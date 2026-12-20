# This file is part of summit_utils.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
from __future__ import annotations

__all__ = [
    "MomentConfig",
    "ShapeMoments",
    "DetectorMoments",
    "makeCutout",
    "annulusBackground",
    "gaussianWeightedCentroid",
    "unweightedMoments",
    "measureStampMoments",
    "decomposeDetector",
    "decomposeExposure",
    "momentsToDataFrame",
    "centroidPsd",
    "PSD_BIN_EDGES",
    "temporalShapeCovariance",
    "temporalMomentCovariance",
    "thirdOrderDecomposition",
    "bandPowerPsd",
    "integralTimescale",
    "summarizeExposure",
    "SCHEMA_VERSION",
]

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from astropy.stats import mad_std, sigma_clipped_stats
from scipy import signal
from scipy.integrate import trapezoid
from scipy.ndimage import gaussian_filter1d

if TYPE_CHECKING:
    from lsst.summit.utils.guiders.reading import GuiderData

_LOG = logging.getLogger(__name__)

# Summary-table schema version (bump when columns change).
# v2: add (Mxx,Myy,Mxy) temporal covariance + their band PSDs/floors.
# v3: add 3rd-moment (coma, trefoil) static/dynamic/cross decomposition.
# v4: add hsm_* (HSM-weighted coadd 2nd+3rd moments) for the matched CCD comparison.
# v5: add tracker flux_med/flux_mean/snr_med per detector (for flux/SNR cuts).
# v6: add centroid fast/slow variance split (Gaussian smooth, 1.6 s FWHM).
SCHEMA_VERSION = 6

# Fixed log-spaced frequency band edges (Hz) for the binned PSDs. 5 bands.
PSD_BIN_EDGES = (0.03, 0.1, 0.2, 0.5, 1.0, 2.5)

# FWHM = 2*sqrt(2*ln 2) * sigma for a Gaussian.
_FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))


@dataclass(frozen=True)
class MomentConfig:
    """Configuration for the guider second-moment decomposition.

    Parameters
    ----------
    apNSigma : `float`
        Aperture radius in units of the (per-detector) Gaussian sigma
        derived from the median HSM FWHM.
    cenNIter : `int`
        Number of iterations for the fixed-width Gaussian weighted
        centroid.
    subtractNoiseFloor : `bool`
        If `True`, subtract the centroid-noise floor ``<err**2>`` from the
        mean per-stamp shape moment and the image-motion covariance.
    """

    apNSigma: float = 4.0
    cenNIter: int = 3
    subtractNoiseFloor: bool = True


@dataclass
class ShapeMoments:
    """A symmetric second-moment matrix, in arcsec**2.

    The traceless combinations ``q1``, ``q2`` carry the shape and ``t``
    the size. These add linearly across a mean coadd (unlike ellipticity).

    Parameters
    ----------
    mxx, myy, mxy : `float`
        Second moments in arcsec**2.
    """

    mxx: float
    myy: float
    mxy: float

    @property
    def q1(self) -> float:
        """Traceless shape moment ``Mxx - Myy`` (arcsec**2)."""
        return self.mxx - self.myy

    @property
    def q2(self) -> float:
        """Traceless shape moment ``2 * Mxy`` (arcsec**2)."""
        return 2.0 * self.mxy

    @property
    def t(self) -> float:
        """Size moment ``Mxx + Myy`` (arcsec**2)."""
        return self.mxx + self.myy


@dataclass
class DetectorMoments:
    """Per-detector second-moment decomposition (all moments arcsec**2).

    Parameters
    ----------
    detector : `str`
        Guide sensor name (e.g. ``R44_SG1``).
    expId : `int`
        Exposure id.
    xfp, yfp : `float`
        Median focal-plane position of the star (mm).
    nStamps : `int`
        Number of stamps contributing.
    noiseFloor : `tuple` [`float`, `float`]
        Centroid-noise floor ``(Nx, Ny)`` in arcsec**2.
    coadd : `ShapeMoments`
        Moments of the mean coadd, centered on the mean weighted centroid.
    stampMean : `ShapeMoments`
        Flux-weighted mean of the per-stamp moments (noise subtracted).
    motion : `ShapeMoments`
        Covariance of the per-stamp weighted centroids (noise subtracted).
    perStamp : `pandas.DataFrame`
        Per-stamp moments and centroids for time-series / PSD analysis.
    """

    detector: str
    expId: int
    xfp: float
    yfp: float
    nStamps: int
    noiseFloor: tuple[float, float]
    coadd: ShapeMoments
    stampMean: ShapeMoments
    motion: ShapeMoments
    perStamp: pd.DataFrame = field(repr=False)
    third: dict[str, float] = field(default_factory=dict, repr=False)
    hsm: dict[str, float] = field(default_factory=dict, repr=False)


def _hsmToDict(mom: dict | None) -> dict[str, float]:
    """Map an ``optatmo.moments_hsm`` result to hsm_* columns (arcsec**n).

    HSM-weighted moments of the coadd, in the guider frame, using the *same*
    estimator as the adjacent-CCD PSF stars -- for an apples-to-apples
    comparison free of the unweighted-vs-weighted confound. moments_hsm uses
    PIFF naming for 2nd order: ``e0=M11=T``, ``e1=M20=Q1``, ``e2=M02=Q2``
    (``e1n/e2n`` are normalized); M21/M12/M30/M03 are coma/trefoil.
    """
    if not mom:
        return {}
    return {
        "hsm_Q1": float(mom["e1"]), "hsm_Q2": float(mom["e2"]), "hsm_T": float(mom["e0"]),
        "hsm_e1": float(mom["e1n"]), "hsm_e2": float(mom["e2n"]),
        "hsm_coma1": float(mom["M21"]), "hsm_coma2": float(mom["M12"]),
        "hsm_tref1": float(mom["M30"]), "hsm_tref2": float(mom["M03"]),
        "hsm_sigma": float(mom.get("sigma_arcsec", np.nan)),
    }


def makeCutout(
    image: np.ndarray, refCenter: tuple[float, float], half: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Square cutout about ``refCenter`` plus its image-frame coordinates.

    Parameters
    ----------
    image : `numpy.ndarray`
        Full ROI image array.
    refCenter : `tuple` [`float`, `float`]
        ``(x, y)`` center in image-frame pixels.
    half : `int`
        Half-width of the cutout in pixels.

    Returns
    -------
    sub : `numpy.ndarray`
        The cutout.
    xx, yy : `numpy.ndarray`
        Image-frame pixel coordinates of ``sub``.
    """
    ix, iy = int(round(refCenter[0])), int(round(refCenter[1]))
    x0, x1 = max(ix - half, 0), min(ix + half + 1, image.shape[1])
    y0, y1 = max(iy - half, 0), min(iy + half + 1, image.shape[0])
    sub = image[y0:y1, x0:x1].astype(float)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return sub, xx, yy


def annulusBackground(
    sub: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    xc: float,
    yc: float,
    rin: float,
    rout: float,
) -> tuple[np.ndarray, float]:
    """Sigma-clipped annulus background subtraction.

    Parameters
    ----------
    sub : `numpy.ndarray`
        Cutout (may contain non-finite pixels).
    xx, yy : `numpy.ndarray`
        Pixel coordinates of ``sub``.
    xc, yc : `float`
        Annulus center (pixels).
    rin, rout : `float`
        Inner and outer annulus radii (pixels).

    Returns
    -------
    subBkg : `numpy.ndarray`
        Background-subtracted cutout.
    bkgStd : `float`
        Robust background standard deviation.
    """
    r2 = (xx - xc) ** 2 + (yy - yc) ** 2
    ann = (r2 >= rin**2) & (r2 <= rout**2) & np.isfinite(sub)
    if ann.sum() < 5:
        return sub, 0.0
    _, med, std = sigma_clipped_stats(sub[ann], sigma=3.0)
    return sub - med, float(std)


def gaussianWeightedCentroid(
    sub: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    xc: float,
    yc: float,
    sigmaW: float,
    nIter: int = 3,
) -> tuple[float, float]:
    """Fixed-width Gaussian weighted centroid, iterated.

    A minimum-variance centroid: the Gaussian weight downweights the noisy
    wings that dominate an unweighted centroid. A fixed width (not adaptive)
    keeps the weighting bias static, so it cancels in the moment
    decomposition. See ``docs/moment_weighting_analysis.md``.

    Parameters
    ----------
    sub : `numpy.ndarray`
        Background-subtracted cutout.
    xx, yy : `numpy.ndarray`
        Pixel coordinates of ``sub``.
    xc, yc : `float`
        Initial centroid guess (pixels).
    sigmaW : `float`
        Gaussian weight width (pixels).
    nIter : `int`
        Number of centroid iterations.

    Returns
    -------
    xc, yc : `float`
        Weighted centroid (pixels).
    """
    for _ in range(nIter):
        g = np.exp(-((xx - xc) ** 2 + (yy - yc) ** 2) / (2.0 * sigmaW**2))
        w = np.where(np.isfinite(sub), sub * g, 0.0)
        tot = w.sum()
        if tot <= 0:
            break
        xc = (w * xx).sum() / tot
        yc = (w * yy).sum() / tot
    return xc, yc


def unweightedMoments(
    sub: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    xc: float,
    yc: float,
    rAper: float,
    third: bool = False,
) -> dict[str, float] | None:
    """Unweighted second moments about a fixed center within an aperture.

    No pixel clipping is applied, so the moments remain a linear function of
    the pixel values and obey the coadd additivity identity. Non-finite
    pixels are treated as zero.

    Parameters
    ----------
    sub : `numpy.ndarray`
        Background-subtracted cutout.
    xx, yy : `numpy.ndarray`
        Pixel coordinates of ``sub``.
    xc, yc : `float`
        Fixed center for the moments (pixels).
    rAper : `float`
        Aperture radius (pixels).

    Returns
    -------
    result : `dict` or `None`
        ``{"flux", "Mxx", "Myy", "Mxy"}`` in pixel**2, or `None` if the
        aperture flux is non-positive.
    """
    r2 = (xx - xc) ** 2 + (yy - yc) ** 2
    ap = (r2 <= rAper**2) & np.isfinite(sub)
    w = np.where(ap, sub, 0.0)
    flux = w.sum()
    if flux <= 0:
        return None
    dx, dy = xx - xc, yy - yc
    out = {
        "flux": float(flux),
        "Mxx": float((w * dx * dx).sum() / flux),
        "Myy": float((w * dy * dy).sum() / flux),
        "Mxy": float((w * dx * dy).sum() / flux),
    }
    if third:
        out["m30"] = float((w * dx * dx * dx).sum() / flux)
        out["m21"] = float((w * dx * dx * dy).sum() / flux)
        out["m12"] = float((w * dx * dy * dy).sum() / flux)
        out["m03"] = float((w * dy * dy * dy).sum() / flux)
    return out


def measureStampMoments(
    image: np.ndarray,
    refCenter: tuple[float, float],
    sigmaW: float,
    rAper: float,
    half: int,
    nIter: int = 3,
    third: bool = True,
) -> dict[str, float] | None:
    """Measure one stamp: weighted centroid then unweighted moments.

    Parameters
    ----------
    image : `numpy.ndarray`
        Full ROI image array.
    refCenter : `tuple` [`float`, `float`]
        Initial ``(x, y)`` centroid guess (image-frame pixels).
    sigmaW : `float`
        Gaussian weight width for the centroid (pixels).
    rAper : `float`
        Aperture radius for the moments (pixels).
    half : `int`
        Cutout half-width (pixels); must contain the background annulus.
    nIter : `int`
        Centroid iterations.

    Returns
    -------
    result : `dict` or `None`
        ``{"flux", "xc", "yc", "Mxx", "Myy", "Mxy"}`` (pixel, pixel**2) or
        `None` on failure.
    """
    sub, xx, yy = makeCutout(image, refCenter, half)
    if not np.any(np.isfinite(sub)):
        return None
    subBkg, _ = annulusBackground(sub, xx, yy, refCenter[0], refCenter[1], rAper, 2 * rAper)
    xc, yc = gaussianWeightedCentroid(subBkg, xx, yy, refCenter[0], refCenter[1], sigmaW, nIter)
    moments = unweightedMoments(subBkg, xx, yy, xc, yc, rAper, third=third)
    if moments is None:
        return None
    moments["xc"] = xc
    moments["yc"] = yc
    return moments


def decomposeDetector(
    guiderData: GuiderData,
    stars: pd.DataFrame,
    detector: str,
    config: MomentConfig | None = None,
    hsmFunc=None,
) -> DetectorMoments | None:
    """Decompose one guide sensor's shape into coadd, stamp-mean, motion.

    Implements the scheme in ``docs/moment_weighting_analysis.md``: a fixed
    Gaussian weighted centroid per stamp, unweighted moments about it, the
    flux-weighted covariance of those centroids for the image motion, and a
    mean coadd centered on the mean weighted centroid. The mean per-stamp
    shape and the motion covariance are noise-floor subtracted.

    Parameters
    ----------
    guiderData : `GuiderData`
        Guider dataset providing ``guiderData[detector, i]`` stamp arrays
        and ``getWcs``.
    stars : `pandas.DataFrame`
        Tracked-star table from `GuiderStarTracker`; must contain columns
        ``detector, stamp, xroi, yroi, xerr, yerr, fwhm, xfp, yfp``.
    detector : `str`
        Guide sensor name to process.
    config : `MomentConfig`, optional
        Measurement configuration.
    hsmFunc : callable, optional
        ``hsmFunc(image, scale, weight)`` returning HSM moments of the coadd cutout,
        with `image` a `numpy.ndarray` in ADU (NaN filled with 0), `scale` in
        arcsec/pixel and `weight` a `bool` array that is `False` on the filled pixels.
        The ``hsm_*`` columns are absent when `None`.

    Returns
    -------
    result : `DetectorMoments` or `None`
        The decomposition, or `None` if no usable stamps were found.
    """
    if config is None:
        config = MomentConfig()

    sub = stars[stars["detector"] == detector].sort_values("stamp")
    if sub.empty:
        return None

    pixscale = guiderData.getWcs(detector).getPixelScale().asArcseconds()
    s2 = pixscale**2  # pixel**2 -> arcsec**2
    sigmaPix = float(np.median(sub["fwhm"])) / (_FWHM_PER_SIGMA * pixscale)
    if not np.isfinite(sigmaPix) or sigmaPix <= 0:
        _LOG.warning("Bad sigma for %s; skipping.", detector)
        return None
    rAper = config.apNSigma * sigmaPix
    half = int(np.ceil(2 * rAper)) + 2

    rows = []
    for _, srow in sub.iterrows():
        image = guiderData[detector, int(srow["stamp"])]
        m = measureStampMoments(
            image, (srow["xroi"], srow["yroi"]), sigmaPix, rAper, half, config.cenNIter
        )
        if m is None:
            continue
        m["stamp"] = int(srow["stamp"])
        m["xerr"] = srow["xerr"]
        m["yerr"] = srow["yerr"]
        rows.append(m)
    if not rows:
        _LOG.warning("No usable stamps for %s.", detector)
        return None
    pm = pd.DataFrame(rows)

    f = pm["flux"].to_numpy()
    wsum = f.sum()
    nx = float(np.nanmean(pm["xerr"].to_numpy() ** 2)) if config.subtractNoiseFloor else 0.0
    ny = float(np.nanmean(pm["yerr"].to_numpy() ** 2)) if config.subtractNoiseFloor else 0.0

    # flux-weighted mean per-stamp moments, noise-floor subtracted (pixel**2)
    mxxS = (f * pm["Mxx"]).sum() / wsum - nx
    myyS = (f * pm["Myy"]).sum() / wsum - ny
    mxyS = (f * pm["Mxy"]).sum() / wsum

    # image motion: flux-weighted covariance of the weighted centroids
    xb, yb = pm["xc"].to_numpy(), pm["yc"].to_numpy()
    xm = (f * xb).sum() / wsum
    ym = (f * yb).sum() / wsum
    vxx = (f * (xb - xm) ** 2).sum() / wsum - nx
    vyy = (f * (yb - ym) ** 2).sum() / wsum - ny
    vxy = (f * (xb - xm) * (yb - ym)).sum() / wsum

    # mean coadd in the raw ROI frame, centered on the mean weighted centroid
    stack = np.array([guiderData[detector, int(s)] for s in pm["stamp"]], dtype=float)
    coadd = np.nanmean(stack, axis=0)
    csub, cxx, cyy = makeCutout(coadd, (xm, ym), half)
    csub, _ = annulusBackground(csub, cxx, cyy, xm, ym, rAper, 2 * rAper)
    mc = unweightedMoments(csub, cxx, cyy, xm, ym, rAper, third=True)
    if mc is None:
        _LOG.warning("Coadd moment measurement failed for %s.", detector)
        return None

    # per-stamp moments in arcsec**2 (2nd) / arcsec**3 (3rd) for the analysis
    s3 = pixscale**3
    perStamp = pm.copy()
    for col in ("Mxx", "Myy", "Mxy"):
        perStamp[col] *= s2
    for col in ("m30", "m21", "m12", "m03"):
        if col in perStamp:
            perStamp[col] *= s3
    perStamp["Q1"] = perStamp["Mxx"] - perStamp["Myy"]
    perStamp["Q2"] = 2.0 * perStamp["Mxy"]
    perStamp["T"] = perStamp["Mxx"] + perStamp["Myy"]
    perStamp["pixscale"] = pixscale

    # 3rd-order static/dynamic/cross decomposition (coma, trefoil)
    third = {}
    if all(c in mc for c in ("m30", "m21", "m12", "m03")) and "m30" in perStamp:
        coadd3rd = {k: mc[k] * s3 for k in ("m30", "m21", "m12", "m03")}
        third = thirdOrderDecomposition(perStamp, coadd3rd)

    # HSM-weighted moments of the coadd, via the injected estimator (same one
    # used for the adjacent-CCD PSF stars) -- matched-algorithm comparison.
    hsm = {}
    if hsmFunc is not None:
        try:
            # Mask the non-finite pixels (ROI-edge padding) rather than count them as
            # zero flux, as the unweighted moments above exclude them.
            mom = hsmFunc(np.nan_to_num(csub, nan=0.0), pixscale, np.isfinite(csub))
            hsm = _hsmToDict(mom)
        except Exception as exc:  # noqa: BLE001 - HSM is best-effort, never fatal
            _LOG.warning("Coadd HSM measurement failed for %s: %s", detector, exc)

    return DetectorMoments(
        detector=detector,
        expId=int(guiderData.expid),
        xfp=float(sub["xfp"].median()),
        yfp=float(sub["yfp"].median()),
        nStamps=len(pm),
        noiseFloor=(nx * s2, ny * s2),
        coadd=ShapeMoments(mc["Mxx"] * s2, mc["Myy"] * s2, mc["Mxy"] * s2),
        stampMean=ShapeMoments(mxxS * s2, myyS * s2, mxyS * s2),
        motion=ShapeMoments(vxx * s2, vyy * s2, vxy * s2),
        perStamp=perStamp,
        third=third,
        hsm=hsm,
    )


def decomposeExposure(
    guiderData: GuiderData,
    stars: pd.DataFrame,
    config: MomentConfig | None = None,
    hsmFunc=None,
) -> dict[str, DetectorMoments]:
    """Decompose every tracked guide sensor in an exposure.

    Parameters
    ----------
    guiderData : `GuiderData`
        Guider dataset.
    stars : `pandas.DataFrame`
        Tracked-star table from `GuiderStarTracker`.
    config : `MomentConfig`, optional
        Measurement configuration.
    hsmFunc : callable, optional
        ``hsmFunc(image, scale, weight)`` passed to `decomposeDetector`,
        with `image` a `numpy.ndarray` in ADU (NaN filled with 0), `scale` in
        arcsec/pixel and `weight` a `bool` array that is `False` on the filled pixels.
        The ``hsm_*`` columns are absent when `None`.

    Returns
    -------
    result : `dict` [`str`, `DetectorMoments`]
        Decomposition keyed by detector name.
    """
    out = {}
    for detector in sorted(stars["detector"].unique()):
        try:
            dm = decomposeDetector(guiderData, stars, detector, config, hsmFunc=hsmFunc)
        except Exception as exc:  # noqa: BLE001 - one bad sensor must not sink the exposure
            _LOG.warning("decomposeDetector failed for %s: %s", detector, exc)
            continue
        if dm is not None:
            out[detector] = dm
    return out


def momentsToDataFrame(decomps: dict[str, DetectorMoments]) -> pd.DataFrame:
    """Flatten a set of decompositions into a tidy long-format table.

    One row per (detector, kind), where ``kind`` is one of ``coadd``,
    ``stamp_mean``, ``motion``, ``stamp+motion``. Suitable as a Snakemake
    per-exposure output that aggregates across many images.

    Parameters
    ----------
    decomps : `dict` [`str`, `DetectorMoments`]
        Output of `decomposeExposure`.

    Returns
    -------
    table : `pandas.DataFrame`
        Columns: ``expId, detector, kind, xfp, yfp, nStamps, Mxx, Myy,
        Mxy, Q1, Q2, T`` (moments in arcsec**2).
    """
    rows = []
    for dm in decomps.values():
        combined = ShapeMoments(
            dm.stampMean.mxx + dm.motion.mxx,
            dm.stampMean.myy + dm.motion.myy,
            dm.stampMean.mxy + dm.motion.mxy,
        )
        for kind, sm in [
            ("coadd", dm.coadd),
            ("stamp_mean", dm.stampMean),
            ("motion", dm.motion),
            ("stamp+motion", combined),
        ]:
            rows.append(
                {
                    "expId": dm.expId,
                    "detector": dm.detector,
                    "kind": kind,
                    "xfp": dm.xfp,
                    "yfp": dm.yfp,
                    "nStamps": dm.nStamps,
                    "Mxx": sm.mxx,
                    "Myy": sm.myy,
                    "Mxy": sm.mxy,
                    "Q1": sm.q1,
                    "Q2": sm.q2,
                    "T": sm.t,
                }
            )
    return pd.DataFrame(rows)


def centroidPsd(
    centroidArcsec: np.ndarray, fs: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """One-sided PSD of a centroid time series, with the variance.

    Uses a Hann-windowed periodogram with linear detrending (removing the
    static mean and any slow drift). By Parseval the integral of the PSD
    approximately equals the variance of the detrended series, which is the
    image-motion moment along that axis. The Hann window suppresses spectral
    leakage (important for the steep tip/tilt slope) at the cost of a small
    (~1%) normalization bias; a boxcar window makes the equality exact.

    Parameters
    ----------
    centroidArcsec : `numpy.ndarray`
        Centroid positions along one axis (arcsec), one value per stamp.
    fs : `float`
        Sampling frequency (Hz), e.g. the guider readout rate.

    Returns
    -------
    freq : `numpy.ndarray`
        Frequencies (Hz).
    psd : `numpy.ndarray`
        Power spectral density (arcsec**2 / Hz).
    variance : `float`
        Integral of the PSD (arcsec**2).
    """
    freq, psd = signal.periodogram(
        centroidArcsec, fs=fs, window="hann", detrend="linear", scaling="density"
    )
    return freq, psd, float(trapezoid(psd, freq))


def temporalShapeCovariance(perStamp: pd.DataFrame) -> dict[str, float]:
    """Temporal covariance of the per-stamp (Q1, Q2, T) series.

    Probes higher-order wavefront fluctuations: T ~ defocus (Z4), Q1/Q2 ~
    defocus x astigmatism (Z4 x Z5, Z4 x Z6). Values in arcsec**4.

    Parameters
    ----------
    perStamp : `pandas.DataFrame`
        Per-stamp moments (arcsec**2) with columns ``Q1, Q2, T``.

    Returns
    -------
    cov : `dict` [`str`, `float`]
        ``var_Q1, var_Q2, var_T, cov_Q1Q2, cov_Q1T, cov_Q2T`` (arcsec**4).
    """
    keys = ["var_Q1", "var_Q2", "var_T", "cov_Q1Q2", "cov_Q1T", "cov_Q2T"]
    m = np.vstack([perStamp["Q1"].to_numpy(), perStamp["Q2"].to_numpy(), perStamp["T"].to_numpy()])
    m = m[:, np.all(np.isfinite(m), axis=0)]
    if m.shape[1] < 2:
        return dict.fromkeys(keys, np.nan)
    c = np.cov(m, bias=True)
    return {
        "var_Q1": float(c[0, 0]), "var_Q2": float(c[1, 1]), "var_T": float(c[2, 2]),
        "cov_Q1Q2": float(c[0, 1]), "cov_Q1T": float(c[0, 2]), "cov_Q2T": float(c[1, 2]),
    }


def temporalMomentCovariance(perStamp: pd.DataFrame) -> dict[str, float]:
    """Temporal covariance of the per-stamp (Mxx, Myy, Mxy) series.

    The (Ixx, Iyy, Ixy) basis, directly comparable to a per-stamp simulation.
    A linear transform of `temporalShapeCovariance` (T=Mxx+Myy, Q1=Mxx-Myy,
    Q2=2*Mxy); both are stored for convenience. Values in arcsec**4.

    Parameters
    ----------
    perStamp : `pandas.DataFrame`
        Per-stamp moments (arcsec**2) with columns ``Mxx, Myy, Mxy``.

    Returns
    -------
    cov : `dict` [`str`, `float`]
        ``var_Mxx, var_Myy, var_Mxy, cov_Mxx_Myy, cov_Mxx_Mxy, cov_Myy_Mxy``.
    """
    keys = ["var_Mxx", "var_Myy", "var_Mxy", "cov_Mxx_Myy", "cov_Mxx_Mxy", "cov_Myy_Mxy"]
    m = np.vstack([perStamp["Mxx"].to_numpy(), perStamp["Myy"].to_numpy(), perStamp["Mxy"].to_numpy()])
    m = m[:, np.all(np.isfinite(m), axis=0)]
    if m.shape[1] < 2:
        return dict.fromkeys(keys, np.nan)
    c = np.cov(m, bias=True)
    return {
        "var_Mxx": float(c[0, 0]), "var_Myy": float(c[1, 1]), "var_Mxy": float(c[2, 2]),
        "cov_Mxx_Myy": float(c[0, 1]), "cov_Mxx_Mxy": float(c[0, 2]), "cov_Myy_Mxy": float(c[1, 2]),
    }


def thirdOrderDecomposition(perStamp: pd.DataFrame, coadd3rd: dict[str, float]) -> dict[str, float]:
    """Static / dynamic / cross split of the 3rd-order moments (coma, trefoil).

    Coma ``(coma1, coma2) = (<u r^2>, <v r^2>)`` and trefoil
    ``(tref1, tref2) = (<u(u^2-3v^2)>, <v(3u^2-v^2)>)``, arcsec^3. By the law of
    total cumulants for the flux-weighted mixture of shifted stamps, the coadd
    3rd moment = static (mean per-stamp) + dynamic (centroid-motion 3rd moment)
    + cross (3 x cov of centroid offset with per-stamp 2nd moment):

        <u^3>   : static <u^3>   + 3 Cov(du, Mxx)              + <du^3>
        <u^2 v> : static <u^2 v> + [Cov(dv,Mxx) + 2 Cov(du,Mxy)] + <du^2 dv>
        <u v^2> : static <u v^2> + [Cov(du,Myy) + 2 Cov(dv,Mxy)] + <du dv^2>
        <v^3>   : static <v^3>   + 3 Cov(dv, Myy)              + <dv^3>

    then coma/trefoil are linear combos. Returns each of coma1/coma2/tref1/tref2
    with suffixes _static, _dyn, _cross, _coadd, and _resid = coadd-(sum).

    NOTE: unlike the 2nd-order additivity (which closes to ~1%), the 3rd-order
    closure is only approximate (``*_resid`` is often tens of %): 3rd moments of
    ~150 stamps are sampling-noisy and the broader coadd is truncated by a
    fixed aperture differently than the per-stamp images. The individual
    ``_static`` (intrinsic coma/trefoil) and ``_dyn`` (centroid-motion skewness)
    terms are robust and are the intended comparison; ``_cross``/``_resid`` are
    diagnostic.

    Parameters
    ----------
    perStamp : `pandas.DataFrame`
        Per-stamp table with ``flux, xc, yc, pixscale`` and arcsec-unit
        ``Mxx, Myy, Mxy`` (arcsec^2) and ``m30, m21, m12, m03`` (arcsec^3),
        the raw 3rd central moments <u^3>, <u^2 v>, <u v^2>, <v^3>.
    coadd3rd : `dict`
        Coadd raw 3rd moments (arcsec^3): ``m30, m21, m12, m03``.
    """
    f = perStamp["flux"].to_numpy()
    wsum = f.sum()

    def wmean(a):
        return float((f * np.asarray(a)).sum() / wsum)

    px = float(perStamp["pixscale"].iloc[0])
    xc, yc = perStamp["xc"].to_numpy(), perStamp["yc"].to_numpy()
    du = (xc - wmean(xc)) * px   # arcsec (wmean(du) = 0)
    dv = (yc - wmean(yc)) * px
    Mxx, Myy, Mxy = (perStamp[k].to_numpy() for k in ("Mxx", "Myy", "Mxy"))

    # raw static / dynamic / cross for <u^3>, <u^2 v>, <u v^2>, <v^3>
    static = (wmean(perStamp["m30"]), wmean(perStamp["m21"]),
              wmean(perStamp["m12"]), wmean(perStamp["m03"]))
    dyn = (wmean(du**3), wmean(du * du * dv), wmean(du * dv * dv), wmean(dv**3))
    cross = (3 * wmean(du * Mxx),
             wmean(dv * Mxx) + 2 * wmean(du * Mxy),
             wmean(du * Myy) + 2 * wmean(dv * Mxy),
             3 * wmean(dv * Myy))
    coadd = (coadd3rd["m30"], coadd3rd["m21"], coadd3rd["m12"], coadd3rd["m03"])

    def combos(u3, u2v, uv2, v3):
        return {"coma1": u3 + uv2, "coma2": u2v + v3,
                "tref1": u3 - 3 * uv2, "tref2": 3 * u2v - v3}

    out = {}
    parts = {"static": combos(*static), "dyn": combos(*dyn),
             "cross": combos(*cross), "coadd": combos(*coadd)}
    for tag, d in parts.items():
        for k, v in d.items():
            out[f"{k}_{tag}"] = float(v)
    for k in ("coma1", "coma2", "tref1", "tref2"):
        out[f"{k}_resid"] = float(parts["coadd"][k]
                                  - (parts["static"][k] + parts["dyn"][k] + parts["cross"][k]))
    return out


def bandPowerPsd(
    series: np.ndarray, fs: float, binEdges: tuple[float, ...] = PSD_BIN_EDGES
) -> tuple[list[float], float]:
    """Band-integrated variance per log-frequency band, plus a noise floor.

    A Hann-windowed, linearly detrended periodogram is integrated over each
    ``[binEdges[i], binEdges[i+1])`` band, so the band powers sum to the
    variance of the (detrended) series and partition it by timescale. The
    floor is the median PSD *density* in the top band (assumed white noise);
    subtract ``floor * (hi - lo)`` from a band to noise-correct it.

    Parameters
    ----------
    series : `numpy.ndarray`
        Time series (one value per stamp). Units u -> band power u**2.
    fs : `float`
        Sampling frequency (Hz).
    binEdges : `tuple` [`float`, ...]
        Band edges (Hz); ``len - 1`` bands.

    Returns
    -------
    bands : `list` [`float`]
        Band-integrated variance per band (NaN if a band has < 2 samples).
    floor : `float`
        White-noise PSD density (u**2 / Hz) from the top band.
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    nBands = len(binEdges) - 1
    if x.size < 4:
        return [np.nan] * nBands, np.nan
    freq, psd = signal.periodogram(x, fs=fs, window="hann", detrend="linear", scaling="density")
    bands = []
    for lo, hi in zip(binEdges[:-1], binEdges[1:]):
        m = (freq >= lo) & (freq < hi)
        bands.append(float(trapezoid(psd[m], freq[m])) if m.sum() >= 2 else np.nan)
    top = (freq >= binEdges[-2]) & (freq <= binEdges[-1])
    floor = float(np.nanmedian(psd[top])) if top.any() else np.nan
    return bands, floor


def integralTimescale(series: np.ndarray, fs: float) -> float:
    """Integral autocorrelation timescale (s) of a detrended series.

    ``tau = dt * (0.5 + sum_k rho_k)`` over positive lags up to the first
    zero crossing of the normalized autocorrelation ``rho`` -- a coherence
    time for the fluctuations (e.g. the image-motion wander timescale).

    Parameters
    ----------
    series : `numpy.ndarray`
        Time series (one value per stamp), uniformly sampled.
    fs : `float`
        Sampling frequency (Hz).

    Returns
    -------
    tau : `float`
        Integral timescale in seconds (NaN if too few points).
    """
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return np.nan
    t = np.arange(x.size)
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    var = float(np.dot(x, x))
    if var <= 0:
        return np.nan
    acf = np.correlate(x, x, mode="full")[x.size - 1:] / var
    tau = 0.0
    for k in range(1, acf.size):
        if acf[k] <= 0:
            break
        tau += acf[k]
    return float((0.5 + tau) / fs)


def _flattenMoments(sm: "ShapeMoments", suffix: str) -> dict[str, float]:
    """Flatten a ShapeMoments into ``{Mxx_suffix, ..., Q1_suffix, ...}``."""
    return {
        f"Mxx_{suffix}": sm.mxx, f"Myy_{suffix}": sm.myy, f"Mxy_{suffix}": sm.mxy,
        f"Q1_{suffix}": sm.q1, f"Q2_{suffix}": sm.q2, f"T_{suffix}": sm.t,
    }


def centroidVarianceSplit(da, dz, fwhmStamps, noiseVar=0.0):
    """Fast/slow split of the centroid motion via Gaussian smoothing.

    ``slow`` = variance of the Gaussian-smoothed (dalt, daz) series (motion above
    the smoothing timescale); ``fast`` = variance of the residual (below it),
    both summed over the two axes (arcsec**2). White measurement noise
    ``noiseVar`` (per axis) is subtracted using the smoother's retained power.
    Centroid motion is scale-free (no knee), so a fixed FWHM is used.
    """
    if fwhmStamps <= 0:
        return np.nan, np.nan
    sig = fwhmStamps / 2.3548
    sumk2 = 1.0 / (2.0 * np.sqrt(np.pi) * sig)      # noise power kept by the smoother
    vslow = vfast = 0.0
    for a in (da, dz):
        a = np.asarray(a, float)
        a = a[np.isfinite(a)]
        if len(a) < 6:
            return np.nan, np.nan
        sm = gaussian_filter1d(a, sig, mode="reflect")
        vslow += float(np.var(sm)) - noiseVar * sumk2
        vfast += float(np.var(a - sm)) - noiseVar * (1.0 - sumk2)
    return vslow, vfast


def summarizeExposure(
    guiderData: GuiderData,
    stars: pd.DataFrame,
    decomps: dict[str, DetectorMoments],
    guiderHz: float = 5.0,
    psdBinEdges: tuple[float, ...] = PSD_BIN_EDGES,
    provenance: dict | None = None,
    residualScale: float = 5.0,
    cenSmoothSec: float = 1.6,
) -> pd.DataFrame:
    """Build the per-(expId, detector) summary table (one row per sensor).

    Combines the moment decomposition, temporal (Q1,Q2,T) covariance, binned
    PSDs of the centroid and shape series, integral timescales, per-stamp HSM
    shape summaries, and the exposure-level `GuiderMetricsBuilder` metrics
    (broadcast to every sensor row) for comparison.

    Parameters
    ----------
    guiderData : `GuiderData`
        Guider dataset (for exposure metadata).
    stars : `pandas.DataFrame`
        Tracked-star table from `GuiderStarTracker`.
    decomps : `dict` [`str`, `DetectorMoments`]
        Output of `decomposeExposure`.
    guiderHz : `float`
        Guider readout rate (Hz) for the PSDs / timescales.
    psdBinEdges : `tuple` [`float`, ...]
        Frequency band edges (Hz) for the binned PSDs.
    provenance : `dict`, optional
        Extra columns to attach to every row (e.g. code versions, config).

    Returns
    -------
    table : `pandas.DataFrame`
        One row per tracked sensor (the G1 schema).
    """
    from lsst.summit.utils.guiders.metrics import GuiderMetricsBuilder

    expId = int(guiderData.expid)
    dayObs, seqNum = expId // 100000, expId % 100000

    # exposure-level defaults (GuiderMetricsBuilder), broadcast to all sensors
    gmRow: dict[str, float] = {}
    try:
        gm = GuiderMetricsBuilder(stars, nMissingStamps=int(guiderData.nMissingStamps),
                                  residualScale=residualScale).buildMetrics(expId)
        if not gm.empty:
            gmRow = {f"gm_{c}": gm.iloc[0][c] for c in gm.columns}
    except Exception as exc:  # noqa: BLE001 - metrics are best-effort
        _LOG.warning("GuiderMetricsBuilder failed for %s: %s", expId, exc)
    with np.errstate(invalid="ignore"):
        jitter = float(np.hypot(mad_std(stars["dalt"], ignore_nan=True),
                                mad_std(stars["daz"], ignore_nan=True)))

    meta = {
        "expId": expId, "dayObs": dayObs, "seqNum": seqNum,
        "filter": guiderData.header.get("filter", "UNKNOWN"),
        "mjd": float(guiderData.obsTime.mjd), "alt": float(guiderData.alt),
        "az": float(guiderData.az), "camRotAngle": float(guiderData.camRotAngle),
        "exptime": float(guiderData.guiderDurationSec),
    }
    prov = provenance or {}

    def _row(det, dm):
        pm = dm.perStamp.sort_values("stamp")
        pixscale = float(pm["pixscale"].iloc[0])
        sub = stars[stars["detector"] == det]

        dx = ((pm["xc"] - pm["xc"].mean()) * pixscale).to_numpy()
        dy = ((pm["yc"] - pm["yc"].mean()) * pixscale).to_numpy()
        psd_dx, floor_dx = bandPowerPsd(dx, guiderHz, psdBinEdges)
        psd_dy, floor_dy = bandPowerPsd(dy, guiderHz, psdBinEdges)
        psd_Q1, floor_Q1 = bandPowerPsd(pm["Q1"].to_numpy(), guiderHz, psdBinEdges)
        psd_Q2, floor_Q2 = bandPowerPsd(pm["Q2"].to_numpy(), guiderHz, psdBinEdges)
        psd_T, floor_T = bandPowerPsd(pm["T"].to_numpy(), guiderHz, psdBinEdges)
        psd_Mxx, floor_Mxx = bandPowerPsd(pm["Mxx"].to_numpy(), guiderHz, psdBinEdges)
        psd_Myy, floor_Myy = bandPowerPsd(pm["Myy"].to_numpy(), guiderHz, psdBinEdges)
        psd_Mxy, floor_Mxy = bandPowerPsd(pm["Mxy"].to_numpy(), guiderHz, psdBinEdges)

        # centroid motion fast/slow split (Gaussian smooth at cenSmoothSec)
        cen_slow = cen_fast = np.nan
        if {"dalt", "daz"} <= set(sub.columns):
            ss = sub.sort_values("stamp")
            nvar = 0.0
            if {"xerr", "yerr"} <= set(ss.columns):
                nvar = 0.5 * (np.nanmedian(ss["xerr"].to_numpy()**2)
                              + np.nanmedian(ss["yerr"].to_numpy()**2)) * pixscale**2
            cen_slow, cen_fast = centroidVarianceSplit(
                ss["dalt"].to_numpy(), ss["daz"].to_numpy(), cenSmoothSec * guiderHz, nvar)

        row = {
            **meta,
            "detector": det, "detid": int(guiderData.getGuiderDetNum(det)),
            "nStamps": int(dm.nStamps), "xfp": dm.xfp, "yfp": dm.yfp,
            **_flattenMoments(dm.coadd, "coadd"),
            **_flattenMoments(dm.stampMean, "stamp"),
            **_flattenMoments(dm.motion, "motion"),
            "Nx": dm.noiseFloor[0], "Ny": dm.noiseFloor[1],
            "resid_Q1": dm.coadd.q1 - (dm.stampMean.q1 + dm.motion.q1),
            "resid_Q2": dm.coadd.q2 - (dm.stampMean.q2 + dm.motion.q2),
            "resid_T": dm.coadd.t - (dm.stampMean.t + dm.motion.t),
            "frac_Q1_static": dm.stampMean.q1 / (dm.stampMean.q1 + dm.motion.q1),
            "frac_Q2_static": dm.stampMean.q2 / (dm.stampMean.q2 + dm.motion.q2),
            **temporalShapeCovariance(pm),
            **temporalMomentCovariance(pm),
            **dm.third,
            **dm.hsm,
            "psd_dx": psd_dx, "psd_dy": psd_dy,
            "psd_Q1": psd_Q1, "psd_Q2": psd_Q2, "psd_T": psd_T,
            "psd_Mxx": psd_Mxx, "psd_Myy": psd_Myy, "psd_Mxy": psd_Mxy,
            "psd_dx_floor": floor_dx, "psd_dy_floor": floor_dy,
            "psd_Q1_floor": floor_Q1, "psd_Q2_floor": floor_Q2, "psd_T_floor": floor_T,
            "psd_Mxx_floor": floor_Mxx, "psd_Myy_floor": floor_Myy, "psd_Mxy_floor": floor_Mxy,
            "tau_x": integralTimescale(dx, guiderHz), "tau_y": integralTimescale(dy, guiderHz),
            "e1_med": float(sub["e1"].median()), "e2_med": float(sub["e2"].median()),
            "fwhm_med": float(sub["fwhm"].median()),
            "e1_rms": float(mad_std(sub["e1"], ignore_nan=True)),
            "e2_rms": float(mad_std(sub["e2"], ignore_nan=True)),
            "fwhm_rms": float(mad_std(sub["fwhm"], ignore_nan=True)),
            # tracker (summit_utils) flux/SNR per detector -- a flux/SNR cut here
            # separates real stars from no-star cases that give spurious T/Q.
            "flux_med": float(sub["flux"].median()) if "flux" in sub else np.nan,
            "flux_mean": float(sub["flux"].mean()) if "flux" in sub else np.nan,
            "snr_med": float(sub["snr"].median()) if "snr" in sub else np.nan,
            # centroid motion split above/below the smoothing timescale (arcsec**2)
            "cen_var_slow": cen_slow, "cen_var_fast": cen_fast, "cen_smooth_sec": cenSmoothSec,
            "jitter_altaz": jitter,
            "schema_version": SCHEMA_VERSION,
            "psd_bin_edges": list(psdBinEdges),
            **gmRow,
            **prov,
        }
        return row

    rows = []
    for det, dm in decomps.items():
        try:
            rows.append(_row(det, dm))
        except Exception as exc:  # noqa: BLE001 - one bad sensor must not sink the summary
            _LOG.warning("summarizeExposure row failed for %s: %s", det, exc)
    return pd.DataFrame(rows)
