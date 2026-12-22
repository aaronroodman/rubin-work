"""Image-position (Z2, Z3) response of the telescope to each DOF, by batoid ray trace.

The optics are those of the ``smatrix/sparse_fit`` donut scan behind ``fitted_smatrix``:
the batoid fiducial ``LSST_r.yaml`` perturbed by batoid_rubin ``LSSTBuilder`` (ZCS) with
DOF amplitudes in the ts_ofc convention of the stored sensitivity matrix (batoid DOF = F·d,
F = −1 on M2 and Camera dy and Ry, `compute_smatrix.OFC_Y_SIGN_FLIP`). Defocus is ts_wep's
`Instrument._applyBatoidOffsets`: the camera ±1.5 mm for the full-array mode (FAM,
``LsstFamCam``), the detector ±1.5 mm for the corner wavefront sensors (CWFS, ``LsstCam``).

Image positions are on the detector, in its own frame, which moves with the camera; with
the camera rotator at 0 deg that frame is OCS. Per field point, four measures of where the
image is, µm:

- ``chief``: the chief ray;
- ``centroid``: the mean of the unvignetted rays of a uniform pupil grid (the G-tilt);
- ``ztilt``: the chief ray plus the Noll 2, 3 Zernikes of the wavefront about it, as a
  displacement (the Z-tilt);
- ``template``: the position of a binary template of the unperturbed donut (10 µm
  pixels, as ts_wep makes one) that maximizes its correlation with the image blurred by
  1 arcsec FWHM seeing, as ts_wep's donut recentering finds it, solved to sub-pixel.

`z2_calibration` gives the image displacement per µm of Noll 2 and 3 in the sign of
`batoid.zernike` (and so of the sensitivity matrix), which converts a displacement into
the Z2, Z3 that would make it. That sign is opposite to a stop-plane `batoid.OPDScreen`:
a screen of +1 µm Noll j reads back as −1 µm from `batoid.zernikeGQ`.
"""
import os
from pathlib import Path

import numpy as np

from . import compute_smatrix as cs

__all__ = ["BAND", "CONFIGS", "DOF_SIGN", "PositionTracer"]

BAND = "r"
CONFIGS = ("focus", "fam", "cwfs")
"""In focus (a star), FAM donut (camera offset), CWFS donut (detector offset)."""

DOF_SIGN = np.ones(50)
DOF_SIGN[cs.OFC_Y_SIGN_FLIP] = -1.0

_INSTRUMENT = {"focus": "LsstCam", "fam": "LsstFamCam", "cwfs": "LsstCam"}
_PIXEL_UM = 10.0
_FINE_UM = 2.5
_SEEING_SIGMA_UM = 50.0 / 2.3548     # 1 arcsec FWHM at 0.2 arcsec per 10 µm pixel


class PositionTracer:
    """Ray-traced image positions of the scan's optics.

    Parameters
    ----------
    band : `str`, optional
        Filter band of the fiducial and of the ts_wep wavelength.
    data_dir : `str`, optional
        batoid_rubin data directory.
    bend_dir : `str`, optional
        Bending-mode subdirectory of ``data_dir``.
    grid_nx : `int`, optional
        Pupil grid size for the centroid and the image.
    """

    def __init__(self, band=BAND, data_dir=cs.DEFAULT_DATA_DIR, bend_dir="bend",
                 grid_nx=512):
        import batoid
        from lsst.ts.wep.instrument import Instrument

        os.environ["BATOID_RUBIN_DATA_DIR"] = str(data_dir)
        self.batoid = batoid
        self.fiducial = batoid.Optic.fromYaml(f"LSST_{band}.yaml")
        self.kwargs = cs._builder_kwargs(data_dir, bend_dir)
        self.instr = {n: Instrument(configFile=f"policy:instruments/{n}.yaml")
                      for n in set(_INSTRUMENT.values())}
        i = self.instr["LsstCam"]
        self.wavelength = i.wavelength[band] if isinstance(i.wavelength, dict) else \
            i.wavelength[i.refBand]
        self.grid_nx = grid_nx
        self._optics = {}
        self._templates = {}

    def optic(self, dof=None):
        """Perturbed in-focus telescope.

        Parameters
        ----------
        dof : `numpy.ndarray`, optional
            50 DOF in the ts_ofc convention, µm and deg; None for the fiducial.
        """
        if dof is None or not np.any(dof):
            return self.fiducial
        key = tuple(np.round(np.asarray(dof, float), 12))
        if key not in self._optics:
            from batoid_rubin import LSSTBuilder
            b = (np.asarray(dof, float) * DOF_SIGN).tolist()
            self._optics[key] = LSSTBuilder(self.fiducial, **self.kwargs).with_aos_dof(
                b).build()
        return self._optics[key]

    def _configured(self, optic, config, side):
        if config == "focus":
            return optic
        sign = +1 if side == "extra" else -1
        return self.instr[_INSTRUMENT[config]]._applyBatoidOffsets(optic, sign)

    def _rays(self, optic, thx, thy):
        rv = self.batoid.RayVector.asGrid(optic=optic, wavelength=self.wavelength,
                                         theta_x=thx, theta_y=thy, nx=self.grid_nx)
        rv = optic.trace(rv)
        ok = ~rv.vignetted
        return rv.x[ok] * 1e6, rv.y[ok] * 1e6

    def measure(self, optic, thx_deg, thy_deg, config="focus", side="extra",
                template=False):
        """Image positions at one field point.

        Parameters
        ----------
        optic : `batoid.Optic`
            In-focus telescope, from `optic`.
        thx_deg, thy_deg : `float`
            Field angle, deg, batoid (CCS) frame.
        config : `str`, optional
            One of `CONFIGS`.
        side : `str`, optional
            ``"intra"`` or ``"extra"``; ignored in focus.
        template : `bool`, optional
            Also find the template-match centre.

        Returns
        -------
        pos : `dict`
            ``chief``, ``centroid``, ``ztilt`` and, if asked, ``template``: (x, y), µm on
            the detector. ``zrel``: Noll 2, 3 about the chief ray, µm of wavefront.
        """
        b = self.batoid
        th = np.deg2rad([thx_deg, thy_deg])
        opt = self._configured(optic, config, side)
        chief = opt.trace(b.RayVector.fromStop(0.0, 0.0, optic=opt,
                                               wavelength=self.wavelength,
                                               theta_x=th[0], theta_y=th[1]))
        c = np.array([chief.x[0], chief.y[0]]) * 1e6
        x, y = self._rays(opt, *th)
        cen = np.array([x.mean(), y.mean()])
        zrel = b.zernikeGQ(opt, *th, self.wavelength, jmax=3, eps=opt.pupilObscuration,
                           rings=8, reference="chief")[2:4] * self.wavelength * 1e6
        out = {"chief": c, "centroid": cen, "zrel": zrel,
               "ztilt": c + self.z2_calibration() @ zrel}
        if template:
            key = (config, side, round(thx_deg, 9), round(thy_deg, 9))
            if key not in self._templates:
                fx, fy = self._rays(self._configured(self.fiducial, config, side), *th)
                f0 = np.array([fx.mean(), fy.mean()])
                self._templates[key] = (f0, _template(fx - f0[0], fy - f0[1]))
            f0, tmpl = self._templates[key]
            out["template"] = f0 + _match(x - f0[0], y - f0[1], tmpl, cen - f0)
        return out

    def z2_calibration(self):
        """Image displacement per µm of Noll 2 and 3, batoid Zernike sign, µm per µm.

        Returns
        -------
        cal : `numpy.ndarray`
            Shape (2, 2): column j is the (x, y) centroid displacement per µm of Noll
            2 (j = 0) or 3 (j = 1), at the field centre, in focus; about −4.21 on the
            diagonal.
        """
        if not hasattr(self, "_cal"):
            b = self.batoid
            i = self.instr["LsstCam"]
            x0 = np.array([m.mean() for m in self._rays(self.fiducial, 0.0, 0.0)])
            cal = np.zeros((2, 2))
            for col, j in enumerate((2, 3)):
                coef = np.zeros(j + 1)
                coef[j] = 1e-6
                scr = b.OPDScreen(b.Plane(), b.Zernike(coef, R_outer=i.radius,
                                                       R_inner=i.radius * i.obscuration),
                                  name="TiltScreen",
                                  coordSys=self.fiducial.stopSurface.coordSys,
                                  inMedium=self.fiducial.inMedium,
                                  outMedium=self.fiducial.inMedium)
                opt = self.fiducial.withInsertedOptic(before="M1", item=scr)
                cal[:, col] = np.array([m.mean() for m in self._rays(opt, 0.0, 0.0)]) - x0
            self._cal = -cal               # screen +1 µm reads as −1 µm in batoid.zernike
        return self._cal


def _template(x, y, half_um=1000.0):
    """Binary template from rays about its centre, blurred by the seeing, as an
    interpolator on a 2.5 µm grid (correlating a blurred image with a binary template
    equals correlating the image with the blurred template)."""
    from scipy.interpolate import RegularGridInterpolator
    from scipy.ndimage import gaussian_filter

    n = int(2 * half_um / _PIXEL_UM)
    h, *_ = np.histogram2d(y, x, bins=n, range=[[-half_um, half_um]] * 2)
    k = int(_PIXEL_UM / _FINE_UM)
    fine = np.kron((h > 0).astype(float), np.ones((k, k)))
    fine = gaussian_filter(fine, _SEEING_SIGMA_UM / _FINE_UM)
    g = -half_um + _FINE_UM * (np.arange(n * k) + 0.5)
    return RegularGridInterpolator((g, g), fine, bounds_error=False, fill_value=0.0)


def _match(x, y, tmpl, start):
    """Template offset (x, y), µm, maximizing the summed template over the rays."""
    from scipy.optimize import minimize

    def neg(s):
        return -tmpl(np.column_stack([y - s[1], x - s[0]])).sum()

    r = minimize(neg, np.asarray(start, float), method="Nelder-Mead",
                 options={"xatol": 1e-3, "fatol": 1e-9 * abs(neg(start)), "maxiter": 400})
    return r.x
