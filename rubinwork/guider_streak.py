"""Guide-star readout streaks: reading, star census, selection, per-row series and spectra.

A bright guide star keeps illuminating its CCD row while the ROI is clocked out, so each
charge packet that crosses that row picks up light at one time set by the sequencer
(`rubinwork.guider_readout`). During the slow line reads the packets cross every
``t_line`` (0.727 ms for a 200-column ROI): the slow streak samples the star's
serial-direction centroid at about 1.4 kHz.

Everything here works in the amplifier readout frame of ``guider_raw`` (row 0 next to the
serial register) and writes no data; the ``guider_streaks`` product calls it.

Bias is the column median of the two shutter-closed stamps 0 and 1, which leaves the streak
in place because no light reaches the CCD during those stamps.
"""

import contextlib
import shutil
import tempfile
import zipfile

import numpy as np
from scipy.ndimage import median_filter

from .guider_readout import GuiderTiming, fit_stamp_clock, line_time, star_crossing
from .guider_roi import amp_name, amp_to_dvcs

__all__ = [
    "PIX_ARCSEC",
    "local_guider_file",
    "read_guider",
    "frame_axes",
    "census",
    "select",
    "cutout",
    "series",
    "spectra",
]

PIX_ARCSEC = 0.2          # arcsec per guider pixel
CORRUPT_RAW_ADU = 20000.0  # raw ADU no light can reach in a closed stamp; bias ~14000
N_CLOSED = 2              # shutter-closed stamps used for the bias
HALF_COL = 4              # streak columns: star column +/- HALF_COL
BKG_COLS = (12, 30)       # side bands, columns from the star
CUT_HALF = 30             # stored cutout: star column +/- CUT_HALF
PSEUDO_OFFSET = 40        # columns from the star for the pseudo-centroid control
EDGE = 10                 # rows dropped at each end of a slow run (PSF wings, boundary)
MAX_MEDIAN_STAMPS = 400   # stamps in the census median image


@contextlib.contextmanager
def local_guider_file(uri):
    """Local path of a ``guider_raw`` Butler URI, for `read_guider`.

    Raws older than the embargo window sit in ``/repo/main`` inside one zip per exposure
    (``...zip#zip-path=<member>``), which fitsio cannot open; the member is extracted to
    a temporary file.

    Parameters
    ----------
    uri : `lsst.resources.ResourcePath` or `str`
        From ``butler.getURI``, or a URL of the same form.

    Yields
    ------
    path : `str`
        Local file path, valid inside the ``with`` block.
    """
    from lsst.resources import ResourcePath

    url = uri if isinstance(uri, str) else uri.geturl()
    if url.startswith("file://") and "#zip-path=" in url:
        zpath, member = url[len("file://"):].split("#zip-path=", 1)
        with zipfile.ZipFile(zpath) as z, tempfile.NamedTemporaryFile(suffix=".fits") as tmp:
            shutil.copyfileobj(z.open(member), tmp)
            tmp.flush()
            yield tmp.name
    else:
        with ResourcePath(uri).as_local() as loc:
            yield loc.ospath


def read_guider(path):
    """Read a ``guider_raw`` file.

    Parameters
    ----------
    path : `str`
        Local path.

    Returns
    -------
    header : `dict`
        Primary header.
    cube : `numpy.ndarray`
        Raw ADU, shape ``(n_stamps, ROIROWS, ROICOLS)``, `numpy.int32`.
    stmp_mjd : `numpy.ndarray`
        ``STMPTIME`` of each stamp, MJD (TAI).

    Notes
    -----
    fitsio, because astropy is ~10x slower on the 100+ tile-compressed HDUs. Older files
    end with two binary tables; only image HDUs are stamps.
    """
    import fitsio

    with fitsio.FITS(str(path)) as f:
        hd = f[0].read_header()
        header = {k: hd[k] for k in hd.keys()}
        idx = [i for i in range(1, len(f)) if f[i].get_exttype() == "IMAGE_HDU"]
        cube = None
        for j, i in enumerate(idx):  # filled in place: a list then np.array doubles memory
            a = f[i].read()
            if cube is None:
                cube = np.empty((len(idx),) + a.shape, dtype=np.int32)
            cube[j] = a
        if cube is None:
            cube = np.zeros((0, 0, 0), dtype=np.int32)
        stmp_mjd = np.array([float(f[i].read_header()["STMPTMJD"]) for i in idx])
    return header, cube, stmp_mjd


def frame_axes(detector, amp):
    """DVCS axes of the parallel and serial directions of an amplifier.

    Parameters
    ----------
    detector : `lsst.afw.cameraGeom.Detector`
        The guide sensor.
    amp : `str`
        Amplifier name, e.g. ``'C14'``.

    Returns
    -------
    axes : `dict`
        ``par_axis``, ``ser_axis`` (``'x'`` or ``'y'``) and ``par_sign``, ``ser_sign``
        (+1 if the amplifier row or column increases with that DVCS coordinate).
    """
    out = {}
    for name, test in (("par", np.tile(np.arange(4.0)[:, None], (1, 4))),
                       ("ser", np.tile(np.arange(4.0)[None, :], (4, 1)))):
        dv = amp_to_dvcs(test, detector, amp)
        dy, dx = dv[-1, 0] - dv[0, 0], dv[0, -1] - dv[0, 0]
        if abs(dy) > abs(dx):
            out[f"{name}_axis"], out[f"{name}_sign"] = "y", int(np.sign(dy))
        else:
            out[f"{name}_axis"], out[f"{name}_sign"] = "x", int(np.sign(dx))
    return out


def _bias(cube):
    return np.median(cube[:N_CLOSED].reshape(-1, cube.shape[2]), axis=0)


def _slow_rows(dwell, t_line, in_cycle):
    """Slow-streak stamp rows above and below the star, trimmed by EDGE at each end."""
    slow = np.isclose(dwell, t_line, rtol=1e-6)
    out = {}
    for side, mask in (("hi", slow & in_cycle), ("lo", slow & ~in_cycle)):
        rows = np.where(mask)[0]
        out[side] = rows[EDGE:-EDGE] if len(rows) > 2 * EDGE else rows[:0]
    return out


def census(header, cube, stmp_mjd, detector, timing=GuiderTiming()):
    """Census row for one guider file: configuration, clock, star, streak geometry, flags.

    Parameters
    ----------
    header : `dict`
        Primary header from `read_guider`.
    cube : `numpy.ndarray`
        Raw stamps.
    stmp_mjd : `numpy.ndarray`
        ``STMPTIME`` per stamp, MJD (TAI).
    detector : `lsst.afw.cameraGeom.Detector`
        The guide sensor.
    timing : `GuiderTiming`, optional
        Sequencer timing.

    Returns
    -------
    row : `dict`
        Peaks and fluxes are ADU above the column bias; ``stamp0_mjd`` is the fitted
        readout start of stamp 0 (MJD, TAI); ``period_s`` and ``stmp_rms_s`` in seconds.
    """
    keys = ("ROIROW", "ROICOL", "ROIROWS", "ROICOLS", "ROIMILLI", "ROISEG", "ROIFLUSH",
            "N_STAMPS", "GDSSTART", "RAFTBAY", "CCDSLOT")
    row = {k.lower(): header.get(k) for k in keys}
    amp = amp_name(header)
    row.update(det_name=detector.getName(), detector=detector.getId(), amp=amp,
               n_stamps_read=int(cube.shape[0]))
    row.update(frame_axes(detector, amp))
    row["n_corrupt_closed"] = int((cube[:N_CLOSED] > CORRUPT_RAW_ADU).sum())
    if cube.shape[0] < N_CLOSED + 3:  # also files of 0 or 1 stamps, with no clock to fit
        return row
    t0, period, rms = fit_stamp_clock((stmp_mjd - stmp_mjd[0]) * 86400.0)
    row.update(stamp0_mjd=stmp_mjd[0] + t0 / 86400.0, period_s=period, stmp_rms_s=rms)
    bias = _bias(cube).astype(np.float32)

    def win(r0, r1, c0, c1, k=slice(None)):  # bias-subtracted float, only where needed
        return cube[k, r0:r1, c0:c1].astype(np.float32) - bias[c0:c1]

    # Median image from at most MAX_MEDIAN_STAMPS stamps: a long file is GB as float.
    k_img = np.unique(np.linspace(N_CLOSED, cube.shape[0] - 1, MAX_MEDIAN_STAMPS).astype(int))
    img = np.median(win(0, cube.shape[1], 0, cube.shape[2], k_img), axis=0)
    sm = median_filter(img, size=3)
    s, c = (int(v) for v in np.unravel_index(int(np.argmax(sm)), sm.shape))
    r0, r1, c0, c1 = max(s - 4, 0), s + 5, max(c - 4, 0), c + 5
    peaks = win(r0, r1, c0, c1, slice(N_CLOSED, None)).max(axis=(1, 2))
    core = img[r0:r1, c0:c1]
    box = win(max(s - 7, 0), s + 8, max(c - 7, 0), c + 8).sum(axis=(1, 2))
    open_ = box > 0.5 * np.median(box[N_CLOSED:])
    # Isolation: brightest other source within the cutout columns, away from the star.
    w = np.r_[max(c - CUT_HALF, 0):max(c - 8, 0), c + 9:min(c + CUT_HALF + 1, img.shape[1])]
    other = float(sm[:, w].max()) if len(w) else 0.0
    row.update(star_row=s, star_col=c, peak_med=float(np.median(peaks)),
               peak_p95=float(np.percentile(peaks, 95)), peak_max=float(peaks.max()),
               n_flat=int((core > 0.99 * core.max()).sum()),
               flux_med=float(np.median(box[open_])) if open_.any() else np.nan,
               n_open=int(open_.sum()),
               first_open=int(np.argmax(open_)) if open_.any() else -1,
               other_peak_frac=other / max(float(sm.max()), 1.0))
    t_line = line_time(timing, row["roicols"])
    _, dwell, in_cycle = star_crossing(s, row["roirow"], row["roirows"], row["roicols"],
                                       period, timing, row["roiflush"] or 2)
    sl = _slow_rows(dwell, t_line, in_cycle)
    row.update(t_line_s=t_line, n_slow_hi=len(sl["hi"]), n_slow_lo=len(sl["lo"]))
    return row


def select(row, cuts, plateau):
    """Apply the star selection to a census row.

    Parameters
    ----------
    row : `dict`
        From `census`.
    cuts : `dict`
        ``configs`` (list of ``[ROIROWS, ROIMILLI]``), ``max_corrupt_closed``,
        ``min_peak_adu``, ``max_flat_px``, ``sat_fraction``, ``col_margin_px``,
        ``min_slow_rows``, ``max_other_peak_frac``.
    plateau : `float`
        Saturation plateau of the star's amplifier, ADU above bias.

    Returns
    -------
    reason : `str`
        ``''`` if selected, else the first cut it fails.
    """
    if [row.get("roirows"), row.get("roimilli")] not in [list(c) for c in cuts["configs"]]:
        return "config"
    if row["n_corrupt_closed"] >= cuts["max_corrupt_closed"]:
        return "corrupt"
    if "star_row" not in row:
        return "no_stamps"
    if row["peak_med"] < cuts["min_peak_adu"]:
        return "faint"
    if row["n_flat"] > cuts["max_flat_px"] or row["peak_max"] >= cuts["sat_fraction"] * plateau:
        return "saturated"
    m = cuts["col_margin_px"]
    if not (m <= row["star_col"] < row["roicols"] - m) or not (5 <= row["star_row"] < row["roirows"] - 5):
        return "edge"
    if max(row["n_slow_hi"], row["n_slow_lo"]) < cuts["min_slow_rows"]:
        return "no_slow_streak"
    if row["other_peak_frac"] > cuts["max_other_peak_frac"]:
        return "not_isolated"
    return ""


def cutout(cube, star_col):
    """Raw cutout of the star columns +/- `CUT_HALF`, clipped to the ROI.

    Returns
    -------
    cut : `numpy.ndarray`
        Raw ADU, shape ``(n_stamps, ROIROWS, n_cols)``.
    col0 : `int`
        ROI column of the cutout's first column.
    """
    col0 = max(star_col - CUT_HALF, 0)
    return cube[:, :, col0:min(star_col + CUT_HALF + 1, cube.shape[2])], col0


def series(cube, row, timing=GuiderTiming()):
    """Per-(stamp, slow row) series of the streak.

    Parameters
    ----------
    cube : `numpy.ndarray`
        Raw stamps.
    row : `dict`
        Census row of this file.
    timing : `GuiderTiming`, optional
        Sequencer timing.

    Returns
    -------
    out : `dict` of `numpy.ndarray`
        One entry per sample: ``stamp``, ``row``, ``side`` (``'hi'`` or ``'lo'``),
        ``t_mjd`` (TAI time the packet sat on the star row), ``dwell_s``, ``flux_adu``
        (star columns summed, side-band level removed), ``xc_arcsec`` (first moment from
        the star column), ``xw_arcsec`` (RMS width), ``pxc_arcsec`` (same estimator on
        star-free columns, normalized by the star flux), ``lvl_adu`` (side-band level per
        pixel). A lower-side sample of stamp k collected its light in cycle k - 1, so it
        needs stamps k - 1 and k both open.
    """
    s, c = row["star_row"], row["star_col"]
    c3 = cube.astype(np.float32) - _bias(cube)
    ncol = c3.shape[2]
    cols = np.arange(max(c - HALF_COL, 0), min(c + HALF_COL + 1, ncol))
    side = np.r_[max(c - BKG_COLS[1], 0):max(c - BKG_COLS[0], 0),
                 c + BKG_COLS[0]:min(c + BKG_COLS[1], ncol)]
    lvl = np.median(c3[..., side], axis=-1)
    a = c3[..., cols] - lvl[..., None]
    flux = a.sum(axis=-1)
    dx = (cols - c).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        xc = (a * dx).sum(axis=-1) / flux
        xw = np.sqrt(np.clip((a * dx ** 2).sum(axis=-1) / flux - xc ** 2, 0, None))
    c2 = c + PSEUDO_OFFSET if c + PSEUDO_OFFSET + HALF_COL < ncol else c - PSEUDO_OFFSET
    cols2 = np.arange(c2 - HALF_COL, c2 + HALF_COL + 1)
    if cols2.min() >= 0 and cols2.max() < ncol:
        side2 = np.r_[max(c2 - BKG_COLS[1], 0):max(c2 - BKG_COLS[0], 0),
                      c2 + BKG_COLS[0]:min(c2 + BKG_COLS[1], ncol)]
        side2 = side2[np.abs(side2 - c) > BKG_COLS[0]]
        lvl2 = np.median(c3[..., side2], axis=-1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            pxc = ((c3[..., cols2] - lvl2) * (cols2 - c2)).sum(axis=-1) / flux
    else:
        pxc = np.full_like(flux, np.nan)

    t_line = line_time(timing, row["roicols"])
    tm, dwell, in_cycle = star_crossing(s, row["roirow"], row["roirows"], row["roicols"],
                                        row["period_s"], timing, row["roiflush"] or 2)
    sl = _slow_rows(dwell, t_line, in_cycle)
    box = c3[:, max(s - 7, 0):s + 8, max(c - 7, 0):c + 8].sum(axis=(1, 2))
    open_ = box > 0.5 * np.median(box[N_CLOSED:])
    k_all = np.arange(cube.shape[0])
    t_stamp = row["stamp0_mjd"] + k_all * row["period_s"] / 86400.0
    parts = []
    for sd, rows in sl.items():
        if not len(rows):
            continue
        ok = open_ & (np.r_[False, open_[:-1]] if sd == "lo" else True)
        ks = k_all[ok]
        kk, jj = np.meshgrid(ks, rows, indexing="ij")
        parts.append(dict(
            stamp=kk.ravel(), row=jj.ravel(), side=np.full(kk.size, sd),
            t_mjd=(t_stamp[kk] + tm[jj] / 86400.0).ravel(), dwell_s=dwell[jj].ravel(),
            flux_adu=flux[kk, jj].ravel(), xc_arcsec=(xc[kk, jj] * PIX_ARCSEC).ravel(),
            xw_arcsec=(xw[kk, jj] * PIX_ARCSEC).ravel(),
            pxc_arcsec=(pxc[kk, jj] * PIX_ARCSEC).ravel(), lvl_adu=lvl[kk, jj].ravel()))
    if not parts:
        return {}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


QUANTITIES = {   # series column -> (scale to the spectrum's unit, unit, fractional?)
    "xc_arcsec": (1e3, "mas", False),
    "xw_arcsec": (1e3, "mas", False),
    "flux_adu": (100.0, "percent", True),
    "pxc_arcsec": (1e3, "mas", False),
    "lvl_adu": (1.0, "adu", False),
}


def spectra(ser, seg_lens=(32, 64, 128)):
    """Welch amplitude spectral densities of the slow-streak series.

    The per-row median over stamps (the fixed pattern along the streak, locked to the
    readout cycle) is removed first; fractional flux divides by it. Segments of a fixed
    length, Hann-windowed with 50% overlap, are taken within each stamp's run of
    consecutive slow rows on one side, so all stars share one frequency grid.

    Parameters
    ----------
    ser : `dict`
        From `series`.
    seg_lens : `tuple` of `int`, optional
        Segment lengths, rows.

    Returns
    -------
    rows : `list` of `dict`
        ``quantity``, ``unit``, ``seg_len``, ``freq_hz``, ``asd`` (unit per sqrt(Hz)),
        ``n_seg``.
    """
    if not ser:
        return []
    dt = float(np.median(ser["dwell_s"]))
    out = []
    for q, (scale, unit, frac) in QUANTITIES.items():
        v = ser[q].astype(np.float64)
        for L in seg_lens:
            w = np.hanning(L)
            acc, n = None, 0
            for sd in ("hi", "lo"):
                m = ser["side"] == sd
                if not m.any():
                    continue
                stamps, rows, val = ser["stamp"][m], ser["row"][m], v[m]
                urows = np.unique(rows)
                if len(urows) < L:
                    continue
                grid = np.full((stamps.max() + 1, len(urows)), np.nan)
                grid[stamps, np.searchsorted(urows, rows)] = val
                grid = grid[np.isfinite(grid).all(axis=1)]
                if len(grid) < 2:
                    continue
                med = np.median(grid, axis=0)
                grid = grid / med - 1.0 if frac else grid - med
                grid = grid * scale
                for start in range(0, len(urows) - L + 1, L // 2):
                    seg = grid[:, start:start + L]
                    seg = (seg - seg.mean(axis=1, keepdims=True)) * w
                    p = np.abs(np.fft.rfft(seg, axis=1)) ** 2 * 2.0 * dt / (w ** 2).sum()
                    acc = p.sum(axis=0) if acc is None else acc + p.sum(axis=0)
                    n += len(seg)
            if n:
                f = np.fft.rfftfreq(L, dt)
                asd = np.sqrt(acc / n)
                out.extend(dict(quantity=q, unit=unit, seg_len=L, freq_hz=fi, asd=ai, n_seg=n)
                           for fi, ai in zip(f[1:], asd[1:]))
    return out
