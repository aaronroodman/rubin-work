"""Streak time series and spectra: x-centroid and flux of the slow streak, row by row.

For each (visit, guider): per stamp, the slow-streak rows (away from the star and from the
fast/slow boundary by `EDGE` rows) give one sample each, at the time the packet sat on the
star's row (`rubinwork.guider_readout`). Per row:

- flux: star columns summed, minus the per-row median of star-free side columns (ADU);
- x-centroid: first moment over the star columns after that subtraction, converted to
  arcsec at 0.2 arcsec/px. The serial (x) direction of the amplifier is the focal-plane
  axis other than ``par_axis``.

The per-row median over stamps is removed from both series first: it holds the fixed
pattern along the streak (charge-path defects), which is locked to the readout cycle and
cannot be an oscillation. Spectra are per-stamp periodograms (mean removed, Hann window) averaged over the
shutter-open stamps, as amplitude spectral density. The control is the same flux
spectrum for a side band of star-free columns, which shows read noise and any pickup
locked to the line rate.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.guider_readout import (GuiderTiming, fit_stamp_clock, line_time,  # noqa: E402
                                      star_crossing)

from band_rms_coherence import coherence_figure  # noqa: E402
from plot_examples import load  # noqa: E402

PIX_ARCSEC = 0.2
HALF_COL = 4
BKG_COLS = (12, 30)
EDGE = 10   # rows dropped at each end of the slow segment (PSF wings, boundary)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("examples", nargs="+", help="visit_id:det_name")
    p.add_argument("--repo", default="embargo")
    p.add_argument("--label", default="spectra")
    p.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"),
                   help="visit_id:det_name of two examples; adds a coherence page")
    return p.parse_args(argv)


def rows_series(cube, c):
    """Per-row flux (ADU), x-centroid (px, from column c) and side-band flux (ADU)."""
    cols = np.arange(max(c - HALF_COL, 0), c + HALF_COL + 1)
    side = np.r_[max(c - BKG_COLS[1], 0):max(c - BKG_COLS[0], 0),
                 c + BKG_COLS[0]:min(c + BKG_COLS[1], cube.shape[-1])]
    lvl = np.median(cube[..., side], axis=-1, keepdims=True)
    a = cube[..., cols] - lvl
    flux = a.sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        xc = (a * (cols - c)).sum(axis=-1) / flux
    # Control band: as many side columns as star columns, same per-row level removed.
    ctrl = (cube[..., side[:len(cols)]] - lvl).sum(axis=-1)
    # Star-free mimic of a centroid shift: right minus left side-band level, ADU per pixel.
    left = side[side < c]
    right = side[side > c]
    lr = (np.median(cube[..., right], axis=-1) - np.median(cube[..., left], axis=-1)
          if len(left) and len(right) else np.zeros(cube.shape[:-1]))
    # Pseudo-centroid: the same estimator on star-free columns 40 px away, normalized by
    # the star's flux, so pickup with column structure shows in mas-equivalent units.
    c2 = c + 40 if c + 40 + HALF_COL < cube.shape[-1] else c - 40
    cols2 = np.arange(c2 - HALF_COL, c2 + HALF_COL + 1)
    side2 = np.r_[max(c2 - BKG_COLS[1], 0):max(c2 - BKG_COLS[0], 0),
                  c2 + BKG_COLS[0]:min(c2 + BKG_COLS[1], cube.shape[-1])]
    side2 = side2[np.abs(side2 - c) > BKG_COLS[0]]
    lvl2 = np.median(cube[..., side2], axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        pxc = ((cube[..., cols2] - lvl2) * (cols2 - c2)).sum(axis=-1) / flux
    return flux, xc, ctrl, lr, pxc


def asd(seg, dt):
    """Mean amplitude spectral density over segments (rows of `seg`), per sqrt(Hz)."""
    n = seg.shape[1]
    w = np.hanning(n)
    x = (seg - seg.mean(axis=1, keepdims=True)) * w
    p = np.abs(np.fft.rfft(x, axis=1)) ** 2 * 2.0 * dt / (w ** 2).sum()
    return np.fft.rfftfreq(n, dt), np.sqrt(p.mean(axis=0))


def analyse(visit, det_name, hd, cube, tsec, timing=GuiderTiming()):
    roirow, roirows, roicols = hd["ROIROW"], hd["ROIROWS"], hd["ROICOLS"]
    cube = cube - np.median(cube[:2].reshape(-1, cube.shape[2]), axis=0)
    img = np.median(cube[2:], axis=0)
    s, c = np.unravel_index(np.argmax(img), img.shape)
    t0, period, _ = fit_stamp_clock(tsec)
    tm, dwell, _ = star_crossing(s, roirow, roirows, roicols, period, timing)
    t_line = line_time(timing, roicols)
    slow = np.where(np.isclose(dwell, t_line, rtol=1e-6))[0]
    slow = slow[EDGE:-EDGE]
    flux, xc, ctrl, lr, pxc = rows_series(cube, c)
    # Shutter-open stamps: slow-streak flux within 20% of its median over the visit.
    fs = flux[:, slow].mean(axis=1)
    open_ = np.where(fs > 0.8 * np.median(fs[2:]))[0]
    open_ = open_[(open_ > 2) & (open_ < len(cube) - 1)]
    dt = t_line
    fx = flux[np.ix_(open_, slow)]
    out = dict(visit=visit, det=det_name, roirow=roirow, s=int(s), c=int(c), n_rows=len(slow),
               n_stamps=len(open_), t_line=t_line, period=period)
    out["t"] = (t0 + open_[:, None] * period + tm[slow][None, :])  # s, from first STMPTIME
    # Fixed pattern along the streak (charge-path defects, anything locked to the
    # readout cycle) is the per-row median over stamps; an oscillation is not locked.
    xs = xc[np.ix_(open_, slow)]
    out["xc_arcsec"] = (xs - np.median(xs, axis=0)) * PIX_ARCSEC
    fn = fx / np.median(fx, axis=0)
    out["fflux"] = fn / fn.mean(axis=1, keepdims=True) - 1.0
    out["ctrl_frac"] = ctrl[np.ix_(open_, slow)] / fx.mean(axis=1, keepdims=True)
    ls = lr[np.ix_(open_, slow)]
    out["ctrl_lr"] = ls - np.median(ls, axis=0)
    ps = pxc[np.ix_(open_, slow)]
    out["pxc_arcsec"] = (ps - np.median(ps, axis=0)) * PIX_ARCSEC
    out["mean_flux_adu"] = float(fx.mean())
    return out


def page(pdf, r):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
    k = np.arange(min(4, r["n_stamps"]))
    for i in k:
        t = (r["t"][i] - r["t"][0, 0]) * 1e3
        axs[0, 0].plot(t, r["xc_arcsec"][i] * 1e3, ".-", ms=2, lw=0.5)
        axs[1, 0].plot(t, r["fflux"][i] * 100, ".-", ms=2, lw=0.5)
    axs[0, 0].set_ylabel("streak x-centroid, serial direction (mas)")
    axs[0, 0].set_title("x-centroid per slow row, first 4 open stamps", fontsize=9)
    axs[1, 0].set_ylabel("streak flux / stamp mean - 1 (%)")
    axs[1, 0].set_title("Fractional flux per slow row", fontsize=9)
    for a in axs[:, 0]:
        a.set_xlabel("time from first sample (ms)")
    f, a_x = asd(r["xc_arcsec"] * 1e3, r["t_line"])
    _, a_f = asd(r["fflux"] * 100, r["t_line"])
    _, a_c = asd(r["ctrl_frac"] * 100, r["t_line"])
    m = f > 0
    axs[0, 1].loglog(f[m], a_x[m], "-", lw=1)
    axs[0, 1].set_ylabel("x-centroid ASD (mas / sqrt(Hz))")
    axs[0, 1].set_title(f"x-centroid amplitude spectral density, mean of {r['n_stamps']} stamps",
                        fontsize=9)
    axs[1, 1].loglog(f[m], a_f[m], "-", lw=1, label="streak flux")
    axs[1, 1].loglog(f[m], a_c[m], "-", lw=1, label="side-band control")
    axs[1, 1].set_ylabel("fractional flux ASD (% / sqrt(Hz))")
    axs[1, 1].set_title("Fractional flux amplitude spectral density", fontsize=9)
    axs[1, 1].legend(fontsize=7)
    for a in axs[:, 1]:
        a.set_xlabel("frequency (Hz)")
        a.axvspan(5, 250, color="0.9", zorder=0)
    fig.suptitle(
        f"Streak time series: visit {r['visit']} {r['det']}, ROIROW {r['roirow']} px, "
        f"star at row {r['s']}, col {r['c']} px\n"
        f"{r['n_rows']} slow rows per stamp, t_line {r['t_line'] * 1e3:.3f} ms "
        f"(Nyquist {0.5 / r['t_line']:.0f} Hz, resolution {1 / (r['n_rows'] * r['t_line']):.1f} Hz); "
        f"mean flux per row {r['mean_flux_adu']:.0f} ADU; grey band 5-250 Hz", fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    return fig


def main(argv=None):
    args = parse_args(argv)
    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam

    run = study_run("guider/streak_oscillation", args.label)
    butler = Butler(args.repo, collections=["LSSTCam/raw/guider"])
    camera = LsstCam.getCamera()
    recs = []
    with PdfPages(run.path / f"{args.label}.pdf") as pdf:
        for ex in args.examples:
            visit, det_name = ex.split(":")
            r = analyse(int(visit), det_name, *load(butler, int(visit), det_name, camera))
            fig = page(pdf, r)
            fig.savefig(run.path / f"{visit}_{det_name}.png", dpi=70)
            plt.close(fig)
            recs.append(pd.DataFrame({
                "visit_id": r["visit"], "det_name": r["det"],
                "stamp": np.repeat(np.arange(r["n_stamps"]), r["n_rows"]),
                "t_s": r["t"].ravel(), "xc_arcsec": r["xc_arcsec"].ravel(),
                "fflux": r["fflux"].ravel(), "ctrl_lr_adu": r["ctrl_lr"].ravel(),
                "pxc_arcsec": r["pxc_arcsec"].ravel()}))
            print(visit, det_name, r["n_stamps"], "stamps", r["n_rows"], "rows", flush=True)
        samples = pd.concat(recs)
        for a, b in args.pair:
            (va, da), (vb, db) = a.split(":"), b.split(":")
            if va != vb:
                raise ValueError(f"pair must be in one visit: {a} {b}")
            fig = coherence_figure(samples, int(va), da, db)
            pdf.savefig(fig)
            plt.close(fig)
    samples.to_parquet(run.path / f"{args.label}_samples.parquet")
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
