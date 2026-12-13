"""Example streak figures: stamp images and streak profiles against the readout model.

For each (visit, guider) given, one page:

- the median bias-subtracted stamp, amplifier frame (row 0, next to the serial register,
  at the bottom), log stretch;
- one single stamp, same stretch;
- the streak profile, summed over the star's columns minus the per-row level of
  star-free side columns, against stamp row, with the model prediction
  F x dwell, where F is the star flux rate from its image;
- the slow part of the streak against time from ``STMPTIME``, for a few stamps.

Bias is the column median of the shutter-closed stamps 0 and 1. It leaves the streak
alone because no light reaches the CCD during those stamps.
"""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from astropy.time import Time  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import SymLogNorm  # noqa: E402

import fitsio  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.guider_readout import (GuiderTiming, fit_stamp_clock, star_crossing)  # noqa: E402

HALF_COL = 4
BKG_COLS = (12, 30)
T_INT = 0.050  # s


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("examples", nargs="+", help="visit_id:det_name, e.g. 2026112700268:R04_SG1")
    p.add_argument("--repo", default="embargo")
    p.add_argument("--label", default="examples")
    p.add_argument("--png", action="store_true", help="also write a PNG per page")
    return p.parse_args(argv)


def load(butler, visit, det_name, camera):
    det = camera[det_name].getId()
    ref = list(butler.query_datasets(
        "guider_raw", where=f"instrument='LSSTCam' and exposure={visit} and detector={det}",
        explain=False))[0]
    with butler.getURI(ref).as_local() as loc, fitsio.FITS(loc.ospath) as f:
        hd = f[0].read_header()
        idx = [i for i in range(1, len(f)) if f[i].get_exttype() == "IMAGE_HDU"]
        cube = np.array([f[i].read() for i in idx], dtype=np.float64)
        stmp = [f[i].read_header()["STMPTIME"] for i in idx]
    t = Time(stmp, scale="tai")
    return hd, cube, (t - t[0]).sec


def profile(img, c):
    """Streak signal per row: star columns summed, minus side-column level per pixel. ADU."""
    cols = slice(max(c - HALF_COL, 0), c + HALF_COL + 1)
    ncol = cols.stop - cols.start
    side = np.r_[max(c - BKG_COLS[1], 0):max(c - BKG_COLS[0], 0),
                 c + BKG_COLS[0]:min(c + BKG_COLS[1], img.shape[-1])]
    lvl = np.median(img[..., side], axis=-1)
    return img[..., cols].sum(axis=-1) - ncol * lvl


def page(pdf, visit, det_name, hd, cube, tsec, png=None):
    roirow, roirows, roicols = hd["ROIROW"], hd["ROIROWS"], hd["ROICOLS"]
    bias = np.median(cube[:2].reshape(-1, cube.shape[2]), axis=0)
    cube = cube - bias
    img = np.median(cube[2:], axis=0)
    s, c = np.unravel_index(np.argmax(img), img.shape)
    t0, period, rms = fit_stamp_clock(tsec)
    tm, dwell, in_cycle = star_crossing(s, roirow, roirows, roicols, period)
    prof = profile(img, c)
    # Flux rate from the star's own image: its packets dwell ~ROIMILLI at the star row.
    star_rows = slice(max(s - 7, 0), s + 8)
    f_rate = prof[star_rows].sum() / dwell[s]
    pred = f_rate * dwell
    pred[star_rows] = np.nan

    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    norm = SymLogNorm(linthresh=20, vmin=-50, vmax=max(img.max(), 100))
    k_show = min(40, len(cube) - 1)
    for i, (a, ttl) in enumerate([(img, "median of stamps 2+"), (cube[k_show], f"stamp {k_show}")]):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(a, origin="lower", norm=norm, cmap="magma", interpolation="nearest")
        ax.set_title(f"{ttl}, ADU (bias-subtracted)", fontsize=9)
        ax.set_xlabel("amp column (px)")
        ax.set_ylabel("amp row (px), serial register below")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = fig.add_subplot(gs[0, 2])
    j = np.arange(roirows)
    ax.semilogy(j, np.clip(prof, 0.3, None), ".", ms=3, label="median stamp")
    ax.semilogy(j, pred, "-", lw=1, label="model F x dwell")
    ax.axvline(s, color="gray", lw=0.5)
    ax.set_xlabel("stamp row j (px)")
    ax.set_ylabel(f"streak signal, sum of {2 * HALF_COL + 1} cols (ADU)")
    ax.set_title("Streak profile vs readout model", fontsize=9)
    ax.legend(fontsize=7)

    ax = fig.add_subplot(gs[1, :])
    slow = np.isclose(dwell, np.median(dwell[dwell < 0.01][dwell[dwell < 0.01] > 1e-4]),
                      rtol=0.05) if np.any((dwell > 1e-4) & (dwell < 0.01)) else np.zeros_like(dwell, bool)
    pst = profile(cube, c)
    for k in range(2, min(len(cube), 2 + 6)):
        tk = t0 + k * period - (t0 + 2 * period)
        ax.plot((tk + tm[slow]) * 1e3, pst[k][slow] / dwell[slow] / f_rate, ".-", ms=2,
                lw=0.5, label=f"stamp {k}")
    ax.set_xlabel("time of light on the star row, from STMPTIME of stamp 2 (ms)")
    ax.set_ylabel("slow-streak signal / (F x dwell) (dimensionless)")
    ax.set_title("Slow streak rows against time, normalized by the model", fontsize=9)
    ax.legend(fontsize=7, ncol=6)

    fig.suptitle(
        f"Streak example: visit {visit} {det_name} {hd['ROISEG']}  ROIROW {roirow} px, "
        f"ROICOL {hd['ROICOL']} px, star at stamp row {s}, col {c} px\n"
        f"stamp period {period * 1e3:.3f} ms (STMPTIME rms about fit {rms * 1e3:.2f} ms); "
        f"F = {f_rate:.3g} ADU/s; slow rows {int(slow.sum())}", fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    if png is not None:
        fig.savefig(png, dpi=70)
    plt.close(fig)
    return dict(visit_id=visit, det_name=det_name, roirow=roirow, star_row=int(s),
                star_col=int(c), f_rate_adu_s=f_rate, period_s=period, n_slow=int(slow.sum()))


def main(argv=None):
    args = parse_args(argv)
    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam

    run = study_run("guider/streak_oscillation", args.label)
    butler = Butler(args.repo, collections=["LSSTCam/raw/guider"])
    camera = LsstCam.getCamera()
    rows = []
    with PdfPages(run.path / f"{args.label}.pdf") as pdf:
        for ex in args.examples:
            visit, det_name = ex.split(":")
            hd, cube, tsec = load(butler, int(visit), det_name, camera)
            png = run.path / f"{visit}_{det_name}.png" if args.png else None
            rows.append(page(pdf, int(visit), det_name, hd, cube, tsec, png))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(run.path / f"{args.label}.csv", index=False)
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
