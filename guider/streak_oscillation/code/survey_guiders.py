"""Survey the guide stars of candidate visits: configuration, brightness and streak levels.

For each visit in a ``select_visits.py`` table and each of the 8 guiders, reads
``guider_raw`` in the amplifier readout frame (row 0 next to the serial register) and
records the ROI configuration, the star's stamp row and column, its peak and flux, the
focal-plane axis of the parallel transfers, and the mean streak level in the four regions
the readout model predicts (slow/fast, above/below the star). Only the 200 x 200 px,
50 ms configuration is kept.

Bias is the column median of stamps 0 and 1 (shutter closed); this first pass does not
correct the streak itself. ``n_corrupt_closed`` counts raw pixels above 20000 ADU in those
two stamps, the signature of flipped high bits. ``n_flat`` counts pixels within 1% of the
star's peak in the median stamp; a flat top marks saturation, whose level is measured from
the survey rather than assumed.
"""

import argparse
import concurrent.futures as cf

import fitsio
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from rubinwork.common import study_run
from rubinwork.guider_roi import amp_name, amp_to_dvcs

N_ROWS = 2000
CORRUPT_RAW_ADU = 20000.0  # raw ADU in a shutter-closed stamp; bias is ~14000
HALF_COL = 3       # streak half-width, columns
BKG_COLS = (10, 25)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("visits", help="parquet from select_visits.py")
    p.add_argument("--coh-min", type=float, default=0.8)
    p.add_argument("--nights", default="", help="comma-separated day_obs; default all")
    p.add_argument("--repo", default="embargo")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--label", default="guider_survey")
    return p.parse_args(argv)


def parallel_axis(detector, amp):
    """Focal-plane (DVCS) axis and sign of increasing amplifier row.

    Returns
    -------
    axis : `str`
        ``'x'`` or ``'y'``, the DVCS axis along which charge moves in parallel transfers.
    sign : `int`
        +1 if amplifier row increases with that DVCS coordinate.
    """
    test = np.tile(np.arange(4.0)[:, None], (1, 4))   # value = amp row
    dv = amp_to_dvcs(test, detector, amp)
    dy = dv[-1, 0] - dv[0, 0]
    dx = dv[0, -1] - dv[0, 0]
    if abs(dy) > abs(dx):
        return "y", int(np.sign(dy))
    return "x", int(np.sign(dx))


def region_rows(roirow, roirows, s):
    """Stamp rows of the four streak regions, from the readout model.

    Rows above the star (j > s) crossed it in this cycle after j - s parallel shifts,
    fast while j - s <= ROIROW. Rows below (j < s) crossed it in the previous cycle,
    s - j shifts before its end, fast while s - j <= 2000 - ROIROW - ROIROWS.
    """
    post = N_ROWS - roirow - roirows
    j = np.arange(roirows)
    up, dn = j - s, s - j
    gap = 6  # rows next to the star, dominated by the PSF wings
    return {
        "fast_hi": (up > gap) & (up <= roirow),
        "slow_hi": (up > max(gap, roirow)),
        "fast_lo": (dn > gap) & (dn <= post),
        "slow_lo": (dn > max(gap, post)),
    }


def stamp_hdus(f):
    """Indices of the stamp HDUs; older files end with two binary tables."""
    return [i for i in range(1, len(f)) if f[i].get_exttype() == "IMAGE_HDU"]


def measure(path, camera):
    with fitsio.FITS(str(path)) as f:
        hd = f[0].read_header()
        cfg = {k: hd.get(k) for k in ("ROIROW", "ROICOL", "ROIROWS", "ROICOLS", "ROIMILLI",
                                      "ROISEG", "N_STAMPS", "GDSSTART", "RAFTBAY", "CCDSLOT")}
        if cfg["ROIROWS"] != 200 or cfg["ROIMILLI"] != 50:
            return cfg
        cube = np.array([f[i].read() for i in stamp_hdus(f)], dtype=np.float32)
    # Corrupted readouts (seen on R40) carry flipped high bits, adding 2^13-2^17 ADU to
    # pixels even in shutter-closed stamps; no light can put a raw pixel there.
    n_corrupt = int((cube[:2] > CORRUPT_RAW_ADU).sum())
    bias = np.median(cube[:2].reshape(-1, cube.shape[2]), axis=0)
    cube = cube - bias
    img = np.median(cube[2:], axis=0)
    sm = median_filter(img, size=3)
    s, c = np.unravel_index(int(np.argmax(sm)), sm.shape)
    r0, r1, c0, c1 = max(s - 4, 0), s + 5, max(c - 4, 0), c + 5
    peaks = cube[2:, r0:r1, c0:c1].max(axis=(1, 2))
    # Saturation shows as a flat top: pixels within 1% of the peak of the median image.
    core = img[r0:r1, c0:c1]
    n_flat = int((core > 0.99 * core.max()).sum())
    b0, b1 = max(s - 7, 0), s + 8
    box = cube[2:, b0:b1, max(c - 7, 0):c + 8].sum(axis=(1, 2))
    det = camera[f"{cfg['RAFTBAY']}_{cfg['CCDSLOT']}"]
    amp = amp_name(cfg)
    ax, sg = parallel_axis(det, amp)
    # Streak profile on the median image: star columns minus side columns, ADU per pixel.
    cols = slice(max(c - HALF_COL, 0), c + HALF_COL + 1)
    side = np.r_[max(c - BKG_COLS[1], 0):max(c - BKG_COLS[0], 0),
                 c + BKG_COLS[0]:min(c + BKG_COLS[1], img.shape[1])]
    prof = img[:, cols].mean(axis=1) - np.median(img[:, side], axis=1)
    reg = region_rows(cfg["ROIROW"], cfg["ROIROWS"], s)
    out = dict(cfg, det_name=det.getName(), detector=det.getId(), amp=amp,
               par_axis=ax, par_sign=sg, star_row=int(s), star_col=int(c),
               peak_med=float(np.median(peaks)), peak_p95=float(np.percentile(peaks, 95)),
               peak_max=float(peaks.max()), n_flat=n_flat, flux_med=float(np.median(box)),
               n_stamps=int(cube.shape[0]), n_corrupt_closed=n_corrupt)
    for k, m in reg.items():
        out[f"n_{k}"] = int(m.sum())
        out[f"lvl_{k}"] = float(np.mean(prof[m])) if m.any() else np.nan
    return out


def main(argv=None):
    args = parse_args(argv)
    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam

    run = study_run("guider/streak_oscillation", args.label)
    camera = LsstCam.getCamera()
    vis = pd.read_parquet(args.visits)
    vis = vis[vis.coherence > args.coh_min]
    if args.nights:
        vis = vis[vis.day_obs.isin([int(n) for n in args.nights.split(",")])]
    butler = Butler(args.repo, collections=["LSSTCam/raw/guider"])
    rows = []
    for day, grp in vis.groupby("day_obs"):
        refs = butler.query_datasets(
            "guider_raw", where=f"instrument='LSSTCam' and day_obs={day}",
            limit=None, explain=False)
        want = set(int(v) for v in grp.visit_id)
        refs = [r for r in refs if r.dataId["exposure"] in want]
        print(f"{day}: {len(grp)} visits, {len(refs)} guider files", flush=True)

        def job(ref):
            try:
                with butler.getURI(ref).as_local() as loc:
                    d = measure(loc.ospath, camera)
            except Exception as e:   # one bad file should not stop the survey
                d = {"error": repr(e)}
            d.update(visit_id=ref.dataId["exposure"], day_obs=day)
            return d

        with cf.ThreadPoolExecutor(args.workers) as ex:
            rows.extend(ex.map(job, refs))
        pd.DataFrame(rows).to_parquet(run.path / "partial.parquet")
    df = pd.DataFrame(rows).merge(
        vis[["visit_id", "seq_num", "band", "fwhm_arcsec", "e_med", "coherence",
             "whisker_deg"]], on="visit_id", how="left")
    out = run.path / f"guiders_{args.label}.parquet"
    df.to_parquet(out)
    print(f"wrote {out}: {len(df)} rows")


if __name__ == "__main__":
    main()
