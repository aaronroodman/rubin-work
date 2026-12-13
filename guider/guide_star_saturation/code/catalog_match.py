"""Guide stars matched to the TCS catalog star, with per-stamp flux and peak.

Visits: ConsDB science visits with PSF FWHM < 1 arcsec and e of the median moments > 0.1
(the streak_oscillation survey cuts, without its coherence cut), 200 x 200 px / 50 ms
guider configuration only. For each guider file: the star in the median stamp, then per
stamp the 15 x 15 px box flux, the 9 x 9 px peak and the flat-top count (pixels within 1%
of that stamp's peak), all ADU above the column bias of the shutter-closed stamps 0 and 1;
and the TCS catalog star of that guider (`rubinwork.guider_catalog`).

Writes ``stars.parquet`` (one row per guider file) and ``stamps.parquet`` (one row per
open stamp) into the run directory.

Run from the repository root::

    python guider/guide_star_saturation/code/catalog_match.py --day-obs-min 20260601
"""

import argparse
import concurrent.futures as cf

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from rubinwork import guider_catalog, guider_streak as gs
from rubinwork.common import study_run
from rubinwork.common.telemetry_clients import make_consdb_client

SIGMA_TO_FWHM_ARCSEC = 2.3548 * 0.2


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--day-obs-min", type=int, default=20260601)
    p.add_argument("--day-obs-max", type=int, default=20261212)
    p.add_argument("--fwhm-max", type=float, default=1.0, help="arcsec")
    p.add_argument("--e-min", type=float, default=0.1)
    p.add_argument("--max-visits", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--label", default="catalog_match")
    return p.parse_args(argv)


def visits(args):
    q = f"""
        SELECT v.visit_id, v.day_obs, v.seq_num, v.band, q.psf_sigma_median,
               q.psf_ixx_median, q.psf_iyy_median, q.psf_ixy_median
        FROM cdb_lsstcam.visit1 AS v
        JOIN cdb_lsstcam.visit1_quicklook AS q ON v.visit_id = q.visit_id
        WHERE v.day_obs BETWEEN {args.day_obs_min} AND {args.day_obs_max}
          AND v.img_type = 'science'
    """
    v = make_consdb_client("auto").query(q).to_pandas()
    for c in ("psf_sigma_median", "psf_ixx_median", "psf_iyy_median", "psf_ixy_median"):
        v[c] = v[c].astype(float)
    v["fwhm_arcsec"] = v.psf_sigma_median * SIGMA_TO_FWHM_ARCSEC
    tr = v.psf_ixx_median + v.psf_iyy_median
    v["e_med"] = np.hypot(v.psf_ixx_median - v.psf_iyy_median, 2 * v.psf_ixy_median) / tr
    v = v[(v.fwhm_arcsec < args.fwhm_max) & (v.e_med > args.e_min)]
    return v.sort_values("visit_id")


def measure(path, camera):
    header, cube, stmp = gs.read_guider(path)
    det = camera[f"{header['RAFTBAY']}_{header['CCDSLOT']}"]
    row = dict(det_name=det.getName(), detector=det.getId(), amp="C" + str(header["ROISEG"])[7:],
               roirow=header["ROIROW"], roicol=header["ROICOL"], roirows=header["ROIROWS"],
               roimilli=header["ROIMILLI"],
               n_corrupt_closed=int((cube[:2] > gs.CORRUPT_RAW_ADU).sum()))
    if row["roirows"] != 200 or row["roimilli"] != 50 or len(cube) < 5:
        return row, None
    c3 = cube.astype(np.float32) - np.median(cube[:2].reshape(-1, cube.shape[2]), axis=0)
    img = np.median(c3[2:], axis=0)
    s, c = np.unravel_index(int(np.argmax(median_filter(img, size=3))), img.shape)
    r0, r1, c0, c1 = max(s - 4, 0), s + 5, max(c - 4, 0), c + 5
    core = c3[:, r0:r1, c0:c1]
    peak = core.max(axis=(1, 2))
    n_flat = (core > 0.99 * peak[:, None, None]).sum(axis=(1, 2))
    box = c3[:, max(s - 7, 0):s + 8, max(c - 7, 0):c + 8].sum(axis=(1, 2))
    open_ = box > 0.5 * np.median(box[2:])
    row.update(star_row=int(s), star_col=int(c), amp_col=row["roicol"] + int(c),
               amp_row=row["roirow"] + int(s), n_open=int(open_.sum()),
               flux_med=float(np.median(box[open_])), peak_med=float(np.median(peak[open_])),
               peak_max=float(peak[open_].max()), n_flat_med=float(np.median(n_flat[open_])))
    k = np.where(open_)[0]
    stamps = pd.DataFrame(dict(stamp=k.astype(np.int16), flux_adu=box[k], peak_adu=peak[k],
                               n_flat=n_flat[k].astype(np.int16)))
    return row, stamps


def main(argv=None):
    args = parse_args(argv)
    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam

    run = study_run("guider/guide_star_saturation", args.label)
    camera = LsstCam.getCamera()
    vis = visits(args)
    if args.max_visits:
        vis = vis.head(args.max_visits)
    print(f"{len(vis)} visits on {vis.day_obs.nunique()} nights", flush=True)
    butler = Butler("embargo", collections=["LSSTCam/raw/guider"])
    groi = guider_catalog.make_guider_rois()
    stars, stamps = [], []
    for day, grp in vis.groupby("day_obs"):
        want = set(int(x) for x in grp.visit_id)
        refs = [r for r in butler.query_datasets(
            "guider_raw", where=f"instrument='LSSTCam' and day_obs={day}", limit=None,
            explain=False) if r.dataId["exposure"] in want]
        recs = {r.id: r for r in butler.query_dimension_records(
            "exposure", where=f"instrument='LSSTCam' and day_obs={day}")}

        def job(ref):
            try:
                with butler.getURI(ref).as_local() as loc:
                    row, st = measure(loc.ospath, camera)
            except Exception as e:  # one bad file must not stop the run
                return dict(error=repr(e)[:200], exposure=ref.dataId["exposure"]), None
            row["exposure"] = ref.dataId["exposure"]
            return row, st

        with cf.ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(job, refs))
        by_exp = {}
        for row, st in res:
            by_exp.setdefault(row["exposure"], []).append((row, st))
        for exp, items in by_exp.items():
            rows = [r for r, _ in items if "star_row" in r]
            if not rows:
                stars.extend(r for r, _ in items)
                continue
            found = {r["det_name"]: (r["amp"], r["amp_col"], r["amp_row"]) for r in rows}
            try:
                tcs = {t["det_name"]: t for t in guider_catalog.match_visit(
                    groi, recs[exp], 200, 50, found)}
            except Exception as e:  # noqa: BLE001
                tcs = {}
                print(f"  {exp}: TCS selection failed: {e!r}"[:200], flush=True)
            for r, st in items:
                r.update(tcs.get(r.get("det_name"), {}))
                stars.append(r)
                if st is not None:
                    stamps.append(st.assign(exposure=exp, det_name=r["det_name"]))
        print(f"{day}: {len(refs)} files, {len(stars)} rows so far", flush=True)
        pd.DataFrame(stars).to_parquet(run.path / "stars_partial.parquet")
    st = pd.DataFrame(stars).merge(
        vis[["visit_id", "day_obs", "seq_num", "fwhm_arcsec", "e_med"]],
        left_on="exposure", right_on="visit_id", how="left")
    st.to_parquet(run.path / "stars.parquet")
    pd.concat(stamps, ignore_index=True).to_parquet(run.path / "stamps.parquet")
    print(f"wrote {run.path}: {len(st)} guider files, {int(st.get('matched', pd.Series()).sum())} "
          f"matched to the TCS star")


if __name__ == "__main__":
    main()
