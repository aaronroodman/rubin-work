"""Per-donut corner deviations from a sample of visits, for maps inside each half-chip.

Reads ``donutBlitzCornerResults`` from the Butler collections of cwfs_science
``d14-sparse_ext20261219`` for one visit in ``--every`` over 20260420-20261219 (the
nights of the ``-ccs-med`` LUT variant), keeps the donuts that pass the cwfs_science
quality mask, and writes ``donuts.parquet``: per donut the visit, half-chip, CCS field
position ``thx_CCS_deg``, ``thy_CCS_deg`` (the Butler table stores radians), SNR, blur
[arcsec] and the CCS deviation and intrinsic [µm] in cwfs_science's Noll list.

Run: python aos/astro_state/code/chip_donuts.py [--every 6]
"""
import argparse
import time

import numpy as np
import pandas as pd

from rubinwork.common import study_run
from rubinwork.products.cwfs_science import reader
from rubinwork.products.cwfs_science.builders import build_night
from rubinwork.products.cwfs_science.builders.summarize import READ_COLUMNS, quality_mask, _bare, _zk

VARIANT = "d14-sparse_ext20261219"
DAY_OBS = (20260420, 20261219)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=6)
    args = ap.parse_args()
    run = study_run("aos/astro_state", "chip_donuts")
    cfg = reader.variant_config(VARIANT)
    noll = cfg["noll"]
    ccd = reader.load_table("ccd_visits", VARIANT)
    ccd = ccd[(ccd.day_obs >= DAY_OBS[0]) & (ccd.day_obs <= DAY_OBS[1]) & (ccd.n_donuts >= 3)]
    vis = ccd.groupby("visit").agg(day_obs=("day_obs", "first"), rot=("rot_tel_pos", "first"))
    vis = vis.iloc[::args.every]
    butler = build_night.butler_for(VARIANT)
    t0 = time.time()
    refs = {int(r.dataId["visit"]): r for r in
            butler.query_datasets(cfg["dataset_type"], limit=None, find_first=True)}
    print(f"{len(refs)} refs queried in {time.time() - t0:.0f} s; {len(vis)} visits sampled", flush=True)
    parts, n_fail = [], 0
    for i, (visit, row) in enumerate(vis.iterrows()):
        if visit not in refs:
            continue
        try:
            tab = butler.get(refs[visit], parameters={"columns": list(READ_COLUMNS),
                                                     "strip_astropy_meta_yaml": False})
        except Exception:
            n_fail += 1
            continue
        tab = tab[quality_mask(tab, noll)]
        if not len(tab):
            continue
        d = pd.DataFrame({"visit": visit, "day_obs": row.day_obs, "rot_tel_pos": row.rot,
                          "det_name": np.asarray(tab["det_name"]).astype(str),
                          "thx_CCS_deg": np.degrees(_bare(tab, "thx_ccs")),
                          "thy_CCS_deg": np.degrees(_bare(tab, "thy_ccs")),
                          "snr": _bare(tab, "snr"), "fwhm": _bare(tab, "group_fwhm")})
        dev, intr = _zk(tab, "deviation", "CCS", noll), _zk(tab, "intrinsic", "CCS", noll)
        for k, j in enumerate(noll):
            d[f"dev_z{j}"] = dev[:, k].astype(np.float32)
            d[f"intr_z{j}"] = intr[:, k].astype(np.float32)
        parts.append(d)
        if i % 1000 == 0:
            print(f"{i} visits, {time.time() - t0:.0f} s", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(run.path / "donuts.parquet")
    print(f"wrote {len(out)} donuts (count) from {out.visit.nunique()} visits (count), "
          f"{n_fail} read failures (count) to {run.path / 'donuts.parquet'}")


if __name__ == "__main__":
    main()
