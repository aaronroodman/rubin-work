"""Attach M1M3 support telemetry (1-minute means) to coadd blocks and FAM DZ pairs.

For each coadd block, the medians over the minutes holding the block's visits
(obs_start, seq_min..seq_max, from value_added) of the balance forces and moments, the
hardpoint net force and moments, and the IMS pose. For each FAM pair, the nearest minute.

    python join_blocks.py NIGHTLY_DIR COADD_VARIANT[@BUILD] OUT_PREFIX
"""
import sys, glob
import numpy as np, pandas as pd
from rubinwork.products.coadds import reader as cr
from rubinwork.products.value_added import reader as va

nightly, variant, prefix = sys.argv[1:4]
COLS = ["bal_fx", "bal_fy", "bal_fz", "bal_mx", "bal_my", "bal_mz", "hp_fz", "hp_mx", "hp_my",
        "ims_xPosition", "ims_yPosition", "ims_zPosition", "ims_xRotation", "ims_yRotation", "ims_zRotation",
        "el_actualPosition"]
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{nightly}/*.parquet"))]).sort_index()
d = d[~d.index.duplicated()]
d = d[[c for c in COLS if c in d]]

GRAD = ["m1m3_x_gradient_c_per_m", "m1m3_y_gradient_c_per_m", "m1m3_z_gradient_c_per_m",
        "m1m3_radial_gradient_c_per_m"]
vis = va.visits(columns=["obs_start"] + GRAD)
vis["t"] = pd.to_datetime(vis.obs_start, format="ISO8601").dt.tz_localize("UTC")
vis = vis.sort_values("t")
vis = pd.merge_asof(vis, d.reset_index().rename(columns={"index": "tm"}).sort_values("tm"),
                    left_on="t", right_on="tm", direction="nearest", tolerance=pd.Timedelta("2min"))

variant, _, build = variant.partition("@")
_, cm = cr.load(variant, build=build or "current")
rows = []
for _, b in cm.iterrows():
    v = vis[(vis.day_obs == b.day_obs) & vis.seq_num.between(b.seq_min, b.seq_max)]
    r = {"block": b.block}
    r.update({f"m1m3_{c}": v[c].median() for c in COLS if c in v})
    r.update({f"va_{c}": v[c].median() for c in GRAD})
    r["m1m3_n"] = v[COLS[0]].notna().sum()
    rows.append(r)
cm.merge(pd.DataFrame(rows), on="block").to_parquet(f"{prefix}_blocks.parquet")

f = va.fam_dz("fam__danish_1_3__batoid__z1toz6__50_34", wide=True)
f = f[f.bad_fit != True].merge(vis[["visit_id", "t"] + [c for c in COLS if c in vis]], on="visit_id", how="left")
f.to_parquet(f"{prefix}_fam_dz.parquet")
print(len(cm), "blocks;", len(f), "FAM pairs")
