"""Test: balance forces and moments averaged over each visit's open shutter, against the
nearest 1-minute mean (used by join_blocks.py) and the session median (moment_history.py).

    python x_pervisit_test.py NIGHTLY_DIR sessions.parquet DAY_OBS [DAY_OBS ...]
"""
import sys, asyncio
import numpy as np, pandas as pd
from rubinwork.products.value_added import reader as va
from efd_q import q

nightly, sess = sys.argv[1:3]
days = [int(d) for d in sys.argv[3:]]
F = ["fx", "fy", "fz", "mx", "my", "mz"]
s = pd.read_parquet(sess)
for day in days:
    v = va.visits(columns=["obs_start"], where=f"day_obs = {day}") if False else va.visits(columns=["obs_start"])
    v = v[v.day_obs == day].copy()
    v = va.join_consdb(v, groups=["meta"])
    v["t0"] = pd.to_datetime(v.obs_start, format="ISO8601").dt.tz_localize("UTC")
    v["t1"] = pd.to_datetime(v.obs_end, format="ISO8601").dt.tz_localize("UTC") if "obs_end" in v else v.t0 + pd.to_timedelta(v.exp_time_sec, "s")
    v = v.dropna(subset=["t0", "t1"]).sort_values("t0")
    a, b = v.t0.min().floor("h"), v.t1.max().ceil("h")
    parts = []
    t = a
    while t < b:
        u = min(t + pd.Timedelta("3h"), b)
        sel = ", ".join(f'mean("{f}") AS "{f}"' for f in F)
        parts.append(q(f'SELECT {sel} FROM "efd"."autogen"."lsst.sal.MTM1M3.appliedBalanceForces" '
                       f"WHERE time >= '{t.isoformat()}' AND time < '{u.isoformat()}' GROUP BY time(1s)"))
        t = u
    d = pd.concat(parts).sort_index().dropna()
    per = []
    for _, r in v.iterrows():
        x = d.loc[r.t0:r.t1, F]
        per.append(x.mean().values if len(x) else np.full(len(F), np.nan))
    per = pd.DataFrame(per, columns=[f"vis_{f}" for f in F], index=v.index)
    m = pd.read_parquet(f"{nightly}/m1m3_cell_{(pd.Timestamp(str(day)) + pd.Timedelta('1D')).strftime('%Y%m%d')}.parquet") \
        if False else pd.concat([pd.read_parquet(f"{nightly}/m1m3_cell_{dd}.parquet") for dd in
                                 (day, int((pd.Timestamp(str(day)) + pd.Timedelta('1D')).strftime('%Y%m%d')))
                                 if __import__('os').path.exists(f"{nightly}/m1m3_cell_{dd}.parquet")]).sort_index()
    m = m[~m.index.duplicated()]
    near = pd.merge_asof(v[["t0"]], m[[f"bal_{f}" for f in F]].reset_index().rename(columns={"index": "tm"}),
                         left_on="t0", right_on="tm", direction="nearest", tolerance=pd.Timedelta("2min"))
    near.index = v.index
    ss = s[(s.t_active <= v.t0.median()) & (s.t_end >= v.t0.median())]
    print(f"\n{day}: {len(v)} visits, exposure time median {(v.t1 - v.t0).dt.total_seconds().median():.1f} s; "
          f"session median mx {ss.bal_mx.iloc[0] if len(ss) else np.nan:+.0f} N m")
    for f in F:
        dv = per[f"vis_{f}"] - near[f"bal_{f}"]
        unit = "N" if f.startswith("f") else "N m"
        print(f"  {f}: per-visit open-shutter median {per[f'vis_{f}'].median():+8.1f}, 5-95 pct "
              f"{per[f'vis_{f}'].quantile(.05):+8.1f} to {per[f'vis_{f}'].quantile(.95):+8.1f} {unit}; "
              f"minus nearest 1-min mean: median {dv.median():+6.1f}, nMAD {1.4826*(dv-dv.median()).abs().median():5.1f}, "
              f"max |.| {dv.abs().max():6.1f} {unit}")
