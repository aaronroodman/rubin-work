"""Paired test: each high-moment session against the nearest normal sessions before and after
(within 7 days), for the open-loop DOFs. Reads olr_sessions.parquet from olr_vs_state.py.

    python olr_paired.py olr_sessions.parquet
"""
import sys
import numpy as np, pandas as pd
from scipy import stats

g = pd.read_parquet(sys.argv[1]).sort_index()
t = g.index.to_series()
hi = g[g.high]
cols = [c for c in g.columns if c.startswith("dof")] + ["resid", "fwhm"]
diffs = []
for ts, r in hi.iterrows():
    nb = g[(~g.high) & ((t - ts).abs() < pd.Timedelta("7D"))]
    before, after = nb[nb.index < ts].tail(1), nb[nb.index > ts].head(1)
    ref = pd.concat([before, after])
    if len(ref) == 0:
        continue
    diffs.append((r[cols] - ref[cols].mean()).rename(ts))
d = pd.DataFrame(diffs)
out = pd.DataFrame({"median_diff": d.median(), "n": d.count(),
                    "p_wilcoxon": [stats.wilcoxon(d[c].dropna()).pvalue for c in cols]})
print(f"{len(d)} high sessions paired with neighbouring normal sessions")
print(out.sort_values("p_wilcoxon").head(10).round(4).to_string())
print("p < 0.01:", (out.p_wilcoxon < 0.01).sum(), "of", len(out))
