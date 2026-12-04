"""Balance forces and moments at each visit: the 1-minute mean nearest obs_start (within
2 min), against time. Open-shutter means differ from these by a median under 20 N m
(x_pervisit_test.py, 3 nights).

    python moment_history_visits.py NIGHTLY_DIR OUT.png
"""
import sys, glob
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rubinwork.products.value_added import reader as va

F = ["bal_fx", "bal_fy", "bal_fz", "bal_mx", "bal_my", "bal_mz", "el_actualPosition"]
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{sys.argv[1]}/*.parquet"))]).sort_index()[F]
d = d[~d.index.duplicated()]
v = va.visits(columns=["obs_start"])
v["t"] = pd.to_datetime(v.obs_start, format="ISO8601").dt.tz_localize("UTC")
v = pd.merge_asof(v.sort_values("t"), d.reset_index().rename(columns={"index": "tm"}), left_on="t",
                  right_on="tm", direction="nearest", tolerance=pd.Timedelta("2min")).dropna(subset=F)
v["low_el"] = v.el_actualPosition < 20     # horizon balance (fy ~ -3800 N) is normal there
v["high"] = (np.hypot(v.bal_mx, v.bal_my) > 700) & ~v.low_el
fig, ax = plt.subplots(6, 1, figsize=(15, 15), sharex=True)
for a, c in zip(ax, ["bal_mx", "bal_my", "bal_mz", "bal_fx", "bal_fy", "bal_fz"]):
    for m, col in ((~v.high & ~v.low_el, "C0"), (v.high, "C3"), (v.low_el, "0.6")):
        a.plot(v.t[m], v[c][m], ",", color=col, alpha=0.5)
    lo, up = np.nanpercentile(v[c], [0.5, 99.5]); pad = 0.1 * (up - lo)
    a.set_ylim(lo - pad, up + pad); a.grid(alpha=0.3)
    a.set_ylabel(c.replace("bal_", "balance ") + (" (N)" if c[4] == "f" else " (N m)"))
ax[0].plot([], [], "s", color="C0", label=f"|(mx, my)| <= 700 N m ({(~v.high & ~v.low_el).sum()} visits)")
ax[0].plot([], [], "s", color="0.6", label=f"elevation < 20 deg ({v.low_el.sum()} visits)")
ax[0].plot([], [], "s", color="C3", label=f"|(mx, my)| > 700 N m ({v.high.sum()} visits)")
ax[0].legend(loc="upper left"); ax[-1].set_xlabel("visit obs_start (UTC)")
fig.suptitle(f"M1M3 Balance Forces and Moments per Visit, 1-minute Mean Nearest obs_start "
             f"({len(v)} visits, {v.day_obs.nunique()} nights)")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=80)
print(f"{len(v)} visits ({v.low_el.sum()} at el < 20 deg) on {v.day_obs.nunique()} nights; high {v.high.sum()} visits "
      f"({100 * v.high.mean():.1f} %) on {v[v.high].day_obs.nunique()} nights")
