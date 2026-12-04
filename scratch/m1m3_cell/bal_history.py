"""Survey history of the M1M3 balance moments: active-minute medians per night and per raise
session, with LOWERINGFAULT and raise times. Prints when the moment state changes and whether
the change falls at a raise.

    python bal_history.py NIGHTLY_DIR detailedState.parquet sessions.parquet OUT.png
"""
import sys, glob
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{sys.argv[1]}/*.parquet"))]).sort_index()
hpmax = d[[f"hp_measuredForce{i}" for i in range(6)]].abs().max(axis=1)
a = d[(d.ims_zPosition.abs() < 1e-3) & (hpmax < 500)].dropna(subset=["bal_mx"])
s = pd.read_parquet(sys.argv[3])
st = pd.read_parquet(sys.argv[2]).detailedState
night = a[["bal_mx", "bal_my", "bal_fz"]].groupby((a.index - pd.Timedelta("12h")).normalize()).median()
fig, ax = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
for axx, c, lab in zip(ax, ["bal_mx", "bal_my", "bal_fz"], ["balance mx (N m)", "balance my (N m)", "balance fz (N)"]):
    axx.plot(night.index, night[c], ".", ms=4, color="0.6", label="night median, active minutes")
    axx.plot(s.t_active, s[c], "r.", ms=5, label="raise-session median")
    axx.set_ylabel(lab)
ax[0].legend()
fig.suptitle(f"M1M3 balance forces and moments over the survey ({len(night)} nights, {len(s)} raise sessions)")
fig.tight_layout(); fig.savefig(sys.argv[4], dpi=70)
s = s.sort_values("t_active").reset_index(drop=True)
s["mag"] = np.hypot(s.bal_mx, s.bal_my)
s["state"] = np.where(s.mag > 700, "high", "normal")
print("session state changes (session medians, N m):")
for i in range(1, len(s)):
    if s.state[i] != s.state[i - 1]:
        print(f"  {s.t_active[i-1]:%Y-%m-%d %H:%M} -> {s.t_active[i]:%Y-%m-%d %H:%M}: "
              f"mx {s.bal_mx[i-1]:+.0f} -> {s.bal_mx[i]:+.0f}, my {s.bal_my[i-1]:+.0f} -> {s.bal_my[i]:+.0f}")
print("high-moment sessions:", (s.state == "high").sum(), "of", len(s))
# within-session drift test: does the moment move during a session?
w = []
for _, r in s[s.n_min > 120].iterrows():
    x = a.loc[r.t_active + pd.Timedelta("3min"):r.t_end - pd.Timedelta("1min"), "bal_mx"]
    if len(x) > 60:
        w.append(x.iloc[-30:].median() - x.iloc[:30].median())
print(f"within-session change of mx, last 30 min minus first 30 min: median {np.median(w):+.0f} N m, "
      f"nMAD {1.4826*np.median(np.abs(np.array(w)-np.median(w))):.0f} N m, n = {len(w)} sessions")
