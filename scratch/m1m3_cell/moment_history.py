"""History of the M1M3 balance forces and moments, one point per raise session.

The balance moments are torques about the mirror centre of gravity (CG),
M = sum over actuators of r x F, with r from the CG (N m). The force actuators sit
dz = -0.393 m below the CG, so lateral forces enter mx and my, and mz is lateral only.
The axial-only parts are mx_ax = mx + dz*fy and my_ax = my - dz*fx.

    python moment_history.py sessions.parquet OUT.png
"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DZ = -2.1587 - (-1.7657)          # FA plane minus CG z, m
s = pd.read_parquet(sys.argv[1]).sort_values("t_active").reset_index(drop=True)
s["mx_ax"] = s.bal_mx + DZ * s.bal_fy
s["my_ax"] = s.bal_my - DZ * s.bal_fx
s["high"] = np.hypot(s.bal_mx, s.bal_my) > 700

panels = [("bal_mx", "balance mx (N m)"), ("bal_my", "balance my (N m)"), ("bal_mz", "balance mz (N m)"),
          ("bal_fx", "balance fx (N)"), ("bal_fy", "balance fy (N)"), ("bal_fz", "balance fz (N)")]
fig, ax = plt.subplots(len(panels), 1, figsize=(15, 15), sharex=True)
for a, (c, lab) in zip(ax, panels):
    for hi, col, name in ((False, "C0", "normal"), (True, "C3", "high: |(mx, my)| > 700 N m")):
        m = s.high == hi
        a.plot(s.t_active[m], s[c][m], ".", color=col, ms=6, label=f"{name} ({m.sum()} sessions)")
    lo, up = np.nanpercentile(s[c], [0.5, 99.5]); pad = 0.1 * (up - lo)
    a.set_ylim(lo - pad, up + pad); a.set_ylabel(lab); a.grid(alpha=0.3)
ax[0].legend(loc="upper left")
ax[-1].set_xlabel("time of raise (UTC)")
fig.suptitle(f"M1M3 Balance Forces and Moments, Median per Raise Session ({len(s)} sessions)")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=80)

cols = ["bal_fx", "bal_fy", "bal_fz", "bal_mx", "bal_my", "bal_mz", "mx_ax", "my_ax"]
t = s.groupby("high")[cols].median().T
t.columns = ["normal", "high"]
print("session medians of the session medians (N, N m):"); print(t.round(0))
print(f"Spearman rho between session bal_mx and bal_fy (N m vs N): "
      f"{s.bal_mx.corr(s.bal_fy, method='spearman'):+.2f}, n = {len(s)}")
print(f"Spearman rho between session bal_mz and |(mx, my)| (N m vs N m): "
      f"{s.bal_mz.corr(np.hypot(s.bal_mx, s.bal_my), method='spearman'):+.2f}")
