"""IMS pose and balance forces against elevation, active minutes only (IMS |z| < 1 mm, HP |f| < 500 N).

    python ims_vs_el.py NIGHTLY_DIR OUT.png
"""
import sys, glob
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{sys.argv[1]}/*.parquet"))]).sort_index()
hpmax = d[[f"hp_measuredForce{i}" for i in range(6)]].abs().max(axis=1)
a = d[(d.ims_zPosition.abs() < 1e-3) & (hpmax < 500) & d.el_actualPosition.between(15, 90.5)].copy()
panels = [("ims_zPosition", 1e3, "IMS z (mm)"), ("ims_xRotation", 3600, "IMS Rx (arcsec)"),
          ("ims_yRotation", 3600, "IMS Ry (arcsec)"), ("ims_yPosition", 1e3, "IMS y (mm)"),
          ("bal_mx", 1, "balance mx (N m)"), ("bal_my", 1, "balance my (N m)"),
          ("bal_fy", 1, "balance fy (N)"), ("bal_fz", 1, "balance fz (N)")]
fig, ax = plt.subplots(2, 4, figsize=(18, 8))
eb = np.arange(15, 92, 5)
for axx, (c, s, lab) in zip(ax.flat, panels):
    y = a[c] * s
    lo, hi = np.nanpercentile(y, [1, 99])
    axx.hexbin(a.el_actualPosition, y, gridsize=70, bins="log", mincnt=1, extent=(15, 91, lo, hi))
    med = y.groupby(pd.cut(a.el_actualPosition, eb), observed=True).median()
    axx.plot([iv.mid for iv in med.index], med.values, "r-", lw=2, label="median per 5 deg")
    axx.set_xlabel("TMA elevation (deg)"); axx.set_ylabel(lab); axx.set_ylim(lo, hi)
    print(f"{lab}: median per 5 deg from {eb[0]} deg:", np.round(med.values, 3).tolist())
ax[0, 0].legend()
fig.suptitle(f"M1M3 IMS pose and balance forces vs elevation, active minutes (n = {len(a)}, "
             f"{a.index.normalize().nunique()} nights)")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=70)
