"""Check the coadd-residual vs balance-moment association: thermal predictors, high-moment
nights removed, partial correlation on the M1M3 vertical gradient, Huber fit.

    python block_check.py PREFIX OUT.png
"""
import sys
import numpy as np, pandas as pd, statsmodels.api as sm, matplotlib
from scipy import stats
matplotlib.use("Agg")
import matplotlib.pyplot as plt

b = pd.read_parquet(f"{sys.argv[1]}_blocks.parquet")
b = b[b.m1m3_n > 0].copy()
b["high"] = np.hypot(b.m1m3_bal_mx, b.m1m3_bal_my) > 700
T = ["resid_rms_z5", "resid_rms_z6", "resid_rms_z7", "resid_rms_z8", "resid_rms_combined"]
P = ["m1m3_bal_mx", "m1m3_bal_my", "va_m1m3_z_gradient_c_per_m", "va_m1m3_y_gradient_c_per_m", "va_m1m3_radial_gradient_c_per_m", "m1m3_ims_yRotation", "alt"]


def cr(df, t, p):
    ok = df[[t, p]].dropna()
    return len(ok), stats.pearsonr(ok[t], ok[p])[0], stats.spearmanr(ok[t], ok[p])[0]


print(f"blocks {len(b)}, high-moment blocks (|M_bal| > 700 N m) {b.high.sum()} on nights",
      sorted(b[b.high].day_obs.unique()))
for sel, lab in [(b, "all"), (b[~b.high], "high-moment removed")]:
    print(f"\n{lab}: n, pearson r, spearman rho (dimensionless)")
    for t in T:
        print(f"  {t:20s}", "  ".join(f"{p}: n={n} r={r:+.2f} rho={rho:+.2f}" for p in P[:5]
                                      for n, r, rho in [cr(sel, t, p)]))
for t in T:
    ok = b[[t, "m1m3_bal_mx", "va_m1m3_z_gradient_c_per_m"]].dropna()
    rx = sm.OLS(ok[t], sm.add_constant(ok.va_m1m3_z_gradient_c_per_m)).fit().resid
    rm = sm.OLS(ok.m1m3_bal_mx, sm.add_constant(ok.va_m1m3_z_gradient_c_per_m)).fit().resid
    h = sm.RLM(ok[t], sm.add_constant(ok[["m1m3_bal_mx", "va_m1m3_z_gradient_c_per_m"]]), M=sm.robust.norms.HuberT()).fit()
    print(f"{t}: partial r (bal_mx | z_gradient) = {stats.pearsonr(rx, rm)[0]:+.2f}, n = {len(ok)}; "
          f"Huber slope {h.params.m1m3_bal_mx*1e3:+.4f} um per 1000 N m (+/- {h.bse.m1m3_bal_mx*1e3:.4f})")
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for a, t in zip(ax, ["resid_rms_z5", "resid_rms_z6", "resid_rms_combined"]):
    s = a.scatter(b.m1m3_bal_mx, b[t], c=b.day_obs // 100 % 10000, s=15, cmap="viridis")
    a.set_xlabel("balance moment mx, block median (N m)"); a.set_ylabel(f"{t} (um of wavefront)")
fig.colorbar(s, ax=ax, label="YYMM")
fig.suptitle(f"Coadd-minus-MIW residual RMS vs M1M3 balance moment mx, {sys.argv[1]} blocks (n = {len(b)})")
fig.savefig(sys.argv[2], dpi=70)
