"""Coadd-minus-MIW residual against the M1M3 balance-moment state, per coadd block.

resid_rms_combined is the RMS, over focal-plane grid cells and Z5-Z8 (OCS), of the block
coadd remnant minus the MIW reference map (um of wavefront); see
rubinwork/products/coadds/builders/run_coadd_blocks_miw.py `_metrics_over`.
A block is "high" when its median |(balance mx, my)| > 700 N m.

    python coadd_vs_state.py BLOCKS.parquet LABEL OUT_PREFIX
"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm

path, label, out = sys.argv[1:4]
b = pd.read_parquet(path).sort_values(["day_obs", "seq_min"]).reset_index(drop=True)
b["bal_m"] = np.hypot(b.m1m3_bal_mx, b.m1m3_bal_my)
b["high"] = b.bal_m > 700
b["zgrad"] = b.va_m1m3_z_gradient_c_per_m
RES = ["resid_rms_combined", "resid_rms_z5", "resid_rms_z6", "resid_rms_z7", "resid_rms_z8"]


def corr(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    return stats.pearsonr(x[ok], y[ok])[0], stats.spearmanr(x[ok], y[ok])[0], ok.sum()


# Time series against block ordinal
fig, ax = plt.subplots(4, 1, figsize=(16, 13), sharex=True)
o = np.arange(len(b))
for c, lab in (("m1m3_bal_mx", "mx"), ("m1m3_bal_my", "my"), ("m1m3_bal_mz", "mz")):
    ax[0].plot(o, b[c], ".-", lw=0.5, label=f"balance {lab}")
ax[0].set_ylabel("balance moment (N m)"); ax[0].legend(ncol=3)
for c in RES:
    ax[1].plot(o, b[c], ".-" if c.endswith("combined") else ".", lw=0.8 if c.endswith("combined") else 0,
               ms=6 if c.endswith("combined") else 3, label=c.replace("resid_rms_", ""))
ax[1].set_ylabel("coadd - MIW RMS (um)"); ax[1].legend(ncol=5)
ax[2].plot(o, b.corr_combined, "k.-", lw=0.5)
ax[2].set_ylabel("coadd vs MIW spatial r, mean Z5-Z8\n(dimensionless)")
ax[3].plot(o, b.zgrad, "g.-", lw=0.5)
ax[3].set_ylabel("M1M3 vertical gradient (C/m)")
for a in ax:
    for i in o[b.high]:
        a.axvspan(i - 0.5, i + 0.5, color="C3", alpha=0.2, lw=0)
    a.grid(alpha=0.3)
first = b.groupby("day_obs").head(1).index
ax[-1].set_xticks(first); ax[-1].set_xticklabels(b.day_obs[first], rotation=90, fontsize=7)
ax[-1].set_xlabel("coadd block, time ordered (tick = first block of each day_obs)")
fig.suptitle(f"{label}: Coadd-minus-MIW Residual and M1M3 Balance Moments per Block "
             f"({len(b)} blocks; red = |(mx, my)| > 700 N m, {b.high.sum()} blocks)")
fig.tight_layout(); fig.savefig(f"{out}_timeseries.png", dpi=80)

# Scatter plots
xs = [("m1m3_bal_mx", "balance mx (N m)"), ("m1m3_bal_my", "balance my (N m)"),
      ("m1m3_bal_mz", "balance mz (N m)"), ("zgrad", "M1M3 vertical gradient (C/m)")]
fig, ax = plt.subplots(2, 4, figsize=(20, 9.5))
nights = b.day_obs.astype(str)
cmap = {n: plt.cm.tab20(i % 20) for i, n in enumerate(sorted(nights.unique()))}
for r, ycol in enumerate(["resid_rms_combined", "cwfs_resid_rms_combined"]):
    for k, (xc, xl) in enumerate(xs):
        a = ax[r, k]
        a.scatter(b[xc], b[ycol], c=[cmap[n] for n in nights], s=18, edgecolor="none")
        a.scatter(b[xc][b.high], b[ycol][b.high], s=50, facecolor="none", edgecolor="C3",
                  label="|(mx, my)| > 700 N m")
        pr, sr, n = corr(b[xc].values, b[ycol].values)
        a.set_title(f"Pearson r = {pr:+.2f}, Spearman rho = {sr:+.2f}, n = {n}", fontsize=10)
        a.set_xlabel(xl); a.grid(alpha=0.3)
        a.set_ylabel("coadd - MIW RMS, Z5-Z8 (um)" if r == 0 else "same, CWFS annulus only (um)")
ax[0, 0].legend(fontsize=8)
fig.suptitle(f"{label}: Coadd-minus-MIW Residual RMS (Z5-Z8, OCS) vs Balance Moments and M1M3 "
             "Vertical Gradient, one point per block (colour = day_obs)")
fig.tight_layout(); fig.savefig(f"{out}_scatter.png", dpi=80)

# Residual after a Huber fit on the vertical gradient, against mx
ok = b[["resid_rms_combined", "zgrad", "m1m3_bal_mx"]].notna().all(axis=1)
g = b[ok]
f = sm.RLM(g.resid_rms_combined, sm.add_constant(g.zgrad), M=sm.robust.norms.HuberT()).fit()
res = g.resid_rms_combined - f.predict(sm.add_constant(g.zgrad))
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2))
for a, (xc, xl) in zip(ax, xs[:3]):
    a.scatter(g[xc], res, c=[cmap[n] for n in g.day_obs.astype(str)], s=18)
    a.scatter(g[xc][g.high], res[g.high], s=50, facecolor="none", edgecolor="C3")
    pr, sr, n = corr(g[xc].values, res.values)
    a.set_title(f"Pearson r = {pr:+.2f}, Spearman rho = {sr:+.2f}, n = {n}", fontsize=10)
    a.set_xlabel(xl); a.set_ylabel("residual RMS minus Huber fit on vertical gradient (um)")
    a.grid(alpha=0.3)
fig.suptitle(f"{label}: Coadd-minus-MIW Residual RMS after Removing the M1M3 Vertical Gradient "
             "(Huber), vs Balance Moments")
fig.tight_layout(); fig.savefig(f"{out}_partial.png", dpi=80)

# High vs normal blocks, overall and within the high nights' neighbourhood
print(f"{label}: {len(b)} blocks, {b.day_obs.nunique()} nights; high {b.high.sum()} blocks on "
      f"{b[b.high].day_obs.nunique()} nights {sorted(b[b.high].day_obs.unique())}")
for c in RES + ["corr_combined"]:
    h, n_ = b[b.high][c].dropna(), b[~b.high][c].dropna()
    print(f"  {c:20s} median high {h.median():.4f}, normal {n_.median():.4f} "
          f"(um or dimensionless for corr), Mann-Whitney p = {stats.mannwhitneyu(h, n_).pvalue:.3g}")
for d, gg in b.groupby("day_obs"):
    if gg.high.any() or d in (20250416, 20250421, 20250422, 20250423, 20250519, 20250521):
        print(f"  {d}: {len(gg)} blocks, high {gg.high.sum()}, |m| median {gg.bal_m.median():.0f} N m, "
              f"resid_rms_combined median {gg.resid_rms_combined.median():.4f} um, "
              f"vertical gradient median {gg.zgrad.median():+.3f} C/m")
