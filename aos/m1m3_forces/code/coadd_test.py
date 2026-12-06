"""Coadd-minus-MIW residual against the per-visit M1M3 balance-moment state, per coadd block.

Each block takes the medians of its on-sky visits' open-shutter balance moments and the
raise session most of them share. Three tests on `resid_rms_combined` (RMS over grid
cells and Z5-Z8 OCS of block coadd minus MIW, um of wavefront):

1. in-sample correlation with block |(bal_mx, bal_my)|;
2. paired: each high session against the normal sessions within 10 days; a pair is
   gradient-matched when the median M1M3 vertical gradients agree within 0.1 C/m;
3. leave-night-out cross-validation of Huber fits, gradient + gradient^2 with and
   without the high flag.

    python aos/m1m3_forces/code/coadd_test.py SESSIONS_RUN_DIR
"""
import sys
import pathlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products.coadds import reader as cr

COADD = "d14s-A_50_34_i_fsm_with22_5rot"
COADD_BUILD = "20261203"
Y = "resid_rms_combined"
PAIR_DAYS = 10
PAIR_DGRAD = 0.1  # C/m

sess_dir = pathlib.Path(sys.argv[1])
run = study_run("aos/m1m3_forces", "coadd_test")
v = pd.read_parquet(sess_dir / "visits.parquet")
v = v[v.on_sky]
b = cr.load_table("coadd_metrics", COADD, build=COADD_BUILD)

rows = []
for _, r in b.iterrows():
    x = v[(v.day_obs == r.day_obs) & v.seq_num.between(r.seq_min, r.seq_max)]
    if x.empty:
        rows.append({"block": r.block, "n_m1m3": 0})
        continue
    rows.append({"block": r.block, "n_m1m3": len(x),
                 "bal_mx": x.m1m3_bal_mx.median(), "bal_my": x.m1m3_bal_my.median(),
                 "bal_mz": x.m1m3_bal_mz.median(), "bal_mxy": x.bal_mxy.median(),
                 "high_frac": x.high.mean(), "raise_utc": x.m1m3_raise_utc.mode().iloc[0],
                 "va_zgrad": x.m1m3_z_gradient_c_per_m.median()})
b = b.merge(pd.DataFrame(rows), on="block")
b["zgrad"] = b.z_gradient.fillna(b.va_zgrad)
b["high"] = b.high_frac > 0.5
b = b[b.n_m1m3 > 0].reset_index(drop=True)
b.to_parquet(run.path / "blocks.parquet")
out = [f"coadds {COADD}@{COADD_BUILD}: {len(b)} blocks with on-sky M1M3 data, "
       f"{b.day_obs.nunique()} nights; high blocks {b.high.sum()} on {b[b.high].day_obs.nunique()} nights, "
       f"{b[b.high].raise_utc.nunique()} sessions"]

# 1. in-sample
pr = stats.pearsonr(b.bal_mxy, b[Y]); sr = stats.spearmanr(b.bal_mxy, b[Y])
out.append(f"1. in-sample, {Y} [um] vs block |(bal_mx, bal_my)| [N m]: Pearson r = {pr[0]:+.3f}, "
           f"Spearman rho = {sr[0]:+.3f} (dimensionless, n = {len(b)} blocks)")
out.append(f"   median {Y}: high {b[b.high][Y].median():.4f} um, normal {b[~b.high][Y].median():.4f} um")

# 2. paired by session
s = b.groupby("raise_utc").agg(day_obs=("day_obs", "first"), high=("high", "mean"),
                                y=(Y, "median"), zgrad=("zgrad", "median"),
                                n=("block", "size")).reset_index()
s["high"] = s.high > 0.5
s["t"] = pd.to_datetime(s.raise_utc, utc=True)
pairs = []
for _, h in s[s.high].iterrows():
    nb = s[(~s.high) & ((s.t - h.t).abs() < pd.Timedelta(f"{PAIR_DAYS}D"))]
    if len(nb):
        dg = (nb.zgrad - h.zgrad).abs().max()
        pairs.append({"raise_utc": h.raise_utc, "day_obs": h.day_obs, "zgrad": h.zgrad,
                      "y_high": h.y, "y_normal": nb.y.median(), "n_normal": len(nb),
                      "normal_days": ",".join(str(d) for d in nb.day_obs),
                      "dgrad_max": dg, "matched": bool(dg < PAIR_DGRAD),
                      "d": h.y - nb.y.median()})
p = pd.DataFrame(pairs)
p.to_csv(run.path / "pairs.csv", index=False)
n_hi = s.high.sum()
if len(p):
    w = stats.wilcoxon(p.d) if len(p) >= 5 else None
    out.append(f"2. paired: {len(p)} of {n_hi} high sessions have a normal session within {PAIR_DAYS} d, "
               f"{p.matched.sum()} of them gradient-matched (within {PAIR_DGRAD} C/m); median (high - normal) "
               f"{Y} = {p.d.median():+.4f} um, {(p.d > 0).sum()} of {len(p)} positive"
               + (f", Wilcoxon p = {w.pvalue:.3f}" if w else ""))
    for _, r in p.iterrows():
        out.append(f"   {r.day_obs}  zgrad {r.zgrad:+.2f} C/m  high {r.y_high:.4f} um  "
                   f"normal {r.y_normal:.4f} um ({r.normal_days})  max |dgrad| {r.dgrad_max:.2f} C/m  "
                   f"d = {r.d:+.4f} um")
else:
    out.append(f"2. paired: no high session of {n_hi} has a matching normal session")

# 3. leave-night-out CV
c = b.dropna(subset=["zgrad"]).reset_index(drop=True)

def design(df, with_high):
    X = pd.DataFrame({"zgrad": df.zgrad, "zgrad2": df.zgrad ** 2})
    if with_high:
        X["high"] = df.high.astype(float)
    return sm.add_constant(X, has_constant="add")

res = {False: np.full(len(c), np.nan), True: np.full(len(c), np.nan)}
for night in c.day_obs.unique():
    tr, te = c.day_obs != night, c.day_obs == night
    for wh in (False, True):
        if wh and c[tr].high.nunique() < 2:
            continue
        f = sm.RLM(c[tr][Y], design(c[tr], wh), M=sm.robust.norms.HuberT()).fit()
        res[wh][te.values] = c[te][Y] - f.predict(design(c[te], wh))
ok = ~np.isnan(res[True])
full = sm.RLM(c[Y], design(c, True), M=sm.robust.norms.HuberT()).fit()
out.append(f"3. leave-night-out CV ({len(c)} blocks with a gradient, {c.day_obs.nunique()} nights): held-out nMAD "
           f"{nmad(res[False][ok]):.4f} um gradient only, {nmad(res[True][ok]):.4f} um with high flag")
out.append(f"   full Huber fit high coefficient {full.params['high']:+.4f} +- {full.bse['high']:.4f} um "
           f"(gradient {full.params['zgrad']:+.4f} um per C/m, gradient^2 {full.params['zgrad2']:+.4f} um per (C/m)^2)")
print("\n".join(out))
(run.path / "summary.txt").write_text("\n".join(out) + "\n")

with PdfPages(run.path / "coadd_test.pdf") as pdf:
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.04, 0.96, "Coadd-minus-MIW residual against per-visit M1M3 balance-moment state",
             fontsize=13, va="top")
    fig.text(0.04, 0.90, "\n".join(out), fontsize=7.5, va="top", family="monospace")
    pdf.savefig(fig); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for hi, col, lab in ((False, "C0", "normal"), (True, "C3", "high")):
        m = b.high == hi
        ax[0].scatter(b[m].bal_mxy, b[m][Y], s=10, c=col, label=f"{lab} ({m.sum()} blocks)")
        ax[1].scatter(b[m].zgrad, b[m][Y], s=10, c=col, label=lab)
    ax[0].set_xlabel("block median |(balance mx, my)| [N m]")
    ax[1].set_xlabel("M1M3 vertical gradient [C/m]")
    for a in ax:
        a.set_ylabel(f"{Y} [um of wavefront]")
    ax[0].legend()
    ax[0].set_title("Coadd residual vs balance moment")
    ax[1].set_title("Coadd residual vs M1M3 vertical gradient")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    if len(p):
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.scatter(p.y_normal, p.y_high, c=p.zgrad, cmap="coolwarm")
        lim = [min(p.y_normal.min(), p.y_high.min()) * 0.95, max(p.y_normal.max(), p.y_high.max()) * 1.05]
        ax.plot(lim, lim, "k:"); ax.set_xlim(lim); ax.set_ylim(lim)
        for _, r in p.iterrows():
            ax.annotate(str(r.day_obs), (r.y_normal, r.y_high), fontsize=7)
        ax.set_xlabel(f"neighbouring normal sessions, median {Y} [um]")
        ax.set_ylabel(f"high session {Y} [um]")
        ax.set_title("Coadd residual, high vs gradient-matched normal sessions")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
print(run.path)
