"""Open-loop DOF (value_added optical_state `dof*_olr`) against the per-visit M1M3
balance-moment state.

A. Paired sessions: per raise session with >= 20 on-sky visits, the median of each DOF;
   each high session against the median of the normal sessions within 10 days whose
   median M1M3 vertical gradient is within 0.1 C/m of it. Wilcoxon p
   per quantity, and the paired difference over the normal sessions' nMAD.
B. Within session: every quantity and regressor demeaned per session, then a Huber fit
   of the DOF on balance mx, my, mz [per 1000 N m], elevation, elevation^2, sin and cos
   of the rotator angle, and vertical gradient. Errors from a 10-group jackknife over sessions, since visits within a
   session are not independent.

    python aos/m1m3_forces/code/olr_test.py SESSIONS_RUN_DIR [VARIANT]
"""
import sys
import pathlib
import warnings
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
from rubinwork.products.value_added import reader as va

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
sess_dir = pathlib.Path(sys.argv[1])
VARIANT = sys.argv[2] if len(sys.argv) > 2 else "v50_34__batoid__consdb_v1"
PAIR_DAYS, PAIR_DGRAD, MIN_VISITS, N_JACK = 10, 0.1, 20, 10
TILT = (3, 4, 8, 9)


def unit(q):
    if q.startswith("dof"):
        return "deg" if int(q[3:].split("_")[0]) in TILT else "um"
    return {"resid_rms_um": "um", "fwhm_cwfs_arcsec": "arcsec"}[q]


run = study_run("aos/m1m3_forces", "olr_test_" + VARIANT.split("__")[0])
v = pd.read_parquet(sess_dir / "visits.parquet")
v = v[v.on_sky][["visit_id", "m1m3_raise_utc", "high", "m1m3_bal_mx", "m1m3_bal_my",
                 "m1m3_bal_mz", "m1m3_z_gradient_c_per_m", "altitude_deg"]]
o = va.optical_state(VARIANT)
DOF = [c for c in o.columns if c.startswith("dof") and c.endswith("_olr")]
Q = DOF + ["resid_rms_um", "fwhm_cwfs_arcsec"]
o = o[["visit_id", "day_obs", "rotator_angle_deg"] + Q].merge(v, on="visit_id")
o = o.rename(columns={"m1m3_raise_utc": "sess", "m1m3_z_gradient_c_per_m": "zgrad"})
nper = o.groupby("sess").visit_id.transform("size")
o = o[nper >= MIN_VISITS].reset_index(drop=True)
o.to_parquet(run.path / "olr_visits.parquet")
out = [f"{VARIANT}: {len(o)} on-sky visits in {o.sess.nunique()} sessions with >= {MIN_VISITS} visits, "
       f"{o.groupby('sess').high.mean().gt(0.5).sum()} high sessions"]

# A. paired sessions
g = o.groupby("sess").agg(day_obs=("day_obs", "first"), high=("high", "mean"), zgrad=("zgrad", "median"),
                          n=("visit_id", "size"), **{q: (q, "median") for q in Q}).reset_index()
g["high"] = g.high > 0.5
g["t"] = pd.to_datetime(g.sess, utc=True)
pairs = []
for _, h in g[g.high].iterrows():
    nb = g[(~g.high) & ((g.t - h.t).abs() < pd.Timedelta(f"{PAIR_DAYS}D"))
           & ((g.zgrad - h.zgrad).abs() < PAIR_DGRAD)]
    if len(nb):
        pairs.append({"sess": h.sess, "day_obs": h.day_obs, "n_normal": len(nb),
                      **{q: h[q] - nb[q].median() for q in Q}})
p = pd.DataFrame(pairs)
p.to_csv(run.path / "pairs.csv", index=False)
scale = g[~g.high][Q].apply(nmad)
ra = pd.DataFrame({"q": Q, "unit": [unit(q) for q in Q],
                   "median_diff": [p[q].median() for q in Q],
                   "diff_over_nmad": [p[q].median() / scale[q] for q in Q],
                   "n_pos": [(p[q] > 0).sum() for q in Q],
                   "p_wilcoxon": [stats.wilcoxon(p[q].dropna()).pvalue for q in Q]})
ra.to_csv(run.path / "paired.csv", index=False)
out.append(f"A. paired: {len(p)} of {g.high.sum()} high sessions have gradient-matched normal neighbours "
           f"(within {PAIR_DAYS} d, {PAIR_DGRAD} C/m); quantities with Wilcoxon p < 0.01: "
           f"{(ra.p_wilcoxon < 0.01).sum()} of {len(Q)} (chance {0.01 * len(Q):.1f})")
top = ra.reindex(ra.p_wilcoxon.sort_values().index).head(8)
for _, r in top.iterrows():
    out.append(f"   {r.q:18s} high - normal {r.median_diff:+.4f} {r.unit} ({r.diff_over_nmad:+.2f} of normal-session "
               f"nMAD, dimensionless), {r.n_pos}/{len(p)} positive, p = {r.p_wilcoxon:.4f}")

# B. within session, per visit
REG = ["m1m3_bal_mx", "m1m3_bal_my", "m1m3_bal_mz", "el", "el2", "srot", "crot", "zgrad"]
w = o.dropna(subset=REG[:3] + ["zgrad", "altitude_deg", "rotator_angle_deg"]).copy()
w[REG[:3]] = w[REG[:3]] / 1000.0
w["el"] = w.altitude_deg - 60.0
w["el2"] = w.el ** 2
w["srot"] = np.sin(np.radians(w.rotator_angle_deg))
w["crot"] = np.cos(np.radians(w.rotator_angle_deg))
dm = w[Q + REG] - w.groupby("sess")[Q + REG].transform("mean")
rng = np.random.default_rng(20261206)
sess = w.sess.unique()
grp = dict(zip(sess, rng.integers(0, N_JACK, len(sess))))
gid = w.sess.map(grp).values
rows = []
for q in Q:
    m = dm[q].notna().values
    X, y = dm.loc[m, REG].values, dm.loc[m, q].values
    full = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit().params[:3]
    jk = np.array([sm.RLM(y[gid[m] != k], X[gid[m] != k], M=sm.robust.norms.HuberT()).fit().params[:3]
                   for k in range(N_JACK)])
    se = np.sqrt((N_JACK - 1) / N_JACK * ((jk - jk.mean(0)) ** 2).sum(0))
    rows.append({"q": q, "unit": unit(q), **{f"slope_{a}": full[i] for i, a in enumerate("xyz")},
                 **{f"se_{a}": se[i] for i, a in enumerate("xyz")}, "nmad_within": nmad(y)})
rb = pd.DataFrame(rows)
for a in "xyz":
    rb[f"t_{a}"] = rb[f"slope_{a}"] / rb[f"se_{a}"]
rb["t_max"] = rb[["t_x", "t_y", "t_z"]].abs().max(axis=1)
gs = o.groupby("sess")[REG[:3]].median() / 1000.0
hs = o.groupby("sess").high.mean() > 0.5
dmom = gs[hs].median() - gs[~hs].median()
rb["pred_high"] = sum(rb[f"slope_{x}"] * dmom.iloc[i] for i, x in enumerate("xyz"))
rb = rb.merge(ra[["q", "median_diff"]], on="q")
rb.to_csv(run.path / "within_session.csv", index=False)
spread = w.groupby("sess")[REG[:3]].std().median() * 1000
out.append(f"B. within session: {len(w)} visits, {len(sess)} sessions; median within-session std of balance "
           f"mx, my, mz = {spread.iloc[0]:.0f}, {spread.iloc[1]:.0f}, {spread.iloc[2]:.0f} N m")
out.append(f"   high-minus-normal session median balance mx, my, mz = {dmom.iloc[0] * 1000:+.0f}, "
           f"{dmom.iloc[1] * 1000:+.0f}, {dmom.iloc[2] * 1000:+.0f} N m; pred = slopes x that offset")
out.append(f"   quantities with any |slope / jackknife SE| > 3: {(rb.t_max > 3).sum()} of {len(Q)} "
           f"(chance about {len(Q) * (1 - (1 - 2 * stats.t.sf(3, N_JACK - 1)) ** 3):.1f}: t with {N_JACK - 1} dof, 3 slopes each)")
for _, r in rb.sort_values("t_max", ascending=False).head(8).iterrows():
    out.append(f"   {r.q:18s} per 1000 N m: mx {r.slope_x:+.4f} +- {r.se_x:.4f}, my {r.slope_y:+.4f} +- {r.se_y:.4f}, "
               f"mz {r.slope_z:+.4f} +- {r.se_z:.4f} {r.unit}; within-session nMAD {r.nmad_within:.4f}; "
               f"pred {r.pred_high:+.4f}, paired {r.median_diff:+.4f} {r.unit}")
print("\n".join(out))
(run.path / "summary.txt").write_text("\n".join(out) + "\n")

with PdfPages(run.path / "olr_test.pdf") as pdf:
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.03, 0.97, f"Open-loop DOF ({VARIANT}) against per-visit M1M3 balance-moment state",
             fontsize=12, va="top")
    fig.text(0.03, 0.92, "\n".join(out), fontsize=6.5, va="top", family="monospace")
    pdf.savefig(fig); plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
    x = np.arange(len(Q))
    ax[0].bar(x, ra.diff_over_nmad, color=np.where(ra.p_wilcoxon < 0.01, "C3", "C0"))
    ax[0].set_ylabel("paired (high - normal) / normal nMAD")
    ax[0].set_title("A. High minus gradient-matched normal sessions (red: Wilcoxon p < 0.01)")
    for a, c in zip("xyz", ("C0", "C1", "C2")):
        ax[1].plot(x, rb[f"t_{a}"], "o", ms=4, c=c, label=f"balance m{a}")
    ax[1].axhline(3, c="k", ls=":"); ax[1].axhline(-3, c="k", ls=":")
    ax[1].set_ylabel("slope / jackknife SE (dimensionless)")
    ax[1].set_title("B. Within-session Huber slopes of each quantity on balance moments")
    ax[1].legend(fontsize=8)
    ax[1].set_xticks(x); ax[1].set_xticklabels([q.replace("_olr", "") for q in Q], rotation=90, fontsize=6)
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
print(run.path)
