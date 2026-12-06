"""Scan every M1M3 support quantity against every wavefront quantity, within session.

Per visit, each telemetry and wavefront quantity is rank-transformed, demeaned per raise
session, and residualized on elevation, elevation^2, sin and cos rotator angle and M1M3
vertical gradient (all demeaned per session). The partial rank correlation of each pair
is computed in each of 10 random groups of sessions (each session its own group when
there are fewer than 20 sessions, as for FAM); t = mean / standard error over
groups (groups - 1 dof). Visits within a session are not independent, so only the group spread
gives the error.

Wavefront sources:
  cwfs  cwfs_science d14-sparse_rso1224 raft_visits: per corner raft, OCS Zernike
        deviation (zk_OCS_mtaos minus zk_intrinsic_OCS_mtaos, um) and donut blur (arcsec).
        Closed loop, so slow effects are corrected away; the within-session test is the
        one that can see them.
  fam   value_added fam_dz fam__danish_1_3__batoid__z1toz6__50_34: DZ(k, j) [um].
  ol    the open-loop table of `build_open_loop.py` (deviation - Trim): corner Zernikes
        [um], the 22 DOF [um, deg] and 12 v-modes [dimensionless]. Pass its parquet.

Modes:
  base  the nuisance terms above.
  ctrl  adds minutes since raise, M1M3, camera and outside air temperature, inside and
        outside wind speed and mean TMA truss temperature (ConsDB; missing values take
        the session median).
  diff  first differences between consecutive visits of a session less than 10 min
        apart, which removes drifts the two series share within a session.

    python aos/m1m3_forces/code/scan.py SESSIONS_RUN_DIR {cwfs,fam,ol} [base|ctrl|diff] [OPEN_LOOP_PARQUET]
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
from rubinwork.products.value_added import reader as va
from rubinwork.products.cwfs_science import reader as cs

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
sess_dir, source = pathlib.Path(sys.argv[1]), sys.argv[2]
mode = sys.argv[3] if len(sys.argv) > 3 else "base"
N_GROUP, T_CUT = 10, 3.0
MIN_VISITS = {"cwfs": 20, "fam": 10, "ol": 20}
CWFS = ("d14-sparse_rso1224", "20261202")
FAM = "fam__danish_1_3__batoid__z1toz6__50_34"

AX = ["x", "y", "z", "rx", "ry", "rz"]
IMS = [f"m1m3_ims_{a}_um" for a in AX[:3]] + [f"m1m3_ims_{a}_arcsec" for a in AX[3:]]
F6 = ["fx", "fy", "fz", "mx", "my", "mz"]
BAL = [f"m1m3_bal_{f}" for f in F6]
HP = [f"m1m3_hp_{f}" for f in F6]
TEL = (IMS + [c + "_rms" for c in IMS] + BAL + [c + "_rms" for c in BAL] + HP
       + [c + "_rms" for c in HP] + ["m1m3_hp_absmax_force", "m1m3_min_since_raise"])
NUIS = ["el", "el2", "srot", "crot", "zgrad"]
CTRL = ["m1m3_min_since_raise", "m1m3_air_temp", "cam_air_temp", "outside_temp",
        "wind_speed_inside", "wind_speed_outside", "truss_temp_mean_c"]
if mode == "ctrl":
    TEL = [c for c in TEL if c != "m1m3_min_since_raise"]
    NUIS = NUIS + CTRL

run = study_run("aos/m1m3_forces", f"scan_{source}_{mode}")
v = pd.read_parquet(sess_dir / "visits.parquet")
v = v[v.on_sky][["visit_id", "day_obs", "seq_num", "obs_start", "m1m3_raise_utc", "altitude_deg",
                 "rotator_angle_deg", "m1m3_z_gradient_c_per_m"]]
extra = va.visits(columns=[c for c in TEL + ["m1m3_min_since_raise"] if c not in v.columns])
v = v.merge(extra[["visit_id"] + [c for c in extra.columns if c not in v.columns]], on="visit_id")

if source == "cwfs":
    r = cs.load_table("raft_visits", CWFS[0], build=CWFS[1])
    js = sorted({int(c.rsplit("_z", 1)[1]) for c in r.columns if c.startswith("zk_OCS_mtaos_z")})
    for j in js:
        r[f"d{j}"] = r[f"zk_OCS_mtaos_z{j}"] - r[f"zk_intrinsic_OCS_mtaos_z{j}"]
    r = r.rename(columns={"blur_mtaos_median": "blur"})
    w = r.pivot_table(index=["day_obs", "seq_num"], columns="raft",
                      values=[f"d{j}" for j in js] + ["blur"], aggfunc="first")
    w.columns = [f"{raft}_{q}" for q, raft in w.columns]
    WF = sorted(w.columns, key=lambda c: (c.split("_")[0], c))
    UNIT = {c: "arcsec" if c.endswith("blur") else "um" for c in WF}
    d = v.merge(w.reset_index(), on=["day_obs", "seq_num"])
    label = f"cwfs_science {CWFS[0]}@{CWFS[1]}, mode {mode}"
elif source == "ol":
    ol = pd.read_parquet(sys.argv[4])
    WF = [c for c in ol.columns if c.startswith(("olz_", "oldof", "olv"))]
    UNIT = {c: "deg" if c in ("oldof3", "oldof4", "oldof8", "oldof9") else
            "dimensionless" if c.startswith("olv") else "um" for c in WF}
    d = v.merge(ol[["visit_id"] + WF], on="visit_id")
    label = f"open loop (deviation - Trim) {sys.argv[4].split('/')[-2]}, mode {mode}"
else:
    f = va.fam_dz(FAM)
    WF = [c for c in f.columns if c.startswith("dz_k") and not c.endswith("_err")]
    UNIT = {c: "um" for c in WF}
    d = v.merge(f[["visit_id"] + WF], on="visit_id")
    label = f"value_added fam_dz {FAM}, mode {mode}"

d = d.rename(columns={"m1m3_raise_utc": "sess", "m1m3_z_gradient_c_per_m": "zgrad"})
d["el"] = d.altitude_deg - 60.0
d["el2"] = d.el ** 2
d["srot"] = np.sin(np.radians(d.rotator_angle_deg))
d["crot"] = np.cos(np.radians(d.rotator_angle_deg))
if mode == "ctrl":
    d = va.join_consdb(d, groups=["thermal", "wind"])
    for c in CTRL:
        d[c] = d[c].fillna(d.groupby("sess")[c].transform("median"))
d = d.dropna(subset=NUIS + ["sess"])
if mode == "diff":
    d["t"] = pd.to_datetime(d.obs_start, format="ISO8601")
    d = d.sort_values(["sess", "t"]).reset_index(drop=True)
    cols = TEL + WF + NUIS
    dd = d[cols].diff()
    ok = (d.sess == d.sess.shift()) & ((d.t - d.t.shift()).dt.total_seconds() < 600)
    d = pd.concat([d.loc[ok, ["visit_id", "day_obs", "sess"]], dd[ok]], axis=1)
d = d[d.groupby("sess").visit_id.transform("size") >= MIN_VISITS[source]].reset_index(drop=True)
TEL = [c for c in TEL if d[c].notna().mean() > 0.5 and d[c].nunique() > 10]
WF = [c for c in WF if d[c].notna().mean() > 0.5]

N = d[NUIS] - d.groupby("sess")[NUIS].transform("mean")


def resid(col):
    """Session-demeaned rank of `col`, residualized on the demeaned nuisance terms."""
    x = d[col].rank(pct=True)
    x = x - x.groupby(d.sess).transform("mean")
    m = x.notna().values
    beta, *_ = np.linalg.lstsq(N.values[m], x.values[m], rcond=None)
    out = pd.Series(np.nan, index=d.index)
    out[m] = x.values[m] - N.values[m] @ beta
    return out


R = pd.DataFrame({c: resid(c) for c in TEL + WF})
sess = d.sess.unique()
rng = np.random.default_rng(20261206)
if len(sess) < 2 * N_GROUP:  # few sessions (FAM): each session is its own group
    N_GROUP = len(sess)
    gid = d.sess.map(dict(zip(sess, range(len(sess))))).values
else:
    gid = d.sess.map(dict(zip(sess, rng.integers(0, N_GROUP, len(sess))))).values
rho_g = np.stack([R[gid == k].corr().loc[TEL, WF].values for k in range(N_GROUP)])
rho_all = R.corr().loc[TEL, WF].values
mean, se = rho_g.mean(0), rho_g.std(0, ddof=1) / np.sqrt(N_GROUP)
tt = mean / se
res = pd.DataFrame([{"tel": a, "wf": b, "rho": rho_all[i, j], "rho_group_mean": mean[i, j],
                     "t": tt[i, j], "n_same_sign": int((np.sign(rho_g[:, i, j]) == np.sign(mean[i, j])).sum())}
                    for i, a in enumerate(TEL) for j, b in enumerate(WF)])
n_pair = len(res)
p_one = 2 * stats.t.sf(T_CUT, N_GROUP - 1)
t_bonf = stats.t.isf(0.025 / n_pair, N_GROUP - 1)
res["p"] = 2 * stats.t.sf(res.t.abs(), N_GROUP - 1)
res = res.sort_values("p").reset_index(drop=True)
res.to_csv(run.path / "pairs.csv", index=False)

# null: rotate each session's telemetry in time by a random offset (n/4 to 3n/4 visits),
# which keeps each series' autocorrelation and breaks only the alignment
d["_t"] = d.visit_id.values
order = d.sort_values(["sess", "_t"]).index.values
sid = d.loc[order, "sess"].values
starts = np.r_[0, np.flatnonzero(sid[1:] != sid[:-1]) + 1, len(order)]
null = []
for s in range(20):
    src = np.empty(len(order), dtype=int)
    for a0, a1 in zip(starts[:-1], starts[1:]):
        n = a1 - a0
        src[a0:a1] = order[a0 + (np.arange(n) + rng.integers(n // 4, 3 * n // 4 + 1)) % n]
    Rt = R[TEL].copy()
    Rt.loc[order] = R[TEL].loc[src].values
    rg = np.stack([pd.concat([Rt[gid == k], R[WF][gid == k]], axis=1).corr().loc[TEL, WF].values
                   for k in range(N_GROUP)])
    tn = rg.mean(0) / (rg.std(0, ddof=1) / np.sqrt(N_GROUP))
    null.append(int((np.abs(tn) > T_CUT).sum()))

out = [f"{label}: {len(d)} visits, {d.sess.nunique()} sessions, {d.day_obs.nunique()} nights; "
       f"{len(TEL)} telemetry x {len(WF)} wavefront = {n_pair} pairs",
       f"pairs with |t| > {T_CUT:.0f} (t over {N_GROUP} session groups, {N_GROUP - 1} dof): "
       f"{(res.t.abs() > T_CUT).sum()}; chance {n_pair * p_one:.0f} (t distribution), "
       f"{np.median(null):.0f} (median of 20 in-session time rotations, range {min(null)}-{max(null)})",
       f"pairs past Bonferroni (|t| > {t_bonf:.1f}, two-sided 0.05 / {n_pair}): {(res.t.abs() > t_bonf).sum()}",
       f"pairs with |rho| > 0.1 and |t| > {T_CUT:.0f}: {((res.rho.abs() > 0.1) & (res.t.abs() > T_CUT)).sum()}",
       "", "by telemetry quantity, pairs with |t| > 3:"]
cnt = res[res.t.abs() > T_CUT].groupby("tel").size().sort_values(ascending=False)
out += [f"   {k:28s} {n:4d} of {len(WF)}" for k, n in cnt.head(15).items()]
out += ["", "top 25 pairs (rho: partial rank correlation within session, dimensionless):"]
for _, r in res.head(25).iterrows():
    out.append(f"   {r.tel:28s} {r.wf:14s} rho {r.rho:+.3f}  t {r.t:+6.1f}  same sign {r.n_same_sign}/{N_GROUP}")
print("\n".join(out))
(run.path / "summary.txt").write_text("\n".join(out) + "\n")

with PdfPages(run.path / f"scan_{source}.pdf") as pdf:
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.03, 0.97, f"M1M3 support telemetry against {label}: within-session partial rank correlation",
             fontsize=11, va="top")
    fig.text(0.03, 0.93, "\n".join(out), fontsize=6.5, va="top", family="monospace")
    pdf.savefig(fig); plt.close(fig)

    T = pd.DataFrame(tt, index=TEL, columns=WF)
    fig, ax = plt.subplots(figsize=(11, 8.5))
    lim = max(6, np.nanpercentile(np.abs(tt), 99.5))
    im = ax.imshow(T.values, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(TEL))); ax.set_yticklabels([c.replace("m1m3_", "") for c in TEL], fontsize=6)
    step = max(1, len(WF) // 64)
    ax.set_xticks(range(0, len(WF), step)); ax.set_xticklabels(WF[::step], rotation=90, fontsize=5)
    fig.colorbar(im, ax=ax, label=f"t = mean / SE of partial rho over {N_GROUP} session groups (dimensionless)")
    ax.set_title(f"t of within-session partial rank correlation, M1M3 telemetry vs {source} wavefront")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.hist(res.t, bins=80, range=(-lim, lim), density=True, label="observed pairs")
    x = np.linspace(-lim, lim, 400)
    ax.plot(x, stats.t.pdf(x, N_GROUP - 1), "k", label=f"t, {N_GROUP - 1} dof")
    ax.set_xlabel("t (dimensionless)"); ax.set_ylabel("density"); ax.legend()
    ax.set_title(f"Distribution of t over {n_pair} telemetry-wavefront pairs ({source})")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    for _, r in res.head(6).iterrows():
        fig, ax = plt.subplots(figsize=(8, 6))
        h = ax.hexbin(R[r.tel], R[r.wf], gridsize=60, mincnt=1, bins="log")
        ax.set_xlabel(f"{r.tel}: residual rank (dimensionless)")
        ax.set_ylabel(f"{r.wf}: residual rank (dimensionless)")
        ax.set_title(f"Within-session residual ranks, {r.wf} vs {r.tel}: rho {r.rho:+.3f}, t {r.t:+.1f}")
        fig.colorbar(h, label="visits")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
print(run.path)
