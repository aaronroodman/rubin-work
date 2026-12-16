"""Between raise sessions: does the IMS mirror position a raise sets go with the open-loop
optical state and the Trim of that session?

Each raise sets the M1M3 position in its cell anew. Between raises, the IMS position
varies about 3 times more than within one. The other scripts here test only
within-session variation. This one tests the session offsets.

1. Per visit, every IMS axis, open-loop quantity (deviation - Trim, from
   `build_open_loop.py`) and Trim DOF is residualized by a pooled Huber fit on
   elevation, elevation^2, sin and cos rotator, vertical gradient, minutes since raise,
   M1M3, camera and outside air temperature, outside wind speed and mean truss
   temperature (``ctrl``), or on the first five only (``geom``). ConsDB inside wind
   ends on 20260713, so it is left out. Temperature also moves the mirror in its cell,
   so ``ctrl`` can remove a real IMS effect along with the confounding; ``geom`` keeps it.
2. Per session with >= MIN_VISITS visits, the median residual.
3. ``nbr`` mode subtracts from each session the median of the other sessions within
   NBR_DAYS days, which removes slow drifts (LUT, seasonal); ``raw`` does not.
4. Pearson r and Spearman rho over sessions. The null permutes the session IMS vectors
   (all six axes together) N_PERM times, so it keeps the correlation among quantities;
   the family-wise threshold is the 99th percentile of the maximum |rho| over all pairs.

    python aos/m1m3_forces/code/between_raise.py SESSIONS_RUN_DIR OPEN_LOOP_RUN_DIR {ctrl,geom}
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
sess_dir, ol_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
MIN_VISITS, NBR_DAYS, N_PERM, N_BOOT, SEED = 20, 10, 2000, 500, 1
TILT = (3, 4, 8, 9)
DOF22 = list(range(10)) + list(range(10, 17)) + list(range(30, 35))
IMS = [f"m1m3_ims_{a}_um" for a in "xyz"] + [f"m1m3_ims_r{a}_arcsec" for a in "xyz"]
MODE = sys.argv[3]
GEOM = ["el", "el2", "srot", "crot", "zgrad"]
CTRL = ["m1m3_min_since_raise", "m1m3_air_temp", "cam_air_temp", "outside_temp",
        "wind_speed_outside", "truss_temp_mean_c"]
NUIS = GEOM + (CTRL if MODE == "ctrl" else [])
ims_unit = {c: c.rsplit("_", 1)[1] for c in IMS}


def wf_unit(q):
    if q.startswith("olv"):
        return "dimensionless"
    if q.startswith(("oldof", "trim")):
        return "deg" if int(q.split("dof")[1]) in TILT else "um"
    return "um"


def short(c):
    return c.replace("m1m3_ims_", "IMS ").replace("_um", "").replace("_arcsec", "")


run = study_run("aos/m1m3_forces", f"between_raise_{MODE}")
v = pd.read_parquet(sess_dir / "visits.parquet")
v = v[v.on_sky][["visit_id", "day_obs", "obs_start", "m1m3_raise_utc", "m1m3_raise_el_deg",
                 "m1m3_min_since_raise", "altitude_deg", "rotator_angle_deg",
                 "m1m3_z_gradient_c_per_m"] + IMS]
ol = pd.read_parquet(ol_dir / "open_loop.parquet")
OL = [c for c in ol.columns if c.startswith(("olz_", "oldof", "olv"))]
tr = va.visits(columns=[f"dof{k}" for k in DOF22])
tr = tr[["visit_id"] + [f"dof{k}" for k in DOF22]].rename(columns={f"dof{k}": f"trimdof{k}" for k in DOF22})
TR = [f"trimdof{k}" for k in DOF22]
WF = OL + TR
d = v.merge(ol[["visit_id"] + OL], on="visit_id").merge(tr, on="visit_id")
d = d.rename(columns={"m1m3_raise_utc": "sess", "m1m3_z_gradient_c_per_m": "zgrad"})
d["el"] = d.altitude_deg - 60.0
d["el2"] = d.el ** 2
d["srot"] = np.sin(np.radians(d.rotator_angle_deg))
d["crot"] = np.cos(np.radians(d.rotator_angle_deg))
d = va.join_consdb(d, groups=["thermal", "wind"])
for c in NUIS[len(GEOM):]:
    d[c] = d[c].fillna(d.groupby("sess")[c].transform("median"))
d = d.dropna(subset=NUIS + IMS + ["sess"])
d = d[d.groupby("sess").visit_id.transform("size") >= MIN_VISITS].reset_index(drop=True)

X = sm.add_constant(((d[NUIS] - d[NUIS].mean()) / d[NUIS].std()).values)
R = {}
for c in IMS + WF:
    y = d[c].astype(float).values
    m = np.isfinite(y)
    fit = sm.RLM(y[m], X[m], M=sm.robust.norms.HuberT()).fit()
    r = np.full(len(y), np.nan)
    r[m] = y[m] - fit.predict(X[m])
    R[c] = r
R = pd.DataFrame(R)
R["sess"] = d.sess.values

g = d.groupby("sess")
S = R.groupby("sess").median()
S["n"] = g.size()
S["day_obs"] = g.day_obs.first()
S["raise_el_deg"] = g.m1m3_raise_el_deg.first()
S["date"] = pd.to_datetime(S.day_obs.astype(str))
S = S.sort_values("date")
# within-session nMAD of the residuals, median over sessions
within = {c: R.groupby("sess")[c].agg(nmad).median() for c in IMS + WF}

t = S.date.values.astype("datetime64[D]").astype(float)
N = S.copy()
for c in IMS + WF:
    x = S[c].values
    nb = np.array([np.nanmedian(np.where((np.abs(t - ti) <= NBR_DAYS) & (np.arange(len(t)) != i), x, np.nan))
                   for i, ti in enumerate(t)])
    N[c] = x - nb
N = N.dropna(subset=IMS)

rng = np.random.default_rng(SEED)


def scan(T):
    T = T.dropna(subset=IMS)
    A = T[IMS].rank().values
    rows = []
    B = T[WF].rank().values
    ok = np.isfinite(T[WF].values)
    rho = np.full((len(IMS), len(WF)), np.nan)
    for j, w in enumerate(WF):
        m = ok[:, j]
        for i, a in enumerate(IMS):
            rho[i, j] = stats.spearmanr(T[a].values[m], T[w].values[m])[0]
            rows.append(dict(ims=a, wf=w, n=int(m.sum()), rho=rho[i, j],
                             r=stats.pearsonr(T[a].values[m], T[w].values[m])[0]))
    # null: permute IMS session vectors together; rank correlation via Pearson on ranks
    Bz = np.where(ok, B, np.nan)
    Bz = (Bz - np.nanmean(Bz, 0)) / np.nanstd(Bz, 0)
    Bz = np.nan_to_num(Bz)
    Az = (A - A.mean(0)) / A.std(0)
    mx = np.empty(N_PERM)
    for p in range(N_PERM):
        P = Az[rng.permutation(len(Az))]
        mx[p] = np.abs(P.T @ Bz / len(Az)).max()
    return pd.DataFrame(rows), np.quantile(mx, 0.99), np.quantile(mx, 0.5)


res = {}
for mode, T in (("raw", S), ("nbr", N)):
    tab, thr99, thr50 = scan(T)
    tab["pass"] = tab.rho.abs() > thr99
    res[mode] = (T, tab, thr99, thr50)
    tab.to_csv(run.path / f"pairs_{mode}.csv", index=False)


def huber_slope(T, a, w):
    m = T[[a, w]].notna().all(axis=1).values
    x, y = T[a].values[m], T[w].values[m]
    f = lambda i: sm.RLM(y[i], sm.add_constant(x[i]), M=sm.robust.norms.HuberT()).fit().params[1]
    b = f(np.arange(len(x)))
    bs = [f(rng.integers(0, len(x), len(x))) for _ in range(N_BOOT)]
    return b, np.std(bs)


out = [f"Mode {MODE}. Between raise sessions, open loop {ol_dir.name} and Trim (value_added), "
       f"{len(d)} on-sky visits in {len(S)} sessions with >= {MIN_VISITS} visits, "
       f"{S.day_obs.min()}-{S.day_obs.max()}.",
       "Per-visit Huber residuals on " + ", ".join(NUIS) + "; session medians.",
       f"{len(IMS)} IMS axes x {len(WF)} quantities ({len(OL)} open loop, {len(TR)} Trim DOF) = "
       f"{len(IMS) * len(WF)} pairs.", "",
       "IMS spread after controls: between-session nMAD (raw, nbr) and median within-session nMAD"]
for c in IMS:
    out.append(f"  {short(c):8s} [{ims_unit[c]}]: {nmad(S[c]):.3f}, {nmad(N[c]):.3f}, {within[c]:.3f}")
lead = {}
for mode in ("raw", "nbr"):
    T, tab, thr99, thr50 = res[mode]
    tab = tab.reindex(tab.rho.abs().sort_values(ascending=False).index)
    out += ["", f"== {mode}: n sessions {len(T.dropna(subset=IMS))}; null max |rho| median {thr50:.3f}, "
            f"99th pct {thr99:.3f} (Spearman, dimensionless); pairs past it: {int(tab['pass'].sum())}"]
    for _, r in tab.head(15).iterrows():
        out.append(f"  {short(r.ims):8s} {r.wf:16s} rho {r.rho:+.3f}  r {r.r:+.3f}  n {r.n}"
                   + ("  *" if r["pass"] else ""))
    lead[mode] = tab.head(6)
# sizes for the leading nbr pairs
out += ["", "Huber slope over nbr sessions (bootstrap error), times the nbr between-session IMS nMAD;"
        " compared with the quantity's between-session (nbr) and median within-session nMAD"]
for _, r in lead["nbr"].iterrows():
    b, e = huber_slope(N, r.ims, r.wf)
    sp = nmad(N[r.ims])
    u, ui = wf_unit(r.wf), ims_unit[r.ims]
    out.append(f"  {r.wf} on {short(r.ims)}: {b:+.3e} +- {e:.1e} {u} per {ui}; x {sp:.3f} {ui} = "
               f"{b * sp:+.4f} {u}; spread between {nmad(N[r.wf]):.4f}, within {within[r.wf]:.4f} {u}")
# raise elevation and the IMS offset
out += ["", "Session IMS (raw, controls removed) against elevation at raise [deg]:"]
for c in IMS:
    m = S[[c, "raise_el_deg"]].notna().all(axis=1)
    out.append(f"  {short(c):8s}: Pearson r {stats.pearsonr(S.raise_el_deg[m], S[c][m])[0]:+.3f}, "
               f"Spearman rho {stats.spearmanr(S.raise_el_deg[m], S[c][m])[0]:+.3f}, n {m.sum()}")
(run.path / "summary.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))
S.to_parquet(run.path / "sessions_raw.parquet")
N.to_parquet(run.path / "sessions_nbr.parquet")

with PdfPages(run.path / "between_raise.pdf") as pdf:
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.04, 0.97, "\n".join(out), va="top", family="monospace", fontsize=5.6)
    pdf.savefig(fig); plt.close(fig)

    fig, axs = plt.subplots(6, 1, figsize=(8.5, 11), sharex=True)
    for ax, c in zip(axs, IMS):
        ax.plot(S.date, S[c], ".", ms=4, label="session median")
        ax.plot(N.date, N[c], ".", ms=4, alpha=0.6, label=f"minus +-{NBR_DAYS} d neighbours")
        ax.set_ylabel(f"{short(c)} [{ims_unit[c]}]")
        lo, hi = np.nanpercentile(np.r_[S[c], N[c]], [1, 99])
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
    axs[0].legend(fontsize=7)
    axs[0].set_title("Session median IMS position after controls, against date")
    pdf.savefig(fig); plt.close(fig)

    for mode in ("raw", "nbr"):
        T = res[mode][0]
        fig, axs = plt.subplots(3, 2, figsize=(8.5, 11))
        for ax, (_, r) in zip(axs.flat, lead[mode].iterrows()):
            ax.plot(T[r.ims], T[r.wf], ".", ms=4)
            ax.set_xlabel(f"{short(r.ims)} [{ims_unit[r.ims]}]")
            ax.set_ylabel(f"{r.wf} [{wf_unit(r.wf)}]")
            ax.set_title(f"rho {r.rho:+.3f}, r {r.r:+.3f}, n {r.n}", fontsize=9)
        fig.suptitle(f"Session median {mode}: leading IMS pairs (open loop and Trim)")
        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

    fig, axs = plt.subplots(3, 2, figsize=(8.5, 11))
    for ax, c in zip(axs.flat, IMS):
        ax.plot(S.raise_el_deg, S[c], ".", ms=4)
        ax.set_xlabel("elevation at raise [deg]")
        ax.set_ylabel(f"{short(c)} [{ims_unit[c]}]")
    fig.suptitle("Session median IMS position after controls, against elevation at raise")
    fig.tight_layout()
    pdf.savefig(fig); plt.close(fig)
print(run.path)
