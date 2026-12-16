"""Does the IMS mirror position predict open-loop focus better than the temperatures do?

Per visit, a Huber fit of open-loop focus (corner-mean Z4 [um] and v1 [dimensionless],
deviation - Trim, from `build_open_loop.py`) on geometry (elevation, elevation^2, sin
and cos rotator, vertical gradient) plus one of: nothing; the temperatures (M1M3,
camera, outside air, mean truss) and minutes since raise; IMS x, y, z; both. Held-out
error from leave-night-out cross-validation over N_FOLD night groups, as nMAD of the
residual, and the per-session median residual's nMAD (the slow part).

    python aos/m1m3_forces/code/focus_ims_vs_temp.py SESSIONS_RUN_DIR OPEN_LOOP_RUN_DIR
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
N_FOLD, SEED, MIN_VISITS = 10, 1, 20
GEOM = ["el", "el2", "srot", "crot", "zgrad"]
TEMP = ["m1m3_min_since_raise", "m1m3_air_temp", "cam_air_temp", "outside_temp", "truss_temp_mean_c"]
IMSXYZ = [f"m1m3_ims_{a}_um" for a in "xyz"]
SETS = {"geom": GEOM, "geom+temp": GEOM + TEMP, "geom+IMS xyz": GEOM + IMSXYZ,
        "geom+temp+IMS xyz": GEOM + TEMP + IMSXYZ}
RAFTS = ["R00", "R04", "R40", "R44"]

run = study_run("aos/m1m3_forces", "focus_ims_vs_temp")
v = pd.read_parquet(sess_dir / "visits.parquet")
v = v[v.on_sky][["visit_id", "day_obs", "m1m3_raise_utc", "m1m3_min_since_raise", "altitude_deg",
                 "rotator_angle_deg", "m1m3_z_gradient_c_per_m"] + IMSXYZ]
ol = pd.read_parquet(ol_dir / "open_loop.parquet")
ol["z4_mean"] = ol[[f"olz_{r}_z4" for r in RAFTS]].mean(axis=1)
d = v.merge(ol[["visit_id", "z4_mean", "olv1"]], on="visit_id")
d = d.rename(columns={"m1m3_raise_utc": "sess", "m1m3_z_gradient_c_per_m": "zgrad"})
d["el"] = d.altitude_deg - 60.0
d["el2"] = d.el ** 2
d["srot"] = np.sin(np.radians(d.rotator_angle_deg))
d["crot"] = np.cos(np.radians(d.rotator_angle_deg))
d = va.join_consdb(d, groups=["thermal"])
for c in TEMP:
    d[c] = d[c].fillna(d.groupby("sess")[c].transform("median"))
d = d.dropna(subset=GEOM + TEMP + IMSXYZ + ["z4_mean", "olv1", "sess"])
d = d[d.groupby("sess").visit_id.transform("size") >= MIN_VISITS].reset_index(drop=True)
nights = d.day_obs.unique()
fold_of = dict(zip(np.random.default_rng(SEED).permutation(nights), np.arange(len(nights)) % N_FOLD))
fold = d.day_obs.map(fold_of).values

out = [f"Open-loop focus {ol_dir.name}: {len(d)} on-sky visits, {d.sess.nunique()} sessions, "
       f"{len(nights)} nights, {d.day_obs.min()}-{d.day_obs.max()}; leave-night-out CV over {N_FOLD} groups.",
       "Held-out residual nMAD per visit, and nMAD of the per-session median residual:"]
pred = {}
for y, u in (("z4_mean", "um"), ("olv1", "dimensionless")):
    out.append(f"  {y} [{u}] (total nMAD {nmad(d[y]):.4f}):")
    for name, cols in SETS.items():
        Z = (d[cols] - d[cols].mean()) / d[cols].std()
        X = sm.add_constant(Z.values)
        p = np.empty(len(d))
        for k in range(N_FOLD):
            tr, te = fold != k, fold == k
            p[te] = sm.RLM(d[y].values[tr], X[tr], M=sm.robust.norms.HuberT()).fit().predict(X[te])
        res = d[y].values - p
        pred[(y, name)] = res
        sm_med = pd.Series(res).groupby(d.sess.values).median()
        out.append(f"    {name:18s}: visit {nmad(res):.4f}, session {nmad(sm_med):.4f} {u}")
    full = sm.RLM(d[y].values, sm.add_constant(((d[SETS['geom+temp+IMS xyz']] - d[SETS['geom+temp+IMS xyz']].mean())
                                                  / d[SETS['geom+temp+IMS xyz']].std()).values),
                  M=sm.robust.norms.HuberT()).fit()
    out.append("    all-terms coefficients per 1 std of each term [" + u + "]: "
               + ", ".join(f"{c} {b:+.3f}" for c, b in zip(SETS['geom+temp+IMS xyz'], full.params[1:])))
out += ["", "IMS against temperature per visit (Spearman rho, Pearson r; dimensionless):"]
for a in IMSXYZ:
    out.append("  " + a + ": " + ", ".join(
        f"{t} {stats.spearmanr(d[a], d[t])[0]:+.2f}/{stats.pearsonr(d[a], d[t])[0]:+.2f}"
        for t in ["m1m3_air_temp", "truss_temp_mean_c", "outside_temp", "m1m3_min_since_raise"]))
(run.path / "summary.txt").write_text("\n".join(out) + "\n")
print("\n".join(out))

S = d.groupby("sess").agg(day=("day_obs", "first"), z4=("z4_mean", "median"),
                          **{a: (a, "median") for a in IMSXYZ},
                          m1m3_air=("m1m3_air_temp", "median"), truss=("truss_temp_mean_c", "median"))
with PdfPages(run.path / "focus_ims_vs_temp.pdf") as pdf:
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.04, 0.97, "\n".join(out), va="top", family="monospace", fontsize=6)
    pdf.savefig(fig); plt.close(fig)
    fig, axs = plt.subplots(3, 2, figsize=(8.5, 11))
    for row, a in zip(axs, IMSXYZ):
        row[0].plot(S[a], S.z4, ".", ms=4)
        row[0].set_xlabel(f"session median {a} [um]")
        row[0].set_ylabel("session median open-loop Z4, corner mean [um]")
        row[1].plot(S.truss, S[a], ".", ms=4)
        row[1].set_xlabel("session median mean truss temperature [C]")
        row[1].set_ylabel(f"session median {a} [um]")
    fig.suptitle("Open-loop focus and IMS position against truss temperature, per raise session")
    fig.tight_layout()
    pdf.savefig(fig); plt.close(fig)
    fig, axs = plt.subplots(2, 1, figsize=(8.5, 11))
    for ax, y, u in zip(axs, ("z4_mean", "olv1"), ("um", "dimensionless")):
        for name in SETS:
            r = pd.Series(pred[(y, name)]).groupby(d.sess.values).median()
            ax.hist(r, bins=40, histtype="step", label=name, range=tuple(np.nanpercentile(
                pd.Series(pred[(y, 'geom')]).groupby(d.sess.values).median(), [1, 99])))
        ax.set_xlabel(f"held-out session median residual of {y} [{u}]")
        ax.set_ylabel("sessions")
        ax.legend(fontsize=7)
    fig.suptitle("Held-out open-loop focus residual per session, by predictor set")
    pdf.savefig(fig); plt.close(fig)
print(run.path)
