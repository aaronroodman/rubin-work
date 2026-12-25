"""Step 3c: the camera-fixed term that turns with the rotator.

The joint hexapod states of ``joint_state.py`` (run ``20261225_joint_state``) follow the
rotator angle r, M2 included, which no physical M2 motion can do. This script separates the
pieces on the science visits of epochs B and C:

1. the pointing datum split into RubinTV and collimation offset, each fitted with
   sin r, cos r, cos El and one constant per epoch;
2. the collimation offset (CA, −CE) against Q·Trim, Q the Batoid pointing per DOF;
3. the Trim and the wavefront-only state x' (22/12 unweighted) against sin r, cos r;
4. pairs of consecutive visits (< 5 min apart, |ΔEl| < 5 deg, |Δr| > 10 deg) with the Trim
   unchanged (every DOF within 1 µm or 1e-3 deg): the change in RubinTV pointing against
   the change in Q·x' and in x' itself. With the Trim frozen the collimation offset is
   constant, so ΔRubinTV is the pointing change of the physical state.

All fits are Huber (statsmodels RLM, HuberT). Run from the repository root::

    python aos/astro_state/code/rotator_term.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from joint_state import DOF_NAMES, pointing_visits, setup  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad, repo_root  # noqa: E402

RUN = "20261225_joint_state"
TAG = "22_12_wf_unweighted"
PAIR_DT_MIN, PAIR_DEL_DEG, PAIR_DROT_DEG, TRIM_TOL = 5.0, 5.0, 10.0, 1.0


def huber(y, X):
    return sm.RLM(np.asarray(y, float), X, M=sm.robust.norms.HuberT()).fit()


def load():
    A, Q, w, V, C = setup()
    v = pointing_visits()
    v = v[v.has_pointing]
    j = pd.read_parquet(repo_root() / "aos/astro_state/output" / RUN / "joint_visits.parquet")
    v = v.merge(j[["visit_id"] + [f"dev_dof{k}_{TAG}" for k in range(10)]], on="visit_id")
    trim = v[[f"dof{k}" for k in range(10)]].to_numpy(float)
    ok = np.isfinite(trim).all(1)
    return v[ok].sort_values("obs_start_mjd").reset_index(drop=True), Q[:, :10]


def main():
    run = study_run("aos/astro_state", "rotator_term")
    v, Q = load()
    r = np.deg2rad(v.rotator_angle_deg.to_numpy())
    cel = np.cos(np.deg2rad(v.altitude_deg.to_numpy()))
    ep = pd.get_dummies(v.epoch).astype(float).to_numpy()
    X = np.column_stack([np.sin(r), np.cos(r), cel, ep])
    trim = v[[f"dof{k}" for k in range(10)]].to_numpy(float)
    xw = -v[[f"dev_dof{k}_{TAG}" for k in range(10)]].to_numpy(float)
    rtv = v[["pointing_dxel_arcsec", "pointing_del_arcsec"]].to_numpy(float)
    coll = np.column_stack([v.colloff_ca_arcsec, -v.colloff_ce_arcsec]).astype(float)
    qt, qx = trim @ Q.T, xw @ Q.T
    L = [f"Rotator term, science visits of B and C with a plate solve and a Trim: n = {len(v)}.",
         "Huber fit with sin r, cos r, cos El and one constant per epoch; r the rotator angle.", ""]

    L.append("1. Pointing [arcsec], coefficients of sin r and cos r:")
    for lab, y in [("RubinTV XEl", rtv[:, 0]), ("RubinTV El", rtv[:, 1]),
                   ("Δp^coll XEl (CA)", coll[:, 0]), ("Δp^coll El (−CE)", coll[:, 1]),
                   ("Q·x' wavefront XEl", qx[:, 0]), ("Q·x' wavefront El", qx[:, 1])]:
        p = huber(y, X).params
        L.append(f"  {lab:20s} sin r {p[0]:+7.2f}  cos r {p[1]:+7.2f}")
    L.append("")
    L.append("2. Δp^coll against Q·Trim (Huber slope, dimensionless; Pearson r):")
    for a, ax in enumerate(["XEl", "El"]):
        m = huber(coll[:, a], sm.add_constant(qt[:, a]))
        L.append(f"  {ax}: slope {m.params[1]:+.3f}, r {np.corrcoef(coll[:, a], qt[:, a])[0, 1]:+.4f}")
    L.append("")
    L.append("3. Trim and wavefront-only state x' (22/12 unweighted), coefficients of sin r, cos r:")
    for k in [1, 2, 6, 7, 8, 9]:
        u = "µm" if k in (1, 2, 6, 7) else "deg"
        pt, px = huber(trim[:, k], X).params, huber(xw[:, k], X).params
        L.append(f"  {DOF_NAMES[k]:6s} Trim sin r {pt[0]:+9.4g} cos r {pt[1]:+9.4g} | "
                 f"x' sin r {px[0]:+9.4g} cos r {px[1]:+9.4g} {u}")
    L.append("")

    t = v.obs_start_mjd.to_numpy()
    el = v.altitude_deg.to_numpy()
    i = np.arange(len(v) - 1)
    k = i + 1
    ok = (((t[k] - t[i]) * 1440 < PAIR_DT_MIN) & (np.abs(el[k] - el[i]) < PAIR_DEL_DEG)
          & (np.abs(np.rad2deg(r[k] - r[i])) > PAIR_DROT_DEG)
          & (np.max(np.abs(trim[k] - trim[i]), axis=1) < TRIM_TOL)
          & (v.epoch.to_numpy()[k] == v.epoch.to_numpy()[i]))
    i, k = i[ok], k[ok]
    Xp = np.column_stack([np.sin(r[k]) - np.sin(r[i]), np.cos(r[k]) - np.cos(r[i])])
    L.append(f"4. Frozen-Trim pairs: n = {len(i)}, median |Δr| "
             f"{np.median(np.abs(np.rad2deg(r[k] - r[i]))):.1f} deg. Coefficients of Δsin r, Δcos r:")
    pair = {}
    for lab, y, u in ([("ΔRubinTV XEl", rtv[k, 0] - rtv[i, 0], "arcsec"),
                       ("ΔRubinTV El", rtv[k, 1] - rtv[i, 1], "arcsec"),
                       ("ΔQ·x' XEl", qx[k, 0] - qx[i, 0], "arcsec"),
                       ("ΔQ·x' El", qx[k, 1] - qx[i, 1], "arcsec")]
                      + [(f"Δx' {DOF_NAMES[d]}", xw[k, d] - xw[i, d],
                          "µm" if d in (1, 2, 6, 7) else "deg") for d in [1, 2, 6, 7, 8, 9]]):
        m = huber(y, Xp)
        pair[lab] = y
        L.append(f"  {lab:14s} sin r {m.params[0]:+9.4g} ± {m.bse[0]:.2g}  cos r "
                 f"{m.params[1]:+9.4g} ± {m.bse[1]:.2g} {u}; resid nMAD {nmad(m.resid):.3g}")
    text = "\n".join(L)
    print(text)
    (run.path / "summary.txt").write_text(text + "\n")

    with PdfPages(run.path / "rotator_term.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.96, text, va="top", family="monospace", fontsize=7.5)
        pdf.savefig(fig)
        plt.close(fig)

        bins = np.arange(-90, 91, 15)
        cen = 0.5 * (bins[1:] + bins[:-1])
        rb = pd.cut(v.rotator_angle_deg, bins)
        fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
        for a, ax in enumerate(["XEl", "El"]):
            for lab, y in [("RubinTV", rtv[:, a]), ("Δp^coll = Q·Trim", coll[:, a]),
                           ("Q·x' wavefront (22/12 unweighted)", qx[:, a])]:
                y = pd.Series(y) - pd.Series(y).groupby(v.epoch).transform("median")
                axs[a].plot(cen, y.groupby(rb, observed=False).median(), "o-", label=lab)
            axs[a].set_xlabel("rotator angle [deg]")
            axs[a].set_title(f"{ax} pointing, median per 15 deg bin, epoch median removed")
            axs[a].grid(alpha=0.3)
        axs[0].set_ylabel("pointing [arcsec]")
        axs[0].legend(fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)

        dr = np.rad2deg(r[k] - r[i])
        fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
        for a, ax in enumerate(["XEl", "El"]):
            axs[a].scatter(pair[f"ΔQ·x' {ax}"], pair[f"ΔRubinTV {ax}"], s=6, c=dr, cmap="coolwarm")
            lim = np.nanpercentile(np.abs(pair[f"ΔQ·x' {ax}"]), 99)
            axs[a].plot([-lim, lim], [-lim, lim], "k--", lw=0.8, label="1:1")
            axs[a].set_xlabel(f"ΔQ·x' {ax}, wavefront prediction [arcsec]")
            axs[a].set_title(f"Frozen-Trim pairs: ΔRubinTV {ax} against ΔQ·x' {ax}")
            axs[a].grid(alpha=0.3)
        axs[0].set_ylabel("ΔRubinTV [arcsec]")
        axs[0].legend()
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", run.path)


if __name__ == "__main__":
    main()
