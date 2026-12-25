"""Step 3c: per-visit optical state from the corner wavefront and the pointing together.

Equations and notation: ``aos/astro_state/plan_3c_equations.md`` (eqn 6). Per science visit:

- **wavefront**: the 60 corner deviations Z_kj (``cwfs_science d14-sparse_ext20261219``, OCS,
  15 Noll terms), weighted by the ``ogk_covariance d14s-T614`` cwfs d2 OCS matrix (or
  unweighted, as ``visit_dof``);
- **pointing**: Δp = Δp^RTV + Δp^coll − Δp^epoch (cross-el, el) [arcsec], weight 1/σ_B. A state
  x' predicts Δp = P x'; ``visit_dof`` reports dev = −x', so Δp = −P dev.

Schemes keep n modes of the corner recovery basis of ``fitted_smatrix sparse_with22@20261114``
(22 DOF): 22/12 (today's) and 22/14 (adds modes 13, 14, the M2-against-camera decenter pair;
``aos/joint_recovery_sim``). Visits with |Δp − epoch median| > 5 nMAD on either axis keep the
wavefront rows only. With no pointing and no weights the fit is `aos_state.
recover_optical_state`, checked against ``visit_dof d14sx-22_12``.

Run from the repository root::

    python aos/astro_state/code/joint_state.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pointing_table import astro_matrix  # noqa: E402

from rubinwork import aos_state  # noqa: E402
from rubinwork import visit_pairs as VP  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import cwfs_science, ogk_covariance, visit_dof  # noqa: E402
from rubinwork.products.fitted_smatrix import reader as fsm_reader  # noqa: E402
from rubinwork.products.value_added import reader as va  # noqa: E402
from rubinwork.tpoint import MAX_OFFSET  # noqa: E402

FSM = ("sparse_with22", "20261114")
CWFS_VARIANT = "d14-sparse_ext20261219"
VISIT_DOF = "d14sx-22_12"
COV = ("d14s-T614", "cwfs", "d2", "OCS")
ZK_NOLL = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]
EPOCHS = {"B": (20260601, 20260714), "C": (20261026, 20261219)}
RESID_RMS_MAX_UM = 0.5        # wavefront-only recovery residual cut, µm of wavefront
SIGMA_Z = 0.050               # µm per corner row, the unweighted scheme
SIGMA_B = 0.1                 # arcsec per axis: the plate-solve error
CUT_NMAD = 5.0                # cut on Δp: |Δp − epoch median| > 5 nMAD per axis
# (label, n modes, pointing rows, covariance weights)
SCHEMES = [("22/12 wf, unweighted", 12, False, False),
           ("22/12 wf", 12, False, True),
           ("22/12 wf+pt", 12, True, True),
           ("22/14 wf+pt", 14, True, True)]
BASE = "22/12 wf, unweighted"
DOF_NAMES = ["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry",
             "Cam dz", "Cam dx", "Cam dy", "Cam rx", "Cam ry"]
DOF_UNITS = ["µm", "µm", "µm", "deg", "deg", "µm", "µm", "µm", "deg", "deg"]


# --------------------------------------------------------------------------- data
def pointing_visits():
    """Science visits of B and C with a plate solve, collOffset and raw Trim."""
    cols = (["pointing_dxel_arcsec", "pointing_del_arcsec", "colloff_ca_arcsec",
             "colloff_ce_arcsec", "hex_n_move"] + [f"dof{k}" for k in range(10)])
    parts = []
    for ep, (lo, hi) in EPOCHS.items():
        v = va.visits((lo, hi), columns=cols)
        v = va.join_consdb(v, groups=("meta",))
        v = v[v.img_type == "science"].copy()
        v["epoch"] = ep
        parts.append(v)
    v = pd.concat(parts, ignore_index=True)
    for c in ("obs_start_mjd", "altitude_deg", "rotator_angle_deg"):
        v[c] = pd.to_numeric(v[c]).astype(float)
    ok = (v.pointing_del_arcsec.notna() & v.colloff_ca_arcsec.notna()
          & (v.hex_n_move.fillna(0) == 0)
          & (np.hypot(v.pointing_dxel_arcsec, v.pointing_del_arcsec) < MAX_OFFSET))
    v["has_pointing"] = ok
    return v


# --------------------------------------------------------------------------- model
def setup():
    """Corner sensitivity A (60, 22) in the stored (dev) sign, pointing Q (2, 22) per DOF
    unit in the true sign, weights w, corner basis V, and the corner covariance."""
    se = fsm_reader.state_estimator(*FSM, dof_set="standard_22", n_modes=12)
    b = aos_state.corner_recovery_basis(se)
    w, V = b["norm_vector"].astype(float), b["V"]
    A = (b["U"] @ np.diag(b["s"]) @ V.T) / w[None, :]
    ca_ce = astro_matrix()
    Q = np.zeros((2, 22))
    Q[:, :10] = np.vstack([ca_ce[0], -ca_ce[1]])
    labels, C = ogk_covariance.matrix(*COV)
    want = [(r, j) for r in VP.RAFTS for j in ZK_NOLL]
    o = [labels.index(q) for q in want]
    return A, Q, w, V, C[np.ix_(o, o)]


def estimator(A, Q, w, V, C, n, pointing, weighted):
    """Linear maps from Z (wavefront only) and from [Z; Δp] (with pointing) to dev.

    dev = −x'. Rows: Wz Z = Wz A dev, and Δp/σ_B = −Q dev/σ_B.
    """
    Wz = np.linalg.cholesky(np.linalg.inv(C)).T if weighted else np.eye(len(A)) / SIGMA_Z
    B = w[:, None] * V[:, :n]
    Gw = Wz @ A @ B
    M_wf = B @ np.linalg.solve(Gw.T @ Gw, Gw.T @ Wz)
    if not pointing:
        return M_wf, None
    Gp = -Q @ B / SIGMA_B
    G = np.vstack([Gw, Gp])
    H = np.linalg.solve(G.T @ G, G.T)
    M_pt = B @ np.hstack([H[:, :len(A)] @ Wz, H[:, len(A):] / SIGMA_B])
    return M_wf, M_pt


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    run = study_run("aos/astro_state", "joint_state")
    A, Q, w, V, C = setup()
    Lc = np.linalg.cholesky(np.linalg.inv(C))

    vd = visit_dof.load_table("visits", VISIT_DOF)
    v = pointing_visits().merge(
        vd[["visit_id", "resid_rms_um"] + [f"dev_dof{k}" for k in range(10)]],
        on="visit_id", how="inner")
    v = v[v.resid_rms_um < RESID_RMS_MAX_UM]
    zdf = VP.corner_deviation(cwfs_science.load_table("ccd_visits", CWFS_VARIANT),
                              v.visit_id.to_numpy(), zk_noll=ZK_NOLL)
    v = v.set_index("visit_id").loc[zdf.index].reset_index()
    z = zdf.to_numpy(float)

    # Δp = Δp^RTV + Δp^coll − Δp^epoch, (cross-el, el) [arcsec]; Δp^coll = (CA, −CE).
    dp = np.column_stack([v.pointing_dxel_arcsec + v.colloff_ca_arcsec,
                          v.pointing_del_arcsec - v.colloff_ce_arcsec]).astype(float)
    has_p = v.has_pointing.to_numpy(bool)
    zero = {}
    for ep in EPOCHS:
        m = (v.epoch == ep).to_numpy()
        zero[ep] = np.median(dp[m & has_p], axis=0)
        dp[m] -= zero[ep]
    lim = CUT_NMAD * np.array([nmad(dp[has_p, 0]), nmad(dp[has_p, 1])])
    bad = has_p & (np.abs(dp) > lim).any(axis=1)
    has_p &= ~bad
    dp[~has_p] = 0.0

    L = [f"Step 3c joint fit, 22/12 against 22/14. {len(v)} science visits in B and C with a "
         f"corner wavefront (resid_rms_um < {RESID_RMS_MAX_UM}); {int(has_p.sum())} with a "
         f"usable plate solve ({int(bad.sum())} cut at |Δp| > {CUT_NMAD:g} nMAD, {lim[0]:.1f}, "
         f"{lim[1]:.1f} arcsec).",
         f"Wavefront weights ogk_covariance {' '.join(COV)} (unweighted scheme: 1/{SIGMA_Z} µm); "
         f"σ_B = {SIGMA_B} arcsec.",
         "Δp = Δp^RTV + Δp^coll − Δp^epoch; epoch zero points (cross-el, el): " + "; ".join(
             f"{ep} {z_[0]:+.2f}, {z_[1]:+.2f} arcsec" for ep, z_ in zero.items())
         + f". Δp nMAD {nmad(dp[has_p, 0]):.2f}, {nmad(dp[has_p, 1]):.2f} arcsec."]

    out = v[["visit_id", "day_obs", "epoch", "obs_start_mjd", "altitude_deg",
             "rotator_angle_deg", "band"]].copy()
    out["dp_xel"], out["dp_el"], out["has_pointing"] = dp[:, 0], dp[:, 1], has_p
    devs, stats = {}, {}
    for label, n, pt, wt in SCHEMES:
        M_wf, M_pt = estimator(A, Q, w, V, C, n, pt, wt)
        dev = z @ M_wf.T
        if pt:
            dev[has_p] = np.hstack([z[has_p], dp[has_p]]) @ M_pt.T
        devs[label] = dev
        rz = z - dev @ A.T
        chi2 = np.sum((rz @ Lc) ** 2, axis=1)
        rp = dp + dev @ Q.T                                # Δp − P x', with x' = −dev
        tag = label.replace("/", "_").replace(" ", "_").replace(",", "").replace("+", "_")
        for k in range(10):
            out[f"dev_dof{k}_{tag}"] = dev[:, k]
        out[f"wf_rms_um_{tag}"] = np.sqrt(np.mean(rz ** 2, axis=1))
        out[f"wf_chi2_{tag}"] = chi2
        out[f"rp_xel_{tag}"], out[f"rp_el_{tag}"] = rp[:, 0], rp[:, 1]
        stats[label] = dict(tag=tag, n=n, rp=(nmad(rp[has_p, 0]), nmad(rp[has_p, 1])),
                            rms=np.median(out[f"wf_rms_um_{tag}"][has_p]),
                            chi2=np.median(chi2[has_p]) / (60 - n))
    base = devs[BASE]
    vd_dev = v[[f"dev_dof{k}" for k in range(10)]].to_numpy(float)
    L.append(f"{BASE} against visit_dof {VISIT_DOF} dev: max |difference| "
             f"{np.nanmax(np.abs(base[:, :10] - vd_dev)):.1e} (µm, deg).")
    L.append("\nPer scheme, over visits with a plate solve: pointing residual Δp − P x̂' nMAD "
             "(cross-el, el) [arcsec]; corner wavefront residual rms, median [µm]; wavefront "
             "χ²/(60 − n) with the OGK covariance, median (dimensionless):")
    for label, s in stats.items():
        L.append(f"  {label:22s} pointing {s['rp'][0]:6.2f}, {s['rp'][1]:6.2f}; wavefront rms "
                 f"{s['rms']:.4f} µm; χ²/dof {s['chi2']:.2f}")
    L.append("\nState x' = −dev, median and nMAD over visits with a plate solve (µm, deg):")
    for label in stats:
        d = -devs[label][has_p]
        L.append(f"  {label:22s} " + "; ".join(
            f"{n} {np.median(d[:, k]):+.3g}±{nmad(d[:, k]):.3g}" for k, n in enumerate(DOF_NAMES)))
    L.append(f"\nJoint − {BASE}, nMAD over visits with a plate solve (µm, deg):")
    for label in stats:
        if label == BASE:
            continue
        dd = (devs[label] - base)[has_p]
        L.append(f"  {label:22s} " + "; ".join(
            f"{n} {nmad(dd[:, k]):.3g}" for k, n in enumerate(DOF_NAMES)))

    o = out.sort_values("obs_start_mjd").reset_index(drop=True)
    dt = np.diff(o.obs_start_mjd.to_numpy()) * 1440.0
    same = (np.diff(o.day_obs.to_numpy()) == 0) & (dt < 5.0)
    L.append(f"\nConsecutive visits under 5 min apart ({same.sum()} pairs): nMAD of the change "
             "per hexapod DOF (µm, deg); the simulation's per-visit 1σ times √2 for 22/14 wf+pt "
             "is M2 dx 167, Cam dx 53 µm:")
    for label, s in stats.items():
        vals = [nmad(np.diff(o[f"dev_dof{k}_{s['tag']}"].to_numpy())[same]) for k in range(10)]
        L.append(f"  {label:22s} " + " ".join(f"{n}={x:.3g}" for n, x in zip(DOF_NAMES, vals)))

    text = "\n".join(L)
    print(text)
    (run.path / "summary.txt").write_text(text + "\n")
    out.to_parquet(run.path / "joint_visits.parquet", index=False)
    make_pdf(run.path / "joint_state.pdf", text, out, stats)


def make_pdf(path, text, out, stats):
    u = out[out.has_pointing]
    tb, tj = stats[BASE]["tag"], stats["22/14 wf+pt"]["tag"]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.02, 0.98, text, va="top", family="monospace", fontsize=4.6)
        pdf.savefig(fig)
        plt.close(fig)
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.92, "22/14 with pointing against today's 22/12", fontsize=15,
                 weight="bold")
        fig.text(0.06, 0.86,
                 "Per science visit of epochs B and C, the hexapod state x' (= −dev) from the\n"
                 "22/14 joint fit (corner wavefront weighted by the OGK d2 covariance, pointing\n"
                 "at σ_B = 0.1 arcsec) against today's unweighted 22/12 wavefront-only recovery.\n"
                 "Then the pointing residual of each scheme, the pointing datum against time, and\n"
                 "the visit-to-visit change of M2 dx and camera dx over consecutive visits under\n"
                 "5 minutes apart.", va="top", fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(2, 5, figsize=(15, 6.5))
        for k, ax in enumerate(axs.ravel()):
            x, y = -u[f"dev_dof{k}_{tb}"], -u[f"dev_dof{k}_{tj}"]
            lo, hi = np.nanpercentile(np.r_[x, y], [0.5, 99.5])
            ax.hexbin(x, y, gridsize=60, extent=(lo, hi, lo, hi), mincnt=1, bins="log")
            ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8)
            ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal",
                   title=f"{DOF_NAMES[k]} [{DOF_UNITS[k]}]", xlabel="22/12 wf, unweighted",
                   ylabel="22/14 wf+pt")
        fig.suptitle("Hexapod state x' per visit: 22/14 with pointing vs today's 22/12")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(11, 5))
        for ax, axis in zip(axs, ("xel", "el")):
            for label, s in stats.items():
                r = u[f"rp_{axis}_{s['tag']}"]
                ax.hist(r.clip(-30, 30), bins=120, range=(-30, 30), histtype="step",
                        label=f"{label}, nMAD {nmad(r.values):.2f}")
            ax.set(xlabel=f"pointing residual Δp − P x', {axis} [arcsec]", ylabel="visits",
                   yscale="log", title=f"Pointing residual per scheme, {axis}")
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(2, 1, figsize=(11, 8))
        for ax, axis in zip(axs, ("xel", "el")):
            for ep, g in u.groupby("epoch"):
                ax.scatter(g.obs_start_mjd, g[f"dp_{axis}"], s=1, label=f"epoch {ep}")
            ax.set(xlabel="MJD (TAI)", ylabel=f"Δp, {axis} [arcsec]",
                   title=f"Pointing datum Δp = Δp^RTV + Δp^coll − Δp^epoch, {axis}")
            ax.legend(markerscale=6)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        o = out.sort_values("obs_start_mjd").reset_index(drop=True)
        dt = np.diff(o.obs_start_mjd.to_numpy()) * 1440.0
        same = (np.diff(o.day_obs.to_numpy()) == 0) & (dt < 5.0)
        fig, axs = plt.subplots(1, 2, figsize=(11, 5))
        for ax, k in zip(axs, (1, 6)):
            for label, s in stats.items():
                d = np.diff(o[f"dev_dof{k}_{s['tag']}"].to_numpy())[same]
                ax.hist(np.clip(d, -800, 800), bins=160, range=(-800, 800), histtype="step",
                        label=f"{label}, nMAD {nmad(d):.0f} µm")
            ax.set(xlabel=f"change of {DOF_NAMES[k]} between consecutive visits [µm]",
                   ylabel="pairs", yscale="log",
                   title=f"{DOF_NAMES[k]}: consecutive visits under 5 min apart")
            ax.legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
