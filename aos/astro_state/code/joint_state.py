"""Step 3c: per-visit optical state from the corner wavefront and the pointing together.

Plan: ``aos/astro_state/plan_3c.md``. Per science visit:

- **wavefront**: the 4 corner deviations (``cwfs_science d14-sparse_ext20261219``, OCS, 15
  Noll terms), as ``visit_dof d14sx-22_12`` recovers them: the truncated SVD of the corner
  sensitivity (`aos_state.corner_recovery_basis` of ``fitted_smatrix
  sparse_with22@20261114``), each row weighted 1/σ_z;
- **pointing**: d = r + Q(collOffset) − Q(Trim) against the TPOINT model in force (no
  refit) less one constant per axis per epoch (the model's zero point), r = encoder-derived − plate-solved (RubinTV central CCD, value_added), Q(x) =
  (ca, −ce)(x) from the ``*_astro`` Noll 2, 3 rows at the field centre. A physical
  deviation state x predicts d = −Q(x). Weight 1/σ_B per axis.

Unknowns: the 12 recovery-basis mode amplitudes (scheme ``22_12``), plus for ``22_12+2``
the amplitudes of v-modes 20 and 21 of the 22-mode estimator basis. Pointing rows more than
5 nMAD (about 25 arcsec) from the epoch median of d are dropped; those visits use the
wavefront alone.
Without pointing rows the fit is exactly `aos_state.recover_optical_state`.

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
from rubinwork.products import cwfs_covariance, cwfs_science, visit_dof  # noqa: E402
from rubinwork.products.fitted_smatrix import reader as fsm_reader  # noqa: E402
from rubinwork.products.value_added import reader as va  # noqa: E402
from rubinwork.tpoint import MAX_OFFSET  # noqa: E402

FSM = ("sparse_with22", "20261114")
CWFS_VARIANT = "d14-sparse_ext20261219"
VISIT_DOF = "d14sx-22_12"
COV_VARIANT = "d14s-T614"
ZK_NOLL = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]
EPOCHS = {"B": (20260601, 20260714), "C": (20261026, 20261219)}
RESID_RMS_MAX_UM = 0.5        # wavefront-only recovery residual cut, µm of wavefront
EXTRA_VMODES = (20, 21)       # 1-based, 22-mode estimator basis (step 3a)
SIGMA_B = (2.0, 5.0)          # arcsec per axis per visit
CUT_NMAD = 5.0               # cut on d: |d − epoch median| > 5 nMAD, per axis (≈ 25 arcsec)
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
def design(se, se22, P):
    """Wavefront design G_w (rows, K), DOF map D (n_dof, K), pointing design G_p (2, K)."""
    basis = aos_state.corner_recovery_basis(se)
    U, s, V, idx, w = (basis["U"], basis["s"], basis["V"], basis["dof_indices"],
                       basis["norm_vector"])
    k = 12
    A_n = U @ np.diag(s) @ V.T                       # µm of wavefront per normalized DOF
    G_w = {"22_12": U[:, :k] * s[:k]}
    D = {"22_12": w[:, None] * V[:, :k]}
    # v-modes of the 22-mode estimator basis, as DOF vectors over the same DOF.
    T = np.asarray(se22.normalization_matrix) @ se22.Vh.T
    assert list(se22.ofc_data.dof_idx) == list(idx)
    ext = T[:, [m - 1 for m in EXTRA_VMODES]]
    G_w["22_12+2"] = np.column_stack([G_w["22_12"], A_n @ (ext / w[:, None])])
    D["22_12+2"] = np.column_stack([D["22_12"], ext])
    hex_rows = [list(idx).index(j) for j in range(10)]
    Q = np.vstack([P[0], -P[1]])                     # (ca, −ce) per hexapod DOF unit
    G_p = {sc: -Q @ D[sc][hex_rows] for sc in D}
    return G_w, D, G_p, idx, hex_rows


def solve(z, d, use_p, G_w, G_p, sigma_z, sigma_b):
    """Joint weighted least squares per visit; rows without pointing use the wavefront only."""
    Hw = G_w.T @ G_w / sigma_z**2
    Hp = G_p.T @ G_p / sigma_b**2
    bw = z @ G_w / sigma_z**2
    bp = d @ G_p / sigma_b**2
    c = np.empty((len(z), G_w.shape[1]))
    for flag in (True, False):
        m = use_p == flag
        if m.any():
            H = Hw + Hp if flag else Hw
            c[m] = np.linalg.solve(H, (bw[m] + (bp[m] if flag else 0.0)).T).T
    return c


def fit_scheme(z, d, use, G_w, G_p, sigma_z, sigma_b):
    return solve(z, d, use, G_w, G_p, sigma_z, sigma_b), use, 0


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args(argv)
    run = study_run("aos/astro_state", "joint_state")

    se = fsm_reader.state_estimator(*FSM, dof_set="standard_22", n_modes=12)
    se22 = fsm_reader.state_estimator(*FSM, dof_set="standard_22", n_modes=22)
    P = astro_matrix()
    G_w, D, G_p, idx, hex_rows = design(se, se22, P)
    _, C = cwfs_covariance.matrix(COV_VARIANT, "d2", "OCS")
    sigma_z = float(np.sqrt(np.mean(np.diag(C))))

    vd = visit_dof.load_table("visits", VISIT_DOF)
    pv = pointing_visits()
    v = pv.merge(vd[["visit_id", "resid_rms_um"] + [f"dev_dof{k}" for k in range(10)]],
                 on="visit_id", how="inner")
    v = v[v.resid_rms_um < RESID_RMS_MAX_UM]
    ccd = cwfs_science.load_table("ccd_visits", CWFS_VARIANT)
    zdf = VP.corner_deviation(ccd, v.visit_id.to_numpy(), zk_noll=ZK_NOLL)
    v = v.set_index("visit_id").loc[zdf.index].reset_index()
    z = zdf.to_numpy(float)
    P_q = np.vstack([P[0], -P[1]])
    trim = v[[f"dof{k}" for k in range(10)]].to_numpy(float)
    co = np.column_stack([v.colloff_ca_arcsec, -v.colloff_ce_arcsec]).astype(float)
    r = np.column_stack([v.pointing_dxel_arcsec, v.pointing_del_arcsec]).astype(float)
    d = r + co - trim @ P_q.T
    has_p = v.has_pointing.to_numpy(bool)
    # The model in force has an epoch zero point (IA/IE-like) that no optical state should
    # take; subtract one constant per axis per epoch (Aaron, 2026-12-24). It cancels in pairs.
    zero = {}
    for ep in EPOCHS:
        m = has_p & (v.epoch == ep).to_numpy()
        zero[ep] = np.median(d[m], axis=0)
        d[(v.epoch == ep).to_numpy()] -= zero[ep]
    # Outliers in d itself (bad plate solves), not in the joint residual (Aaron, 2026-12-24).
    lim = CUT_NMAD * np.array([nmad(d[has_p, 0]), nmad(d[has_p, 1])])
    d_bad = has_p & (np.abs(d) > lim).any(axis=1)
    n_d_bad = int(d_bad.sum())
    has_p &= ~d_bad
    d[~has_p] = 0.0

    L = [f"Step 3c joint fit. {len(v)} science visits in B and C with a corner wavefront "
         f"(resid_rms_um < {RESID_RMS_MAX_UM}), {int(has_p.sum())} with a usable plate solve.",
         f"σ_z = {sigma_z:.4f} µm of wavefront per row (rms of the {COV_VARIANT} d2 OCS "
         f"diagonal); σ_B = {', '.join(str(x) for x in SIGMA_B)} arcsec per axis.",
         "epoch zero point subtracted from d (cross-el, el): " + "; ".join(
             f"{ep} {z[0]:+.2f}, {z[1]:+.2f} arcsec" for ep, z in zero.items()) + ".",
         f"d = r + Q(collOffset) − Q(Trim) − zero point, against the TPOINT model in force: median "
         f"{np.median(d[has_p, 0]):+.2f}, {np.median(d[has_p, 1]):+.2f} arcsec, nMAD "
         f"{nmad(d[has_p, 0]):.2f}, {nmad(d[has_p, 1]):.2f} arcsec (cross-el, el), after "
         f"cutting {n_d_bad} visits with |d| > {CUT_NMAD:g} nMAD ({lim[0]:.1f}, {lim[1]:.1f} "
         "arcsec)."]

    # Wavefront-only reproduces visit_dof.
    c0 = solve(z, d, np.zeros(len(z), bool), G_w["22_12"], G_p["22_12"], sigma_z, 1.0)
    dof0 = c0 @ D["22_12"].T
    vd_dev = v[[f"dev_dof{k}" for k in range(10)]].to_numpy(float)
    L.append(f"wavefront-only against visit_dof {VISIT_DOF} dev: max |difference| "
             f"{np.nanmax(np.abs(dof0[:, hex_rows] - vd_dev)):.2e} (µm, deg)")
    q0 = dof0[:, hex_rows] @ P_q.T
    L.append(f"wavefront-only: H1 pointing residual d + Q(dev) nMAD "
             f"{nmad((d + q0)[has_p, 0]):.2f}, {nmad((d + q0)[has_p, 1]):.2f} arcsec; "
             f"Q(dev) nMAD {nmad(q0[has_p, 0]):.2f}, {nmad(q0[has_p, 1]):.2f} arcsec")
    rms0 = np.sqrt(np.mean((z - c0 @ G_w["22_12"].T) ** 2, axis=1))

    out = v[["visit_id", "day_obs", "epoch", "obs_start_mjd", "altitude_deg",
             "rotator_angle_deg", "band"]].copy()
    out["d_xel"], out["d_el"], out["has_pointing"] = d[:, 0], d[:, 1], has_p
    out["wf_rms_um_wfonly"] = rms0
    for j, k in enumerate(range(10)):
        out[f"dev_dof{k}_wfonly"] = dof0[:, hex_rows[j]]

    summary = {}
    for sc in G_w:
        for sb in SIGMA_B:
            tag = f"{sc}_sB{sb:g}"
            c, use, n_cut = fit_scheme(z, d, has_p, G_w[sc], G_p[sc], sigma_z, sb)
            dof = c @ D[sc].T
            hexd = dof[:, hex_rows]
            q = hexd @ P_q.T
            rms = np.sqrt(np.mean((z - c @ G_w[sc].T) ** 2, axis=1))
            dz = (c @ G_w[sc].T) - (c0 @ G_w["22_12"].T)  # wavefront the joint fit moves
            for k in range(10):
                out[f"dev_dof{k}_{tag}"] = hexd[:, k]
            out[f"wf_rms_um_{tag}"], out[f"used_p_{tag}"] = rms, use
            res = (d + q)[use]
            delta = hexd - dof0[:, hex_rows]
            summary[tag] = dict(n_use=int(use.sum()), n_cut=n_cut,
                                res=(nmad(res[:, 0]), nmad(res[:, 1])),
                                rms=(np.median(rms0[use]), np.median(rms[use])),
                                delta=[nmad(delta[use, k]) for k in range(10)],
                                dz_static=float(np.sqrt(np.mean(np.median(dz[use], 0) ** 2))),
                                dz_var=float(np.sqrt(np.mean(np.array(
                                    [nmad(dz[use, i]) for i in range(dz.shape[1])]) ** 2))))
            L.append(f"\n{tag}: pointing rows used on {use.sum()} visits. "
                     f"Joint pointing residual d + Q(dev) nMAD "
                     f"{summary[tag]['res'][0]:.2f}, {summary[tag]['res'][1]:.2f} arcsec. "
                     f"Wavefront residual rms, median over those visits: "
                     f"{summary[tag]['rms'][0]:.4f} → {summary[tag]['rms'][1]:.4f} µm.")
            L.append("  joint − wavefront-only, nMAD over visits: " + "; ".join(
                f"{n} {x:.3g} {u}" for n, x, u in zip(DOF_NAMES, summary[tag]["delta"],
                                                      DOF_UNITS)))
            L.append(f"  corner wavefront the joint fit moves: rms over rows of the median over "
                     f"visits {summary[tag]['dz_static']:.4f} µm; of the nMAD over visits "
                     f"{summary[tag]['dz_var']:.4f} µm")

    # Stability: consecutive visits on a night, under 5 min apart.
    o = out.sort_values("obs_start_mjd").reset_index(drop=True)
    dt = np.diff(o.obs_start_mjd.to_numpy()) * 1440.0
    same = (np.diff(o.day_obs.to_numpy()) == 0) & (dt < 5.0)
    L.append(f"\nstability, {same.sum()} consecutive pairs under 5 min: nMAD of the visit-to-"
             "visit change per hexapod DOF")
    for tag in ["wfonly"] + [f"{sc}_sB{sb:g}" for sc in G_w for sb in SIGMA_B]:
        vals = [nmad(np.diff(o[f"dev_dof{k}_{tag}"].to_numpy())[same]) for k in range(10)]
        L.append(f"  {tag:14s} " + " ".join(f"{n}={x:.3g}" for n, x in zip(DOF_NAMES, vals)))

    text = "\n".join(L)
    print(text)
    (run.path / "summary.txt").write_text(text + "\n")
    out.to_parquet(run.path / "joint_visits.parquet", index=False)
    make_pdf(run.path / "joint_state.pdf", text, out, list(summary))


def make_pdf(path, text, out, tags):
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.03, 0.97, text, va="top", family="monospace", fontsize=5.0, wrap=True)
        pdf.savefig(fig)
        plt.close(fig)
        u = out[out.has_pointing]
        for tag in [t for t in tags if t.endswith("sB2")]:
            fig, axs = plt.subplots(2, 5, figsize=(14, 6.5))
            for k, ax in enumerate(axs.ravel()):
                x, y = u[f"dev_dof{k}_wfonly"], u[f"dev_dof{k}_{tag}"]
                lo, hi = np.nanpercentile(np.r_[x, y], [0.5, 99.5])
                ax.hexbin(x, y, gridsize=60, extent=(lo, hi, lo, hi), mincnt=1, bins="log")
                ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8)
                ax.set(xlim=(lo, hi), ylim=(lo, hi), aspect="equal",
                       title=f"{DOF_NAMES[k]} [{DOF_UNITS[k]}]", xlabel="wavefront only",
                       ylabel="joint")
            fig.suptitle(f"Recovered hexapod deviation: joint ({tag}) vs wavefront only")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(11, 5))
        for ax, ax_name, col in zip(axs, ("cross-elevation", "elevation"), ("d_xel", "d_el")):
            for ep, g in u.groupby("epoch"):
                ax.scatter(g.obs_start_mjd, g[col], s=1, label=f"epoch {ep}")
            ax.set(xlabel="MJD (TAI)", ylabel=f"d, {ax_name} [arcsec]",
                   title=f"Pointing datum d = r + Q(collOffset) − Q(Trim), {ax_name}")
            ax.legend(markerscale=6)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
