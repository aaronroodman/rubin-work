"""Step 3a: Fisher-matrix observability of the DOF from wavefront plus image position.

Wavefront rows: the corner wavefront sensor (CWFS) Zernikes of ``fitted_smatrix``
``sparse_with22_astro`` at the 4 corners, rotator 0 (OCS), through
`aos_state.make_state_estimator`, weighted by the ``cwfs_covariance`` d14s-T614 d2 OCS
covariance (the CWFS noise per visit, same 15 Zernikes). Image-position rows: pupil Noll
2, 3 of the same matrix, either

- **B**, the boresight: the field-constant term (field k = 1), what a plate solve's
  pointing measures, with σ_B arcsec per axis per visit (mount error after TPOINT about
  2.5 arcsec; less for visit pairs), or
- **C**, the donut position at each corner, with a free affine term (mount shift,
  rotator angle, refraction scale and shear: 6 nuisance parameters marginalized), σ_C
  arcsec per corner per axis.

Per case, for the 10 hexapod DOF and the 22 DOF: the Fisher errors on each DOF, the
errors on each v-mode (22 DOF, `StateEstimator` basis), and the DOF combinations that
image position constrains most relative to the wavefront (generalized eigenvectors of
F_astro against F_wavefront).

Run from ``aos/astro_state/code``::

    python observability.py

writes ``observability.npz`` and ``observability.pdf`` into run ``<date>_observability``.
"""
import argparse

import matplotlib
import numpy as np
import scipy.linalg

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork import aos_state  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import catalog  # noqa: E402
from rubinwork.products import cwfs_covariance  # noqa: E402
from rubinwork.products.fitted_smatrix import reader  # noqa: E402
from rubinwork.smatrix.field_fit import field_basis  # noqa: E402

VARIANT = "sparse_with22_astro"
COV_VARIANT = "d14s-T614"
# Image µm per µm of Noll 2 (or 3) wavefront, batoid Zernike sign
# (`PositionTracer.z2_calibration`); 50 µm of image per arcsec.
Z2_IMAGE_UM_PER_UM = -4.20761918
UM_PER_ARCSEC = 50.0
SIGMA_B = (2.5, 1.0, 0.3)          # arcsec per axis per visit
SIGMA_C = (0.1, 0.03)              # arcsec per corner per axis
DOF_NAMES = (["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry",
              "Cam dz", "Cam dx", "Cam dy", "Cam rx", "Cam ry"]
             + [f"M1M3 B{i}" for i in range(1, 21)] + [f"M2 B{i}" for i in range(1, 21)])
DOF_UNITS = ["µm", "µm", "µm", "deg", "deg", "µm", "µm", "µm", "deg", "deg"] + ["µm"] * 40


def wf_per_arcsec():
    """µm of Noll 2 (3) wavefront per arcsec of image position (absolute)."""
    return UM_PER_ARCSEC / abs(Z2_IMAGE_UM_PER_UM)


def regularize(C, mode):
    """Positive-definite noise covariance from the robust (element-wise) one.

    ``full``: eigenvalues raised to a floor of the smallest diagonal variance (the robust
    estimate is not positive semidefinite: 9 of 60 eigenvalues negative for d2).
    ``diag``: the diagonal only. Returns the matrix and the number of eigenvalues raised.
    """
    if mode == "diag":
        return np.diag(np.diag(C)), 0
    w, V = np.linalg.eigh(C)
    floor = np.min(np.diag(C))
    return (V * np.maximum(w, floor)) @ V.T, int(np.sum(w < floor))


def setup(dof_set, cov="full"):
    """Wavefront design (rows, dof), its inverse noise covariance, corner field angles,
    the Noll 2, 3 slab (31, 2, ndof) and the estimator."""
    path = catalog.path("fitted_smatrix", VARIANT)
    S, noll = reader.load(VARIANT)
    se = aos_state.make_state_estimator(config_dir=str(path / "ofc"), dof_set=dof_set,
                                        n_modes=len(aos_state.DOF_SETS[dof_set]))
    zk = [int(j) for j in noll if j >= 4]
    se.ofc_data.zn_selected = np.array(zk)
    fa = [se.ofc_data.sample_points[s] for s in aos_state.SENSOR_NAMES]
    A = se.get_sensitivity_matrix(fa, aos_state.SMATRIX_ROTATION_ANGLE_DEG,
                                  normalize=False, truncate=False, check_invertible=False)
    labels, C = cwfs_covariance.matrix(COV_VARIANT, "d2", "OCS")
    want = [(s.split("_")[0], j) for s in aos_state.SENSOR_NAMES for j in zk]
    order = [labels.index(q) for q in want]
    C, n_raised = regularize(C[np.ix_(order, order)], cov)
    idx = list(se.ofc_data.dof_idx)
    # Check the field evaluation against ts_ofc on the j >= 4 rows.
    fx, fy = np.array(fa).T
    B = field_basis(30, fx, fy)
    mine = np.einsum("pk,kjd->pjd", B, S[1:31][:, zk][:, :, idx]).reshape(-1, len(idx))
    err = np.max(np.abs(mine - A)) / np.max(np.abs(A))
    if err > 1e-6:
        raise RuntimeError(f"field evaluation differs from ts_ofc by {err:.2e} (relative)")
    return A, np.linalg.inv(C), np.array(fa), S[:, [2, 3]][:, :, idx], se, idx, n_raised


def fisher_boresight(S23, sigma_b):
    """Fisher from the field-constant Noll 2, 3 (k = 1), σ_B arcsec per axis."""
    G = S23[1]                                   # (2, ndof) µm wavefront per DOF unit
    s = sigma_b * wf_per_arcsec()
    return G.T @ G / s ** 2


def fisher_corners(S23, fa, sigma_c):
    """Fisher from Noll 2, 3 at the 4 corners with a free affine term marginalized."""
    fx, fy = fa.T
    B = field_basis(30, fx, fy)
    G = np.einsum("pk,kjd->pjd", B, S23[1:31]).reshape(-1, S23.shape[2])   # (8, ndof)
    # Affine nuisance: shift x, y; x and y gradients of each axis (rows x0, y0, x1, ...).
    N = np.zeros((8, 6))
    for p in range(4):
        N[2 * p] = [1, 0, fx[p], fy[p], 0, 0]
        N[2 * p + 1] = [0, 1, 0, 0, fx[p], fy[p]]
    W = np.eye(8) / (sigma_c * wf_per_arcsec()) ** 2
    # Marginalize: project out the nuisance span in the W metric.
    P = W - W @ N @ np.linalg.solve(N.T @ W @ N, N.T @ W)
    return G.T @ P @ G


def _scale(F):
    """Diagonal scaling that gives F unit diagonal (DOF units differ by 1e4)."""
    return np.diag(1 / np.sqrt(np.diag(F)))


def errors(F):
    """1σ errors from a Fisher matrix, and the condition number of the unit-diagonal
    (scaled) Fisher matrix."""
    D = _scale(F)
    Fs = D @ F @ D
    return np.sqrt(np.diag(D @ np.linalg.inv(Fs) @ D)), np.linalg.cond(Fs)


def gen_eig(Fa, Fw):
    """Generalized eigenvectors of Fa v = λ Fw v, largest λ first, in DOF units."""
    D = _scale(Fw)
    lam, V = scipy.linalg.eigh(D @ Fa @ D, D @ Fw @ D)
    o = np.argsort(lam)[::-1]
    return lam[o], D @ V[:, o]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cov", choices=("full", "diag"), default="full",
                    help="noise covariance: eigenvalue-floored full matrix, or diagonal")
    a = ap.parse_args(argv)
    run = study_run("aos/astro_state", f"observability_{a.cov}")
    res = {}
    for dof_set in ("hexapod_10", "standard_22"):
        A, Cinv, fa, S23, se, idx, n_raised = setup(dof_set, a.cov)
        Fw = A.T @ Cinv @ A
        cases = {"W": Fw}
        for s in SIGMA_B:
            cases[f"W+B {s:g}\""] = Fw + fisher_boresight(S23, s)
        for s in SIGMA_C:
            cases[f"W+C {s:g}\""] = Fw + fisher_corners(S23, fa, s)
        err = {k: errors(F) for k, F in cases.items()}
        # v-modes: dof = N Vh^T v over the active DOF.
        T = np.asarray(se.normalization_matrix) @ se.Vh.T
        verr = {k: errors(T.T @ F @ T)[0] for k, F in cases.items()}
        eig = {"B": gen_eig(fisher_boresight(S23, 1.0), Fw),
               "C": gen_eig(fisher_corners(S23, fa, 0.1), Fw)}
        res[dof_set] = dict(idx=idx, err=err, verr=verr, eig=eig, cond_w=err["W"][1])

    lines = ["Step 3a: DOF observability from CWFS wavefront plus image position (Fisher)",
             "",
             f"Matrix fitted_smatrix {VARIANT} (current), CWFS corners at rotator 0 (OCS);",
             f"wavefront noise cwfs_covariance {COV_VARIANT} d2 OCS (15 Zernikes x 4 corners),",
             f"  covariance '{a.cov}': {n_raised} of 60 eigenvalues raised to the smallest"
             " diagonal variance." if a.cov == "full" else "  diagonal only.",
             "B = boresight (field-constant Noll 2, 3), σ_B arcsec per axis per visit.",
             "C = 4 corner donut positions, affine (shift, rotation, scale, shear) free,",
             "    σ_C arcsec per corner per axis.",
             f"{wf_per_arcsec():.2f} µm of Noll 2 wavefront per arcsec of image position.", ""]
    for dof_set, r in res.items():
        names = [DOF_NAMES[i] for i in r["idx"]]
        lines.append(f"{dof_set}: σ(DOF) with / σ(DOF) wavefront only (dimensionless); "
                     f"cond(F_W, unit diagonal) = {r['cond_w']:.1e}")
        keys = list(r["err"])
        lines.append(f"  {'DOF':9s} {'σ W':>10s} " + " ".join(f"{k:>9s}" for k in keys[1:]))
        e0 = r["err"]["W"][0]
        for i, n in enumerate(names):
            lines.append(f"  {n:9s} {e0[i]:10.3g} " + " ".join(
                f"{r['err'][k][0][i] / e0[i]:9.3f}" for k in keys[1:])
                + f"   ({DOF_UNITS[r['idx'][i]]})")
        lines.append("")
    v0 = res["standard_22"]["verr"]
    lines.append("standard_22 v-modes, σ(v) with / σ(v) wavefront only (dimensionless):")
    lines.append("  " + " ".join(f"v{i + 1:<5d}" for i in range(22)))
    for k in list(v0)[1:]:
        lines.append(f"  {k:10s} " + " ".join(f"{x:5.2f}" for x in v0[k] / v0["W"]))
    print("\n".join(lines))

    out = {}
    for dof_set, r in res.items():
        out[f"{dof_set}__idx"] = np.array(r["idx"])
        out[f"{dof_set}__cases"] = np.array(list(r["err"]))
        out[f"{dof_set}__sigma"] = np.array([e[0] for e in r["err"].values()])
        out[f"{dof_set}__cond"] = np.array([e[1] for e in r["err"].values()])
        out[f"{dof_set}__vsigma"] = np.array(list(r["verr"].values()))
        for q, (lam, V) in r["eig"].items():
            out[f"{dof_set}__eig{q}_lambda"] = lam
            out[f"{dof_set}__eig{q}_vec"] = V
    np.savez(run.path / "observability.npz", sigma_b=SIGMA_B, sigma_c=SIGMA_C,
             wf_per_arcsec=wf_per_arcsec(), **out)

    style = [("C0", "o"), ("C1", "s"), ("C2", "^"), ("C3", "v"), ("C4", "D")]
    with PdfPages(run.path / "observability.pdf") as pdf:
        for chunk in range(0, len(lines), 62):
            fig = plt.figure(figsize=(11, 8.5))
            fig.text(0.03, 0.97, "\n".join(lines[chunk:chunk + 62]), va="top",
                     family="monospace", fontsize=7.2)
            pdf.savefig(fig)
            plt.close(fig)
        for dof_set, r in res.items():
            names = [DOF_NAMES[i] for i in r["idx"]]
            x = np.arange(len(names))
            e0 = r["err"]["W"][0]
            fig, ax = plt.subplots(figsize=(11, 6))
            for (k, (e, _)), (c, m) in zip(list(r["err"].items())[1:], style):
                ax.plot(x, e / e0, color=c, marker=m, lw=1, label=k)
            ax.axhline(1, color="k", lw=1)
            ax.set_yscale("log")
            ax.set_xticks(x)
            ax.set_xticklabels(names, rotation=90, fontsize=8)
            ax.set_ylabel("σ(DOF) with image position / σ(DOF) wavefront only "
                          "(dimensionless)")
            ax.set_title(f"Fisher error ratio per DOF, {dof_set}: wavefront plus "
                         "boresight (B) or corner positions (C)")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3, which="both")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        r = res["standard_22"]
        fig, ax = plt.subplots(figsize=(11, 6))
        x = np.arange(22)
        for (k, v), (c, m) in zip(list(r["verr"].items())[1:], style):
            ax.plot(x + 1, v / r["verr"]["W"], color=c, marker=m, lw=1, label=k)
        ax.axhline(1, color="k", lw=1)
        ax.set_yscale("log")
        ax.set_xticks(x + 1)
        ax.set_xlabel("v-mode (StateEstimator basis, standard_22)")
        ax.set_ylabel("σ(v) with image position / σ(v) wavefront only (dimensionless)")
        ax.set_title("Fisher error ratio per v-mode, standard_22")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3, which="both")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        for dof_set, r in res.items():
            names = [DOF_NAMES[i] for i in r["idx"]]
            fig, axs = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
            for ax, q, lab in zip(axs, ("B", "C"), ("boresight σ_B = 1 arcsec",
                                                    "corners σ_C = 0.1 arcsec")):
                lam, V = r["eig"][q]
                for n, c in zip(range(2), ("C0", "C1")):
                    v = V[:, n] / r["err"]["W"][0]
                    v = v / np.max(np.abs(v))
                    ax.bar(np.arange(len(names)) + 0.4 * n - 0.2, v, width=0.4, color=c,
                           label=f"eigenvector {n + 1}: λ = {lam[n]:.3g}")
                ax.set_ylabel("component / σ_W(DOF), max-normalized\n(dimensionless)")
                ax.set_title(f"{dof_set}: DOF combinations image position constrains "
                             f"most over wavefront ({lab})", fontsize=10)
                ax.legend(fontsize=8)
                ax.grid(alpha=0.3)
            axs[1].set_xticks(np.arange(len(names)))
            axs[1].set_xticklabels(names, rotation=90, fontsize=8)
            fig.text(0.01, 0.005, "λ = image-position χ² / wavefront χ² for that "
                     "combination (dimensionless); λ > 1: image position constrains it "
                     "better than the wavefront.", fontsize=8)
            fig.tight_layout(rect=(0, 0.02, 1, 1))
            pdf.savefig(fig)
            plt.close(fig)
    print(run.path)


if __name__ == "__main__":
    main()
