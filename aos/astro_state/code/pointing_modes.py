"""Which DOF combinations move the pointing without moving the corner wavefront.

Matrices from ``fitted_smatrix sparse_with22_astro`` (Noll 2 and 3 rows from the Danish
image shift; Noll 4+ rows identical to ``sparse_with22@20261114``) and the v-mode basis of
``sparse_with22@20261114`` (22 DOF, `aos_state.make_state_estimator`; ts_ofc does not take
Noll 2, 3, so the basis is that of the Noll 4+ rows).

Notation (``plan_3c_equations.md``): x is the 22-DOF state [µm, deg]; x = W x_n with W the
normalization weights, x_n dimensionless; v-modes x = W Vhᵀ v.

- S_c (60 x 22): corner Noll 4+ wavefront per DOF unit, the 4 CWFS corners (OCS, rotator 0)
  [µm of wavefront].
- P (2 x 22): pointing (cross-el, el) per DOF unit [arcsec], from the field-centre Noll 2, 3
  rows: P = K Z23(0), K = diag(−c, +c) / 50, c = −4.2076 µm of image per µm of Noll 2.
  Checked against `pointing_table.astro_matrix`.

Analyses:

1. For each subspace of DOF (the 8 hexapod decenters and tilts, the 10 hexapod DOF, all 22,
   the 12 kept v-modes, the 12 kept modes plus v20 and v21), the smallest corner
   wavefront change that moves the pointing by 1 arcsec, and the DOF that do it.
2. The singular values of the corner wavefront over the 8 DOF and the pointing of each
   singular vector.
3. The loading of the 8 DOF on the v-modes.
4. Matrix plots, Noll 2 and 3 included: DOF vs v-modes; double Zernike (k = 1..6, j ≥ 2)
   vs v-modes and vs DOF; corner Z_j vs v-modes and vs DOF.

Run from the repository root::

    python aos/astro_state/code/pointing_modes.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pointing_table import astro_matrix  # noqa: E402

from rubinwork import aos_state  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products.fitted_smatrix import reader as fsm_reader  # noqa: E402
from rubinwork.smatrix.field_fit import field_basis  # noqa: E402

C_Z2 = -4.20761918            # µm of image per µm of Noll 2 (3) wavefront, batoid sign
UM_PER_ARCSEC = 50.0
SIGMA_Z = 0.050               # µm of wavefront per corner row (step 3c)
DOF22 = (["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry", "Cam dz", "Cam dx", "Cam dy",
          "Cam rx", "Cam ry"] + [f"M1M3 B{i}" for i in range(1, 8)]
         + [f"M2 B{i}" for i in range(1, 6)])
UNITS22 = ["µm", "µm", "µm", "deg", "deg", "µm", "µm", "µm", "deg", "deg"] + ["µm"] * 12
EIGHT = [1, 2, 3, 4, 6, 7, 8, 9]       # positions in the 22-DOF order
K_MODES = 12
EXTRA = (20, 21)


def setup():
    S, noll = fsm_reader.load("sparse_with22_astro")
    se = fsm_reader.state_estimator("sparse_with22", "20261114", dof_set="standard_22",
                                    n_modes=22)
    idx = [int(i) for i in se.ofc_data.dof_idx]
    w = np.diag(np.asarray(se.normalization_matrix)).astype(float)
    Vh = np.asarray(se.Vh, float)                      # (22 modes, 22 normalized DOF)
    fa = np.array([se.ofc_data.sample_points[s] for s in aos_state.SENSOR_NAMES], float)
    J = [int(j) for j in noll]                          # 2, 3, 4, ...
    Bc = field_basis(30, fa[:, 0], fa[:, 1])           # (4, 30)
    B0 = field_basis(30, np.array([0.0]), np.array([0.0]))[0]
    Sk = S[1:31][:, J][:, :, idx]                      # (30, nJ, 22)
    Zc = np.einsum("ck,kjd->cjd", Bc, Sk)              # corner Z_j per DOF unit [µm]
    Z0 = np.einsum("k,kjd->jd", B0, Sk)                # field-centre Z_j per DOF unit
    DZ = S[1:7][:, J][:, :, idx]                        # (6, nJ, 22)
    j4 = [i for i, j in enumerate(J) if j >= 4]
    A = Zc[:, j4, :].reshape(-1, len(idx))             # (60, 22) µm per DOF unit
    K = np.diag([-C_Z2, C_Z2]) / UM_PER_ARCSEC         # arcsec per µm of Z2, Z3
    P = K @ Z0[:2]                                     # (2, 22) arcsec per DOF unit
    ca_ce = astro_matrix()                             # (2, 10), the 3b convention
    Q3b = np.vstack([ca_ce[0], -ca_ce[1]])
    check = np.max(np.abs(P[:, :10] - Q3b)) / np.max(np.abs(Q3b))
    return dict(S=S, J=J, idx=idx, w=w, Vh=Vh, fa=fa, Zc=Zc, Z0=Z0, DZ=DZ, A=A, P=P,
                check=check, se=se)


def min_cost(A_n, P_n, B, axis, eps=1e-12):
    """Smallest ||A_n B y|| with P_n B y = unit pointing on `axis`; y in subspace B."""
    G, H = A_n @ B, P_n @ B
    M = G.T @ G
    M = M + eps * np.trace(M) / len(M) * np.eye(len(M))
    e = np.zeros(2)
    e[axis] = 1.0
    Mi_Ht = np.linalg.solve(M, H.T)
    y = Mi_Ht @ np.linalg.solve(H @ Mi_Ht, e)
    return B @ y, G @ y


def main():
    run = study_run("aos/astro_state", "pointing_modes")
    m = setup()
    A, P, w, Vh = m["A"], m["P"], m["w"], m["Vh"]
    A_n, P_n = A * w, P * w                            # per normalized DOF unit
    basis = aos_state.corner_recovery_basis(m["se"])
    Vrec = basis["V"]                                  # recovery basis, normalized DOF
    I22 = np.eye(22)
    subspaces = {
        "8 hexapod decenters and tilts": I22[:, EIGHT],
        "10 hexapod DOF": I22[:, :10],
        "all 22 DOF": I22,
        "22/12, kept recovery modes": Vrec[:, :K_MODES],
        "22/12, kept v-modes (estimator basis)": Vh[:K_MODES].T,
        "22/12 + v20, v21": np.column_stack([Vrec[:, :K_MODES]] + [Vh[e - 1] for e in EXTRA]),
    }
    L = ["Pointing without wavefront: fitted_smatrix sparse_with22_astro, v-modes of "
         "sparse_with22@20261114 (22 DOF).",
         f"P from the field-centre Noll 2, 3 rows against the step 3b matrix: max relative "
         f"difference {m['check']:.1e} (dimensionless).",
         f"Corner wavefront: 4 corners x 15 Noll 4+ = 60 rows; σ_z = {SIGMA_Z} µm per row.",
         "",
         "1. Smallest corner wavefront change for 1 arcsec of pointing, per subspace:",
         "   rms over the 60 rows [µm]; χ² = Σ(row/σ_z)²; then the DOF that do it [µm, deg]"]
    for name, B in subspaces.items():
        for axis, an in ((0, "cross-el"), (1, "el")):
            x_n, zc = min_cost(A_n, P_n, B, axis)
            x = x_n * w
            rms = np.sqrt(np.mean(zc ** 2))
            top = np.argsort(-np.abs(x_n))[:4]
            L.append(f"   {name:40s} {an:8s}: rms {rms:.2e} µm, χ² {np.sum((zc / SIGMA_Z) ** 2):.2e}; "
                     + ", ".join(f"{DOF22[i]} {x[i]:+.3g} {UNITS22[i]}" for i in top))

    A8, P8 = A_n[:, EIGHT], P_n[:, EIGHT]
    U8, s8, V8t = np.linalg.svd(A8, full_matrices=False)
    L += ["", "2. Corner wavefront over the 8 DOF, per normalized DOF unit: singular values "
          "[µm, norm over 60 rows] and the pointing of each singular vector [arcsec]:"]
    for i in range(8):
        pv = P8 @ V8t[i]
        comp = ", ".join(f"{DOF22[EIGHT[j]]} {V8t[i, j]:+.2f}" for j in np.argsort(-np.abs(V8t[i]))[:4])
        L.append(f"   s{i + 1} {s8[i]:8.3f} µm; pointing ({pv[0]:+8.2f}, {pv[1]:+8.2f}) arcsec; "
                 f"arcsec per µm {np.hypot(*pv) / s8[i]:8.2f}; {comp}")

    L += ["", "3. Loading of each DOF (normalized unit vector) on the kept v-modes v1-v12 "
          "and on v13-v22 (fraction of the squared norm), and its largest v-modes:"]
    for d in range(10):
        c = Vh[:, d]
        top = np.argsort(-np.abs(c))[:3]
        L.append(f"   {DOF22[d]:7s}: v1-v12 {np.sum(c[:12] ** 2):.3f}, v13-v22 "
                 f"{np.sum(c[12:] ** 2):.3f}; " + ", ".join(f"v{t + 1} {c[t]:+.2f}" for t in top))
    L += ["", "   Each v-mode: wavefront rms over the 60 corner rows [µm per unit v] and pointing "
          "[arcsec per unit v]:"]
    for k in range(22):
        x_n = Vh[k]
        zc, pv = A_n @ x_n, P_n @ x_n
        L.append(f"   v{k + 1:<2d} rms {np.sqrt(np.mean(zc ** 2)):8.4f} µm, pointing "
                 f"({pv[0]:+8.2f}, {pv[1]:+8.2f}) arcsec, 8-DOF share {np.sum(x_n[EIGHT] ** 2):.2f}")

    text = "\n".join(L)
    print(text)
    (run.path / "summary.txt").write_text(text + "\n")
    np.savez(run.path / "matrices.npz", A=A, P=P, w=w, Vh=Vh, Zc=m["Zc"], DZ=m["DZ"],
             J=np.array(m["J"]), idx=np.array(m["idx"]))
    make_pdf(run.path / "pointing_modes.pdf", text, m)


# --------------------------------------------------------------------------- plots
def _heat(ax, M, rows, cols, title, cbar_label, fig, vlim=None, row_fs=5, col_fs=6):
    v = vlim or np.nanpercentile(np.abs(M), 99.5) or 1.0
    im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(rows)), rows, fontsize=row_fs)
    ax.set_xticks(range(len(cols)), cols, fontsize=col_fs, rotation=90)
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.8)


def _two_block(pdf, M, row_labels, is23, cols, title, unit, vline=None):
    """Noll 2, 3 rows and Noll 4+ rows in separate panels (their scales differ)."""
    fig, axs = plt.subplots(2, 1, figsize=(11, 8.5),
                            gridspec_kw=dict(height_ratios=[max(1, is23.sum()),
                                                            max(1, (~is23).sum())]))
    for ax, sel, lab in ((axs[0], is23, "Noll 2, 3"), (axs[1], ~is23, "Noll 4+")):
        _heat(ax, M[sel], [r for r, s in zip(row_labels, sel) if s], cols,
              f"{title}: {lab}", unit, fig, row_fs=5 if sel.sum() > 20 else 7)
        if vline is not None:
            ax.axvline(vline, color="k", lw=0.8)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def _page(pdf, title, body):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.92, title, fontsize=15, weight="bold")
    fig.text(0.06, 0.86, body, va="top", fontsize=10.5)
    pdf.savefig(fig)
    plt.close(fig)


def make_pdf(path, text, m):
    w, Vh, J, Zc, DZ = m["w"], m["Vh"], m["J"], m["Zc"], m["DZ"]
    T = w[:, None] * Vh.T                              # DOF per unit v-mode
    vcols = [f"v{k + 1}" for k in range(22)]
    dcols = [f"{n} [{u}]" for n, u in zip(DOF22, UNITS22)]
    dz_rows = [f"k{k + 1} Z{j}" for k in range(6) for j in J]
    dz_23 = np.array([j in (2, 3) for k in range(6) for j in J])
    DZ2 = DZ.reshape(-1, 22)                           # µm per DOF unit
    cn = [s.split("_")[0] for s in aos_state.SENSOR_NAMES]
    c_rows = [f"{c} Z{j}" for c in cn for j in J]
    c_23 = np.array([j in (2, 3) for c in cn for j in J])
    Zc2 = Zc.reshape(-1, 22)
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.02, 0.98, text, va="top", family="monospace", fontsize=4.6)
        pdf.savefig(fig)
        plt.close(fig)
        _page(pdf, "The matrices, Noll 2 and 3 included",
              "fitted_smatrix sparse_with22_astro: Noll 2 and 3 rows from the Danish image\n"
              "shift (µm of Noll 2, 3 wavefront; 11.88 µm per arcsec of image position),\n"
              "Noll 4+ rows as sparse_with22@20261114. v-modes: the 22-DOF estimator basis of\n"
              "sparse_with22@20261114, x = W Vhᵀ v with W the normalization weights.\n\n"
              "Pages: (a) DOF vs v-modes, as Vhᵀ (normalized DOF, dimensionless) and as W Vhᵀ\n"
              "(DOF units per unit v); (b) double Zernike (field k = 1-6, pupil j ≥ 2) vs v-modes;\n"
              "(c) double Zernike vs DOF, per normalized DOF unit; (b′), (c′) the same with the\n"
              "Zernikes at the four CWFS corners (OCS, rotator 0) in place of the double Zernikes.\n"
              "Noll 2, 3 rows and Noll 4+ rows are in separate panels with their own scales.\n"
              "The vertical line marks the 12 kept v-modes.")
        fig, axs = plt.subplots(1, 2, figsize=(14, 7.5))
        _heat(axs[0], Vh.T, dcols, vcols, "(a) DOF vs v-mode: Vhᵀ, normalized DOF", "dimensionless", fig,
              vlim=1.0, row_fs=7)
        Tn = T / np.abs(T).max(axis=1, keepdims=True)
        _heat(axs[1], Tn, dcols, vcols, "(a) W Vhᵀ, each row scaled to its largest |value|",
              "DOF units per unit v, row-scaled", fig, vlim=1.0, row_fs=7)
        for ax in axs:
            ax.axvline(K_MODES - 0.5, color="k", lw=0.8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        _two_block(pdf, DZ2 @ T, dz_rows, dz_23, vcols, "(b) double Zernike vs v-mode",
                   "µm of wavefront per unit v", vline=K_MODES - 0.5)
        _two_block(pdf, DZ2 * w, dz_rows, dz_23, DOF22, "(c) double Zernike vs DOF",
                   "µm per normalized DOF unit")
        _two_block(pdf, Zc2 @ T, c_rows, c_23, vcols, "(b′) corner Zernike vs v-mode",
                   "µm of wavefront per unit v", vline=K_MODES - 0.5)
        _two_block(pdf, Zc2 * w, c_rows, c_23, DOF22, "(c′) corner Zernike vs DOF",
                   "µm per normalized DOF unit")


if __name__ == "__main__":
    main()
