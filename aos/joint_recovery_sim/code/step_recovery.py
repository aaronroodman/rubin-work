"""Recovery of single-DOF steps by optical-state schemes with and without pointing.

Truth: one DOF i moves by a step δ_i (for example camera dx by 1000 µm); nothing else
changes. The data it makes, from the sensitivity matrix alone (no image or donut
simulation):

- corner wavefront Z_kj = Σ_i S_(kj),i x'_i, the 4 CWFS corners × 15 Noll 4+ terms, OCS,
  rotator 0 [µm];
- pointing Δp = K Σ_i S_(cj),i x'_i, j = 2, 3 at the field centre c, as (cross-el, el)
  [arcsec], K = diag(−γ, +γ)/50, γ = −4.2076 µm of image per µm of Noll 2.

S is ``fitted_smatrix sparse_with22_astro`` (Noll 2, 3 from the Danish image shift; Noll 4+
equal to ``sparse_with22@20261114``). Notation as ``aos/astro_state/plan_3c_equations.md``.

A scheme keeps n modes of the corner recovery basis, x' = W V_n a (`aos_state.
corner_recovery_basis` of ``sparse_with22@20261114``, 22 DOF), and solves the weighted least
squares of eqn (6) of that document: the corner rows weighted by C^(-1/2) (C the
``ogk_covariance d14s-T614`` cwfs d2 OCS matrix) or by 1/σ_Z (unweighted, as `visit_dof`),
and, with pointing, the two pointing rows by 1/σ_B. Each scheme is a linear map,
x̂ = A [Z; Δp], so every result is exact without random draws:

- recovery matrix R = A [S; P]: column i is what a unit step of DOF i is recovered as;
- recovered fraction R_ii, leakage into the other DOF (normalized units), wavefront
  corrected 1 − |S(x' − x̂)| / |S x'|, pointing left |P(x' − x̂)|;
- noise: cov(x̂) = A diag(C, σ_B² I) Aᵀ, per DOF, for σ_B = 0.1, 0.5 and 2 arcsec; C is the
  true corner noise for every scheme, including the unweighted one.

Run from the repository root::

    python aos/joint_recovery_sim/code/step_recovery.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork import aos_state  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import ogk_covariance  # noqa: E402
from rubinwork.products.fitted_smatrix import reader as fsm_reader  # noqa: E402
from rubinwork.smatrix.field_fit import field_basis  # noqa: E402

GAMMA = -4.20761918           # µm of image per µm of Noll 2 (3), batoid sign
UM_PER_ARCSEC = 50.0
SIGMA_Z = 0.050               # µm per corner row, the unweighted schemes
SIGMA_B = (0.1, 0.5, 2.0)     # arcsec per axis: plate solve, + mount, step 3b residual
SIGMA_B_MAIN = 0.1
NAMES = (["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry", "Cam dz", "Cam dx", "Cam dy",
          "Cam rx", "Cam ry"] + [f"M1M3 B{i}" for i in range(1, 8)]
         + [f"M2 B{i}" for i in range(1, 6)])
UNITS = ["µm", "µm", "µm", "deg", "deg", "µm", "µm", "µm", "deg", "deg"] + ["µm"] * 12
# Truth step per DOF: decenters as in Aaron's example (camera dx 1 mm), the rest of similar
# size in wavefront.
STEP = np.array([50, 500, 500, 0.005, 0.005, 50, 1000, 1000, 0.01, 0.01] + [0.1] * 12)
# (label, n modes, pointing rows, covariance weights)
SCHEMES = [
    ("22/12, wavefront, unweighted", 12, False, False),
    ("22/12, wavefront", 12, False, True),
    ("22/12, wavefront + pointing", 12, True, True),
    ("22/14, wavefront", 14, False, True),
    ("22/14, wavefront + pointing", 14, True, True),
    ("22/22, wavefront + pointing", 22, True, True),
]
COLORS = ["#7f7f7f", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]


def setup():
    S, noll = fsm_reader.load("sparse_with22_astro")
    se = fsm_reader.state_estimator("sparse_with22", "20261114", dof_set="standard_22",
                                    n_modes=22)
    idx = [int(i) for i in se.ofc_data.dof_idx]
    J = [int(j) for j in noll]
    j4 = [j for j in J if j >= 4]
    fa = np.array([se.ofc_data.sample_points[s] for s in aos_state.SENSOR_NAMES], float)
    Bc = field_basis(30, fa[:, 0], fa[:, 1])
    B0 = field_basis(30, np.array([0.0]), np.array([0.0]))[0]
    Sz = np.einsum("ck,kjd->cjd", Bc, S[1:31][:, j4][:, :, idx]).reshape(-1, len(idx))
    Z23 = np.einsum("k,kjd->jd", B0, S[1:31][:, [2, 3]][:, :, idx])
    P = np.diag([-GAMMA, GAMMA]) / UM_PER_ARCSEC @ Z23          # arcsec per DOF unit
    basis = aos_state.corner_recovery_basis(se)
    w = basis["norm_vector"].astype(float)
    V = basis["V"]
    # The corner rows must be the ones the recovery basis inverts.
    A_n = basis["U"] @ np.diag(basis["s"]) @ V.T
    err = np.abs(Sz * w - A_n).max() / np.abs(A_n).max()
    if err > 1e-9:
        raise RuntimeError(f"corner sensitivity differs from the recovery basis by {err:.1e}")
    labels, C = ogk_covariance.matrix("d14s-T614", "cwfs", "d2", "OCS")
    want = [(s.split("_")[0], j) for s in aos_state.SENSOR_NAMES for j in j4]
    o = [labels.index(q) for q in want]
    C = C[np.ix_(o, o)]
    return Sz, P, w, V, C


def estimator(Sz, P, w, V, C, n, pointing, weighted, sigma_b):
    """Linear map A (22, 60 + 2): x̂ = A [Z; Δp]."""
    Wz = np.linalg.cholesky(np.linalg.inv(C)).T if weighted else np.eye(len(Sz)) / SIGMA_Z
    B = w[:, None] * V[:, :n]
    rows = [Wz @ Sz @ B]
    Wd = [Wz]
    if pointing:
        rows.append(P @ B / sigma_b)
        Wd.append(np.eye(2) / sigma_b)
    G = np.vstack(rows)
    Wfull = np.zeros((G.shape[0], len(Sz) + 2))
    Wfull[:len(Sz), :len(Sz)] = Wd[0]
    if pointing:
        Wfull[len(Sz):, len(Sz):] = Wd[1]
    return B @ np.linalg.solve(G.T @ G, G.T @ Wfull)


def main():
    run = study_run("aos/joint_recovery_sim", "step_recovery")
    Sz, P, w, V, C = setup()
    M = np.vstack([Sz, P])                                       # data per DOF unit
    res, noise, Rs = [], [], {}
    for label, n, pt, wt in SCHEMES:
        A = estimator(Sz, P, w, V, C, n, pt, wt, SIGMA_B_MAIN)
        R = A @ M
        Rs[label] = R
        for i in range(22):
            x = np.zeros(22)
            x[i] = STEP[i]
            xh = R @ x
            zt, zr = Sz @ x, Sz @ (x - xh)
            lk = (xh - x) / w
            lk[i] = 0.0
            res.append(dict(scheme=label, dof=NAMES[i], unit=UNITS[i], step=STEP[i],
                            frac=R[i, i], leak_norm=np.linalg.norm(lk) / (STEP[i] / w[i]),
                            wf_rms_um=np.sqrt(np.mean(zt ** 2)),
                            wf_left_frac=np.linalg.norm(zr) / np.linalg.norm(zt),
                            pt_true=np.hypot(*(P @ x)), pt_left=np.hypot(*(P @ (x - xh))),
                            **{f"rec_{k}": xh[k] for k in range(22)}))
        for sb in SIGMA_B if pt else (None,):
            A = estimator(Sz, P, w, V, C, n, pt, wt, sb or 1.0)
            Cd = np.zeros((len(Sz) + 2, len(Sz) + 2))
            Cd[:len(Sz), :len(Sz)] = C        # the true noise, whatever the weights
            Cd[len(Sz):, len(Sz):] = (sb or 1.0) ** 2 * np.eye(2)
            sig = np.sqrt(np.diag(A @ Cd @ A.T))
            noise.append(dict(scheme=label, sigma_b=sb, **{NAMES[k]: sig[k] for k in range(22)}))
    res, noise = pd.DataFrame(res), pd.DataFrame(noise)
    res.to_csv(run.path / "step_recovery.csv", index=False)
    noise.to_csv(run.path / "noise.csv", index=False)
    text = summary(res, noise)
    (run.path / "summary.txt").write_text(text + "\n")
    print(text)
    make_pdf(run.path / "step_recovery.pdf", text, res, noise, Rs, w)


def summary(res, noise):
    L = ["Single-DOF steps through each recovery scheme (sensitivity matrix only, no noise in "
         "the truth). fitted_smatrix sparse_with22_astro; corner basis of sparse_with22@20261114;",
         f"wavefront weights ogk_covariance d14s-T614 cwfs d2 OCS (or 1/{SIGMA_Z} µm, "
         f"unweighted); pointing σ_B = {SIGMA_B_MAIN} arcsec unless stated.", "",
         "Per stepped hexapod DOF: recovered fraction (dimensionless), leakage into other DOF "
         "(normalized, per normalized step), wavefront left (fraction of the step's corner rms, "
         "amplitude), pointing left [arcsec] of the truth's [arcsec]:"]
    for dof in NAMES[:10]:
        g = res[res.dof == dof]
        L.append(f"  {dof} step {g.step.iloc[0]:g} {g.unit.iloc[0]} (corner wavefront "
                 f"{g.wf_rms_um.iloc[0]:.3f} µm rms, pointing {g.pt_true.iloc[0]:.1f} arcsec):")
        for _, r in g.iterrows():
            L.append(f"    {r.scheme:32s} frac {r.frac:+.3f}  leak {r.leak_norm:.3f}  "
                     f"wf left {r.wf_left_frac:.3f}  pointing left {r.pt_left:.2f}")
    L += ["", "Noise, 1σ per DOF [µm, deg], from the wavefront covariance and σ_B:"]
    for _, r in noise.iterrows():
        sb = "" if pd.isna(r.sigma_b) else f", σ_B {r.sigma_b:g}"
        L.append(f"  {r.scheme + sb:44s} " + " ".join(f"{n}={r[n]:.3g}" for n in NAMES[:10]))
    return "\n".join(L)


# --------------------------------------------------------------------------- plots
def _page(pdf, title, body):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.92, title, fontsize=15, weight="bold")
    fig.text(0.06, 0.86, body, va="top", fontsize=10.5)
    pdf.savefig(fig)
    plt.close(fig)


def _bars(ax, res, col, ylabel, title, hline=None, log=False):
    labels = [s[0] for s in SCHEMES]
    x = np.arange(10)
    wd = 0.8 / len(labels)
    for k, (lab, c) in enumerate(zip(labels, COLORS)):
        g = res[res.scheme == lab].set_index("dof").loc[NAMES[:10]]
        ax.bar(x - 0.4 + wd * (k + 0.5), g[col], wd, color=c, label=lab)
    if hline is not None:
        ax.axhline(hline, color="0.4", lw=0.8)
    ax.set_xticks(x, NAMES[:10])
    ax.set(ylabel=ylabel, title=title)
    if log:
        ax.set_yscale("log")


def make_pdf(path, text, res, noise, Rs, w):
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.02, 0.98, text, va="top", family="monospace", fontsize=4.4)
        pdf.savefig(fig)
        plt.close(fig)
        _page(pdf, "Single-DOF steps: what each scheme recovers",
              "Each hexapod DOF in turn moves by one step (M2 dz, camera dz 50 µm; M2 dx, dy\n"
              "500 µm; camera dx, dy 1000 µm; M2 rx, ry 0.005 deg; camera rx, ry 0.01 deg). The\n"
              "corner wavefront and the boresight pointing it makes come from the sensitivity\n"
              "matrix, Noll 2 and 3 included. Each scheme recovers a state from them:\n"
              "22/12 is today's recovery (12 corner modes); 22/14 adds modes 13, 14, the\n"
              "M2-against-camera decenter pair; 22/22 keeps all. 'With pointing' adds the two\n"
              "pointing rows at σ_B = 0.1 arcsec. All but the first weight the corner rows by the\n"
              "OGK d2 covariance. Pages: the recovered fraction of the stepped DOF, the leakage\n"
              "into the others, the wavefront and pointing left uncorrected, the full recovered\n"
              "state for each step, the recovery matrices and the noise per DOF.")
        fig, axs = plt.subplots(2, 1, figsize=(11, 8.5))
        _bars(axs[0], res, "frac", "recovered / true (dimensionless)",
              "Recovered fraction of the stepped DOF", hline=1.0)
        _bars(axs[1], res, "leak_norm", "leakage, normalized (dimensionless)",
              "Leakage into the other 21 DOF, per normalized unit of step")
        axs[0].legend(fontsize=7, ncol=3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(2, 1, figsize=(11, 8.5))
        _bars(axs[0], res, "wf_left_frac", "left / step (dimensionless, amplitude)",
              "Corner wavefront left uncorrected, fraction of the step's (rms over 60 rows)",
              log=True)
        _bars(axs[1], res, "pt_left", "pointing left [arcsec]",
              "Boresight pointing left uncorrected", log=True)
        axs[0].legend(fontsize=7, ncol=3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        # The recovered state for each step: one panel per stepped DOF.
        fig, axs = plt.subplots(5, 2, figsize=(11, 14))
        for ax, i in zip(axs.T.ravel(), range(10)):
            for k, (lab, c) in enumerate(zip([s[0] for s in SCHEMES], COLORS)):
                r = res[(res.scheme == lab) & (res.dof == NAMES[i])].iloc[0]
                rec = np.array([r[f"rec_{j}"] for j in range(22)]) / w / (STEP[i] / w[i])
                ax.plot(range(22), rec, "o-", ms=2.5, lw=0.8, color=c, label=lab)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.axvline(i, color="0.6", lw=0.6, ls=":")
            ax.set_xticks(range(22), NAMES, fontsize=5, rotation=90)
            ax.set_title(f"step: {NAMES[i]} {STEP[i]:g} {UNITS[i]}", fontsize=8)
            ax.set_ylabel("recovered, normalized\nper normalized step", fontsize=6)
        axs[0, 0].legend(fontsize=5)
        fig.suptitle("Recovered state for each single-DOF step (normalized DOF, per normalized "
                     "step; the stepped DOF at the dotted line)", fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        for lab, R in Rs.items():
            fig, ax = plt.subplots(figsize=(9, 8))
            Rn = R / w[:, None] * w[None, :]                     # normalized units
            im = ax.imshow(Rn, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
            ax.set_xticks(range(22), NAMES, fontsize=6, rotation=90)
            ax.set_yticks(range(22), NAMES, fontsize=6)
            ax.set(xlabel="true DOF (unit step)", ylabel="recovered DOF",
                   title=f"Recovery matrix R, normalized DOF: {lab}")
            fig.colorbar(im, ax=ax, label="recovered per unit true (dimensionless)")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        fig, axs = plt.subplots(2, 1, figsize=(11, 8.5))
        for ax, sel, ttl in ((axs[0], slice(0, 5), "M2 hexapod"), (axs[1], slice(5, 10), "camera hexapod")):
            names = NAMES[sel]
            rows = noise.copy()
            rows["tag"] = rows.scheme + rows.sigma_b.map(lambda s: "" if pd.isna(s) else f", σ_B {s:g}")
            x = np.arange(len(names))
            wd = 0.8 / len(rows)
            lab2col = {sc[0]: c for sc, c in zip(SCHEMES, COLORS)}
            shade = {0.1: 1.0, 0.5: 0.6, 2.0: 0.3}
            for k, (_, r) in enumerate(rows.iterrows()):
                vals = [r[n] / STEP[NAMES.index(n)] for n in names]
                a = 1.0 if pd.isna(r.sigma_b) else shade[r.sigma_b]
                ax.bar(x - 0.4 + wd * (k + 0.5), vals, wd, color=lab2col[r.scheme], alpha=a,
                       label=r.tag)
            ax.set_xticks(x, names)
            ax.set_yscale("log")
            ax.set(ylabel="1σ noise / step (dimensionless)",
                   title=f"Noise per DOF relative to its step size: {ttl} (shade: σ_B 0.1, 0.5, 2 arcsec)")
        axs[0].legend(fontsize=5, ncol=3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
