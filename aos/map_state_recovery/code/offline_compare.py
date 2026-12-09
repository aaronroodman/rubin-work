"""MAP state recovery against 50/34 truncation and 50/50 RBR on the d14s MIW triplets.

No MIW rebuild: the DZ fits w (donut Zernikes minus the bin's MIW) and the stored
50/34 and RBR states come from the two MIW builds' ``dz_fits``. MAP uses the full
50-DoF fitted S-matrix, the OGK second-difference noise covariance (OCS) scaled per
night, and a zero-mean prior of width c x range. Writes ``offline_compare.pdf``,
``states.parquet`` and ``scales.json`` into the run directory.

Usage::

    python aos/map_state_recovery/code/offline_compare.py
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lsst.ts.intrinsic.wavefront import ofc_svd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.stats import chi2 as chi2_dist  # noqa: E402

from rubinwork import map_state as ms  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import miw  # noqa: E402
from rubinwork.products import ogk_covariance as oc  # noqa: E402
from rubinwork.products.fitted_smatrix import reader as fsm  # noqa: E402

V34 = "d14s-A_50_34_i_fsm_sparse_with22"
VRBR = "d14s-A_50_50_i_rbr_fsm_with22"
MIW_BUILD = "20261203"
OGK = ("d14s-T614", "20261209")
C_VALUES = (1.0, 0.5, 0.25)
C_SHOW = 0.5
BC_CUT = 5 / 9
FOCUS_DOF = ["M2_dz", "Cam_dz", "Cam_dx", "B1_3", "B1_12", "B1_20", "B2_5", "B2_18", "B2_19"]


def dz_matrix(rows, kj_grid, prefix="dz"):
    """DZ columns of a dz_fits table as ``(n_rows, n_kj)``, µm."""
    return np.column_stack([rows[f"{prefix}_z{j}_c{k}"].to_numpy(float) for k, j in kj_grid])


def fast_noise_scale(Y, night, seq):
    """Per-night s^2 from consecutive-triplet first differences of noise-whitened DZ.

    Median of |dY|^2 / 2 over the night's pairs, over the median of chi2 with n_kj
    degrees of freedom, so slow structure and outliers do not enter.
    """
    n = Y.shape[1]
    out = {}
    for k in np.unique(night):
        i = np.flatnonzero(night == k)
        i = i[np.argsort(seq[i])]
        dY = (Y[i[1:]] - Y[i[:-1]]) / np.sqrt(2)
        out[k] = float(np.median((dY**2).sum(1)) / chi2_dist.median(n))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--label", default="offline_compare")
    args = ap.parse_args()
    run = study_run("aos/map_state_recovery", args.label)

    r34, _, _, svd34, _ = miw.visit_state(V34, MIW_BUILD)
    rrb, _, _, svdrb, _ = miw.visit_state(VRBR, MIW_BUILD)
    key = ["day_obs", "seq_num"]
    rrb = r34[key].merge(rrb, on=key, how="left")
    js = sorted({j for _, j in svd34.estimator.kj_grid})
    est = ofc_svd.build_ofc_svd(js, 1, 6, 50, n_dof=50,
                                ofc_config_dir=fsm.ofc_config_dir(*miw.fitted_smatrix(V34))).estimator
    names, units = est.dof_labels()
    rng_ = est.dof_ranges()
    kj = est.kj_grid
    W = dz_matrix(r34, kj)
    night = r34.day_obs.to_numpy()
    seq = r34.seq_num.to_numpy()

    labels, m = oc.matrix(*OGK[:1], "fam", "d2", "OCS", build=OGK[1])
    N = ms.noise_in_grid(labels, m, kj)
    S = est.sensitivity()
    L = np.linalg.cholesky(N)
    Y = np.linalg.solve(L, W.T).T
    A = np.linalg.solve(L, S)
    Q, _ = np.linalg.qr(A)
    Yperp = Y - (Y @ Q) @ Q.T

    s2_fast = fast_noise_scale(Y, night, seq)
    s2_perp = {k: float(np.median((Yperp[night == k] ** 2).sum(1)) / chi2_dist.median(90 - 50))
               for k in np.unique(night)}
    s2v = np.array([s2_fast[k] for k in night])

    # Empirical-Bayes fits, kept as a diagnostic: the slow out-of-model structure in w
    # drives them (see the Log).
    eb_free = ms.fit_scales(W, night, S, N, rng_)
    eb_fast = ms.fit_scales(W / np.sqrt(s2v)[:, None], night, S, N, rng_)

    states = {"50/34": r34[[f"dof_{n}" for n in names]].to_numpy(float),
              "RBR": rrb[[f"dof_{n}" for n in names]].to_numpy(float)}
    resid = {"50/34": dz_matrix(r34, kj, "dz_resid"), "RBR": dz_matrix(rrb, kj, "dz_resid")}
    nkeep = {"50/34": 34, "RBR": 50}
    maps = {}
    for c in C_VALUES + (100.0,):
        res = est.dof_map(W, N, ms.prior_sigma(rng_, c), s2v)
        lab = f"MAP c={c:g}" if c < 100 else "GLS (c=100)"
        maps[lab] = res
        states[lab] = res.dof
        resid[lab] = W - res.dof @ S.T
    show = f"MAP c={C_SHOW:g}"

    # Pure noise: w ~ N(0, s^2 N) at the median night scale.
    s2_med = float(np.median(list(s2_fast.values())))
    E = np.random.default_rng(2).multivariate_normal(np.zeros(len(kj)), s2_med * N, size=len(W))
    noise_states = {"RBR": est.dof_range_bounded(E, full_dof=True),
                    show: est.dof_map(E, N, ms.prior_sigma(rng_, C_SHOW), s2_med).dof}

    methods = list(states)
    u = {k: v / rng_[None, :] for k, v in states.items()}
    bend = np.arange(10, 50)
    summary = {}
    for k in methods:
        rw = np.linalg.solve(L, resid[k].T).T
        ndf = 90 - nkeep.get(k, 0) if k in nkeep else maps[k].residual_dof()
        bc = ms.bimodality_coefficient(u[k])
        summary[k] = dict(
            out_of_range=float(np.mean(np.abs(u[k]) > 1)),
            out_of_range_bend=float(np.mean(np.abs(u[k][:, bend]) > 1)),
            max_abs_u_med=float(np.median(np.max(np.abs(u[k]), axis=1))),
            n_bimodal_bend=int(np.sum(bc[bend] > BC_CUT)),
            chi2_per_dof=float(np.median((rw**2).sum(1) / s2v / ndf)),
            n_eff=float(np.median(maps[k].n_eff)) if k in maps else float(nkeep[k]),
            k4z4_mean=float(np.mean(resid[k][:, kj.index((4, 4))])))
    nbc = {k: int(np.sum(ms.bimodality_coefficient(v / rng_[None, :])[bend] > BC_CUT))
           for k, v in noise_states.items()}

    out = pd.concat([r34[key].assign(method=k, **{f"dof_{n}": states[k][:, i]
                                                  for i, n in enumerate(names)})
                     for k in methods], ignore_index=True)
    out.to_parquet(run.path / "states.parquet", index=False)
    (run.path / "scales.json").write_text(json.dumps(dict(
        s2_fast={int(k): v for k, v in s2_fast.items()},
        s2_perp={int(k): v for k, v in s2_perp.items()},
        eb_free={kk: (vv if not isinstance(vv, dict) else {str(a): float(b) for a, b in vv.items()})
                 for kk, vv in eb_free.items()},
        eb_fast={kk: (vv if not isinstance(vv, dict) else {str(a): float(b) for a, b in vv.items()})
                 for kk, vv in eb_fast.items()},
        summary=summary, noise_bimodal_bend=nbc), indent=1, default=str))

    colors = {k: f"C{i}" for i, k in enumerate(methods)}
    with PdfPages(run.path / "offline_compare.pdf") as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis("off")
        lines = [f"MAP state recovery against 50/34 and 50/50 RBR: d14s MIW triplets "
                 f"({len(W)} FAM triplets, {len(np.unique(night))} nights)",
                 f"w = DZ fit minus the bin's MIW ({V34}@{MIW_BUILD}); N = OGK d2 OCS "
                 f"({OGK[0]}@{OGK[1]}); RBR states from {VRBR}@{MIW_BUILD} (its own MIW)", "",
                 f"{'method':14s} {'out of range':>13s} {'bending':>8s} {'max|d|/r':>9s} "
                 f"{'bimodal':>8s} {'chi2/dof':>9s} {'n_eff':>6s} {'mean DZ(4,Z4) left':>19s}",
                 f"{'':14s} {'(fraction)':>13s} {'':>8s} {'(median)':>9s} {'of 40':>8s} "
                 f"{'(median)':>9s} {'':>6s} {'(µm)':>19s}"]
        for k in methods:
            s = summary[k]
            lines.append(f"{k:14s} {s['out_of_range']:13.3f} {s['out_of_range_bend']:8.3f} "
                         f"{s['max_abs_u_med']:9.2f} {s['n_bimodal_bend']:8d} "
                         f"{s['chi2_per_dof']:9.2f} {s['n_eff']:6.1f} {s['k4z4_mean']:19.4f}")
        lines += ["", "Bimodal: Sarle's bimodality coefficient above 5/9 (dimensionless). chi2/dof:"
                  " residual in the s^2 N metric over its expected value.",
                  f"Pure-noise input (w ~ N(0, s^2 N), s^2 = {s2_med:.2f}): bimodal bending DoF, "
                  + ", ".join(f"{k} {v}" for k, v in nbc.items()) + " of 40.", "",
                  "Noise scale s^2 per night (dimensionless; first differences / out-of-model "
                  "directions):"]
        for k in np.unique(night):
            lines.append(f"   {k}: {s2_fast[k]:.2f} / {s2_perp[k]:.2f}")
        lines += ["", "Empirical-Bayes prior scales c (marginal likelihood; dimensionless):",
                  "   group      free s^2   s^2 fixed (fast)"]
        for g in ms.GROUP_NAMES:
            lines.append(f"   {g:9s} {eb_free['c'][g]:9.4f} {eb_fast['c'][g]:12.4f}")
        ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=7.5)
        pdf.savefig(fig)
        plt.close(fig)

        # Whitened spectrum and Wiener gains.
        fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
        sv = np.linalg.svd(A * rng_[None, :], compute_uv=False)
        axs[0].semilogy(np.arange(1, 51), sv, "o-", ms=3)
        axs[0].axhline(np.sqrt(s2_med), color="0.5", ls="--", lw=0.8,
                       label=f"noise level sqrt(s^2) = {np.sqrt(s2_med):.2f}")
        axs[0].set_xlabel("whitened mode")
        axs[0].set_ylabel("singular value of N^-1/2 S diag(range) (dimensionless)")
        axs[0].legend(fontsize=8)
        axs[0].set_title("Singular values of the noise-whitened, range-scaled sensitivity")
        for c in C_VALUES:
            g = (c * sv) ** 2 / ((c * sv) ** 2 + s2_med)
            axs[1].plot(np.arange(1, 51), g, "o-", ms=3, label=f"c = {c:g}: sum {g.sum():.1f}")
        axs[1].set_xlabel("whitened mode")
        axs[1].set_ylabel("Wiener gain (dimensionless)")
        axs[1].legend(fontsize=8)
        axs[1].set_title("Wiener gain per whitened mode for prior width c x range")
        pdf.savefig(fig)
        plt.close(fig)

        # Data per whitened mode against the noise and the prior.
        Uw, sw, _ = np.linalg.svd(A * rng_[None, :], full_matrices=False)
        b = Y @ Uw
        o = np.lexsort((seq, night))
        same = night[o][1:] == night[o][:-1]
        db = ((b[o][1:] - b[o][:-1]) / np.sqrt(2))[same]
        fig, ax = plt.subplots(figsize=(14, 6), layout="constrained")
        xm = np.arange(1, 51)
        ax.semilogy(xm, np.apply_along_axis(nmad, 0, b), "o-", ms=3, label="nMAD of the data amplitude")
        ax.semilogy(xm, np.abs(np.median(b, axis=0)), "s", ms=3, mfc="none",
                    label="|median| of the data amplitude")
        ax.semilogy(xm, np.apply_along_axis(nmad, 0, db), "o-", ms=3,
                    label="nMAD of consecutive-triplet differences / sqrt(2): noise")
        for c in (1.0, C_SHOW):
            ax.semilogy(xm, c * sw, "--", lw=1, label=f"prior: c x singular value, c = {c:g}")
        ax.set_xlabel("whitened mode")
        ax.set_ylabel("amplitude in noise-whitened units (dimensionless)")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        ax.set_title("DZ data per whitened mode against the noise and the prior "
                     "(modes of N^-1/2 S diag(range))")
        pdf.savefig(fig)
        plt.close(fig)

        # Resolution and posterior width per DoF.
        fig, axs = plt.subplots(2, 1, figsize=(16, 8), layout="constrained", sharex=True)
        x = np.arange(50)
        for n, c in enumerate(C_VALUES):
            res = maps[f"MAP c={c:g}"]
            axs[0].bar(x + (n - 1) * 0.27, np.median(np.diagonal(res.resolution, axis1=1, axis2=2), 0),
                       0.27, label=f"c = {c:g}")
            axs[1].bar(x + (n - 1) * 0.27,
                       np.median(np.sqrt(np.diagonal(res.cov, axis1=1, axis2=2)), 0) / rng_, 0.27,
                       label=f"c = {c:g}")
        axs[0].set_ylabel("diagonal of resolution matrix\n(dimensionless; 1 = set by data)")
        axs[1].set_ylabel("posterior sigma / range\n(dimensionless)")
        axs[1].set_yscale("log")
        axs[1].set_xticks(x, names, rotation=90, fontsize=7)
        for a in axs:
            a.legend(fontsize=8)
            a.grid(axis="y", alpha=0.3)
        axs[0].set_title("Resolution-matrix diagonal and posterior sigma per DoF, MAP, "
                         "median over triplets")
        pdf.savefig(fig)
        plt.close(fig)

        # Histograms of DoF / range, three methods.
        hist_methods = ["50/34", "RBR", show]
        allu = np.concatenate([u[k] for k in hist_methods])
        for page in range(2):
            fig, axs = plt.subplots(5, 5, figsize=(16, 13), layout="constrained")
            for a, i in zip(axs.flat, range(page * 25, page * 25 + 25)):
                lo, hi = np.percentile(allu[:, i], [1, 99])
                bins = np.linspace(lo, hi, 31)
                for k in hist_methods:
                    a.hist(np.clip(u[k][:, i], lo, hi), bins, histtype="step", color=colors[k],
                           label=k)
                a.set_title(f"{names[i]}", fontsize=9)
                a.tick_params(labelsize=7)
            axs.flat[0].legend(fontsize=7)
            fig.suptitle("DoF / range per FAM triplet: 50/34, RBR and MAP "
                         f"(c = {C_SHOW:g}); 1-99 pct of the three pooled, clipped at the edges")
            pdf.savefig(fig)
            plt.close(fig)

        # Out-of-range fraction and bimodality per DoF.
        fig, axs = plt.subplots(2, 1, figsize=(16, 8), layout="constrained", sharex=True)
        wbar = 0.8 / len(methods)
        for n, k in enumerate(methods):
            axs[0].bar(x + (n - len(methods) / 2) * wbar, np.mean(np.abs(u[k]) > 1, 0), wbar,
                       color=colors[k], label=k)
            axs[1].bar(x + (n - len(methods) / 2) * wbar, ms.bimodality_coefficient(u[k]), wbar,
                       color=colors[k], label=k)
        axs[1].axhline(BC_CUT, color="k", lw=0.8, ls="--")
        axs[0].set_ylabel("fraction of triplets with |DoF| > range")
        axs[1].set_ylabel("bimodality coefficient (dimensionless)")
        axs[1].set_xticks(x, names, rotation=90, fontsize=7)
        axs[0].legend(fontsize=7, ncol=3)
        axs[0].set_title("Out-of-range fraction and bimodality coefficient per DoF, by method")
        pdf.savefig(fig)
        plt.close(fig)

        # Pure noise.
        fig, axs = plt.subplots(3, 3, figsize=(14, 11), layout="constrained")
        for a, n in zip(axs.flat, FOCUS_DOF):
            i = names.index(n)
            vals = {k: v[:, i] / rng_[i] for k, v in noise_states.items()}
            lo, hi = np.percentile(np.concatenate(list(vals.values())), [1, 99])
            for k, v in vals.items():
                a.hist(np.clip(v, lo, hi), np.linspace(lo, hi, 31), histtype="step",
                       color=colors[k], label=k)
            a.set_title(n)
        axs.flat[0].legend(fontsize=8)
        fig.suptitle(f"DoF / range recovered from pure noise, w ~ N(0, s^2 N), s^2 = {s2_med:.2f}: "
                     f"RBR and MAP (c = {C_SHOW:g})")
        pdf.savefig(fig)
        plt.close(fig)

        # Time series.
        order = np.lexsort((seq, night))
        fig, axs = plt.subplots(len(FOCUS_DOF), 1, figsize=(16, 2.2 * len(FOCUS_DOF)),
                                layout="constrained", sharex=True)
        res = maps[show]
        for a, n in zip(axs, FOCUS_DOF):
            i = names.index(n)
            for k in hist_methods:
                y = u[k][order, i]
                if k == show:
                    a.errorbar(np.arange(len(y)), y, np.sqrt(res.cov[order, i, i]) / rng_[i],
                               fmt=".", ms=3, color=colors[k], lw=0.5, label=k)
                else:
                    a.plot(y, ".", ms=3, color=colors[k], label=k)
            lo, hi = np.percentile(np.concatenate([u[k][:, i] for k in hist_methods]), [1, 99])
            a.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
            a.set_ylabel(f"{n} / range", fontsize=8)
            for b in np.flatnonzero(night[order][1:] != night[order][:-1]):
                a.axvline(b + 0.5, color="0.6", lw=0.6)
        axs[0].legend(fontsize=7, ncol=3)
        axs[-1].set_xlabel("FAM triplet, time order (grey lines: night boundaries)")
        axs[0].set_title(f"DoF / range per triplet: 50/34, RBR and MAP (c = {C_SHOW:g}, with "
                         "posterior sigma)")
        pdf.savefig(fig)
        plt.close(fig)

        # Mean residual per (k, j): what the MIW would absorb.
        fig, ax = plt.subplots(figsize=(18, 5.5), layout="constrained")
        xs = np.arange(len(kj))
        for n, k in enumerate(["50/34", "RBR", show]):
            ax.bar(xs + (n - 1) * 0.27, np.mean(resid[k], 0), 0.27, color=colors[k], label=k)
        ax.set_xticks(xs, [f"{a},{b}" for a, b in kj], rotation=90, fontsize=6)
        ax.set_ylabel("mean residual DZ (µm)")
        ax.set_xlabel("(k, j)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title("Mean over triplets of the DZ residual after state removal, w - S d, "
                     "by method")
        pdf.savefig(fig)
        plt.close(fig)
    print(run.path / "offline_compare.pdf")
    for k in methods:
        print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in summary[k].items()})
    print("noise bimodal", nbc)


if __name__ == "__main__":
    main()
