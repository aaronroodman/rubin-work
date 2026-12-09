"""MAP state recovery against truncation and RBR, 50 and 22 DoF, on the d14s MIW triplets.

No MIW rebuild: the DZ fits w (donut Zernikes minus the bin's MIW) come from the 50/34
MIW build's ``dz_fits``, and every method is solved on them: truncation (50/34, 22/12),
RBR (50/50, 22/22), MAP and GLS without a prior (50 and 22 DoF). MAP uses the fitted
S-matrix, the OGK second-difference noise covariance (OCS) scaled per night, and a
zero-mean prior of width c x range. Each is scored by the AOS FWHM of its residual
(``aos/code/aos_fwhm.py``), the DoF out of range and the residual chi2. Writes ``offline_compare.pdf``,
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

import sys  # noqa: E402
import pathlib  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "code"))  # aos/code
import aos_fwhm as afw  # noqa: E402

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
DOF22 = list(range(0, 17)) + list(range(30, 35))
C_HINGE = (1.0, 0.5)
HINGE_WEIGHT = 1e3


def n_eff_from_cov(S, N, s2v, cov):
    """Median number of modes the data set, tr(C S^T (s^2 N)^-1 S), over visits."""
    F = S.T @ np.linalg.solve(N, S)
    return float(np.median([np.trace(c @ F) / s for c, s in zip(cov, s2v)]))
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
    key = ["day_obs", "seq_num"]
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

    cfg = dict(ofc_config_dir=fsm.ofc_config_dir(*miw.fitted_smatrix(V34)))
    e22 = ofc_svd.build_ofc_svd(js, 1, 6, 22, n_dof=DOF22, **cfg).estimator
    estimators = {"50/34": ofc_svd.build_ofc_svd(js, 1, 6, 34, n_dof=50, **cfg).estimator,
                  "22/12": ofc_svd.build_ofc_svd(js, 1, 6, 12, n_dof=DOF22, **cfg).estimator}
    show = f"MAP c={C_SHOW:g}"

    # Correctable AOS FWHM of a DZ residual: median over a field grid within 1.75 deg.
    from lsst.ts.wep.utils import convertZernikesToPsfWidth as conv
    grid = afw.fp_grid()
    B = afw.focal_basis(est, js, grid)

    def fwhm(X):
        z = (X @ B.T).reshape(len(X) * len(grid), len(js))
        return np.median(afw.zj_to_fwhm(z, js, conv).reshape(len(X), len(grid)), axis=1)

    def solve_all(W, s2v):
        """Every method on one w, each in its own DoF set."""
        states, resid, ndf, n_eff, used, maps, cov = {}, {}, {}, {}, {}, {}, {}

        def put(name, e, d, nd, ne, c=None):
            full = np.zeros((len(W), 50))
            full[:, e.dof_idx] = d
            states[name] = full
            resid[name] = W - d @ e.sensitivity().T
            ndf[name], n_eff[name], used[name] = nd, ne, list(e.dof_idx)
            if c is not None:
                cov[name] = c

        for tag, tr, base in (("50", "50/34", est), ("22", "22/12", e22)):
            et = estimators[tr]
            put(tr, et, et.dof(et.project_amplitudes(W)), 90 - et.n_keep_eff, et.n_keep_eff)
            put("RBR" if tag == "50" else "22 RBR", base,
                base.dof_range_bounded(W, full_dof=True), 90 - base.n_dof, base.n_dof)
            pre = "MAP" if tag == "50" else "MAP22"
            for c in C_VALUES + (100.0,):
                res = base.dof_map(W, N, ms.prior_sigma(base.dof_ranges(), c, base.dof_idx), s2v)
                name = f"{pre} c={c:g}" if c < 100 else f"GLS {tag} (no prior)"
                put(name, base, res.dof, res.residual_dof(), np.median(res.n_eff), res.cov)
                maps[name] = res
            Sb, rb = base.sensitivity(), base.dof_ranges()
            for c in (C_HINGE + (None,)):
                sig = (np.full(base.n_dof, np.inf) if c is None
                       else ms.prior_sigma(rb, c, base.dof_idx))
                d, cv, _ = ms.map_hinge(Sb, W, N, sig, rb, s2v, weight=HINGE_WEIGHT)
                name = (f"{pre} c={c:g} + edge" if c is not None else f"GLS {tag} + edge")
                put(name, base, d, 90 - n_eff_from_cov(Sb, N, s2v, cv), np.nan, cv)
        return states, resid, ndf, n_eff, used, maps, cov

    def score(W, s2v, solved):
        states, resid, ndf, n_eff, used, maps, cov = solved
        # Predictive: correct triplet i+1 with the state of triplet i, same night.
        o = np.lexsort((seq, night))
        nxt = o[1:][night[o][1:] == night[o][:-1]]
        prv = o[:-1][night[o][1:] == night[o][:-1]]
        out = {}
        for k in states:
            rw = np.linalg.solve(L, resid[k].T).T
            uu = np.abs(states[k][:, used[k]] / rng_[used[k]][None, :])
            over = uu[uu > 1]
            bu = [i for i in used[k] if i >= 10]
            bc = ms.bimodality_coefficient(states[k][:, bu] / rng_[bu][None, :])
            fa = fwhm(resid[k])
            fp = fwhm(W[nxt] - states[k][prv] @ S.T)
            out[k] = dict(
                n_dof=len(used[k]), out_of_range=float(np.mean(uu > 1)),
                over_median=float(np.median(over)) if len(over) else np.nan,
                over_p90=float(np.percentile(over, 90)) if len(over) else np.nan,
                frac_gt2=float(np.mean(uu > 2)), frac_gt5=float(np.mean(uu > 5)),
                frac_gt10=float(np.mean(uu > 10)),
                max_abs_u_med=float(np.median(np.max(uu, axis=1))),
                n_bimodal_bend=int(np.sum(bc > BC_CUT)), n_bend=len(bu),
                at_edge=float(np.mean((uu > 0.97) & (uu < 1.03))),
                chi2_per_dof=float(np.median((rw**2).sum(1) / s2v / ndf[k])),
                fwhm_after=float(np.median(fa)), fwhm_pred=float(np.median(fp)),
                k4z4_mean=float(np.mean(resid[k][:, kj.index((4, 4))])))
        out["_ref"] = dict(fwhm_before=float(np.median(fwhm(W))),
                           fwhm_pred_none=float(np.median(fwhm(W[nxt]))),
                           fwhm_pred_wprev=float(np.median(fwhm(W[nxt] - W[prv]))))
        return out

    sets = {"50/34 MIW": W}
    rrb = r34[key].merge(miw.visit_state(VRBR, MIW_BUILD)[0], on=key, how="left")
    sets["RBR MIW"] = dz_matrix(rrb, kj)
    results, solved_sets = {}, {}
    for name, Ws in sets.items():
        Ys = np.linalg.solve(L, Ws.T).T
        s2s = fast_noise_scale(Ys, night, seq)
        sv_ = np.array([s2s[k] for k in night])
        solved_sets[name] = solve_all(Ws, sv_)
        results[name] = score(Ws, sv_, solved_sets[name])
    states, resid, ndf, n_eff, used, maps, cov = solved_sets["50/34 MIW"]
    summary = results["50/34 MIW"]

    # Pure noise: w ~ N(0, s^2 N) at the median night scale.
    s2_med = float(np.median(list(s2_fast.values())))
    E = np.random.default_rng(2).multivariate_normal(np.zeros(len(kj)), s2_med * N, size=len(W))
    noise_states = {"RBR": est.dof_range_bounded(E, full_dof=True),
                    show: est.dof_map(E, N, ms.prior_sigma(rng_, C_SHOW), s2_med).dof,
                    "GLS 50 + edge": ms.map_hinge(S, E, N, np.full(50, np.inf), rng_, s2_med,
                                                  weight=HINGE_WEIGHT)[0]}
    fwhm_noise = float(np.median(fwhm(E)))

    methods = [k for k in states]
    u = {k: v / rng_[None, :] for k, v in states.items()}
    bend = np.arange(10, 50)
    nbc = {k: int(np.sum(ms.bimodality_coefficient(v / rng_[None, :])[bend] > BC_CUT))
           for k, v in noise_states.items()}

    out = pd.concat([r34[key].assign(miw=sname, method=k,
                                     **{f"dof_{n}": solved_sets[sname][0][k][:, i]
                                        for i, n in enumerate(names)})
                     for sname in sets for k in methods], ignore_index=True)
    out.to_parquet(run.path / "states.parquet", index=False)
    (run.path / "scales.json").write_text(json.dumps(dict(
        s2_fast={int(k): v for k, v in s2_fast.items()},
        s2_perp={int(k): v for k, v in s2_perp.items()},
        eb_free={kk: (vv if not isinstance(vv, dict) else {str(a): float(b) for a, b in vv.items()})
                 for kk, vv in eb_free.items()},
        eb_fast={kk: (vv if not isinstance(vv, dict) else {str(a): float(b) for a, b in vv.items()})
                 for kk, vv in eb_fast.items()},
        fwhm_noise=fwhm_noise, results=results, noise_bimodal_bend=nbc), indent=1, default=str))
    methods50 = [k for k in methods if summary[k]["n_dof"] == 50 and "edge" not in k]

    colors = {k: f"C{i % 10}" for i, k in enumerate(methods)}
    with PdfPages(run.path / "offline_compare.pdf") as pdf:
        for sname, res_ in results.items():
            ref = res_["_ref"]
            fig, ax = plt.subplots(figsize=(11, 8.5))
            ax.axis("off")
            lines = [f"State recovery by method, w from the {sname} "
                     f"({len(W)} d14s MIW FAM triplets, {len(np.unique(night))} nights)",
                     f"N = OGK d2 OCS ({OGK[0]}@{OGK[1]}). AOS FWHM in arcsec, median over "
                     "triplets of the median over the field:",
                     f"  before correction {ref['fwhm_before']:.3f}; next triplet uncorrected "
                     f"{ref['fwhm_pred_none']:.3f}; next minus this triplet's w "
                     f"{ref['fwhm_pred_wprev']:.3f}; pure noise {fwhm_noise:.3f}", "",
                     f"{'method':20s} {'FWHM':>6s} {'FWHM':>6s} {'chi2/':>6s} {'out of':>7s} "
                     f"{'|d|/r when out':>15s} {'>2r':>6s} {'>5r':>6s} {'>10r':>6s} "
                     f"{'at edge':>7s} {'bimodal':>8s}",
                     f"{'':20s} {'after':>6s} {'pred':>6s} {'expect':>6s} {'range':>7s} "
                     f"{'median  p90':>15s} {'':>6s} {'':>6s} {'':>6s} {'+-3%':>7s} "
                     f"{'bending':>8s}"]
            for k in methods:
                s_ = res_[k]
                lines.append(f"{k:20s} {s_['fwhm_after']:6.3f} {s_['fwhm_pred']:6.3f} "
                             f"{s_['chi2_per_dof']:6.1f} {s_['out_of_range']:7.3f} "
                             f"{s_['over_median']:7.2f} {s_['over_p90']:7.1f} "
                             f"{s_['frac_gt2']:6.3f} {s_['frac_gt5']:6.3f} {s_['frac_gt10']:6.3f} "
                             f"{s_['at_edge']:7.3f} {s_['n_bimodal_bend']:4d}/{s_['n_bend']}")
            lines += ["",
                      "FWHM after: of this triplet's residual w - S d. FWHM pred: of the next "
                      "triplet (same night) corrected with this triplet's d.",
                      "chi2/expect: median over triplets of r^T (s^2 N)^-1 r, r = w - S d, over "
                      "its value for pure noise (90 - modes fit).",
                      "out of range: fraction of (triplet, used DoF) with |d| > range; >2r etc.: "
                      "beyond 2, 5, 10 ranges; at edge: |d|/r within 0.97-1.03.",
                      f"+ edge: MAP plus weight x max(0, |d|/r - 1)^2, weight {HINGE_WEIGHT:g} "
                      "(chi2 units). Bimodal: Sarle coefficient > 5/9.",
                      f"Pure-noise input (s^2 = {s2_med:.2f}): bimodal bending DoF, "
                      + ", ".join(f"{k} {v}" for k, v in nbc.items()) + " of 40."]
            if sname == "50/34 MIW":
                lines += ["", "Noise scale s^2 per night (dimensionless; first differences / "
                          "out-of-model directions):"]
                lines += [f"   {k}: {s2_fast[k]:.2f} / {s2_perp[k]:.2f}" for k in np.unique(night)]
                lines += ["", "Empirical-Bayes prior scales c (marginal likelihood; "
                          "dimensionless):", "   group      free s^2   s^2 fixed (fast)"]
                lines += [f"   {g:9s} {eb_free['c'][g]:9.4f} {eb_fast['c'][g]:12.4f}"
                          for g in ms.GROUP_NAMES]
            ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=6.0)
            pdf.savefig(fig)
            plt.close(fig)

        # FWHM after correction, both MIWs, and the distance out of range.
        fig, axs = plt.subplots(1, 2, figsize=(17, 7), layout="constrained")
        y = np.arange(len(methods))
        for n, (sname, res_) in enumerate(results.items()):
            axs[0].barh(y + (n - 0.5) * 0.38, [res_[k]["fwhm_pred"] for k in methods], 0.38,
                        color=f"C{n}", label=f"predictive, w from the {sname}")
            axs[0].plot([res_[k]["fwhm_after"] for k in methods], y + (n - 0.5) * 0.38, "k|",
                        ms=6, label="same-triplet residual" if n == 0 else None)
        ref = results["50/34 MIW"]["_ref"]
        axs[0].axvline(ref["fwhm_pred_none"], color="C3", ls="--",
                       label=f"no correction {ref['fwhm_pred_none']:.3f}")
        axs[0].axvline(ref["fwhm_pred_wprev"], color="0.3", ls="-.",
                       label=f"next minus this w {ref['fwhm_pred_wprev']:.3f}")
        axs[0].axvline(fwhm_noise, color="0.4", ls=":", label=f"pure noise {fwhm_noise:.3f}")
        axs[0].set_yticks(y, methods, fontsize=8)
        axs[0].invert_yaxis()
        axs[0].set_xlim(0, 0.3)
        axs[0].set_xlabel("AOS FWHM of the residual DZ (arcsec), median over triplets")
        axs[0].legend(fontsize=7, loc="lower right")
        axs[0].set_title("AOS FWHM after state correction by method: predictive and "
                         "same-triplet")
        for n, k in enumerate(methods):
            uu = np.sort(np.abs(u[k][:, used[k]]).ravel())
            axs[1].plot(uu, 1 - np.arange(len(uu)) / len(uu), color=f"C{n % 10}",
                        ls="-" if summary[k]["n_dof"] == 50 else "--", label=k)
        axs[1].set_xscale("log")
        axs[1].set_yscale("log")
        axs[1].set_xlim(1e-2, None)
        axs[1].set_ylim(1e-3, 1)
        axs[1].axvline(1, color="k", lw=0.8)
        axs[1].set_xlabel("|DoF| / range")
        axs[1].set_ylabel("fraction of (triplet, DoF) above")
        axs[1].legend(fontsize=6, ncol=2)
        axs[1].set_title("Fraction of DoF values beyond |DoF| / range, w from the 50/34 MIW "
                         "(dashed: 22 DoF)")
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
        wbar = 0.8 / len(methods50)
        for n, k in enumerate(methods50):
            axs[0].bar(x + (n - len(methods50) / 2) * wbar, np.mean(np.abs(u[k]) > 1, 0), wbar,
                       color=colors[k], label=k)
            axs[1].bar(x + (n - len(methods50) / 2) * wbar, ms.bimodality_coefficient(u[k]), wbar,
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
    for sname, res_ in results.items():
        print(sname, res_["_ref"])
        for k in methods:
            r_ = res_[k]
            print(f"  {k:20s} after {r_['fwhm_after']:.3f} pred {r_['fwhm_pred']:.3f} "
                  f"chi2 {r_['chi2_per_dof']:.1f} out {r_['out_of_range']:.3f} "
                  f"med {r_['over_median']:.2f} p90 {r_['over_p90']:.1f} >2 {r_['frac_gt2']:.3f} "
                  f">5 {r_['frac_gt5']:.3f} >10 {r_['frac_gt10']:.3f} edge {r_['at_edge']:.3f} "
                  f"bimod {r_['n_bimodal_bend']}/{r_['n_bend']}")
    print("noise FWHM", fwhm_noise)
    print("noise bimodal", nbc)


if __name__ == "__main__":
    main()
