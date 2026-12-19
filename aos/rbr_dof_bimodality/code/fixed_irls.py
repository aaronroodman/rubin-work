"""RBR DoF bimodality with the IRLS reweighting weight corrected.

Until ts_ofc 729da51 the Range-Bounded Recovery (RBR) solver linearized the barrier
``lambda * sum (|d_j| / (kappa r_j))^(2p)`` with the curvature
``lambda (kappa r)^(-2p) |d|^(2p-2)``; the gradient of the barrier needs ``p`` times
that. This script re-solves every FAM triplet of one MIW build with both weights and
scores the per-triplet DoF with this study's bimodality measures, against the stored
(as-built, old-weight) states and against the damped-Newton minimum of `locate_split`.

    python aos/rbr_dof_bimodality/code/fixed_irls.py \
        --miw d14s-A_50_50_i_rbr_fsm_with22@20261203
"""
import argparse
import inspect

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from locate_split import rbr_true_minimum  # noqa: E402  (this study's code/)
from populations import (D_MIN, DBIC_MIN, W_MIN, dip_ratio, dip_threshold,  # noqa: E402
                         mixture_stats)
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import miw  # noqa: E402

OLD = "curvature = lam * scale ** (-2 * exponent) * magnitude ** (2 * exponent - 2)"
NEW = ("curvature = exponent * lam * scale ** (-2 * exponent)"
       " * magnitude ** (2 * exponent - 2)")


def solvers():
    """ts_ofc's `invert_range_penalty` with the old weight and with the corrected one.

    Built from the installed source, whichever of the two it holds (ts_ofc 729da51
    corrected it), so the comparison reruns either side of that commit.
    """
    from lsst.ts.ofc import range_bounded_recovery as rbr
    src = inspect.getsource(rbr.invert_range_penalty)
    if src.count(OLD) == 1:
        sources = (src, src.replace(OLD, NEW))
    elif src.count(NEW) == 1:
        sources = (src.replace(NEW, OLD), src)
    else:
        raise RuntimeError("ts_ofc invert_range_penalty has neither expected weight line")
    out = []
    for code in sources:
        ns = dict(vars(rbr))
        exec(code, ns)
        out.append(ns["invert_range_penalty"])
    return tuple(out)


def solve_all(est, W, settings, solver):
    """Per-triplet RBR DoF with `solver`, the arguments `dof_range_bounded` passes."""
    from lsst.ts.ofc import dz_state_estimator as dse
    kap, p, lam = settings
    keep = dse.invert_range_penalty
    dse.invert_range_penalty = solver
    try:
        out = est.dof_range_bounded(W, kappa=kap, power=p, penalty_weight=lam,
                                    full_dof=True, return_info=True)
    finally:
        dse.invert_range_penalty = keep
    dof, info = out
    return np.atleast_2d(dof), info


def objective(F, sc, lam, p, w, x):
    """``||w - F x||^2 + lam * sum (x / sc)^(2p)``, µm of wavefront squared."""
    r = w - F @ x
    return float(r @ r + lam * np.sum((x / sc) ** (2 * p)))


def score(X, rng, names, dmax, sel_ref=None):
    """Bimodality summary of per-triplet DoF ``X`` (n, 50)."""
    bend = [i for i, n in enumerate(names) if n.startswith(("B1_", "B2_"))]
    rows = []
    for i, n in enumerate(names):
        st, _ = mixture_stats(X[:, i])
        rows.append(dict(dof=n, **st))
    bm = pd.DataFrame(rows)
    bm["bimodal"] = ((bm.ashman_d > D_MIN) & (bm.dbic > DBIC_MIN) & (bm.w_min >= W_MIN)
                     & (bm.dip < dmax))
    R = X / rng
    sel = (sel_ref if sel_ref is not None else
           bm[bm.bimodal].sort_values("ashman_d", ascending=False).dof.tolist())
    idx = [names.index(n) for n in sel]
    Z = X[:, idx]
    Z = (Z - np.median(Z, 0)) / np.subtract(*np.percentile(Z, [75, 25], axis=0))
    u, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    pc1 = u[:, 0] * s[0] * np.sign(vt[0, 0])
    pst, _ = mixture_stats(pc1)
    return dict(
        n_bimodal_of_50=int(bm.bimodal.sum()),
        n_bending_dip_of_40=int(sum(dip_ratio(R[:, i]) < dmax for i in bend)),
        median_abs_ratio_bending=float(np.median(np.abs(R[:, bend]))),
        frac_out_of_range=float(np.mean(np.abs(R) > 1)),
        pc1_var_frac=float(s[0] ** 2 / np.sum(s ** 2)),
        pc1_ashman_d=pst["ashman_d"], pc1=pc1, bm=bm, sel=sel)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--miw", default="d14s-A_50_50_i_rbr_fsm_with22@20261203",
                    metavar="VARIANT@BUILD")
    ap.add_argument("--label", default="fixed_irls")
    args = ap.parse_args()
    variant, _, build = args.miw.partition("@")
    run = study_run("aos/rbr_dof_bimodality", args.label)

    d, _vb, _va, svd, _marks = miw.visit_state(variant, build)
    est = svd.estimator
    names = list(est.dof_labels()[0])
    rng = np.asarray(est.dof_ranges(), float)
    settings = (4.0, 3, 1.0)                     # kappa, power, penalty weight, as built
    kap, p, lam = settings
    cols = [f"dz_z{j}_c{k}" for k, j in svd.kj_grid]
    W = np.nan_to_num(d[cols].to_numpy(float))
    X_stored = np.column_stack([d[f"dof_{n}"].to_numpy(float) for n in names])
    noise = np.random.default_rng(3).normal(0, np.nanstd(d[cols].to_numpy(float), 0),
                                            W.shape)

    current, fixed = solvers()
    X_cur, info_cur = solve_all(est, W, settings, current)
    X_fix, info_fix = solve_all(est, W, settings, fixed)
    X_fix_noise, _ = solve_all(est, noise, settings, fixed)
    X_cur_noise, _ = solve_all(est, noise, settings, current)
    X_newton, ratio_newton = rbr_true_minimum(d, svd, settings)

    F = np.asarray(est.forward_operator(), float)
    sc = kap * rng
    f_cur = np.array([objective(F, sc, lam, p, w, x) for w, x in zip(W, X_cur)])
    f_fix = np.array([objective(F, sc, lam, p, w, x) for w, x in zip(W, X_fix)])
    f_new = np.array([objective(F, sc, lam, p, w, x) for w, x in zip(W, X_newton)])

    dmax = dip_threshold(len(X_stored))
    s_st = score(X_stored, rng, names, dmax)
    sel = s_st["sel"]
    s_fix = score(X_fix, rng, names, dmax, sel_ref=sel)
    s_fix_own = score(X_fix, rng, names, dmax)
    s_noise_cur = score(X_cur_noise, rng, names, dmax)
    s_noise_fix = score(X_fix_noise, rng, names, dmax)
    r_pc1 = float(np.corrcoef(s_st["pc1"], s_fix["pc1"])[0, 1])

    n = len(d)
    repro = float(np.max(np.abs(X_cur - X_stored) / rng))
    fix_vs_newton = np.max(np.abs(X_fix - X_newton) / rng, axis=1)
    shift = np.max(np.abs(X_fix - X_stored) / rng, axis=1)
    n_iter_fix = np.array([i["n_iter"] for i in info_fix])
    conv_fix = np.array([i["converged"] for i in info_fix])
    n_iter_cur = np.array([i["n_iter"] for i in info_cur])

    table = pd.DataFrame([
        dict(states="stored (as built)", **{k: v for k, v in s_st.items()
                                            if k not in ("pc1", "bm", "sel")}),
        dict(states="fixed IRLS", **{k: v for k, v in s_fix_own.items()
                                     if k not in ("pc1", "bm", "sel")}),
        dict(states="old-weight IRLS, pure-noise DZ", **{k: v for k, v in s_noise_cur.items()
                                                      if k not in ("pc1", "bm", "sel")}),
        dict(states="fixed IRLS, pure-noise DZ", **{k: v for k, v in s_noise_fix.items()
                                                    if k not in ("pc1", "bm", "sel")}),
    ])
    table.to_csv(run.path / "bimodality_summary.csv", index=False)
    s_st["bm"].merge(s_fix_own["bm"], on="dof", suffixes=("_stored", "_fixed")).to_csv(
        run.path / "bimodality_per_dof.csv", index=False)

    lines = [
        f"{variant}@{build}: {n} FAM triplets (count); RBR kappa {kap:g}, power {p}, "
        f"penalty weight {lam:g} (dimensionless), full-DoF solve, as built", "",
        "Solver checks",
        f"  old-weight IRLS re-run vs stored states: max |diff| / range {repro:.2g}",
        f"  old-weight IRLS objective over the Newton minimum: median "
        f"{np.median(f_cur / f_new):.4f}, max {np.max(f_cur / f_new):.4f}",
        f"  fixed IRLS objective over the Newton minimum: median "
        f"{np.median(f_fix / f_new):.6f}, max {np.max(f_fix / f_new):.6f}",
        f"  fixed IRLS vs Newton, max over DoF of |diff| / range: median "
        f"{np.median(fix_vs_newton):.2g}, max {np.max(fix_vs_newton):.2g}",
        f"  fixed IRLS: converged {int(conv_fix.sum())} of {n}; iterations median "
        f"{np.median(n_iter_fix):.0f}, max {n_iter_fix.max()} (old weight: median "
        f"{np.median(n_iter_cur):.0f}, max {n_iter_cur.max()})",
        f"  fixed vs stored, max over DoF of |diff| / range: median {np.median(shift):.3f},"
        f" 95th pct {np.percentile(shift, 95):.3f}, max {np.max(shift):.3f}", "",
        "Bimodality (this study's criteria; ratios are DoF over DoF range, dimensionless)",
    ]
    for _, r in table.iterrows():
        lines.append(
            f"  {r.states}: bimodal DoF {r.n_bimodal_of_50} of 50; bending DoF with a dip "
            f"{r.n_bending_dip_of_40} of 40; median |ratio| bending {r.median_abs_ratio_bending:.3f}; "
            f"out of range {r.frac_out_of_range:.3f} of (triplet, DoF); PC1 "
            f"{r.pc1_var_frac:.3f} of variance, Ashman D {r.pc1_ashman_d:.2f}")
    lines += ["",
              f"PC1 of the stored states' {len(sel)} bimodal DoF, recomputed on the fixed "
              f"states: {s_fix['pc1_var_frac']:.3f} of variance, Ashman D "
              f"{s_fix['pc1_ashman_d']:.2f}; Pearson r with the stored PC1 {r_pc1:.3f} "
              f"(n = {n})"]
    print("\n".join(lines))

    pdf_path = run.path / "fixed_irls.pdf"
    top = [nm for nm in sel if nm.startswith(("B1_", "B2_"))][:8]
    rows = {"stored (as built)": X_stored, "fixed IRLS": X_fix,
            "fixed IRLS, pure-noise DZ": X_fix_noise}
    with PdfPages(pdf_path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.96, "RBR DoF bimodality with the IRLS weight corrected: summary",
                 fontsize=13, va="top", weight="bold")
        fig.text(0.04, 0.91, "\n".join(lines), fontsize=8, va="top", family="monospace",
                 wrap=True)
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.96, "Next page: per-triplet DoF histograms", fontsize=13,
                 va="top", weight="bold")
        fig.text(0.04, 0.90, "\n".join([
            "Each panel is one bending DoF, in units of its range, clipped to +-1; one entry",
            "per FAM triplet. Columns: the eight DoF with the largest Ashman D among the",
            "stored states' bimodal DoF. Rows: the stored states (old-weight IRLS), the",
            "same triplets re-solved with the corrected weight, and the corrected solver on",
            "pure-noise DZ (Gaussian, each DZ term's standard deviation over triplets).",
            "If the two peaks at about +-0.5 of the range were an IRLS stopping artifact,",
            "the second row would lose them."]), fontsize=10, va="top")
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(len(rows), len(top), figsize=(18, 9), layout="constrained",
                                squeeze=False)
        bins = np.linspace(-1, 1, 41)
        for ax_row, (lab, Xt) in zip(axs, rows.items()):
            for ax, nm in zip(ax_row, top):
                i = names.index(nm)
                ax.hist(np.clip(Xt[:, i] / rng[i], -1, 1), bins=bins, color="0.4")
                ax.tick_params(labelsize=6)
                if lab == next(iter(rows)):
                    ax.set_title(nm, fontsize=9)
            ax_row[0].set_ylabel(f"{lab}\ntriplets (count)", fontsize=8)
        fig.supxlabel("DoF / DoF range (dimensionless), clipped to ±1")
        fig.suptitle("Histograms of per-triplet RBR DoF / range: stored IRLS, corrected IRLS, "
                     "and corrected IRLS on pure-noise DZ")
        pdf.savefig(fig)
        plt.close(fig)
    print(pdf_path)


if __name__ == "__main__":
    main()
