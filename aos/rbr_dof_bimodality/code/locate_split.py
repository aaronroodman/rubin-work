"""Where the two-valued RBR bending-mode DoF come from: nights, v-modes and the Trim.

For each MIW build, the per-visit solved state of every rotator bin (``dz_fits``), the
unconstrained v-mode amplitudes of the same DZ (the build's own SVD), and the Trim from
the value-added database. The high bending DoF (B1_3 to B1_20, B2_5 to B2_20) are put
in units of their allowed range, and their first principal component (PC1) splits the
visits into two groups with a two-component Gaussian mixture.

Each row is one FAM triplet. For an RBR build the objective is also solved to its
minimum by damped Newton, to test whether the stored (IRLS) state is a fitting artifact.

Pages: summary; per-night median of each high bending DoF over its range; PC1 by night;
how well each v-mode separates the two groups, before and after RBR; solved against
unconstrained v-mode amplitude, v-modes 31 and up (heat maps); group against ordinal
triplet number with the rotator angle and the Trim blocks; Trim of the 22-DoF set by
group; stored PC1 against PC1 at the minimum.

Writes ``locate_split.pdf``, ``night_medians.csv`` and ``trim_blocks.csv`` into the run
directory.

Usage::

    python aos/rbr_dof_bimodality/code/locate_split.py \\
        --miw d14s-RBR=d14s-A_50_50_i_rbr_fsm_with22@20261203 \\
        --miw d14s-50/34=d14s-A_50_34_i_fsm_sparse_with22@20261203 \\
        --miw d13s-RBR=d13s-A_50_50_i_rbr_fsm_sparse_no22@20261116
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402

import yaml  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import miw, value_added  # noqa: E402

# The 22-DoF set: 10 hexapod, B1_1..B1_7, B2_1..B2_5 (ts_ofc 50-DoF indices).
DOF22 = list(range(0, 17)) + list(range(30, 35))


def high_bending(names):
    """Indices of B1_3..B1_20 and B2_5..B2_20, the DoF that show the split."""
    return [i for i, n in enumerate(names)
            if (n.startswith("B1_") and int(n[3:]) >= 3)
            or (n.startswith("B2_") and int(n[3:]) >= 5)]


def analyse(variant, build, trim):
    """Per-visit state, PC1 and group label for one build."""
    d, v_ls, _v_after, svd, marks = miw.visit_state(variant, build)
    names, _ = svd.estimator.dof_labels()
    rng = np.asarray(svd.estimator.dof_ranges(), float)
    dof = np.column_stack([d[f"dof_{n}"].to_numpy(float) for n in names])
    w = np.asarray(svd.normalization_weights, float)
    v_state = (dof / w) @ np.asarray(svd.V, float)[:, :svd.n_keep_eff]
    hi = high_bending(names)
    settings = rbr_settings(variant)
    dof_min = ratio = None
    if settings is not None:
        dof_min, ratio = rbr_true_minimum(d, svd, settings)
    r = dof[:, hi] / rng[hi]
    u, s, _ = np.linalg.svd(r - r.mean(0), full_matrices=False)
    pc1 = u[:, 0] * s[0]
    if np.corrcoef(pc1, r[:, 0])[0, 1] < 0:        # fix PC1's sign: B1_3 positive
        pc1 = -pc1
    gm = GaussianMixture(2, random_state=0).fit(pc1[:, None])
    group = gm.predict(pc1[:, None])
    if pc1[group == 0].mean() > pc1[group == 1].mean():
        group = 1 - group
    pc1_min = None
    if dof_min is not None:
        rm = dof_min[:, hi] / rng[hi]
        um, sm, _ = np.linalg.svd(rm - rm.mean(0), full_matrices=False)
        pc1_min = um[:, 0] * sm[0]
        pc1_min *= np.sign(np.corrcoef(pc1_min, pc1)[0, 1])
    m = d[["day_obs", "seq_num", "rotator_angle"]].assign(pc1=pc1, group=group).merge(
        trim.rename(columns={f"dof{i}": f"trim_{n}" for i, n in enumerate(names)}),
        on=["day_obs", "seq_num"], how="left")
    m["block"] = trim_blocks(m, names)
    return dict(d=d, names=names, rng=rng, dof=dof, hi=hi, pc1=pc1, group=group,
                marks=marks, dof_min=dof_min, ratio=ratio, pc1_min=pc1_min,
                v_ls=v_ls[:, :svd.n_keep_eff], v_state=v_state,
                sigma=np.asarray(svd.Sigma, float)[:svd.n_keep_eff],
                pc1_frac=float(s[0] ** 2 / (s ** 2).sum()), m=m)


def rbr_settings(variant):
    """(kappa, power, penalty_weight) of an RBR build, or None for a non-RBR build."""
    b = (yaml.safe_load(miw.variant_config(variant)["text"])[0].get("build") or {})
    if not b.get("range_bounded_recovery"):
        return None
    return float(b["rbr_kappa"]), int(b["rbr_power"]), float(b["rbr_penalty_weight"])


def rbr_true_minimum(d, svd, settings):
    """Each triplet's full-DoF RBR objective solved to its minimum by damped Newton.

    The objective ``||w - F d||^2 + lambda * sum (|d_j| / (kappa r_j))^(2p)`` is the one
    `lsst.ts.ofc.range_bounded_recovery.invert_range_penalty` minimizes with
    ``forward_operator``; it is convex and smooth, so Newton with the exact Hessian and a
    backtracking line search reaches its unique minimum. Started from the stored state.

    Returns
    -------
    dof_min : `numpy.ndarray`, shape (n_rows, n_dof)
        DoF at the minimum, µm or deg.
    ratio : `numpy.ndarray`, shape (n_rows,)
        Objective at the stored (IRLS) state over the objective at the minimum,
        dimensionless.
    """
    kap, p, lam = settings
    est = svd.estimator
    names, _ = est.dof_labels()
    sc = kap * np.asarray(est.dof_ranges(), float)
    F = np.asarray(est.forward_operator(), float)
    FtF = 2 * F.T @ F
    W = np.nan_to_num(np.column_stack([d[f"dz_z{j}_c{k}"].to_numpy(float)
                                       for k, j in svd.kj_grid]))
    D = np.column_stack([d[f"dof_{n}"].to_numpy(float) for n in names])

    def obj(x, w):
        r, t = w - F @ x, x / sc
        return (r @ r + lam * np.sum(t ** (2 * p)),
                -2 * F.T @ r + lam * 2 * p * t ** (2 * p - 1) / sc)

    out, ratio = np.empty_like(D), np.empty(len(D))
    for i, (w, x) in enumerate(zip(W, D)):
        f0 = f = obj(x, w)[0]
        g = obj(x, w)[1]
        for _ in range(300):
            t = x / sc
            H = FtF + np.diag(lam * 2 * p * (2 * p - 1) * t ** (2 * p - 2) / sc ** 2)
            step, a = np.linalg.solve(H, g), 1.0
            while True:
                fn, gn = obj(x - a * step, w)
                if fn <= f - 1e-4 * a * (g @ step) or a < 1e-12:
                    break
                a *= 0.5
            x, f, g = x - a * step, fn, gn
            if a * np.sqrt(step @ step) < 1e-13 * (1 + np.sqrt(x @ x)):
                break
        out[i], ratio[i] = x, f0 / f
    return out, ratio


def trim_blocks(m, names):
    """Label runs of consecutive triplets (time order, one night) with unchanged Trim."""
    t = m.sort_values(["day_obs", "seq_num"])
    cols = [f"trim_{n}" for n in names]
    x = t[cols].to_numpy(float)
    new = np.r_[True, (np.nanmax(np.abs(np.diff(x, axis=0)), axis=1) > 0)
                | (t.day_obs.values[1:] != t.day_obs.values[:-1])]
    return pd.Series(np.cumsum(new), index=t.index).reindex(m.index)


def separation(v, group):
    """(mean of group 1 - mean of group 0) / sd, per v-mode; dimensionless."""
    return (v[group == 1].mean(0) - v[group == 0].mean(0)) / v.std(0)


def bimodality_coefficient(x):
    """Sarle's (skew^2 + 1) / kurtosis; above 5/9 suggests two modes. Dimensionless."""
    z = (x - x.mean()) / x.std()
    return float((np.mean(z ** 3) ** 2 + 1) / np.mean(z ** 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--miw", action="append", required=True, metavar="LABEL=VARIANT@BUILD")
    ap.add_argument("--label", default="locate_split")
    args = ap.parse_args()
    run = study_run("aos/rbr_dof_bimodality", args.label)

    cases = {}
    for spec in args.miw:
        lab, _, vb = spec.partition("=")
        cases[lab] = vb.partition("@")[::2]
    trim = value_added.visits((20260301, 20260430), columns=[f"dof{i}" for i in range(50)])
    res = {}
    for lab, (v, b) in cases.items():
        res[lab] = analyse(v, b, trim)
    names = next(iter(res.values()))["names"]
    blocks = []
    for lab, r in res.items():
        g = r["m"].groupby("block")
        blocks.append(pd.DataFrame(dict(miw=lab, day_obs=g.day_obs.first(),
                                        seq_min=g.seq_num.min(), seq_max=g.seq_num.max(),
                                        n_triplets=g.size(), n_group1=g.group.sum(),
                                        rotator_mean_deg=g.rotator_angle.mean())))
    blocks = pd.concat(blocks).reset_index()
    blocks.to_csv(run.path / "trim_blocks.csv", index=False)

    rows = []
    for lab, r in res.items():
        dd = pd.DataFrame(r["dof"][:, r["hi"]] / r["rng"][r["hi"]],
                          columns=[names[i] for i in r["hi"]]).assign(day_obs=r["d"].day_obs)
        med = dd.groupby("day_obs").median()
        for night, row in med.iterrows():
            rows.append(dict(miw=lab, day_obs=night, **row.to_dict()))
    nm = pd.DataFrame(rows)
    nm.to_csv(run.path / "night_medians.csv", index=False)

    pdf_path = run.path / "locate_split.pdf"
    with PdfPages(pdf_path) as pdf:
        # summary
        fig = plt.figure(figsize=(11, 8.5))
        lines = ["Two-valued high bending-mode DoF (B1_3..B1_20, B2_5..B2_20)", ""]
        for lab, r in res.items():
            ct = pd.crosstab(r["d"].day_obs, r["group"])
            bc = bimodality_coefficient(r["pc1"])
            lines.append(f"{lab}: {len(r['pc1'])} visits; PC1 of DoF/range carries "
                         f"{r['pc1_frac']:.3f} of the variance (dimensionless); "
                         f"bimodality coefficient of PC1 {bc:.2f} (dimensionless; >0.56 "
                         f"suggests two modes)")
            for night, c in ct.iterrows():
                lines.append(f"    {night}: group 0 {c.get(0, 0):3d}, group 1 {c.get(1, 0):3d} "
                             "visits")
            bl = blocks[blocks.miw == lab]
            pure = ((bl.n_group1 == 0) | (bl.n_group1 == bl.n_triplets)).sum()
            lines.append(f"    Trim blocks (runs of triplets with unchanged Trim): {len(bl)}; "
                         f"all one group: {pure}; median triplets per block "
                         f"{bl.n_triplets.median():.0f}")
            if r["dof_min"] is not None:
                dm = np.abs(r["dof_min"] - r["dof"])[:, r["hi"]] / r["rng"][r["hi"]]
                lines.append(f"    RBR solved to its minimum (damped Newton): objective at the "
                             f"stored state over the minimum, median {np.median(r['ratio']):.4f}, "
                             f"max {r['ratio'].max():.4f} (dimensionless)")
                lines.append(f"      |stored - minimum| DoF / range, high modes: median "
                             f"{np.median(dm):.3f}, 95th pct {np.percentile(dm, 95):.3f}; "
                             f"PC1 at the minimum: bimodality coefficient "
                             f"{bimodality_coefficient(r['pc1_min']):.2f}, Pearson r with the "
                             f"stored PC1 {np.corrcoef(r['pc1'], r['pc1_min'])[0, 1]:.3f}")
            lines.append("")
        fig.text(0.04, 0.96, "\n".join(lines), va="top", family="monospace", fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)

        # per-night medians, DoF over range
        for lab in res:
            sub = nm[nm.miw == lab].set_index("day_obs").drop(columns="miw")
            fig, ax = plt.subplots(figsize=(14, 5), layout="constrained")
            im = ax.imshow(sub.to_numpy(float), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_yticks(range(len(sub)), sub.index)
            ax.set_xticks(range(sub.shape[1]), sub.columns, rotation=90, fontsize=7)
            fig.colorbar(im, ax=ax, label="per-night median of DoF / DoF range "
                         "(dimensionless)")
            ax.set_title(f"{lab}: per-night median of each high bending DoF over its range")
            pdf.savefig(fig)
            plt.close(fig)

        # PC1 per visit, by night
        fig, axs = plt.subplots(len(res), 1, figsize=(11, 2.8 * len(res)),
                                layout="constrained", squeeze=False)
        allp = np.concatenate([r["pc1"] for r in res.values()])
        lim = np.percentile(allp, [1, 99])
        for ax, (lab, r) in zip(axs[:, 0], res.items()):
            d = r["d"].assign(pc1=r["pc1"], group=r["group"]).sort_values(["day_obs", "seq_num"])
            x = np.arange(len(d))
            for g, col in ((0, "C0"), (1, "C3")):
                k = d.group.to_numpy() == g
                ax.plot(x[k], np.clip(d.pc1.to_numpy()[k], *lim), ".", ms=3, color=col,
                        label=f"group {g}")
            for i in np.flatnonzero(np.r_[True, d.day_obs.values[1:] != d.day_obs.values[:-1]]):
                ax.axvline(i - 0.5, color="0.4", lw=0.5)
                ax.text(i, 1.0, str(d.day_obs.iloc[i]), transform=ax.get_xaxis_transform(),
                        fontsize=6, va="bottom")
            ax.set_ylim(lim)
            ax.set_ylabel("PC1 of DoF / range\n(dimensionless)", fontsize=8)
            ax.set_title(lab, loc="left", fontsize=9, pad=10)
            ax.legend(fontsize=7, markerscale=3)
        axs[-1, 0].set_xlabel("ordinal visit (night, then seq_num)")
        pdf.savefig(fig)
        plt.close(fig)

        # separation of the groups by v-mode, before (unconstrained) and after (solved state)
        fig, axs = plt.subplots(len(res), 1, figsize=(14, 3 * len(res)),
                                layout="constrained", squeeze=False)
        for ax, (lab, r) in zip(axs[:, 0], res.items()):
            k = np.arange(1, r["v_ls"].shape[1] + 1)
            ax.bar(k - 0.2, separation(r["v_ls"], r["group"]), 0.4,
                   label="unconstrained fit of the DZ")
            ax.bar(k + 0.2, separation(r["v_state"], r["group"]), 0.4, color="C3",
                   label="solved state")
            ax.axhline(0, color="k", lw=0.5)
            ax.set_ylabel("(group 1 - group 0) mean / sd\n(dimensionless)", fontsize=8)
            ax.set_title(lab, loc="left", fontsize=9)
            ax.legend(fontsize=7)
        axs[-1, 0].set_xlabel("v-mode")
        fig.suptitle("Which v-modes separate the two groups")
        pdf.savefig(fig)
        plt.close(fig)

        # solved against unconstrained amplitude, weak modes, heat maps
        for lab, r in res.items():
            ks = [k for k in range(30, r["v_ls"].shape[1])]
            if not ks:
                continue
            ncol = 5
            nrow = -(-len(ks) // ncol)
            fig, axs = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 3 * nrow),
                                    layout="constrained", squeeze=False)
            for ax in axs.ravel()[len(ks):]:
                ax.set_visible(False)
            for ax, k in zip(axs.ravel(), ks):
                x, y = r["v_ls"][:, k], r["v_state"][:, k]
                xl, yl = np.percentile(x, [1, 99]), np.percentile(y, [1, 99])
                ax.hist2d(np.clip(x, *xl), np.clip(y, *yl), bins=25, range=[xl, yl],
                          norm=LogNorm(), cmap="viridis")
                ax.set_title(f"v{k + 1}, sigma {r['sigma'][k]:.4f}; BC {bimodality_coefficient(y):.2f}",
                             fontsize=8)
                ax.tick_params(labelsize=6)
            fig.supxlabel("unconstrained v-mode amplitude [normalized DoF units]")
            fig.supylabel("solved-state v-mode amplitude [normalized DoF units]")
            fig.suptitle(f"{lab}: solved against unconstrained amplitude, v-modes 31 and up "
                         "(BC = bimodality coefficient of the solved amplitude, dimensionless)")
            pdf.savefig(fig)
            plt.close(fig)

        # group against ordinal triplet number, rotator-bin order, rotator angle shown
        for lab, r in res.items():
            m = r["m"]
            fig, (ax, ax2) = plt.subplots(2, 1, figsize=(14, 6.5), sharex=True,
                                          layout="constrained", height_ratios=[2, 1])
            x = np.arange(len(m))
            lim = np.percentile(m.pc1, [1, 99])
            for g, col in ((0, "C0"), (1, "C3")):
                k = m.group.to_numpy() == g
                ax.plot(x[k], np.clip(m.pc1.to_numpy()[k], *lim), ".", ms=4, color=col,
                        label=f"group {g}: {k.sum()} triplets")
            ax2.plot(x, m.rotator_angle, ".", ms=2, color="k")
            newblk = np.flatnonzero(np.r_[True, m.block.values[1:] != m.block.values[:-1]])
            for i in newblk:
                for a_ in (ax, ax2):
                    a_.axvline(i - 0.5, color="0.75", lw=0.4, ls=":")
            for i, rot in r["marks"]:
                for a_ in (ax, ax2):
                    a_.axvline(i - 0.5, color="0.3", lw=0.8)
                ax.text(i, 1.0, f"rot {rot:+.0f}°", transform=ax.get_xaxis_transform(),
                        fontsize=6, va="bottom")
            ax.set_ylim(lim)
            ax.set_ylabel("PC1 of high bending DoF / range\n(dimensionless)")
            ax.legend(fontsize=7, markerscale=2)
            ax2.set_ylabel("camera rotator angle [deg]")
            ax2.set_xlabel("ordinal FAM triplet number (rotator-bin order, then time); solid "
                           "lines: rotator bins, dotted: Trim blocks")
            fig.suptitle(f"{lab}: group of each FAM triplet")
            pdf.savefig(fig)
            plt.close(fig)

        # Trim of the 22-DoF set, group 0 against group 1
        for lab, r in res.items():
            m = r["m"]
            fig, axs = plt.subplots(4, 6, figsize=(17, 10), layout="constrained")
            for ax in axs.ravel()[len(DOF22):]:
                ax.set_visible(False)
            for ax, i in zip(axs.ravel(), DOF22):
                n = names[i]
                x = m[f"trim_{n}"].to_numpy(float)
                f = np.isfinite(x)
                lo, hi_ = np.percentile(x[f], [0.5, 99.5]) if f.any() else (-1, 1)
                if hi_ <= lo:
                    lo, hi_ = lo - 1, hi_ + 1
                bins = np.linspace(lo, hi_, 31)
                for g, col in ((0, "C0"), (1, "C3")):
                    k = f & (m.group.to_numpy() == g)
                    ax.hist(np.clip(x[k], lo, hi_), bins=bins, histtype="step", color=col,
                            lw=1.2, label=f"group {g}")
                unit = "deg" if n.endswith(("_rx", "_ry")) else "µm"
                ax.set_title(f"Trim {n} [{unit}]", fontsize=8)
                ax.tick_params(labelsize=6)
            axs[0, 0].set_ylabel("FAM triplets")
            axs[0, 0].legend(fontsize=7)
            fig.suptitle(f"{lab}: Trim of the 22-DoF set by group. Trim is constant within a "
                         "FAM block of 8 to 12 triplets, so the counts move block by block")
            pdf.savefig(fig)
            plt.close(fig)

        # stored (IRLS) PC1 against PC1 at the true minimum
        for lab, r in res.items():
            if r["pc1_min"] is None:
                continue
            fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
            ax.plot(r["pc1"], r["pc1_min"], ".", ms=4)
            ax.set_xlabel("PC1, stored RBR state (dimensionless)")
            ax.set_ylabel("PC1, RBR objective at its minimum (dimensionless)")
            ax.set_aspect("equal")
            ax.set_title(f"{lab}: the two levels survive at the minimum")
            pdf.savefig(fig)
            plt.close(fig)
    print(pdf_path)


if __name__ == "__main__":
    main()
