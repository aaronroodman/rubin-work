"""Where the two-valued RBR bending-mode DoF come from: nights, v-modes and the Trim.

For each MIW build, the per-visit solved state of every rotator bin (``dz_fits``), the
unconstrained v-mode amplitudes of the same DZ (the build's own SVD), and the Trim from
the value-added database. The high bending DoF (B1_3 to B1_20, B2_5 to B2_20) are put
in units of their allowed range, and their first principal component (PC1) splits the
visits into two groups with a two-component Gaussian mixture.

Pages: summary; per-night median of each high bending DoF over its range; PC1 by night
and visit; RBR against unconstrained v-mode amplitude per mode (heat maps); how well each
v-mode separates the two groups, before and after RBR; PC1 against the Trim.

Writes ``locate_split.pdf`` and ``night_medians.csv`` into the run directory.

Usage::

    python aos/rbr_dof_bimodality/code/locate_split.py \\
        --miw d14s-RBR=d14s-A_50_50_i_rbr_fsm_with22@20261203 \\
        --miw d14s-50/34=d14s-A_50_34_i_fsm_sparse_with22@20261203 \\
        --miw d13s-RBR=d13s-A_50_50_i_rbr_fsm_sparse_no22@20261116
"""

import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
import yaml  # noqa: E402
from astropy.table import Table  # noqa: E402
from lsst.ts.intrinsic.wavefront import ofc_svd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import catalog, value_added  # noqa: E402

TRIM_DOFS = ["B1_3", "B1_6", "B1_7", "B2_5", "M2_dz", "Cam_dz"]


def ofc_config_dir(variant, build):
    """The OFC config (fitted S-matrix) the build used, from its rot_-3_3 build log."""
    log = catalog.path("miw", variant, build) / "_work" / "logs" / "build_rot_-3_3.log"
    m = re.search(r"OFC config: (\S+)", log.read_text())
    return None if m is None or m.group(1) == "ts_config_mttcs" else m.group(1)


def load_case(variant, build):
    """Per-visit rows of all bins in plotting order, the SVD, and per-bin markers."""
    base = catalog.path("miw", variant, build)
    vis = pd.read_parquet(base / "fits.parquet", columns=["day_obs", "seq_num",
                                                          "rotator_angle"])
    parts = []
    for p in (base / "build").glob("rot_*/dz_fits.parquet"):
        d = pd.read_parquet(p).merge(vis, on=["day_obs", "seq_num"], how="left")
        parts.append(d.assign(rot_bin=p.parent.name,
                              rot_mean=d.rotator_angle.mean()))
    d = (pd.concat(parts, ignore_index=True)
         .sort_values(["rot_mean", "day_obs", "seq_num"], ignore_index=True))

    cfg = yaml.safe_load((base / "build" / "rot_-3_3" / "mi_config.yaml").read_text())
    b = cfg["build"]
    js = sorted({int(m.group(1)) for c in d.columns
                 if (m := re.fullmatch(r"dz_z(\d+)_c1", c))})
    svd = ofc_svd.build_ofc_svd(js, b.get("k_min", 1), b.get("k_max", 6), cfg["n_keep"],
                                n_dof=cfg["n_dof"],
                                ofc_normalization_yaml=b.get("ofc_normalization_yaml"),
                                ofc_config_dir=ofc_config_dir(variant, build))
    t = Table.from_pandas(d)
    v_before = ofc_svd.project_dz_table(t, "dz", svd)[0]
    v_after = ofc_svd.project_dz_table(t, "dz_resid", svd)[0]
    stored = d[[f"vmode_{i + 1}" for i in range(v_before.shape[1])]].to_numpy(float)
    dev = np.nanmax(np.abs(v_before - stored))
    print(f"{variant}@{build}: {len(d)} visits, n_keep {svd.n_keep_eff}, "
          f"max |recomputed - stored v-mode| = {dev:.2e}")
    edges = np.flatnonzero(np.r_[True, d.rot_bin.values[1:] != d.rot_bin.values[:-1]])
    marks = [(i, d.rot_mean.iloc[i]) for i in edges]
    return d, v_before, v_after, svd, marks


def high_bending(names):
    """Indices of B1_3..B1_20 and B2_5..B2_20, the DoF that show the split."""
    return [i for i, n in enumerate(names)
            if (n.startswith("B1_") and int(n[3:]) >= 3)
            or (n.startswith("B2_") and int(n[3:]) >= 5)]


def analyse(variant, build, trim):
    """Per-visit state, PC1 and group label for one build."""
    d, v_ls, _v_after, svd, _marks = load_case(variant, build)
    names, _ = svd.estimator.dof_labels()
    rng = np.asarray(svd.estimator.dof_ranges(), float)
    dof = np.column_stack([d[f"dof_{n}"].to_numpy(float) for n in names])
    w = np.asarray(svd.normalization_weights, float)
    v_state = (dof / w) @ np.asarray(svd.V, float)[:, :svd.n_keep_eff]
    hi = high_bending(names)
    r = dof[:, hi] / rng[hi]
    u, s, _ = np.linalg.svd(r - r.mean(0), full_matrices=False)
    pc1 = u[:, 0] * s[0]
    if np.corrcoef(pc1, r[:, 0])[0, 1] < 0:        # fix PC1's sign: B1_3 positive
        pc1 = -pc1
    gm = GaussianMixture(2, random_state=0).fit(pc1[:, None])
    group = gm.predict(pc1[:, None])
    if pc1[group == 0].mean() > pc1[group == 1].mean():
        group = 1 - group
    m = d[["day_obs", "seq_num"]].assign(pc1=pc1, group=group).merge(
        trim, on=["day_obs", "seq_num"], how="left")
    return dict(d=d, names=names, rng=rng, dof=dof, hi=hi, pc1=pc1, group=group,
                v_ls=v_ls[:, :svd.n_keep_eff], v_state=v_state,
                sigma=np.asarray(svd.Sigma, float)[:svd.n_keep_eff],
                pc1_frac=float(s[0] ** 2 / (s ** 2).sum()), m=m)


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
    for r in res.values():
        r["m"] = r["m"].rename(columns={f"dof{i}": f"trim_{n}" for i, n in enumerate(names)})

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
            ok = r["m"][[f"trim_{n}" for n in TRIM_DOFS]].std() > 0
            for n in [n for n, k in zip(TRIM_DOFS, ok) if k]:
                x = r["m"][f"trim_{n}"].to_numpy(float)
                f = np.isfinite(x)
                lines.append(f"    PC1 vs Trim {n}: Pearson r {pearsonr(r['pc1'][f], x[f])[0]:+.2f}"
                             f", Spearman rho {spearmanr(r['pc1'][f], x[f])[0]:+.2f}, "
                             f"n {f.sum()}")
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

        # PC1 against Trim
        for lab, r in res.items():
            ok = [n for n in TRIM_DOFS if r["m"][f"trim_{n}"].std() > 0]
            fig, axs = plt.subplots(1, len(ok), figsize=(3.4 * len(ok), 3.4),
                                    layout="constrained", squeeze=False)
            for ax, n in zip(axs[0], ok):
                for night, g in r["m"].groupby("day_obs"):
                    ax.plot(g[f"trim_{n}"], g.pc1, ".", ms=3, label=str(night))
                ax.set_xlabel(f"Trim {n} [{'deg' if n.endswith(('rx', 'ry')) else 'µm'}]",
                              fontsize=8)
                ax.tick_params(labelsize=6)
            axs[0, 0].set_ylabel("PC1 of DoF / range (dimensionless)")
            axs[0, -1].legend(fontsize=6, markerscale=3)
            fig.suptitle(f"{lab}: PC1 against the Trim, coloured by night")
            pdf.savefig(fig)
            plt.close(fig)
    print(pdf_path)


if __name__ == "__main__":
    main()
