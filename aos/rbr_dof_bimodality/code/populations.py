"""Two populations in the 50/50 RBR optical state: which DoF are bimodal, and who is in each.

One MIW build (the d14s 50/50 RBR by default); each row is one FAM triplet's solved state
from its rotator bin's ``dz_fits``. Steps, one or more PDF pages each:

1. Histograms of all 50 DoF, 1-99 percentile ranges, DoF range dashed.
2. Per DoF, a one- and a two-component Gaussian mixture on the values inside the 1-99
   percentiles. Ashman's D = |mu1 - mu2| / sqrt((s1^2 + s2^2) / 2) and
   dBIC = BIC(1) - BIC(2), both dimensionless, plus a kernel-density dip ratio (valley over
   the smaller peak). A DoF is bimodal when D > 2, dBIC > 10, the smaller component holds
   at least 15 % of the triplets, and the dip ratio is below what a flat (uniform) sample
   of the same size reaches 1 % of the time: D and dBIC alone pass a flat top.
3. Spearman correlation matrix of the bimodal DoF; pair scatter plots of the top 8 by D.
4. PCA of the bimodal DoF, each standardized by median and interquartile range: explained
   variance, PC1 and PC2 loadings, PC1 against PC2, PC1 histogram.
5. Two populations from a two-component mixture on PC1; the 50 histograms again, by
   population; agreement of each DoF's own mixture label with the population.
6. Population against night and FAM Trim block (table), and against per-triplet
   metadata from the FAM visits table.
7. Mechanism: the RBR objective solved to its minimum (damped Newton) on the real DZ with
   penalty power p = 3 (as built), 2 and 1, and on pure-noise DZ (Gaussian, each DZ term's
   spread matched to the data) with p = 3; histograms of the most bimodal DoF for each.

Writes ``populations.pdf``, ``bimodality.csv`` and ``triplets.csv`` into the run directory.

Usage::

    python aos/rbr_dof_bimodality/code/populations.py \\
        --miw d14s-A_50_50_i_rbr_fsm_with22@20261203 --fam-build 20261203
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.stats import gaussian_kde, spearmanr  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402

from locate_split import rbr_true_minimum, trim_blocks  # noqa: E402  (this study's code/)
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import catalog, miw, value_added  # noqa: E402

D_MIN, DBIC_MIN, W_MIN = 2.0, 10.0, 0.15
N_PAIRS = 8
META = ["alt", "az", "rotator_angle", "hour", "n_donuts", "n_detectors_with_min_donuts",
        "median_blur_arcsec", "median_blur_intra_arcsec", "median_blur_extra_arcsec"]
META_UNITS = dict(alt="deg", az="deg", rotator_angle="deg", hour="h since 18 UTC",
                  n_donuts="count", n_detectors_with_min_donuts="count",
                  median_blur_arcsec="arcsec", median_blur_intra_arcsec="arcsec",
                  median_blur_extra_arcsec="arcsec")
POP_COLORS = ("C0", "C3")


def unit(name):
    """Hexapod tilts are deg; hexapod pistons, decenters and bending modes µm."""
    return "deg" if name.endswith(("_rx", "_ry")) else "µm"


def dip_ratio(x):
    """Kernel-density valley between the two highest peaks over the smaller peak.

    1 means no dip (one peak, or a flat top); 0 means fully separated. Dimensionless.
    Evaluated on the values inside the 1-99 percentiles, Scott's bandwidth.
    """
    lo, hi = np.percentile(x, [1, 99])
    v = x[(x >= lo) & (x <= hi)]
    if np.ptp(v) == 0:
        return 1.0
    grid = np.linspace(lo, hi, 400)
    f = gaussian_kde(v)(grid)
    peaks = np.flatnonzero((f[1:-1] > f[:-2]) & (f[1:-1] >= f[2:])) + 1
    if len(peaks) < 2:
        return 1.0
    a, b = sorted(peaks[np.argsort(f[peaks])[-2:]])
    return float(f[a:b + 1].min() / min(f[a], f[b]))


def dip_threshold(n, n_sim=2000, quantile=0.01, seed=0):
    """Dip ratio a flat (uniform) sample of size n falls below with probability quantile."""
    r = np.random.default_rng(seed)
    return float(np.quantile([dip_ratio(r.uniform(-1, 1, n)) for _ in range(n_sim)], quantile))


def mixture_stats(x):
    """Ashman's D, dBIC, smaller weight, and labels for one DoF (dimensionless)."""
    lo, hi = np.percentile(x, [1, 99])
    keep = (x >= lo) & (x <= hi)
    z = ((x - np.median(x)) / (np.subtract(*np.percentile(x, [75, 25])) or 1.0))[:, None]
    g1 = GaussianMixture(1, random_state=0).fit(z[keep])
    g2 = GaussianMixture(2, n_init=5, random_state=0).fit(z[keep])
    mu, sd = g2.means_.ravel(), np.sqrt(g2.covariances_.ravel())
    d = abs(mu[0] - mu[1]) / np.sqrt((sd[0] ** 2 + sd[1] ** 2) / 2)
    labels = g2.predict(z)
    if mu[0] > mu[1]:
        labels = 1 - labels
    return dict(ashman_d=float(d), dbic=float(g1.bic(z[keep]) - g2.bic(z[keep])),
                w_min=float(g2.weights_.min()), dip=dip_ratio(x)), labels


def hist_pages(pdf, X, names, rng, title, pop=None):
    """Two 5x5 pages of DoF histograms, 1-99 percentile ranges; by population if given."""
    for page in range(2):
        fig, axs = plt.subplots(5, 5, figsize=(17, 13), layout="constrained")
        for ax, i in zip(axs.ravel(), range(25 * page, 25 * page + 25)):
            x = X[:, i]
            lo, hi = np.percentile(x, [1, 99])
            bins = np.linspace(lo, hi, 31)
            if pop is None:
                ax.hist(np.clip(x, lo, hi), bins=bins, color="0.4")
            else:
                for k, col in enumerate(POP_COLORS):
                    ax.hist(np.clip(x[pop == k], lo, hi), bins=bins, histtype="step",
                            color=col, lw=1.3, label=f"population {'AB'[k]}")
            for r in (-rng[i], rng[i]):
                if lo <= r <= hi:
                    ax.axvline(r, color="k", ls="--", lw=0.7)
            ax.set_title(f"{names[i]} [{unit(names[i])}]", fontsize=9)
            ax.tick_params(labelsize=6)
        axs[0, 0].set_ylabel("FAM triplets", fontsize=8)
        if pop is not None:
            axs[0, 0].legend(fontsize=7)
        fig.suptitle(f"{title} ({page + 1} of 2). Range: 1-99 percentiles, outside values "
                     "in the edge bins; dashed: ± DoF range")
        pdf.savefig(fig)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--miw", default="d14s-A_50_50_i_rbr_fsm_with22@20261203",
                    metavar="VARIANT@BUILD")
    ap.add_argument("--fam-build", default="20261203")
    ap.add_argument("--label", default="populations")
    args = ap.parse_args()
    variant, _, build = args.miw.partition("@")
    run = study_run("aos/rbr_dof_bimodality", args.label)

    d, _vb, _va, svd, marks = miw.visit_state(variant, build)
    names, _ = svd.estimator.dof_labels()
    names = list(names)
    rng = np.asarray(svd.estimator.dof_ranges(), float)
    X = np.column_stack([d[f"dof_{n}"].to_numpy(float) for n in names])

    # 2. bimodality per DoF
    stats, labels = [], {}
    for i, n in enumerate(names):
        st, labels[n] = mixture_stats(X[:, i])
        stats.append(dict(dof=n, **st))
    bm = pd.DataFrame(stats)
    dip_max = dip_threshold(len(X))
    loose = (bm.ashman_d > D_MIN) & (bm.dbic > DBIC_MIN) & (bm.w_min >= W_MIN)
    bm["bimodal"] = loose & (bm.dip < dip_max)
    sel = bm[bm.bimodal].sort_values("ashman_d", ascending=False).dof.tolist()
    sel_idx = [names.index(n) for n in sel]

    # 4. PCA of the bimodal DoF, robust-standardized
    Z = X[:, sel_idx]
    Z = (Z - np.median(Z, 0)) / np.subtract(*np.percentile(Z, [75, 25], axis=0))
    Zc = Z - Z.mean(0)
    u, s, vt = np.linalg.svd(Zc, full_matrices=False)
    evr = s ** 2 / (s ** 2).sum()
    if vt[0, 0] < 0:                              # PC1 loads the top-D DoF positively
        u[:, 0], vt[0] = -u[:, 0], -vt[0]
    if vt[1, 0] < 0:
        u[:, 1], vt[1] = -u[:, 1], -vt[1]
    pc = u[:, :2] * s[:2]

    # 5. populations from PC1
    pst, pop = mixture_stats(pc[:, 0])
    agree = {n: max(np.mean(labels[n] == pop), np.mean(labels[n] != pop)) for n in sel}
    bm["agree_with_population"] = bm.dof.map(agree)
    bm.to_csv(run.path / "bimodality.csv", index=False)

    # 6. metadata, nights and Trim blocks
    fam = pd.read_parquet(catalog.path("fam_tables", "d14-sparse", args.fam_build)
                          / "visits.parquet")
    fam["hour"] = (fam.mjd - np.floor(fam.mjd - 0.75) - 0.75) * 24.0
    trim = value_added.visits((int(d.day_obs.min()), int(d.day_obs.max())),
                              columns=[f"dof{i}" for i in range(50)])
    trim = trim.rename(columns={f"dof{i}": f"trim_{n}" for i, n in enumerate(names)})
    t = (d[["day_obs", "seq_num", "rot_bin"]].assign(pc1=pc[:, 0], pc2=pc[:, 1], pop=pop)
         .merge(fam[["day_obs", "seq_num"] + META], on=["day_obs", "seq_num"], how="left")
         .merge(trim, on=["day_obs", "seq_num"], how="left"))
    t["block"] = trim_blocks(t, names)
    t.drop(columns=[c for c in t.columns if c.startswith("trim_")]).to_csv(
        run.path / "triplets.csv", index=False)
    g = t.groupby("block")
    blocks = pd.DataFrame(dict(day_obs=g.day_obs.first(), seq_min=g.seq_num.min(),
                               seq_max=g.seq_num.max(), n=g.size(), n_B=g["pop"].sum(),
                               rot=g.rotator_angle.mean(), alt=g.alt.mean()))

    pdf_path = run.path / "populations.pdf"
    with PdfPages(pdf_path) as pdf:
        # summary
        fig = plt.figure(figsize=(11, 8.5))
        pure = ((blocks.n_B == 0) | (blocks.n_B == blocks.n)).sum()
        lines = [f"{variant}@{build}: {len(d)} FAM triplets, one solved state each", "",
                 f"Bimodal DoF (Ashman D > {D_MIN:g}, dBIC > {DBIC_MIN:g}, smaller "
                 f"component >= {W_MIN:.0%}, dip ratio < {dip_max:.3f}): {len(sel)} of 50",
                 f"  dip-ratio cut: 1st percentile of 2000 uniform samples of {len(X)}; "
                 f"without it {int(loose.sum())} pass (a flat top fits two Gaussians)",
                 "  " + ", ".join(sel), "",
                 f"PCA of those {len(sel)} DoF (median/IQR standardized): PC1 carries "
                 f"{evr[0]:.3f}, PC2 {evr[1]:.3f} of the variance (dimensionless)",
                 f"Populations from a two-component mixture on PC1: A {np.sum(pop == 0)}, "
                 f"B {np.sum(pop == 1)} triplets; Ashman D of PC1 {pst['ashman_d']:.2f}, "
                 f"dBIC {pst['dbic']:.1f} (dimensionless)",
                 f"Median agreement of a bimodal DoF's own mixture label with the population: "
                 f"{np.median(list(agree.values())):.3f} (fraction of triplets)", "",
                 f"Trim blocks (runs of triplets with unchanged Trim): {len(blocks)}, of which "
                 f"{pure} are all one population", "",
                 "Population by night (triplets A / B):"]
        for night, c in pd.crosstab(t.day_obs, t["pop"]).iterrows():
            lines.append(f"  {night}: {c.get(0, 0):3d} / {c.get(1, 0):3d}")
        lines += ["", "Population by Trim block (night, seq_num range, triplets, in B, "
                  "mean rotator angle deg):"]
        for _, b in blocks.iterrows():
            lines.append(f"  {int(b.day_obs)} {int(b.seq_min):4d}-{int(b.seq_max):4d}  {int(b.n):3d}  {int(b.n_B):3d}  "
                         f"{b.rot:+6.1f}")
        fig.text(0.04, 0.97, "\n".join(lines), va="top", family="monospace", fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)

        # 1. histograms
        hist_pages(pdf, X, names, rng, "Solved-state DoF, all FAM triplets")

        # 2. bimodality bar chart
        fig, (ax, ax3, ax2) = plt.subplots(3, 1, figsize=(15, 11), sharex=True,
                                           layout="constrained")
        ax3.bar(np.arange(50), bm.dip, color=np.where(bm.bimodal, "C3", "0.6"))
        ax3.axhline(dip_max, color="k", ls="--", lw=0.8)
        ax3.set_ylabel("dip ratio: KDE valley / smaller peak\n(dimensionless; 1 = no dip)")
        x = np.arange(50)
        cols = np.where(bm.bimodal, "C3", "0.6")
        ax.bar(x, bm.ashman_d, color=cols)
        ax.axhline(D_MIN, color="k", ls="--", lw=0.8)
        ax.set_ylabel("Ashman's D (dimensionless)")
        ax.set_title("Bimodality per DoF; red: selected (D > 2, dBIC > 10, smaller "
                     f"component >= 15 %, dip ratio < {dip_max:.3f})")
        ax2.bar(x, np.clip(bm.dbic, -20, None), color=cols)
        ax2.axhline(DBIC_MIN, color="k", ls="--", lw=0.8)
        ax2.set_yscale("symlog", linthresh=10)
        ax2.set_ylabel("BIC(1) - BIC(2) (dimensionless)")
        ax2.set_xticks(x, names, rotation=90, fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)

        # 3. correlation matrix and pair scatters
        if len(sel) >= 2:
            rho = spearmanr(X[:, sel_idx]).statistic
            fig, ax = plt.subplots(figsize=(11, 9.5), layout="constrained")
            im = ax.imshow(rho, cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks(range(len(sel)), sel, rotation=90, fontsize=7)
            ax.set_yticks(range(len(sel)), sel, fontsize=7)
            fig.colorbar(im, ax=ax, label="Spearman rho (dimensionless)")
            ax.set_title(f"Spearman correlation of the bimodal DoF, n = {len(d)} triplets")
            pdf.savefig(fig)
            plt.close(fig)

            top = sel[:N_PAIRS]
            k = len(top)
            fig, axs = plt.subplots(k - 1, k - 1, figsize=(16, 15), layout="constrained",
                                    squeeze=False)
            lab0 = labels[top[0]]
            for r_ in range(1, k):
                for c_ in range(k - 1):
                    ax = axs[r_ - 1, c_]
                    if c_ >= r_:
                        ax.set_visible(False)
                        continue
                    xi, yi = names.index(top[c_]), names.index(top[r_])
                    xl, yl = np.percentile(X[:, xi], [1, 99]), np.percentile(X[:, yi], [1, 99])
                    for kk, col in enumerate(POP_COLORS):
                        m = lab0 == kk
                        ax.plot(np.clip(X[m, xi], *xl), np.clip(X[m, yi], *yl), ".", ms=3,
                                color=col)
                    ax.set_xlim(xl)
                    ax.set_ylim(yl)
                    ax.tick_params(labelsize=5)
                    if r_ == k - 1:
                        ax.set_xlabel(f"{top[c_]} [{unit(top[c_])}]", fontsize=7)
                    if c_ == 0:
                        ax.set_ylabel(f"{top[r_]} [{unit(top[r_])}]", fontsize=7)
            fig.suptitle(f"Pairs of the {k} most bimodal DoF; colour: the mixture label of "
                         f"{top[0]} (blue lower, red upper); 1-99 percentile ranges")
            pdf.savefig(fig)
            plt.close(fig)

        # 4. PCA
        fig, axs = plt.subplots(3, 1, figsize=(14, 11), layout="constrained")
        nk = min(len(evr), 10)
        axs[0].bar(np.arange(1, nk + 1), evr[:nk])
        axs[0].set_ylabel("fraction of variance\n(dimensionless)")
        axs[0].set_xlabel("principal component")
        for ax, j in zip(axs[1:], (0, 1)):
            ax.bar(np.arange(len(sel)), vt[j], color="C0" if j == 0 else "C2")
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(np.arange(len(sel)), sel, rotation=90, fontsize=7)
            ax.set_ylabel(f"PC{j + 1} loading\n(dimensionless)")
        fig.suptitle("PCA of the bimodal DoF, each standardized by median and IQR")
        pdf.savefig(fig)
        plt.close(fig)

        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
        for kk, col in enumerate(POP_COLORS):
            m = pop == kk
            ax.plot(pc[m, 0], pc[m, 1], ".", ms=4, color=col,
                    label=f"population {'AB'[kk]}: {m.sum()}")
        ax.set_xlabel("PC1 (dimensionless)")
        ax.set_ylabel("PC2 (dimensionless)")
        ax.legend(fontsize=8)
        bins = np.linspace(*np.percentile(pc[:, 0], [0.5, 99.5]), 41)
        for kk, col in enumerate(POP_COLORS):
            ax2.hist(pc[pop == kk, 0], bins=bins, color=col, alpha=0.6,
                     label=f"population {'AB'[kk]}")
        ax2.set_xlabel("PC1 (dimensionless)")
        ax2.set_ylabel("FAM triplets")
        ax2.set_title(f"Ashman D of PC1 {pst['ashman_d']:.2f}, dBIC {pst['dbic']:.1f}")
        ax2.legend(fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)

        # 5. histograms by population, label agreement
        hist_pages(pdf, X, names, rng, "Solved-state DoF by population (from PC1)", pop=pop)
        fig, ax = plt.subplots(figsize=(14, 4.5), layout="constrained")
        ax.bar(np.arange(len(sel)), [agree[n] for n in sel])
        ax.set_xticks(np.arange(len(sel)), sel, rotation=90, fontsize=7)
        ax.set_ylim(0.5, 1.0)
        ax.set_ylabel("fraction of triplets where the DoF's\nown label matches the "
                      "population")
        ax.set_title("Does each bimodal DoF split the triplets the same way?")
        pdf.savefig(fig)
        plt.close(fig)

        # 6. population against metadata
        fig, axs = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
        for ax, c in zip(axs.ravel(), META):
            v = t[c].to_numpy(float)
            f = np.isfinite(v)
            if not f.any():
                ax.set_visible(False)
                continue
            lo, hi = np.percentile(v[f], [1, 99])
            bins = np.linspace(lo, hi + (1e-9 if hi == lo else 0), 26)
            for kk, col in enumerate(POP_COLORS):
                m = f & (pop == kk)
                ax.hist(np.clip(v[m], lo, hi), bins=bins, histtype="step", color=col,
                        lw=1.3, label=f"population {'AB'[kk]}")
            ax.set_xlabel(f"{c} [{META_UNITS[c]}]", fontsize=8)
            ax.tick_params(labelsize=6)
        axs[0, 0].set_ylabel("FAM triplets")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle("Per-triplet metadata (FAM visits table) by population")
        pdf.savefig(fig)
        plt.close(fig)

        # population against ordinal triplet, time order, with rotator angle
        tt = t.sort_values(["day_obs", "seq_num"]).reset_index(drop=True)
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(15, 6.5), sharex=True,
                                      layout="constrained", height_ratios=[2, 1])
        xx = np.arange(len(tt))
        for kk, col in enumerate(POP_COLORS):
            m = tt["pop"].to_numpy() == kk
            ax.plot(xx[m], tt.pc1[m], ".", ms=4, color=col, label=f"population {'AB'[kk]}")
        ax2.plot(xx, tt.rotator_angle, ".", ms=2, color="k")
        for i in np.flatnonzero(np.r_[True, tt.block.values[1:] != tt.block.values[:-1]]):
            for a_ in (ax, ax2):
                a_.axvline(i - 0.5, color="0.7", lw=0.5, ls=":")
        for i in np.flatnonzero(np.r_[True, tt.day_obs.values[1:] != tt.day_obs.values[:-1]]):
            for a_ in (ax, ax2):
                a_.axvline(i - 0.5, color="0.2", lw=0.9)
            ax.text(i, 1.0, str(tt.day_obs.iloc[i]), transform=ax.get_xaxis_transform(),
                    fontsize=7, va="bottom")
        ax.set_ylabel("PC1 (dimensionless)")
        ax.legend(fontsize=8)
        ax2.set_ylabel("camera rotator angle [deg]")
        ax2.set_xlabel("ordinal FAM triplet number, time order; solid: nights, dotted: "
                       "Trim blocks")
        pdf.savefig(fig)
        plt.close(fig)

        # 7. mechanism: penalty power and pure-noise input
        cols = [f"dz_z{j}_c{k}" for k, j in svd.kj_grid]
        W = d[cols].to_numpy(float)
        noise = d.copy()
        noise[cols] = np.random.default_rng(3).normal(0, np.nanstd(W, 0), W.shape)
        kap, lam = 4.0, 1.0
        tests = {"real DZ, p = 3 (as built)": rbr_true_minimum(d, svd, (kap, 3, lam))[0],
                 "pure-noise DZ, p = 3": rbr_true_minimum(noise, svd, (kap, 3, lam))[0],
                 "real DZ, p = 2": rbr_true_minimum(d, svd, (kap, 2, lam))[0],
                 "real DZ, p = 1": rbr_true_minimum(d, svd, (kap, 1, lam))[0]}
        bend = [i for i, n in enumerate(names) if n.startswith(("B1_", "B2_"))]
        dmax = dip_threshold(len(X))
        top = sel[:8]
        fig, axs = plt.subplots(len(tests), len(top), figsize=(18, 10), layout="constrained",
                                squeeze=False)
        for row, (lab, Xt) in zip(axs, tests.items()):
            nb = sum(dip_ratio(Xt[:, i] / rng[i]) < dmax for i in bend)
            for ax, n in zip(row, top):
                i = names.index(n)
                ax.hist(np.clip(Xt[:, i] / rng[i], -1, 1), bins=np.linspace(-1, 1, 41),
                        color="0.4")
                ax.tick_params(labelsize=6)
                if lab == next(iter(tests)):
                    ax.set_title(n, fontsize=9)
            row[0].set_ylabel(f"{lab}\n{nb} of 40 bending DoF\nwith a dip", fontsize=8)
        fig.supxlabel("DoF / DoF range (dimensionless), clipped to ±1")
        fig.suptitle("Mechanism: the two peaks at about ±0.5 of the range appear for pure-noise "
                     "input and vanish for p = 1 -- they come from the (|d| / (kappa r))^(2p) "
                     "barrier on weakly constrained DoF")
        pdf.savefig(fig)
        plt.close(fig)
    print(pdf_path)


if __name__ == "__main__":
    main()
