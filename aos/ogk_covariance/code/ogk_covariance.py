"""How the OGK covariance of the T614 wavefront noise is formed, and whether it is calibrated.

Writes ``ogk_covariance.pdf`` and ``calibration.parquet`` to a dated run directory.

Run from the repository root::

    python aos/ogk_covariance/code/ogk_covariance.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

from rubinwork.common import study_run
from rubinwork.common.covariance import ogk_cov, robust_cov
from rubinwork.common.utils import nmad
from rubinwork.products import catalog, cwfs_covariance, fam_covariance
from rubinwork.products import ogk_covariance as oc
from rubinwork.products.ogk_covariance.builders.build_ogk_covariance import (
    cwfs_samples, fam_samples)

BUILD = "20261209"
VARIANTS = ("d14s-T614", "d13-T614")
N_ITER = oc.variant_config("d14s-T614")["ogk_iter"]


def corr(C):
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def chi2(X, C):
    """x^T C^-1 x per row."""
    return np.einsum("ij,ij->i", X, np.linalg.solve(C, X.T).T)


def ie_keyed(variant):
    """FAM intra minus extra over 2, OCS, centred, with (day_obs, seq_num) of each triplet."""
    labels, _ = fam_covariance.matrix(variant, "ie", "OCS", "cov")
    cols = [f"dz_z{j}_c{k}" for k, j in labels]
    sd = fam_covariance.load("side_dz", variant)
    key = ["day_obs", "seq_num"]
    a = sd[(sd.side == "intra") & (sd.frame == "OCS")].set_index(key)[cols]
    b = sd[(sd.side == "extra") & (sd.frame == "OCS")].set_index(key)[cols]
    x = (a - b).dropna() / 2
    return labels, x - x.median()


def visit_info(variant):
    cfg = fam_covariance.variant_config(variant)
    vis = pd.read_parquet(catalog.path("fam_tables", cfg["fam_variant"], cfg["fam_build"])
                          / "visits.parquet")
    return vis.set_index(["day_obs", "seq_num"])[["median_blur_arcsec", "n_donuts", "alt"]]


def ogk_passes(X, n):
    """OGK after 1..n passes."""
    out = [ogk_cov(X)]
    for _ in range(n - 1):
        _, E = np.linalg.eigh(out[-1])
        C = E @ ogk_cov(X @ E) @ E.T
        out.append((C + C.T) / 2)
    return out


def page_text(pdf, lines, size=8.5, portrait=False):
    fig = plt.figure(figsize=(8.5, 11) if portrait else (11, 8.5))
    fig.text(0.04, 0.97, "\n".join(lines), va="top", family="monospace", fontsize=size)
    pdf.savefig(fig)
    plt.close(fig)


def toy_page(pdf):
    """Two correlated terms with 5% outliers: sample covariance, rotation, OGK."""
    rng = np.random.default_rng(1)
    T = np.array([[1.0, 0.8], [0.8, 1.0]])
    X = rng.multivariate_normal([0, 0], T, size=2000)
    bad = rng.random(2000) < 0.05
    X[bad] = rng.normal(0, 4, (bad.sum(), 2)) * [1, -1]
    s = np.array([nmad(X[:, a]) for a in range(2)])
    Y = X / s
    U = robust_cov(Y)
    np.fill_diagonal(U, 1.0)
    _, E = np.linalg.eigh(U)
    Z = Y @ E
    lam = np.array([nmad(c) for c in Z.T]) ** 2
    O = (E * lam) @ E.T * np.outer(s, s)
    S = np.cov(X.T)
    fig, axs = plt.subplots(1, 3, figsize=(14, 5))
    lim = 5
    axs[0].plot(Y[~bad, 0], Y[~bad, 1], ".", ms=2, alpha=0.4, label="noise")
    axs[0].plot(Y[bad, 0], Y[bad, 1], ".", ms=3, color="C3", label="5% outliers")
    for e, lab in zip(E.T, ["e1", "e2"]):
        axs[0].arrow(0, 0, 2 * e[0], 2 * e[1], width=0.04, color="k")
        axs[0].text(2.3 * e[0], 2.3 * e[1], lab)
    axs[0].set_title(f"step 1-3: standardized samples y = x / nMAD;\npairwise robust "
                     f"correlation {U[0, 1]:.2f}, eigenvectors e1, e2", fontsize=9)
    axs[1].plot(Z[~bad, 0], Z[~bad, 1], ".", ms=2, alpha=0.4)
    axs[1].plot(Z[bad, 0], Z[bad, 1], ".", ms=3, color="C3")
    axs[1].set_title(f"step 4-5: rotated, z = E^T y; robust variances\nnMAD^2 = "
                     f"{lam[0]:.2f}, {lam[1]:.2f} (dimensionless)", fontsize=9)
    axs[1].set_xlabel("z1")
    axs[1].set_ylabel("z2")
    t = np.linspace(0, 2 * np.pi, 200)
    circ = np.c_[np.cos(t), np.sin(t)]
    axs[2].plot(X[~bad, 0], X[~bad, 1], ".", ms=2, alpha=0.3, color="0.6")
    axs[2].plot(X[bad, 0], X[bad, 1], ".", ms=3, color="C3", alpha=0.5)
    for C, lab, c in [(T, "truth", "k"), (S, f"sample covariance, corr {corr(S)[0, 1]:.2f}", "C3"),
                      (O, f"OGK, corr {corr(O)[0, 1]:.2f}", "C0")]:
        L = np.linalg.cholesky(C)
        e = 2 * circ @ L.T
        axs[2].plot(e[:, 0], e[:, 1], color=c, lw=1.5, label=lab)
    axs[2].set_title("step 6: C = D E diag(nMAD^2) E^T D, 2-sigma contours;\ntruth corr 0.80",
                     fontsize=9)
    for ax in axs:
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    axs[2].legend(fontsize=8)
    axs[0].set_xlabel("y1")
    axs[0].set_ylabel("y2")
    axs[2].set_xlabel("x1 (any unit)")
    axs[2].set_ylabel("x2 (any unit)")
    fig.suptitle("OGK on a two-term toy: 2000 samples, true correlation 0.8, 5% outliers "
                 "anti-correlated")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def spectra_page(pdf, variant, G, passes, H):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    for M, lab, c in [(G, "pairwise robust (fam_covariance)", "C3"), (passes[0], "OGK, 1 pass", "C1"),
                      (passes[-1], f"OGK, {len(passes)} passes", "C0"),
                      (H, "Higham repair of pairwise", "C2")]:
        w = np.sort(np.linalg.eigvalsh(corr(M)))
        axs[0].plot(np.arange(len(w)), w, "o-", ms=2, color=c, label=f"{lab}: min {w.min():.2f}")
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set_yscale("symlog", linthresh=0.01)
    axs[0].set_xlabel("eigenvalue rank")
    axs[0].set_ylabel("eigenvalue of the correlation matrix (dimensionless)")
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)
    axs[0].set_title("A covariance cannot have a negative eigenvalue", fontsize=9)
    off = ~np.eye(len(G), dtype=bool)
    rg, ro, rh = corr(G)[off], corr(passes[-1])[off], corr(H)[off]
    axs[1].plot(rg, ro, ".", ms=1, alpha=0.3, label="OGK")
    axs[1].plot(rg, rh, ".", ms=1, alpha=0.3, label="Higham")
    axs[1].plot([-1.5, 1.5], [-1.5, 1.5], "k-", lw=0.8)
    axs[1].set_xlabel("pairwise robust correlation (dimensionless)")
    axs[1].set_ylabel("repaired correlation (dimensionless)")
    axs[1].set_title(f"{off.sum()} off-diagonal pairs; |pairwise| > 1 for "
                     f"{int((np.abs(rg) > 1).sum())}", fontsize=9)
    axs[1].legend(fontsize=8, markerscale=8)
    axs[1].grid(alpha=0.3)
    fig.suptitle(f"{variant} FAM DZ, second differences (d2), OCS: correlation eigenvalues and "
                 "entries, pairwise vs OGK vs Higham")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def maps_page(pdf, variant, labels, G, O, H):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.4))
    ks = [k for k, _ in labels]
    edges = [i for i in range(1, len(ks)) if ks[i] != ks[i - 1]]
    for ax, M, lab in zip(axs, [G, O, H], ["pairwise robust", f"OGK, {N_ITER} passes", "Higham"]):
        im = ax.imshow(corr(M), vmin=-1, vmax=1, cmap="RdBu_r")
        for e in edges:
            ax.axhline(e - 0.5, color="k", lw=0.4)
            ax.axvline(e - 0.5, color="k", lw=0.4)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("term index, blocks of field order k = 1..6")
    fig.colorbar(im, ax=axs, shrink=0.8, label="correlation (dimensionless)")
    fig.suptitle(f"{variant} FAM DZ_kj correlation, second differences (d2), OCS; within a "
                 "block, pupil Noll j ascending")
    pdf.savefig(fig)
    plt.close(fig)


def iteration_page(pdf, variant, X, passes):
    n, p = X.shape
    lo, hi = (1 - np.sqrt(p / n)) ** 2, (1 + np.sqrt(p / n)) ** 2
    wmin, wmax = [], []
    for C in passes:
        Li = np.linalg.inv(np.linalg.cholesky(C))
        w = np.linalg.eigvalsh(ogk_cov(X @ Li.T))
        wmin.append(w.min())
        wmax.append(w.max())
    rng = np.random.default_rng(3)
    T = passes[-1]
    loss = {k: [] for k in range(1, len(passes) + 1)}
    loss_s = []
    for _ in range(3):
        G = rng.multivariate_normal(np.zeros(p), T, size=n)
        for k, C in enumerate(ogk_passes(G, len(passes)), start=1):
            M = np.linalg.solve(C, T)
            loss[k].append(np.trace(M) - np.linalg.slogdet(M)[1] - p)
        M = np.linalg.solve(np.cov(G.T), T)
        loss_s.append(np.trace(M) - np.linalg.slogdet(M)[1] - p)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    k = np.arange(1, len(passes) + 1)
    axs[0].plot(k, wmin, "o-", label="smallest")
    axs[0].plot(k, wmax, "o-", label="largest")
    axs[0].axhspan(lo, hi, color="0.85", label="white-noise range (Marchenko-Pastur)")
    axs[0].set_xlabel("OGK passes")
    axs[0].set_ylabel("eigenvalue of the robust covariance of\nwhitened samples C^-1/2 x "
                      "(dimensionless)")
    axs[0].set_title(f"data: {n} samples, {p} terms", fontsize=9)
    axs[0].legend(fontsize=8)
    axs[1].errorbar(k, [np.mean(loss[i]) for i in k], yerr=[np.std(loss[i]) for i in k],
                    fmt="o-", label="OGK")
    axs[1].axhline(np.mean(loss_s), color="C3", label="sample covariance (optimal for "
                   "Gaussian noise, no outliers)")
    axs[1].set_xlabel("OGK passes")
    axs[1].set_ylabel("Stein loss tr(C^-1 T) - log det(C^-1 T) - p\n(dimensionless; 0 = exact)")
    axs[1].set_title(f"simulation: Gaussian, true covariance T = the {len(passes)}-pass "
                     f"OGK, {n} samples, 3 draws", fontsize=9)
    axs[1].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle(f"{variant} FAM DZ d2 OCS: why the product uses {N_ITER} OGK passes")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return dict(white_min_1=wmin[0], white_min_n=wmin[-1], mp_lo=lo, mp_hi=hi,
                stein_1=np.mean(loss[1]), stein_n=np.mean(loss[len(passes)]),
                stein_sample=np.mean(loss_s))


def variance_page(pdf):
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.5))
    for row, variant in zip(axs, VARIANTS):
        for method, c in [("d2", "C0"), ("ie", "C1")]:
            labels, O = oc.matrix(variant, "fam", method, "OCS", build=BUILD)
            _, G = fam_covariance.matrix(variant, method, "OCS", "cov")
            x = np.arange(len(labels))
            row[0].plot(x, np.sqrt(np.diag(O)), "o", ms=2, color=c, label=method)
            row[1].plot(x, np.diag(O) / np.diag(G), "o", ms=2, color=c,
                        label=f"{method}: median {np.median(np.diag(O) / np.diag(G)):.2f}")
        row[0].set_yscale("log")
        row[0].set_ylabel(f"{variant}\nsqrt(OGK variance) [µm]")
        row[1].set_ylabel("OGK variance / nMAD^2\n(dimensionless)")
        row[1].axhline(1, color="k", lw=0.8)
        for ax in row:
            ax.set_xlabel("term index (k blocks, Noll j ascending)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
    fig.suptitle("Per-term noise of FAM DZ_kj per triplet, OCS: OGK sigma, and OGK variance "
                 "over the pairwise (nMAD^2) variance")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def heteroscedastic_page(pdf, variant):
    labels, x = ie_keyed(variant)
    _, O = oc.matrix(variant, "fam", "ie", "OCS", build=BUILD)
    p = len(labels)
    q = pd.Series(chi2(x.to_numpy(), O) / p, index=x.index, name="chi2_p")
    v = visit_info(variant)
    m = pd.concat([q, v], axis=1, join="inner").dropna()
    null = stats.chi2(p).rvs(size=100000, random_state=0) / p
    fig, axs = plt.subplots(1, 4, figsize=(18, 4.8))
    bins = np.logspace(-1, 1.3, 60)
    axs[0].hist(q, bins=bins, density=True, alpha=0.6, label="data")
    axs[0].hist(null, bins=bins, density=True, histtype="step", color="k",
                label=f"chi2 with {p} dof, over {p}")
    axs[0].set_xscale("log")
    axs[0].set_xlabel(f"x^T C^-1 x / {p} per triplet (dimensionless)")
    axs[0].legend(fontsize=8)
    axs[0].set_title(f"{len(q)} triplets: 16th/84th percentile {np.percentile(q, 16):.2f}/"
                     f"{np.percentile(q, 84):.2f}, null {np.percentile(null, 16):.2f}/"
                     f"{np.percentile(null, 84):.2f}", fontsize=9)
    out = dict(variant=variant, n=len(m))
    for ax, col, lab in [(axs[1], "median_blur_arcsec", "median donut blur [arcsec]"),
                         (axs[2], "n_donuts", "donuts in the triplet")]:
        ax.plot(m[col], m.chi2_p, ".", ms=2, alpha=0.4)
        ax.set_yscale("log")
        if col == "n_donuts":
            ax.set_xscale("log")
        r, rho = stats.pearsonr(np.log(m[col]), np.log(m.chi2_p))[0], stats.spearmanr(m[col], m.chi2_p)[0]
        ax.set_title(f"Pearson r (log-log) {r:.2f}, Spearman rho {rho:.2f}, n = {len(m)}",
                     fontsize=9)
        ax.set_xlabel(lab)
        ax.set_ylabel(f"x^T C^-1 x / {p} (dimensionless)")
        ax.grid(alpha=0.3)
        out[f"pearson_log_{col}"], out[f"spearman_{col}"] = r, rho
    night = q.groupby(level=0).median()
    within = q / q.groupby(level=0).transform("median")
    axs[3].plot(np.arange(len(night)), night.to_numpy(), "o", ms=4)
    axs[3].set_yscale("log")
    axs[3].set_xticks(np.arange(len(night)), [str(d) for d in night.index], rotation=90,
                      fontsize=6)
    axs[3].set_ylabel(f"night median of x^T C^-1 x / {p} (dimensionless)")
    axs[3].set_title(f"{len(night)} nights: 10th/90th pct {np.percentile(night, 10):.2f}/"
                     f"{np.percentile(night, 90):.2f}; within a night,\n"
                     "chi2/p over the night "
                     f"median 16th/84th pct {np.percentile(within, 16):.2f}/"
                     f"{np.percentile(within, 84):.2f}", fontsize=9)
    axs[3].grid(alpha=0.3)
    out.update(night_p10=np.percentile(night, 10), night_p90=np.percentile(night, 90),
               within_p16=np.percentile(within, 16), within_p84=np.percentile(within, 84),
               n_nights=len(night))
    fit = np.polyfit(np.log(m.median_blur_arcsec), np.log(m.chi2_p), 1)
    out["blur_power"] = fit[0]
    axs[1].set_title(axs[1].get_title() + f"\nslope of log chi2/p on log blur {fit[0]:.2f}",
                     fontsize=9)
    fig.suptitle(f"{variant}: one fixed matrix vs per-triplet noise, FAM DZ intra-minus-extra "
                 "(ie), OCS")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return out


def processing_page(pdf):
    l14, O14 = oc.matrix("d14s-T614", "fam", "d2", "OCS", build=BUILD)
    l13, O13 = oc.matrix("d13-T614", "fam", "d2", "OCS", build=BUILD)
    shared = [t for t in l14 if t in l13]
    i14 = [l14.index(t) for t in shared]
    i13 = [l13.index(t) for t in shared]
    r = np.sqrt(np.diag(O13)[i13] / np.diag(O14)[i14])
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for k in range(1, 7):
        sel = [i for i, t in enumerate(shared) if t[0] == k]
        axs[0].plot([shared[i][1] for i in sel], r[sel], "o-", ms=3, label=f"k = {k}")
    axs[0].axhline(1, color="k", lw=0.8)
    axs[0].set_xlabel("pupil Noll j")
    axs[0].set_ylabel("sigma d13 / sigma d14s (dimensionless)")
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)
    axs[0].set_title(f"{len(shared)} shared DZ_kj terms; median {np.median(r):.2f}", fontsize=9)
    lab, C = oc.matrix("d14s-T614", "cwfs", "d2", "OCS", build=BUILD)
    im = axs[1].imshow(corr(C), vmin=-1, vmax=1, cmap="RdBu_r")
    corners = [c for c, _ in lab]
    edges = [i for i in range(1, len(corners)) if corners[i] != corners[i - 1]]
    for e in edges:
        axs[1].axhline(e - 0.5, color="k", lw=0.4)
        axs[1].axvline(e - 0.5, color="k", lw=0.4)
    ticks = [0] + edges
    axs[1].set_xticks(ticks, [corners[t] for t in ticks])
    axs[1].set_yticks(ticks, [corners[t] for t in ticks])
    fig.colorbar(im, ax=axs[1], label="correlation (dimensionless)")
    axs[1].set_title("d14s CWFS Z_j over the four corners, d2, OCS, OGK; Noll j ascending "
                     "within a corner", fontsize=9)
    fig.suptitle("d13 dense against d14s sparse FAM noise (d2, OCS), and the CWFS OGK correlation")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return np.median(r)


def main():
    run = study_run("aos/ogk_covariance", "ogk_t614")
    rep = pd.concat([oc.load("repair", v, BUILD).assign(variant=v) for v in VARIANTS])
    rep.to_parquet(run.path / "calibration.parquet", index=False)
    pages, notes = [], {}
    with PdfPages(run.path / "ogk_covariance.pdf") as pdf:
        # The summary page goes first; it is written last, so draw it into a placeholder.
        summary = plt.figure(figsize=(11, 8.5))
        pdf.savefig(summary)
        toy_page(pdf)
        for variant in VARIANTS:
            cfg = oc.variant_config(variant)
            labels, X = fam_samples(cfg["fam_variant"], cfg["fam_build"], "d2", "OCS")
            _, G = fam_covariance.matrix(cfg["fam_variant"], "d2", "OCS", "cov")
            _, H = oc.matrix(variant, "fam", "d2", "OCS", estimator="higham", build=BUILD)
            passes = ogk_passes(X, max(N_ITER, 8))
            spectra_page(pdf, variant, G, passes[:N_ITER], H)
            if variant == "d14s-T614":
                maps_page(pdf, variant, labels, G, passes[N_ITER - 1], H)
            notes[variant] = iteration_page(pdf, variant, X, passes)
        variance_page(pdf)
        het = [heteroscedastic_page(pdf, v) for v in VARIANTS]
        ratio = processing_page(pdf)
        head = (f"{'variant':<10} {'src':<4} {'method':<6} {'frame':<5} {'p':>3} {'n':>5} "
                f"{'blocks':>6} {'random':>6} {'null':>5} {'chi2p16':>7} {'chi2p84':>7} "
                f"{'wmin':>5} {'wmax':>5} {'MPlo':>5} {'MPhi':>5}")
        lines = ["Calibration of every OGK matrix (all dimensionless).",
                 "blocks / random / null: median x^T C^-1 x of one half's samples, C the OGK of "
                 "the other half, over the chi2 median;",
                 "  halves are alternating tenths in time order (blocks), a random split, and "
                 "Gaussian samples from C split as blocks (null).",
                 "chi2p16, chi2p84: percentiles of x^T C^-1 x / p over the samples (Gaussian: "
                 "about 0.88 and 1.13).",
                 "wmin, wmax: extreme eigenvalues of the OGK of the whitened samples; MPlo, MPhi: "
                 "white-noise range.", "", head]
        for r in rep.itertuples():
            lines.append(f"{r.variant:<10} {r.source:<4} {r.method:<6} {r.frame:<5} "
                         f"{r.n_terms:>3} {r.n_samples:>5} {r.split_blocks:6.2f} "
                         f"{r.split_random:6.2f} {r.split_null:5.2f} {r.chi2p_16:7.2f} "
                         f"{r.chi2p_84:7.2f} {r.robust_white_eig_min:5.2f} "
                         f"{r.robust_white_eig_max:5.2f} {r.mp_lo:5.2f} {r.mp_hi:5.2f}")
        page_text(pdf, lines, size=7.5)
    # Rewrite with the summary in front now that the numbers exist.
    d = rep[(rep.source == "fam") & (rep.method == "d2") & (rep.frame == "OCS")].set_index("variant")
    summ = [
        "OGK covariance of the T614 wavefront noise: how it is formed, and its calibration",
        "",
        f"ogk_covariance builds {BUILD}: d14s-T614 (FAM 90 DZ_kj terms, CWFS 60 corner Z_j), "
        "d13-T614 (126 and 84).",
        "Samples: per-triplet noise from BLOCK-T614 repeats at fixed Trim (method.md).",
        "",
        "1. The pairwise robust matrices are not covariances: smallest correlation eigenvalue "
        f"{d.loc['d14s-T614', 'min_eig_in']:.2f} (d14s), {d.loc['d13-T614', 'min_eig_in']:.2f} (d13), "
        "FAM d2 OCS.",
        "2. OGK is positive definite by construction; its variances are "
        f"{d.loc['d14s-T614', 'ogk_var_over_nmad2']:.2f}x / {d.loc['d13-T614', 'ogk_var_over_nmad2']:.2f}x "
        "the pairwise nMAD^2 (median over terms).",
        f"3. One OGK pass overestimates the weakest directions: robust whitened smallest eigenvalue "
        f"{notes['d14s-T614']['white_min_1']:.2f},",
        f"   white noise >= {notes['d14s-T614']['mp_lo']:.2f}. {N_ITER} passes give "
        f"{notes['d14s-T614']['white_min_n']:.2f} (d14s). Simulated Stein loss "
        f"{notes['d14s-T614']['stein_1']:.1f} -> {notes['d14s-T614']['stein_n']:.1f}",
        f"   (sample covariance {notes['d14s-T614']['stein_sample']:.1f}; 0 = exact).",
        "4. Split halves: an estimated matrix scores new data high even when right (null "
        f"{d.loc['d14s-T614', 'split_null']:.2f} d14s, {d.loc['d13-T614', 'split_null']:.2f} d13).",
        f"   A random split gives {d.loc['d14s-T614', 'split_random']:.2f} / "
        f"{d.loc['d13-T614', 'split_random']:.2f}, {d.loc['d14s-T614', 'split_random'] / d.loc['d14s-T614', 'split_null']:.2f}x / "
        f"{d.loc['d13-T614', 'split_random'] / d.loc['d13-T614', 'split_null']:.2f}x the null; split by blocks of nights "
        f"{d.loc['d14s-T614', 'split_blocks']:.2f} / {d.loc['d13-T614', 'split_blocks']:.2f}:",
        "   the noise changes from night to night.",
        "5. The noise amplitude is a property of the night: per-night median x^T C^-1 x / p "
        f"{het[0]['night_p10']:.2f}-{het[0]['night_p90']:.2f}",
        f"   (10th-90th pct over {het[0]['n_nights']} nights, d14s ie OCS); within a night, "
        f"over the night median, {het[0]['within_p16']:.2f}-{het[0]['within_p84']:.2f} "
        "(16th-84th pct; Gaussian 0.85-1.15).",
        "   Donut blur explains little of it: Spearman rho of chi2/p with blur "
        f"{het[0]['spearman_median_blur_arcsec']:.2f} (d14s), "
        f"{het[1]['spearman_median_blur_arcsec']:.2f} (d13).",
        "   So the shape is stable and the amplitude is not: a fit should scale C per night or "
        "per ladder, from its own residuals.",
        f"6. d13 dense is noisier than d14s sparse on the shared terms: sigma ratio {ratio:.2f} "
        "(median, d2 OCS).",
        "",
        "Use: ogk_covariance.matrix(variant, source, method, frame). The matrix is the T614 noise "
        "shape and typical size;",
        "scale it to the data at hand (per ladder or per night). Higham is kept only "
        "for comparison: it is forced",
        "positive definite by moving correlations, not estimated from the samples.",
    ]
    import fitz
    tmp = run.path / "ogk_covariance.pdf"
    with PdfPages(run.path / "summary.pdf") as pdf:
        page_text(pdf, summ, size=8.5)
    doc = fitz.open(tmp)
    s = fitz.open(run.path / "summary.pdf")
    doc.delete_page(0)
    doc.insert_pdf(s, from_page=0, to_page=0, start_at=0)
    doc.save(run.path / "ogk_covariance_tmp.pdf")
    doc.close()
    s.close()
    (run.path / "ogk_covariance_tmp.pdf").replace(tmp)
    (run.path / "summary.pdf").unlink()
    pd.DataFrame(het).to_parquet(run.path / "heteroscedastic.parquet", index=False)
    print("\n".join(summ))
    print(f"wrote {tmp}")


if __name__ == "__main__":
    main()
