"""A plain-language primer on the OGK noise covariance, with plots from the T614 data.

Writes ``ogk_primer.pdf`` to a dated run directory. Everything is CCS, second
differences (d2), µm of wavefront, unless a page says otherwise.

Run from the repository root::

    python aos/ogk_covariance/code/ogk_primer.py
"""

import textwrap

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork.common import study_run
from rubinwork.common.covariance import covm86, ogk_cov, robust_cov
from rubinwork.common.utils import nmad
from rubinwork.products import fam_covariance
from rubinwork.products import ogk_covariance as oc
from rubinwork.products.ogk_covariance.builders.build_ogk_covariance import fam_samples

BUILD = "20261209"
FRAME = "CCS"
COVM86 = "/sdf/home/r/roodman/notebooks/AOS/covM86.mat"
NAMES = {"d14s-T614": "d14s (Danish 1.4 sparse)", "d13-T614": "d13 (Danish 1.3 dense)"}
SPREAD = (1, 7)
# The most correlated pair of the d14s d2 CCS OGK matrix: the field tilts of x and y coma.
PAIR = ((2, 7), (3, 8))


def corr(C):
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def text_page(pdf, title, paragraphs):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.07, 0.95, title, fontsize=14, weight="bold", va="top")
    y = 0.91
    for p in paragraphs:
        if not p:
            y -= 0.008
            continue
        lines = textwrap.wrap(p, 92)
        fig.text(0.07, y, "\n".join(lines), fontsize=10, va="top", family="serif")
        y -= 0.0148 * len(lines) + 0.006
    pdf.savefig(fig)
    plt.close(fig)


def caption(fig, s):
    fig.text(0.5, 0.01, "\n".join(textwrap.wrap(s, 170)), ha="center", va="bottom", fontsize=8)


def covm86_parts():
    """covM86 per Noll j: sigma of the part common to the 4 CWFS, and the mean per-corner sigma."""
    labels, c = covm86(COVM86)
    idx = {q: n for n, q in enumerate(labels)}
    common, single = {}, {}
    for j in range(4, 23):
        off = [c[idx[(a, j)], idx[(b, j)]] for a in range(4) for b in range(4) if a != b]
        common[j] = np.sqrt(max(np.mean(off), 0.0))
        single[j] = np.sqrt(np.mean([c[idx[(a, j)], idx[(a, j)]] for a in range(4)]))
    return common, single


def intro(pdf):
    text_page(pdf, "The OGK noise covariance, from the beginning", [
        "Each FAM triplet gives a set of double-Zernike coefficients DZ_kj: k says how the "
        "wavefront term changes across the field (k = 1 is the same everywhere, k = 2, 3 a "
        "tilt across the field, and so on to k = 6), and j is the pupil Zernike (Noll 4 = "
        "focus, 5 and 6 astigmatism, 7 and 8 coma, ...). d14s fits 15 pupil terms, so a "
        "triplet is a list of 6 x 15 = 90 numbers; d13 fits 21, so 126.",
        "",
        "If the telescope did not change, two triplets would still not give the same 90 "
        "numbers. Atmospheric turbulence moves the donuts, and each donut is noisy. That "
        "scatter is the noise. A fit that compares data with a model needs to know how big "
        "the noise is for each term and how the terms move together. That is the noise "
        "covariance C: a 90 x 90 table. The diagonal holds the variance of each term (its "
        "sigma squared); the off-diagonal entries say whether two terms go up and down "
        "together.",
        "",
        "Why the off-diagonal matters: turbulence moves several terms at once. If two terms "
        "always move together, seeing both move is one piece of evidence, not two. A fit "
        "that ignores this counts the same noise twice and claims too small an error. The "
        "chi2 of a fit uses the inverse of C, so C must be invertible and must never give a "
        "negative chi2. In matrix language C must be positive definite: every eigenvalue "
        "greater than zero.",
        "",
        "Where the noise samples come from: BLOCK-T614 takes FAM triplets one after another "
        "at a fixed telescope state, 1283 triplets on 33 nights for d14s. For three "
        "consecutive triplets a, b, c, the combination (a - 2b + c)/sqrt(6) cancels the fixed "
        "wavefront and any steady drift, and leaves pure noise with the size of one "
        "triplet's noise. These second differences (d2) are the samples: 1073 of them, each "
        "a list of 90 numbers.",
        "",
        "The pages that follow:",
        "  1. robust spread: measuring sigma without being fooled by a few bad samples;",
        "  2. robust covariance of two terms, from the spread of their sum and difference;",
        "  3. why filling the 90 x 90 table pair by pair fails;",
        "  4. the OGK fix: rotate the data so the terms no longer move together, measure "
        "spreads there, rotate back;",
        "  5. the diagonal before and after OGK, against the old LSST simulation;",
        "  6. FAM k = 1 against the corner wavefront sensors (CWFS);",
        "  7. d14s sparse against d13 dense;",
        "  8. is it ready to use, and how.",
        "",
        "Frame: CCS (camera coordinates) throughout, as in the fam_covariance comparison "
        "pages. Units: µm of wavefront.",
    ])


def robust_spread_page(pdf, X, labels):
    i = labels.index(SPREAD)
    x = X[:, i]
    s_std, s_nmad = np.std(x), nmad(x)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.3))
    lim = np.percentile(np.abs(x), 99.5)
    bins = np.linspace(-lim, lim, 80)
    for ax, log in zip(axs, [False, True]):
        ax.hist(x, bins=bins, density=True, alpha=0.5, label=f"{len(x)} samples")
        g = np.linspace(-lim, lim, 400)
        for s, lab, c in [(s_std, f"Gaussian, sigma = std = {s_std:.4f} µm", "C3"),
                          (s_nmad, f"Gaussian, sigma = nMAD = {s_nmad:.4f} µm", "k")]:
            ax.plot(g, np.exp(-0.5 * (g / s) ** 2) / (s * np.sqrt(2 * np.pi)), color=c, label=lab)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(1e-1 / s_nmad / 100, None)
        ax.set_xlabel(f"second difference of DZ(k={SPREAD[0]}, j={SPREAD[1]}) [µm]")
        ax.set_ylabel("probability density [1/µm]")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    out = np.mean(np.abs(x) > 3 * s_nmad)
    fig.suptitle(f"1. Robust spread: one term, d14s DZ(1,7), coma, {FRAME}")
    caption(fig, "The standard deviation (std) squares every deviation, so a few large samples "
            "inflate it. The nMAD is 1.4826 x the median absolute deviation from the median: "
            "it ignores how far out the tail samples are and equals sigma for Gaussian noise. "
            f"Here {100 * out:.1f}% of samples lie beyond 3 nMAD (Gaussian: 0.27%), and "
            f"std / nMAD = {s_std / s_nmad:.2f}. Right panel: same, log scale, to show the tails.")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    pdf.savefig(fig)
    plt.close(fig)


def pair_page(pdf, X, labels):
    a, b = (labels.index(t) for t in PAIR)
    x, y = X[:, a], X[:, b]
    sx, sy = nmad(x), nmad(y)
    u, v = x / sx + y / sy, x / sx - y / sy
    su, sv = nmad(u), nmad(v)
    r_gk = (su ** 2 - sv ** 2) / (su ** 2 + sv ** 2)
    r_s = np.corrcoef(x, y)[0, 1]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    lim = 6
    axs[0].plot(x / sx, y / sy, ".", ms=2, alpha=0.4)
    t = np.linspace(0, 2 * np.pi, 200)
    for r, lab, c in [(r_gk, f"robust: corr {r_gk:.2f}", "k"), (r_s, f"sample: corr {r_s:.2f}", "C3")]:
        L = np.linalg.cholesky(np.array([[1, r], [r, 1]]))
        e = 2 * np.c_[np.cos(t), np.sin(t)] @ L.T
        axs[0].plot(e[:, 0], e[:, 1], color=c, label=lab)
    axs[0].set_xlim(-lim, lim)
    axs[0].set_ylim(-lim, lim)
    axs[0].set_aspect("equal")
    axs[0].set_xlabel(f"DZ{PAIR[0]} / its nMAD (dimensionless)")
    axs[0].set_ylabel(f"DZ{PAIR[1]} / its nMAD (dimensionless)")
    axs[0].legend(fontsize=8, title="2-sigma contours", title_fontsize=8)
    bins = np.linspace(-8, 8, 80)
    for ax, w, s, lab in [(axs[1], u, su, "sum u = x + y"), (axs[2], v, sv, "difference v = x - y")]:
        ax.hist(w, bins=bins, density=True, alpha=0.5)
        g = np.linspace(-8, 8, 400)
        ax.plot(g, np.exp(-0.5 * (g / s) ** 2) / (s * np.sqrt(2 * np.pi)), "k")
        ax.set_title(f"{lab}: nMAD {s:.2f}", fontsize=10)
        ax.set_xlabel(f"{lab} (standardized, dimensionless)")
        ax.set_ylabel("probability density")
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle(f"2. Robust covariance of two terms: d14s DZ{PAIR[0]} and DZ{PAIR[1]} (the "
                 f"field tilts of x and y coma), {FRAME}")
    caption(fig, "If x and y move together, their sum u spreads more and their difference v "
            "less. The identity cov(x, y) = [var(u) - var(v)] / 4 turns two spreads into a "
            "covariance; with robust spreads (nMAD) it ignores outliers. For standardized "
            f"terms the correlation is (su^2 - sv^2)/(su^2 + sv^2) = ({su:.2f}^2 - {sv:.2f}^2)/"
            f"({su:.2f}^2 + {sv:.2f}^2) = {r_gk:.2f}. This is the Gnanadesikan-Kettenring (GK) "
            f"estimate. The ordinary sample correlation is {r_s:.2f}; for this pair the tails "
            "barely move it. This is the most correlated pair of the 90 terms; among the k = 1 "
            "terms the largest correlation is 0.24.")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    pdf.savefig(fig)
    plt.close(fig)


def failure_page(pdf, G, labels):
    R = corr(G)
    w = np.sort(np.linalg.eigvalsh(R))
    off = ~np.eye(len(R), dtype=bool)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.3))
    axs[0].plot(np.arange(1, len(w) + 1), w, "o", ms=3, color="C3")
    axs[0].axhline(0, color="k", lw=0.8)
    axs[0].set_yscale("symlog", linthresh=0.01)
    axs[0].set_xlabel("eigenvalue rank")
    axs[0].set_ylabel("eigenvalue of the pairwise robust correlation (dimensionless)")
    axs[0].set_title(f"{int((w < 0).sum())} of {len(w)} eigenvalues are negative; smallest "
                     f"{w.min():.2f}", fontsize=10)
    axs[1].hist(R[off], bins=np.linspace(-1.6, 1.6, 81), color="C3", alpha=0.6)
    axs[1].axvline(-1, color="k", lw=0.8)
    axs[1].axvline(1, color="k", lw=0.8)
    axs[1].set_yscale("log")
    axs[1].set_xlabel("pairwise robust correlation of two DZ terms (dimensionless)")
    axs[1].set_ylabel("term pairs")
    axs[1].set_title(f"{int((np.abs(R[off]) > 1).sum() // 2)} of {off.sum() // 2} pairs have "
                     "|correlation| > 1, which is impossible", fontsize=10)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle(f"3. Filling the 90 x 90 table pair by pair (fam_covariance d14s-T614, d2, {FRAME})")
    caption(fig, "Each entry is a good robust estimate on its own, but each pair sees a "
            "different subset of 'outliers', so the entries do not fit together. A simple "
            "case: if A moves with B (corr 0.9) and B with C (0.9), A must move with C; a "
            "table that says A and C are anti-correlated (-0.7) describes no possible data. "
            "Such a table has negative eigenvalues: there are combinations of terms whose "
            "'variance' it says is negative, and its chi2 can be negative. It cannot weight a "
            "fit.")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    pdf.savefig(fig)
    plt.close(fig)


def ogk_page(pdf, X, labels, G, O1, O5):
    a, b = (labels.index(t) for t in PAIR)
    Y = X[:, [a, b]] / np.array([nmad(X[:, a]), nmad(X[:, b])])
    U = robust_cov(Y)
    np.fill_diagonal(U, 1.0)
    _, E = np.linalg.eigh(U)
    Z = Y @ E
    lam = [nmad(c) ** 2 for c in Z.T]
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
    lim = 6
    axs[0].plot(Y[:, 0], Y[:, 1], ".", ms=2, alpha=0.4)
    for e, lab in zip(E.T, ["e1", "e2"]):
        axs[0].arrow(0, 0, 2.5 * e[0], 2.5 * e[1], width=0.05, color="k")
        axs[0].text(2.9 * e[0], 2.9 * e[1], lab, fontsize=11)
    axs[0].set_title("a. standardized samples and the eigenvectors\nof their robust "
                     "correlation", fontsize=10)
    axs[0].set_xlabel(f"DZ{PAIR[0]} / nMAD")
    axs[0].set_ylabel(f"DZ{PAIR[1]} / nMAD")
    axs[1].plot(Z[:, 0], Z[:, 1], ".", ms=2, alpha=0.4)
    axs[1].set_title(f"b. rotated: z = E^T y, nearly uncorrelated;\nrobust variances "
                     f"{lam[0]:.2f} and {lam[1]:.2f}", fontsize=10)
    axs[1].set_xlabel("z1 (dimensionless)")
    axs[1].set_ylabel("z2 (dimensionless)")
    for ax in axs[:2]:
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
    for M, lab, c in [(G, "pairwise", "C3"), (O1, "OGK, 1 pass", "C1"), (O5, "OGK, 5 passes", "C0")]:
        w = np.sort(np.linalg.eigvalsh(corr(M)))
        axs[2].plot(np.arange(1, len(w) + 1), w, "o-", ms=2, color=c, label=f"{lab}: min {w.min():.3f}")
    axs[2].axhline(0, color="k", lw=0.8)
    axs[2].set_yscale("symlog", linthresh=0.01)
    axs[2].set_xlabel("eigenvalue rank")
    axs[2].set_ylabel("correlation eigenvalue (dimensionless)")
    axs[2].legend(fontsize=8)
    axs[2].grid(alpha=0.3)
    axs[2].set_title("c. all 90 terms: OGK has no negative eigenvalue", fontsize=10)
    fig.suptitle(f"4. The OGK fix (orthogonalized GK), d14s d2 {FRAME}")
    caption(fig, "OGK keeps the pairwise table only to find directions: its eigenvectors E. "
            "It turns every sample into those directions (b), where the combinations hardly "
            "move together, and measures one robust variance per direction. A variance "
            "cannot be negative. Rotating back, C = E diag(variances) E^T (times the nMAD "
            "scales) is a true covariance. One pass leaves the weakest directions too "
            "noisy, because E is only approximately right; repeating the rotation with the "
            "eigenvectors of the new C, 5 times, fixes it (aos/ogk_covariance, method.md).")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    pdf.savefig(fig)
    plt.close(fig)


def diagonal_page(pdf, labels, G, O1, O5, sim):
    k1 = [i for i, (k, _) in enumerate(labels) if k == 1]
    js = [labels[i][1] for i in k1]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    ax = axs[0]
    for M, lab, c, m in [(G, "before: pairwise nMAD (fam_covariance)", "C3", "s"),
                         (O1, "OGK, 1 pass", "C1", "^"), (O5, "after: OGK, 5 passes (product)", "C0", "o")]:
        ax.plot(js, np.sqrt(np.diag(M)[k1]), m + "-", ms=5, color=c, label=lab)
    sj = sorted(j for j in sim if j in js or True)
    ax.plot(sj, [sim[j] for j in sj], "k*-", ms=8, lw=0.8,
            label="old LSST simulation (covM86): part common to the 4 CWFS")
    ax.set_yscale("log")
    ax.set_xlabel("pupil Noll j")
    ax.set_ylabel("sqrt(Variance of DZ(1, j)) [µm]")
    ax.set_xticks(range(4, 29))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title(f"k = 1 (field-constant) terms, d14s d2 {FRAME}", fontsize=10)
    ax = axs[1]
    x = np.arange(len(labels))
    for M, lab, c in [(O1, "OGK 1 pass", "C1"), (O5, "OGK 5 passes", "C0")]:
        r = np.sqrt(np.diag(M) / np.diag(G))
        ax.plot(x, r, "o", ms=3, color=c, label=f"{lab}: median {np.median(r):.3f}")
    ax.axhline(1, color="k", lw=0.8)
    for i in range(1, len(labels)):
        if labels[i][0] != labels[i - 1][0]:
            ax.axvline(i - 0.5, color="0.6", lw=0.6)
    ax.set_xticks([i for i in range(len(labels)) if i == 0 or labels[i][0] != labels[i - 1][0]],
                  [f"k={labels[i][0]}" for i in range(len(labels))
                   if i == 0 or labels[i][0] != labels[i - 1][0]])
    ax.set_ylabel("sigma after / sigma before (dimensionless)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("all 90 terms: OGK sigma over the pairwise nMAD sigma", fontsize=10)
    fig.suptitle("5. The diagonal (each term's own noise) before and after OGK")
    caption(fig, "OGK changes the correlations a lot but each term's own sigma only a little: "
            "a few percent up, because a robust variance measured along combinations of "
            "terms is slightly larger than the term-by-term nMAD when the noise has tails. "
            "The old LSST simulation (covM86, CWFS per-corner covariance; its part common to "
            "the four corners stands in for the field-constant k = 1 noise) gives 0.77 to 1.36 "
            "times the OGK sigma on the 13 shared Noll terms (sigma ratio, dimensionless), "
            "highest for Z6, Z14 and Z10.")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    pdf.savefig(fig)
    plt.close(fig)


def cwfs_page(pdf, sim_common, sim_single):
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
    for ax, v in zip(axs, NAMES):
        lf, F = oc.matrix(v, "fam", "d2", FRAME, build=BUILD)
        lc, C = oc.matrix(v, "cwfs", "d2", FRAME, build=BUILD)
        idx = {q: n for n, q in enumerate(lc)}
        corners = sorted({c for c, _ in lc})
        js = sorted({j for _, j in lc})
        single = [np.sqrt(np.mean([C[idx[(c, j)], idx[(c, j)]] for c in corners])) for j in js]
        common = [np.sqrt(max(np.mean([C[idx[(a, j)], idx[(b, j)]] for a in corners
                                       for b in corners if a != b]), 0)) for j in js]
        fk = [np.sqrt(F[lf.index((1, j)), lf.index((1, j))]) for j in js]
        ax.plot(js, fk, "o-", color="C0", label="FAM DZ(1, j), OGK")
        ax.plot(js, single, "s-", color="C2", label="CWFS Z_j, OGK: mean variance over the 4 corners")
        ax.plot(js, common, "d--", color="C2", label="CWFS Z_j, OGK: mean covariance between corners")
        sj = sorted(sim_common)
        ax.plot(sj, [sim_single[j] for j in sj], "k*-", ms=7, lw=0.8,
                label="covM86: mean per-corner variance")
        ax.plot(sj, [sim_common[j] for j in sj], "k*--", ms=7, lw=0.8,
                label="covM86: mean covariance between corners")
        ax.set_yscale("log")
        ax.set_xticks(range(4, 29))
        ax.set_xlabel("pupil Noll j")
        ax.set_title(f"{NAMES[v]}, d2, {FRAME}", fontsize=10)
        ax.grid(alpha=0.3)
        r = np.median(np.array(fk) / np.array(single))
        rc = np.nanmedian(np.array(fk) / np.where(np.array(common) > 0, common, np.nan))
        ax.text(0.02, 0.02, f"median FAM k=1 sigma / CWFS per-corner sigma {r:.2f}\n"
                f"median FAM k=1 sigma / CWFS common sigma {rc:.2f} (dimensionless)",
                transform=ax.transAxes, fontsize=8)
    axs[0].set_ylabel("sqrt(Variance) per triplet [µm]")
    axs[0].legend(fontsize=7)
    fig.suptitle("6. FAM field-constant noise DZ(1, j) against the corner wavefront sensors' Z_j noise")
    caption(fig, "A corner sensor sees the whole wavefront at its field point: the "
            "field-constant part DZ(1, j) plus the field-varying parts, plus the noise of the "
            "few donuts on one sensor. So its per-corner variance (solid green) should be at "
            "least the FAM k = 1 variance. The part the four corners share (dashed green: the "
            "mean covariance between corners) is the field-constant part seen by the CWFS, the "
            "closest match to FAM k = 1, but it also holds every rotationally symmetric field "
            "term (k = 4, 11, ...), which has the same value at the four corners, so it sits "
            "above FAM k = 1. Both come from the same T614 triplets.")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    pdf.savefig(fig)
    plt.close(fig)


def processing_page(pdf, sim_common):
    sig = {}
    for v in NAMES:
        lab, O = oc.matrix(v, "fam", "d2", FRAME, build=BUILD)
        sig[v] = {t: np.sqrt(O[i, i]) for i, t in enumerate(lab)}
    every = sorted(set().union(*sig.values()))
    x = {t: i for i, t in enumerate(every)}
    fig, ax = plt.subplots(figsize=(18, 7), layout="constrained")
    for n, (v, s) in enumerate(sig.items()):
        for k in range(1, 7):
            kj = [t for t in every if t[0] == k and t in s]
            ax.plot([x[t] for t in kj], [s[t] for t in kj], "o-", ms=4, lw=1.0, color=f"C{n}",
                    label=NAMES[v] if k == 1 else None)
    pts = sorted((x[(1, j)], s) for j, s in sim_common.items() if (1, j) in x)
    ax.plot(*zip(*pts), "k*-", ms=10, lw=1.0,
            label="old LSST simulation (covM86), k = 1: part common to the 4 CWFS")
    ax.set_yscale("log")
    ax.set_ylabel("sqrt(Variance of DZ_kj) [µm]")
    ax.set_xticks(range(len(every)), [f"k{k} Z{j}" for k, j in every], rotation=90, fontsize=5)
    for i in range(1, len(every)):
        if every[i][0] != every[i - 1][0]:
            ax.axvline(i - 0.5, color="0.6", lw=0.6)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    shared = [t for t in every if all(t in s for s in sig.values())]
    r = np.median([sig["d13-T614"][t] / sig["d14s-T614"][t] for t in shared])
    ax.set_title(f"7. sqrt(Variance of DZ_kj), OGK of Second Differences (d2), {FRAME}: each "
                 f"processing's own Noll j; median d13/d14s over the {len(shared)} shared terms "
                 f"{r:.2f} (dimensionless)")
    pdf.savefig(fig)
    plt.close(fig)


def readiness(pdf):
    r = {v: oc.load("repair", v, BUILD) for v in NAMES}
    q = {v: t[(t.source == "fam") & (t.method == "d2") & (t.frame == "OCS")].iloc[0]
         for v, t in r.items()}
    text_page(pdf, "8. Is it ready to use, and how", [
        "Yes, for the shape of the noise. Every matrix in ogk_covariance (FAM DZ and CWFS Z_j; "
        "ie, d2 and the CWFS methods; OCS and CCS; d14s and d13) is positive definite and "
        "robust. After whitening the T614 samples with it, their spectrum is that of white "
        "noise, so the correlations between terms are right.",
        "",
        "Scale the amplitude to your data. The overall noise level is a property of the "
        "night: the per-night median chi2/p ranges from about 0.5 to 2.4 over 33 nights, "
        "while within a night it is close to Gaussian. So C from the product is the shape "
        "and a typical size; a fit should multiply it by a factor s^2 measured from its own "
        "residuals, per night, per block or per ladder. smatrix/ladder_slopes does this, "
        "plus a few extra modes for the drift over a ladder.",
        "",
        "Pick the method that matches the question. d2 (second differences) is the noise of "
        "one triplet relative to its neighbours a few minutes apart; it removes slow drift. "
        "ie (intra minus extra) is larger, because it includes errors that are equal and "
        "opposite on the two sides and cancel in the combined DZ; do not use it as the "
        "triplet noise. For a single-visit optical state, the noise relative to the true "
        "state also contains slow changes d2 removes.",
        "",
        f"Mind d13. Its smallest correlation eigenvalue is {q['d13-T614'].ogk_min_eig:.3f} "
        f"(d14s {q['d14s-T614'].ogk_min_eig:.3f}): the dense fit has nearly degenerate "
        "combinations of terms. Inverting it is fine, but a direction with tiny noise gets "
        "a huge weight; check that a fit is not driven by one such direction, or floor the "
        "eigenvalues.",
        "",
        "Out of sample it is slightly optimistic: a matrix from half the samples scores the "
        "other half 1.05-1.14 times higher than an exact matrix would (median chi2, after "
        "the expected penalty for estimating it).",
        "",
        "How to read it: ogk_covariance.matrix(variant, source, method, frame) returns the "
        "term labels and the matrix, µm^2. Variants d14s-T614 and d13-T614, build 20261209. "
        "The Higham matrices in the same build are for comparison only.",
    ])


def main():
    run = study_run("aos/ogk_covariance", "primer")
    cfg = oc.variant_config("d14s-T614")
    labels, X = fam_samples(cfg["fam_variant"], cfg["fam_build"], "d2", FRAME)
    _, G = fam_covariance.matrix(cfg["fam_variant"], "d2", FRAME, "cov")
    O1 = ogk_cov(X)
    _, O5 = oc.matrix("d14s-T614", "fam", "d2", FRAME, build=BUILD)
    sim_common, sim_single = covm86_parts()
    with PdfPages(run.path / "ogk_primer.pdf") as pdf:
        intro(pdf)
        robust_spread_page(pdf, X, labels)
        pair_page(pdf, X, labels)
        failure_page(pdf, G, labels)
        ogk_page(pdf, X, labels, G, O1, O5)
        diagonal_page(pdf, labels, G, O1, O5, sim_common)
        cwfs_page(pdf, sim_common, sim_single)
        processing_page(pdf, sim_common)
        readiness(pdf)
    print(f"wrote {run.path / 'ogk_primer.pdf'}")


if __name__ == "__main__":
    main()
