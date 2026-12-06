"""Evaluate one cwfs_covariance build: the corner wavefront sensor (CWFS) noise-plus-jitter
covariance over (corner, Noll j) from CWFS minus FAM (cf) and second differences (d2).

Writes ``evaluate.pdf`` into the run directory. Zernikes in µm of wavefront.

Usage::

    python aos/cwfs_covariance/code/evaluate.py --variant d14s-T614 \\
        --covm86 /sdf/home/r/roodman/notebooks/AOS/covM86.mat
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import covariance, study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import cwfs_covariance as cc  # noqa: E402
from rubinwork.products import fam_covariance as fc  # noqa: E402

SIGMA_YLIM = (1e-3, 0.4)   # µm, shared by every variant
RATIO_YLIM = (0.0, 2.5)    # dimensionless
N_TOP = 24
J_PER_PAGE = 5
NAME = {"cf": "CWFS−FAM (cf)", "d2": "Second Differences (d2)",
        "d2_fam": "d2 of the interpolated FAM (d2_fam)"}


def sigmas(variant, frame):
    t = cc.load("terms", variant)
    t = t[t.frame == frame]
    return {m: {(a, int(j)): s for a, j, s in zip(g.corner, g.j, g.sigma_um)}
            for m, g in t.groupby("method")}


def covm86_sigma(path):
    """Noll j -> (median over the 4 CWFS of sigma, sigma of the part common to all 4), µm."""
    labels, c = covariance.covm86(path)
    idx = {q: n for n, q in enumerate(labels)}
    out = {}
    for j in range(4, 23):
        d = [c[idx[(a, j)], idx[(a, j)]] for a in range(4)]
        o = [c[idx[(a, j)], idx[(b, j)]] for a in range(4) for b in range(4) if a != b]
        out[j] = (float(np.median(np.sqrt(d))), float(np.sqrt(max(np.mean(o), 0.0))))
    return out


def common_part(labels, m):
    """Noll j -> (median over corners of sigma, sigma of the part common to all corners)."""
    idx = {q: n for n, q in enumerate(labels)}
    out = {}
    for j in sorted({j for _, j in labels}):
        cs = [a for a, jj in labels if jj == j]
        d = [m[idx[(a, j)], idx[(a, j)]] for a in cs]
        o = [m[idx[(a, j)], idx[(b, j)]] for a in cs for b in cs if a != b]
        out[j] = (float(np.median(np.sqrt(d))), float(np.sqrt(max(np.mean(o), 0.0))))
    return out


def summary_page(pdf, variant, sig, n):
    js = sorted({j for _, j in sig["d2"]})
    lines = [f"cwfs_covariance {variant}, CCS. sigma = median over the 4 corners, µm of "
             f"wavefront. cf: {n['cf']} triplets; d2 and d2_fam: {n['d2']} trios.", "",
             f"{'Noll j':>7} {'cf':>8} {'d2':>8} {'d2_fam':>8}   "
             f"{'cf / sqrt(d2^2 + d2_fam^2)':>28}   {'d2_fam / d2':>12}"]
    for j in js:
        s = {m: np.median([v for (a, jj), v in sig[m].items() if jj == j]) for m in cc.METHODS}
        lines.append(f"{j:>7} {s['cf']:8.4f} {s['d2']:8.4f} {s['d2_fam']:8.4f}   "
                     f"{s['cf'] / np.hypot(s['d2'], s['d2_fam']):28.2f}   "
                     f"{s['d2_fam'] / s['d2']:12.2f}")
    lines += ["", "Ratios are dimensionless. If the noise is white and the CWFS and FAM errors "
              "are independent, cf / sqrt(d2^2 + d2_fam^2) = 1."]
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.95, "\n".join(lines), family="monospace", fontsize=9, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def sigma_page(pdf, variant, frame, sig, m86):
    labels = sorted(sig["d2"])
    x = {q: i for i, q in enumerate(labels)}
    fig, ax = plt.subplots(figsize=(18, 7), layout="constrained")
    for n, m in enumerate(cc.METHODS):
        for a in cc.CORNERS:
            q = [p for p in labels if p[0] == a]
            ax.plot([x[p] for p in q], [sig[m][p] for p in q], "o-", ms=4, lw=1.0,
                    color=f"C{n}", label=NAME[m] if a == cc.CORNERS[0] else None)
    if m86:
        pts = sorted((x[p], m86[p[1]][0]) for p in labels if p[1] in m86)
        ax.plot(*zip(*pts), "k*", ms=8,
                label="old LSST simulation (covM86): median over the 4 CWFS")
    ax.set_yscale("log")
    ax.set_ylim(*SIGMA_YLIM)
    ax.set_ylabel("sqrt(Variance of Z_j) [µm]")
    ax.set_xticks(range(len(labels)), [f"{a} Z{j}" for a, j in labels], rotation=90, fontsize=7)
    for i in range(1, len(labels)):
        if labels[i][0] != labels[i - 1][0]:
            ax.axvline(i - 0.5, color="0.6", lw=0.6)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"sqrt(Variance of Z_j) per corner for CWFS−FAM (cf), Second Differences (d2) "
                 f"and d2 of the interpolated FAM (d2_fam), {frame}, {variant}")
    pdf.savefig(fig)
    plt.close(fig)


def ratio_page(pdf, variant, sig):
    labels = sorted(sig["d2"])
    r1 = [sig["cf"][q] / np.hypot(sig["d2"][q], sig["d2_fam"][q]) for q in labels]
    r2 = [sig["d2_fam"][q] / sig["d2"][q] for q in labels]
    fig, ax = plt.subplots(figsize=(18, 6), layout="constrained")
    ax.plot(r1, "o-", ms=4, lw=1.0, label="sigma_cf / sqrt(sigma_d2^2 + sigma_d2_fam^2)")
    ax.plot(r2, "s-", ms=4, lw=1.0, label="sigma_d2_fam / sigma_d2")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_ylim(*RATIO_YLIM)
    ax.set_ylabel("ratio (dimensionless)")
    ax.set_xticks(range(len(labels)), [f"{a} Z{j}" for a, j in labels], rotation=90, fontsize=7)
    for i in range(1, len(labels)):
        if labels[i][0] != labels[i - 1][0]:
            ax.axvline(i - 0.5, color="0.6", lw=0.6)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"sigma_cf / sqrt(sigma_d2^2 + sigma_d2_fam^2) and sigma_d2_fam / sigma_d2 "
                 f"per corner and Z_j, CCS, {variant}")
    pdf.savefig(fig)
    plt.close(fig)


def hist_pages(pdf, variant, frame):
    """cf and d2 / sqrt(6) per (corner, j): 4 corners across, J_PER_PAGE Noll j per page."""
    lab, cf = cc.samples(variant, "cf", frame)
    _, d2 = cc.samples(variant, "d2", frame)
    d2 = d2 / np.sqrt(6)
    idx = {q: i for i, q in enumerate(lab)}
    js = sorted({j for _, j in lab})
    for p0 in range(0, len(js), J_PER_PAGE):
        pj = js[p0:p0 + J_PER_PAGE]
        fig, axs = plt.subplots(len(pj), 4, figsize=(17, 2.6 * len(pj) + 1),
                                layout="constrained", squeeze=False)
        for r, j in enumerate(pj):
            both = np.concatenate([np.r_[cf[:, idx[(a, j)]], d2[:, idx[(a, j)]]]
                                   for a in cc.CORNERS])
            lo, hi = np.percentile(both, [0.5, 99.5])
            bins = np.linspace(lo, hi, 50)
            for c, a in enumerate(cc.CORNERS):
                ax = axs[r, c]
                for x, m, col in ((cf[:, idx[(a, j)]], "cf", "C0"),
                                  (d2[:, idx[(a, j)]], "d2 / sqrt(6)", "C1")):
                    ax.hist(np.clip(x, lo, hi), bins=bins, histtype="step", color=col,
                            label=f"{m}: nMAD {nmad(x):.4f} µm, n {len(x)}")
                ax.set_title(f"{a} Z{j}", fontsize=9)
                ax.legend(fontsize=6)
                ax.set_xlabel("µm of wavefront", fontsize=7)
        fig.suptitle(f"CWFS−FAM (cf) and Second Differences / sqrt(6) (d2) of Z_j per corner, "
                     f"{frame}, {variant}; 0.5–99.5 percentile range per row")
        pdf.savefig(fig)
        plt.close(fig)


def heat_page(pdf, variant, method, frame, j_major=False):
    labels, m = cc.matrix(variant, method, frame, kind="corr")
    order = (sorted(range(len(labels)), key=lambda i: (labels[i][1], labels[i][0]))
             if j_major else list(range(len(labels))))
    m = m[np.ix_(order, order)]
    lab = [labels[i] for i in order]
    fig, ax = plt.subplots(figsize=(13, 11.5), layout="constrained")
    im = ax.imshow(m, cmap="RdBu_r", vmin=-1, vmax=1)
    t = [f"Z{j} {a}" if j_major else f"{a} Z{j}" for a, j in lab]
    ax.set_xticks(range(len(t)), t, rotation=90, fontsize=5)
    ax.set_yticks(range(len(t)), t, fontsize=5)
    fig.colorbar(im, ax=ax, label="correlation (dimensionless)", shrink=0.8)
    ax.set_title(f"Correlation of Z_j between (corner, j) for {NAME[method]}, {frame}, {variant}"
                 + (", ordered j then corner" if j_major else ", ordered corner then j"))
    pdf.savefig(fig)
    plt.close(fig)


def common_page(pdf, variant, m86):
    fig, ax = plt.subplots(figsize=(14, 6.5), layout="constrained")
    for n, method in enumerate(("cf", "d2")):
        labels, m = cc.matrix(variant, method, "CCS")
        cp = common_part(labels, m)
        js = sorted(cp)
        x = np.arange(len(js))
        ax.plot(x, [cp[j][0] for j in js], "o-", color=f"C{n}", lw=1.0,
                label=f"{NAME[method]}: median over corners of sigma")
        ax.plot(x, [cp[j][1] for j in js], "o--", color=f"C{n}", lw=1.0, mfc="none",
                label=f"{NAME[method]}: sigma of the part common to the 4 corners")
    if variant in fc.variants():
        t = fc.load("terms", variant)
        t = t[(t.method == "d2") & (t.frame == "CCS") & (t.k == 1)]
        k1 = dict(zip(t.j.astype(int), t.sigma_um))
        ax.plot([x[js.index(j)] for j in js if j in k1], [k1[j] for j in js if j in k1],
                "D", color="C2", label=f"fam_covariance {variant}: FAM DZ(1, j) sigma, d2")
    if m86:
        ax.plot([x[js.index(j)] for j in js if j in m86], [m86[j][1] for j in js if j in m86],
                "k*", ms=9, label="old LSST simulation (covM86): part common to the 4 CWFS")
    ax.set_xticks(x, [f"Z{j}" for j in js])
    ax.set_yscale("log")
    ax.set_ylim(*SIGMA_YLIM)
    ax.set_ylabel("sigma [µm]")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"sigma of Z_j per corner and of its part common to the 4 corners, CCS, "
                 f"{variant}")
    pdf.savefig(fig)
    plt.close(fig)


def top_pairs_page(pdf, variant):
    fig, axs = plt.subplots(1, 2, figsize=(17, 9))
    for ax, method in zip(axs, ("d2", "cf")):
        labels, m = cc.matrix(variant, method, "CCS", kind="corr")
        ia, ib = np.triu_indices(len(labels), 1)
        o = np.argsort(-np.abs(m[ia, ib]))[:N_TOP]
        rows = [f"{labels[ia[k]][0]} Z{labels[ia[k]][1]:<3} {labels[ib[k]][0]} "
                f"Z{labels[ib[k]][1]:<3} {m[ia[k], ib[k]]:+.3f}" for k in o]
        ax.axis("off")
        ax.text(0, 1, f"{NAME[method]}, CCS: {N_TOP} largest |correlation| "
                f"(dimensionless)\n\n" + "\n".join(rows), family="monospace", fontsize=9,
                va="top")
    fig.suptitle(f"Most correlated (corner, j) pairs, {variant}")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", default="d14s-T614")
    ap.add_argument("--covm86", default=None)
    args = ap.parse_args()
    run = study_run("aos/cwfs_covariance", f"evaluate_{args.variant.split('-')[0]}")
    m86 = covm86_sigma(args.covm86) if args.covm86 else None
    t = cc.load("terms", args.variant)
    n = t.groupby("method").n.first().to_dict()
    with PdfPages(run.path / "evaluate.pdf") as pdf:
        summary_page(pdf, args.variant, sigmas(args.variant, "CCS"), n)
        for frame in ("CCS", "OCS"):
            sigma_page(pdf, args.variant, frame, sigmas(args.variant, frame), m86)
        ratio_page(pdf, args.variant, sigmas(args.variant, "CCS"))
        common_page(pdf, args.variant, m86)
        hist_pages(pdf, args.variant, "CCS")
        for method, frame, jm in (("d2", "CCS", False), ("d2", "CCS", True),
                                  ("cf", "CCS", False), ("d2", "OCS", False),
                                  ("d2_fam", "CCS", False)):
            heat_page(pdf, args.variant, method, frame, jm)
        top_pairs_page(pdf, args.variant)
    print(run.path / "evaluate.pdf")


if __name__ == "__main__":
    main()
