"""Evaluate one fam_covariance build: intra minus extra against second differences.

Pages: summary; histograms of DZ_intra - DZ_extra and of the second differences for
every (k, j), CCS then OCS, six k across and four Noll j per page, each with its median
and nMAD; the correlation matrices (ie CCS, ie OCS, d2 CCS, d2 OCS) and d2 - ie; the
diagonals of the two methods and their ratio, with the k = 1 sigma of the old LSST
simulation (covM86) if given; 2-D histograms of the most correlated pairs of each method.

Writes ``evaluate.pdf`` into the run directory.

Usage::

    python aos/fam_covariance/code/evaluate.py --variant d14s-T614 --build 20261204 \\
        --covm86 /sdf/home/r/roodman/notebooks/AOS/covM86.mat
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io  # noqa: E402

from rubinwork.products import catalog, value_added  # noqa: E402
from rubinwork.products import fam_covariance as fc  # noqa: E402
from rubinwork.products.fam_covariance.builders.build_fam_covariance import (  # noqa: E402
    second_differences)

N_TOP = 24


def ie_differences(side_dz, frame, cols):
    """DZ_intra - DZ_extra per triplet, µm, as a `pandas.DataFrame`."""
    key = ["day_obs", "seq_num"]
    s = side_dz[side_dz.frame == frame]
    a = s[s.side == "intra"].set_index(key)[cols]
    b = s[s.side == "extra"].set_index(key)[cols]
    return (a - b).dropna()


def covm86_k1(path):
    """sigma of the part of the old LSST simulation's CWFS covariance common to all corners.

    ``covM`` is 76 x 76, nm^2: 4 corner wavefront sensors x Noll 4-22, sensor-major. The
    part fully correlated between the corners is field-constant, so it is the k = 1 term:
    its variance is the mean of the between-sensor covariances of each Noll j.

    Returns
    -------
    sigma : `dict` [`int`, `float`]
        Noll j -> sigma, µm of wavefront.
    """
    c = scipy.io.loadmat(path)["covM"]
    nz = 19
    out = {}
    for i, j in enumerate(range(4, 23)):
        v = np.mean([c[a * nz + i, b * nz + i] for a in range(4) for b in range(4) if a != b])
        out[j] = float(np.sqrt(max(v, 0.0))) / 1000.0
    return out


def hist_pages(pdf, d, ks, js, title, xlabel, scale=1.0):
    """Six k across, four Noll j per page; median and nMAD marked; scale divides nMAD."""
    for p0 in range(0, len(js), 4):
        pj = js[p0:p0 + 4]
        fig, axs = plt.subplots(len(pj), len(ks), figsize=(17, 2.6 * len(pj) + 1),
                                layout="constrained", squeeze=False)
        for r, j in enumerate(pj):
            for c, k in enumerate(ks):
                ax = axs[r, c]
                x = d[f"dz_z{j}_c{k}"].to_numpy()
                med, sig = np.median(x), nmad(x)
                lo, hi = np.percentile(x, [0.5, 99.5])
                ax.hist(np.clip(x, lo, hi), bins=np.linspace(lo, hi, 41), color="0.45")
                ax.axvline(med, color="C3", lw=1)
                for s_ in (-1, 1):
                    ax.axvline(med + s_ * sig, color="C0", lw=0.8, ls="--")
                ax.set_title(f"k{k} Z{j}: median {med:+.4f}, sigma {sig / scale:.4f}",
                             fontsize=7)
                ax.tick_params(labelsize=6)
        fig.supxlabel(xlabel)
        fig.suptitle(f"{title} (Noll {pj[0]} to {pj[-1]})")
        pdf.savefig(fig)
        plt.close(fig)


def pair_page(pdf, d, labels, c, title):
    """2-D histograms of the N_TOP most correlated pairs, (x - median) / nMAD."""
    cols = [f"dz_z{j}_c{k}" for k, j in labels]
    z = (d[cols] - d[cols].median()) / d[cols].apply(nmad)
    c = c.copy()
    np.fill_diagonal(c, 0)
    iu = np.triu_indices(len(labels), 1)
    order = np.argsort(-np.abs(c[iu]))[:N_TOP]
    fig, axs = plt.subplots(4, 6, figsize=(17, 11.5), layout="constrained")
    for ax, o in zip(axs.ravel(), order):
        a, b = iu[0][o], iu[1][o]
        ax.hist2d(np.clip(z[cols[a]], -4, 4), np.clip(z[cols[b]], -4, 4), bins=40,
                  range=[[-4, 4], [-4, 4]], norm=LogNorm(), cmap="viridis")
        ax.set_title(f"k{labels[a][0]} Z{labels[a][1]} vs k{labels[b][0]} Z{labels[b][1]}: "
                     f"rho {c[a, b]:+.2f}", fontsize=7)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=5)
    fig.supxlabel("(x - median) / nMAD, dimensionless, clipped to ±4")
    fig.suptitle(title)
    pdf.savefig(fig)
    plt.close(fig)


def heat(pdf, m, labels, title, vlim=1.0, cmap="RdBu_r", cbar="correlation (dimensionless)"):
    fig, ax = plt.subplots(figsize=(13, 12), layout="constrained")
    im = ax.imshow(m, cmap=cmap, vmin=-vlim, vmax=vlim, interpolation="nearest")
    tick = [f"k{k} Z{j}" for k, j in labels]
    ax.set_xticks(range(len(tick)), tick, rotation=90, fontsize=4)
    ax.set_yticks(range(len(tick)), tick, fontsize=4)
    nj = len({j for _, j in labels})
    for b in range(nj, len(labels), nj):
        ax.axhline(b - 0.5, color="k", lw=0.4)
        ax.axvline(b - 0.5, color="k", lw=0.4)
    fig.colorbar(im, ax=ax, shrink=0.8, label=cbar)
    ax.set_title(title)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", default="d14s-T614")
    ap.add_argument("--build", default="current")
    ap.add_argument("--label", default="evaluate")
    ap.add_argument("--covm86", default=None,
                    help="the old LSST simulation's CWFS covariance, covM86.mat, to overplot "
                    "its corner-common (k = 1) sigma")
    args = ap.parse_args()
    run = study_run("aos/fam_covariance", args.label)

    side_dz = fc.load("side_dz", args.variant, args.build)
    terms = fc.load("terms", args.variant, args.build)
    labels, _ = fc.matrix(args.variant, "ie", "CCS", build=args.build)
    ks = sorted({k for k, _ in labels})
    js = sorted({j for _, j in labels}, key=lambda j: [jj for _, jj in labels].index(j))
    cols = [f"dz_z{j}_c{k}" for k, j in labels]
    corr = {(m, f): fc.matrix(args.variant, m, f, kind="corr", build=args.build)[1]
            for m in ("ie", "d2") for f in ("CCS", "OCS")}

    pdf_path = run.path / "evaluate.pdf"
    with PdfPages(pdf_path) as pdf:
        # summary
        fig = plt.figure(figsize=(11, 8.5))
        lines = [f"fam_covariance {args.variant}@{args.build}", ""]
        for f in ("CCS", "OCS"):
            for m in ("ie", "d2"):
                t = terms[(terms.method == m) & (terms.frame == f)]
                lines.append(f"{m} {f}: n = {int(t.n.iloc[0])} "
                             f"{'triplets' if m == 'ie' else 'trios'}")
        lines.append("")
        lines.append("sigma per k, median over Noll j, µm of wavefront (CCS):")
        lines.append("   k    ie     d2    d2/ie (dimensionless)")
        ti = terms[(terms.method == "ie") & (terms.frame == "CCS")].set_index(["k", "j"])
        td = terms[(terms.method == "d2") & (terms.frame == "CCS")].set_index(["k", "j"])
        for k in ks:
            a, b = ti.loc[k].sigma_um, td.loc[k].sigma_um
            lines.append(f"  {k}  {a.median():.4f} {b.median():.4f}  {np.median(b / a):.3f}")
        off = np.abs(corr[("ie", "CCS")][np.triu_indices(len(labels), 1)])
        lines.append("")
        lines.append(f"ie CCS off-diagonal |correlation|: median {np.median(off):.3f}, "
                     f"95th pct {np.percentile(off, 95):.3f}, max {off.max():.3f}")
        dd = (corr[("d2", "CCS")] - corr[("ie", "CCS")])[np.triu_indices(len(labels), 1)]
        lines.append(f"d2 - ie correlation, CCS off-diagonal: median |diff| "
                     f"{np.median(np.abs(dd)):.3f}, 95th pct {np.percentile(np.abs(dd), 95):.3f}")
        fig.text(0.05, 0.95, "\n".join(lines), va="top", family="monospace", fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)

        # histograms: intra minus extra, then second differences
        cfg = fc.variant_config(args.variant)
        vis = pd.read_parquet(catalog.path("fam_tables", cfg["fam_variant"], cfg["fam_build"])
                              / "visits.parquet")
        trim = value_added.visits((int(side_dz.day_obs.min()), int(side_dz.day_obs.max())),
                                  columns=[f"dof{i}" for i in range(50)])
        d2 = {f: second_differences(side_dz, vis, trim, f, cols, cfg["d2_max_gap_min"])
              for f in ("CCS", "OCS")}
        for f in ("CCS", "OCS"):
            d = ie_differences(side_dz, f, cols)
            hist_pages(pdf, d, ks, js, f"Intra minus extra, {f}, {len(d)} triplets",
                       f"DZ_intra - DZ_extra, {f} [µm]; red: median (the offset removed), blue "
                       "dashed: median ± nMAD; sigma = nMAD / 2, the combined-DZ value; "
                       "range 0.5-99.5 percentiles", scale=2.0)
        for f in ("CCS", "OCS"):
            hist_pages(pdf, d2[f], ks, js, f"Second differences, {f}, {len(d2[f])} trios",
                       f"x[i+1] - 2 x[i] + x[i-1], combined DZ, {f} [µm]; red: median, blue "
                       "dashed: median ± nMAD; sigma = nMAD / sqrt(6); range 0.5-99.5 "
                       "percentiles", scale=np.sqrt(6))

        # correlation matrices
        for m, f in (("ie", "CCS"), ("ie", "OCS"), ("d2", "CCS"), ("d2", "OCS")):
            heat(pdf, corr[(m, f)], labels,
                 f"{'Intra minus extra' if m == 'ie' else 'Second differences'}, {f}: robust "
                 "correlation of the median-subtracted terms")
        heat(pdf, corr[("d2", "CCS")] - corr[("ie", "CCS")], labels,
             "Correlation, second differences minus intra-minus-extra, CCS", vlim=0.5,
             cbar="difference of correlations (dimensionless)")

        # diagonals
        fig, axs = plt.subplots(2, 1, figsize=(15, 9), layout="constrained")
        x = np.arange(len(labels))
        for f, ls in (("CCS", "-"), ("OCS", ":")):
            for m, col in (("ie", "C0"), ("d2", "C3")):
                t = terms[(terms.method == m) & (terms.frame == f)].set_index(["k", "j"])
                axs[0].plot(x, [t.loc[kj].sigma_um for kj in labels], ls, color=col,
                            marker=".", label=f"{m} {f}")
        if args.covm86:
            sim = covm86_k1(args.covm86)
            xs = [i for i, (k, j) in enumerate(labels) if k == 1 and j in sim]
            axs[0].plot(xs, [sim[labels[i][1]] for i in xs], "k*", ms=9,
                        label="old LSST simulation (covM86), k = 1: part common to the 4 CWFS")
        axs[0].set_yscale("log")
        axs[0].set_ylabel("sigma = sqrt(covariance diagonal) [µm]")
        axs[0].legend(fontsize=8)
        rat = [td.loc[kj].sigma_um / ti.loc[kj].sigma_um for kj in labels]
        axs[1].bar(x, rat, color="0.4")
        axs[1].axhline(1, color="k", lw=0.8)
        axs[1].set_ylabel("sigma d2 / sigma ie, CCS\n(dimensionless)")
        for ax in axs:
            ax.set_xticks(x, [f"k{k} Z{j}" for k, j in labels], rotation=90, fontsize=5)
            for b in range(len(js), len(labels), len(js)):
                ax.axvline(b - 0.5, color="0.6", lw=0.5)
        fig.suptitle("Diagonal of the two estimates: above 1 means noise beyond a minute "
                     "(slow jitter or non-linear drift)")
        pdf.savefig(fig)
        plt.close(fig)

        # most correlated pairs
        pair_page(pdf, ie_differences(side_dz, "CCS", cols), labels, corr[("ie", "CCS")],
                  f"Intra minus extra, CCS: the {N_TOP} most correlated pairs")
        pair_page(pdf, d2["CCS"], labels, corr[("d2", "CCS")],
                  f"Second differences, CCS: the {N_TOP} most correlated pairs")
    print(pdf_path)


if __name__ == "__main__":
    main()
