"""sqrt(Variance of DZ_kj) from second differences, several fam_covariance variants on one plot.

The x axis is the union of the variants' (k, j) terms, k then Noll j; a variant without a
term leaves a gap. The k = 1 sigma of the old LSST simulation (covM86, the part common to
the four corner wavefront sensors) is overplotted when given. CCS, µm of wavefront.

Writes ``compare_variants.pdf`` into the run directory.

Usage::

    python aos/fam_covariance/code/compare_variants.py \\
        --variant d14s-T614 --variant d13-T614 --variant d12-T614 \\
        --covm86 /sdf/home/r/roodman/notebooks/AOS/covM86.mat
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from evaluate import covm86_k1  # noqa: E402  (this study's code/)
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import fam_covariance as fc  # noqa: E402

DESCRIPTION = {"d14s-T614": "Danish 1.4 sparse (d14s)", "d13-T614": "Danish 1.3 dense (d13)",
               "d12-T614": "Danish 1.2 dense (d12)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--frame", default="CCS", choices=["CCS", "OCS"])
    ap.add_argument("--covm86", default=None)
    ap.add_argument("--label", default="compare_variants")
    args = ap.parse_args()
    run = study_run("aos/fam_covariance", args.label)

    sig = {}
    for v in args.variant:
        t = fc.load("terms", v)
        t = t[(t.method == "d2") & (t.frame == args.frame)]
        sig[v] = {(int(k), int(j)): s for k, j, s in zip(t.k, t.j, t.sigma_um)}
    every = sorted(set().union(*sig.values()))
    common = sorted(set.intersection(*(set(s) for s in sig.values())))

    with PdfPages(run.path / "compare_variants.pdf") as pdf:
        for labels, which in ((every, "all DZ_kj terms"),
                              (common, "only the Noll j fit in every variant")):
            x = {kj: i for i, kj in enumerate(labels)}
            fig, ax = plt.subplots(figsize=(18, 7), layout="constrained")
            # One connected line per focal order k for each variant, across its own terms.
            for n, (v, s) in enumerate(sig.items()):
                for k in sorted({k for k, _ in labels}):
                    kj = [q for q in labels if q[0] == k and q in s]
                    ax.plot([x[q] for q in kj], [s[q] for q in kj], "o-", ms=4, lw=1.0,
                            color=f"C{n}", label=DESCRIPTION.get(v, v) if k == 1 else None)
            if args.covm86:
                sim = covm86_k1(args.covm86)
                pts = sorted((x[(1, j)], s) for j, s in sim.items() if (1, j) in x)
                ax.plot(*zip(*pts), "k*-", ms=10, lw=1.0,
                        label="old LSST simulation (covM86), k = 1: part common to the 4 CWFS")
            ax.set_yscale("log")
            ax.set_ylabel("sqrt(Variance of DZ_kj) [µm]")
            ax.set_xticks(range(len(labels)), [f"k{k} Z{j}" for k, j in labels], rotation=90,
                          fontsize=5 if len(labels) > 80 else 7)
            for i in range(1, len(labels)):
                if labels[i][0] != labels[i - 1][0]:
                    ax.axvline(i - 0.5, color="0.6", lw=0.6)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            ax.set_title(f"sqrt(Variance of DZ_kj), Second Differences (d2), {args.frame}, "
                         f"{which}: " + ", ".join(DESCRIPTION.get(v, v) for v in sig))
            pdf.savefig(fig)
            plt.close(fig)
    print(run.path / "compare_variants.pdf")


if __name__ == "__main__":
    main()
