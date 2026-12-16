"""sqrt(Variance of Z_j) per corner from second differences, several cwfs_covariance
variants on one plot. CCS, µm of wavefront.

Page 1 has every (corner, j) term; page 2 only the Noll j every variant fits; page 3 the
median over corners and the part common to the 4 corners, per j. Writes
``compare_variants.pdf`` into the run directory.

Usage::

    python aos/cwfs_covariance/code/compare_variants.py \\
        --variant d14s-T614 --variant d13-T614 --variant d12-T614
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from evaluate import common_part  # noqa: E402  (this study's code/)
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import cwfs_covariance as cc  # noqa: E402

DESCRIPTION = {"d14s-T614": "Danish 1.4 sparse (d14s)", "d13-T614": "Danish 1.3 dense (d13)",
               "d12-T614": "Danish 1.2 dense (d12)",
               "d13ai-T614": "AIDonut dense (d13ai)"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--frame", default="CCS", choices=["CCS", "OCS"])
    ap.add_argument("--label", default="compare_variants")
    args = ap.parse_args()
    run = study_run("aos/cwfs_covariance", args.label)

    sig = {}
    for v in args.variant:
        t = cc.load("terms", v)
        t = t[(t.method == "d2") & (t.frame == args.frame)]
        sig[v] = {(a, int(j)): s for a, j, s in zip(t.corner, t.j, t.sigma_um)}
    every = sorted(set().union(*sig.values()))
    common = sorted(set.intersection(*(set(s) for s in sig.values())))
    names = ", ".join(DESCRIPTION.get(v, v) for v in sig)

    with PdfPages(run.path / "compare_variants.pdf") as pdf:
        for labels, which in ((every, "all terms"), (common, "only the Noll j fit in every variant")):
            x = {q: i for i, q in enumerate(labels)}
            fig, ax = plt.subplots(figsize=(18, 7), layout="constrained")
            for n, (v, s) in enumerate(sig.items()):
                for a in cc.CORNERS:
                    q = [p for p in labels if p[0] == a and p in s]
                    ax.plot([x[p] for p in q], [s[p] for p in q], "o-", ms=4, lw=1.0,
                            color=f"C{n}", label=DESCRIPTION.get(v, v) if a == cc.CORNERS[0] else None)
            ax.set_yscale("log")
            ax.set_ylabel("sqrt(Variance of Z_j) [µm]")
            ax.set_xticks(range(len(labels)), [f"{a} Z{j}" for a, j in labels], rotation=90,
                          fontsize=7)
            for i in range(1, len(labels)):
                if labels[i][0] != labels[i - 1][0]:
                    ax.axvline(i - 0.5, color="0.6", lw=0.6)
            ax.grid(axis="y", alpha=0.3)
            ax.legend(fontsize=8)
            ax.set_title(f"sqrt(Variance of Z_j) per corner, Second Differences (d2), {args.frame}, "
                         f"{which}: {names}")
            pdf.savefig(fig)
            plt.close(fig)

        js = sorted({j for s in sig.values() for _, j in s})
        fig, ax = plt.subplots(figsize=(14, 6.5), layout="constrained")
        for n, v in enumerate(sig):
            labels, m = cc.matrix(v, "d2", args.frame)
            cp = common_part(labels, m)
            q = [j for j in js if j in cp]
            ax.plot([js.index(j) for j in q], [cp[j][0] for j in q], "o-", color=f"C{n}",
                    lw=1.0, label=f"{DESCRIPTION.get(v, v)}: median over corners of sigma")
            ax.plot([js.index(j) for j in q], [cp[j][1] for j in q], "o--", color=f"C{n}",
                    lw=1.0, mfc="none",
                    label=f"{DESCRIPTION.get(v, v)}: sigma of the part common to the 4 corners")
        ax.set_xticks(np.arange(len(js)), [f"Z{j}" for j in js])
        ax.set_yscale("log")
        ax.set_ylabel("sigma [µm]")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        ax.set_title(f"sigma of Z_j per corner and of its part common to the 4 corners, Second "
                     f"Differences (d2), {args.frame}: {names}")
        pdf.savefig(fig)
        plt.close(fig)
    print(run.path / "compare_variants.pdf")


if __name__ == "__main__":
    main()
