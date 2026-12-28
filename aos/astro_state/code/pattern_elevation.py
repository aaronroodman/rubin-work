"""Plan 3e, 2a: does the rotator-dependent corner pattern scale with elevation?

Fits the `pattern_frame.py` rotator curves of the corner deviation (total − Batoid, OCS)
from the rotator pairs of ``visit_pairs_lut v23post-cells-10_10pt-az`` in six elevation
bins of equal pair count. A camera-fixed term gives the same curves at every elevation; the
lateral camera-gravity term scales as sin z (z = 90 deg − elevation). Each bin's curves are
fitted as s × (all-pairs curves); s is then fitted against sin z, s = a + b sin z (Huber),
and a pure sin z scaling (s ∝ sin z) and a constant (s = 1) are compared by chi2.
Prints a table and writes ``pattern_elevation.pdf``. Run from the repository root::

    python aos/astro_state/code/pattern_elevation.py
"""
import sys
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pattern_frame as PF  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import cwfs_science, visit_pairs_lut as vpl  # noqa: E402
from rubinwork.products.visit_pairs_lut import reader as vr  # noqa: E402
from rubinwork.visit_pairs import RAFTS  # noqa: E402

N_BINS = 6


def scale(F, E, Fref):
    """Weighted LS scale s of F on Fref over the free knots, with its error."""
    f, e, r = F[:, PF.FREE].ravel(), E[:, PF.FREE].ravel(), Fref[:, PF.FREE].ravel()
    w = 1.0 / e ** 2
    s = np.sum(w * f * r) / np.sum(w * r * r)
    chi2 = np.sum(w * (f - s * r) ** 2)
    dof = f.size - 1
    err = np.sqrt(1.0 / np.sum(w * r * r) * max(chi2 / dof, 1.0))
    return s, err, chi2 / dof


def main():
    vc = vr.variant_config(PF.V)
    zk = list(vc["zk_noll"])
    p = vpl.load_table("pairs", PF.V)
    q = p[p.kind == "rotator"].reset_index(drop=True)
    q["el_mid"] = 0.5 * (q.el_1_deg + q.el_2_deg)
    vis = np.unique(np.r_[q.visit_id_1, q.visit_id_2])
    ccd = cwfs_science.load_table("ccd_visits", vc["cwfs_variant"])
    ccd = ccd[ccd.visit.isin(vis)]
    tab = PF.wide(ccd, "dev_OCS", zk)
    cols = list(tab.columns)
    rot = ccd.groupby("visit").rot_tel_pos.median()

    def curves_of(g):
        return PF.curves(tab, g, rot.reindex(g.visit_id_1).to_numpy(), rot.reindex(g.visit_id_2).to_numpy())

    Fall, Eall = curves_of(q)
    edges = np.quantile(q.el_mid, np.linspace(0, 1, N_BINS + 1))
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        g = q[(q.el_mid >= lo) & (q.el_mid <= hi)]
        F, E = curves_of(g)
        s, se, red = scale(F, E, Fall)
        el = np.median(g.el_mid)
        rows.append(dict(lo=lo, hi=hi, n=len(g), el=el, sinz=np.cos(np.radians(el)), s=s, se=se, red=red, F=F, E=E,
                         cos=(F[:, PF.FREE].ravel() @ Fall[:, PF.FREE].ravel())
                         / np.linalg.norm(F[:, PF.FREE]) / np.linalg.norm(Fall[:, PF.FREE])))
    sz = np.array([r["sinz"] for r in rows])
    s = np.array([r["s"] for r in rows])
    se = np.array([r["se"] for r in rows])
    X = sm.add_constant(sz)
    hub = sm.RLM(s, X, M=sm.robust.norms.HuberT()).fit()
    # Pure models on the scale factors, chi2 with the per-bin errors.
    chi_const = np.sum(((s - 1.0) / se) ** 2)
    k = np.sum(s * sz / se ** 2) / np.sum(sz ** 2 / se ** 2)
    chi_sinz = np.sum(((s - k * sz) / se) ** 2)
    pr, sr = stats.pearsonr(sz, s)[0], stats.spearmanr(sz, s)[0]

    lines = [f"rotator pairs n {len(q)} in {N_BINS} elevation bins of equal count; curves as pattern_frame "
             "(OCS, 60 corner terms x 16 knots)",
             f"{'elevation bin [deg]':<22}{'pairs':>7}{'median el [deg]':>17}{'sin z':>8}"
             f"{'scale s':>10}{'+-':>8}{'chi2/dof of s fit':>19}{'cosine with all':>17}"]
    for r in rows:
        lines.append(f"{r['lo']:6.1f} - {r['hi']:6.1f}{'':<7}{r['n']:>7d}{r['el']:>17.1f}{r['sinz']:>8.3f}"
                     f"{r['s']:>10.3f}{r['se']:>8.3f}{r['red']:>19.1f}{r['cos']:>17.3f}")
    lines += ["(s: scale of each bin's curves on the all-pairs curves, dimensionless; chi2/dof over 960 values "
              "with the bin's Huber errors)",
              "",
              f"Huber fit s = a + b sin z: a {hub.params[0]:+.3f} +- {hub.bse[0]:.3f}, b {hub.params[1]:+.3f} +- "
              f"{hub.bse[1]:.3f} (dimensionless); Pearson r {pr:+.3f}, Spearman rho {sr:+.3f} (s against sin z, "
              f"n {len(s)} bins)",
              f"s = 1 (camera-fixed, no elevation dependence): chi2/dof {chi_const / len(s):.2f} (dof {len(s)})",
              f"s = k sin z (lateral gravity only), k {k:.3f}: chi2/dof {chi_sinz / (len(s) - 1):.2f} (dof {len(s) - 1})",
              f"sin z over the bins runs {sz.min():.3f} to {sz.max():.3f}: pure sin z scaling predicts s from "
              f"{k * sz.min():.2f} to {k * sz.max():.2f}"]
    text = "\n".join(lines)
    print(text)
    run = study_run("aos/astro_state", "pattern_elevation")
    (run.path / "summary.txt").write_text(text + "\n")
    with PdfPages(run.path / "pattern_elevation.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.96, "Rotator-dependent corner pattern against elevation", fontsize=14, va="top")
        fig.text(0.04, 0.90, __doc__.split("Prints")[0].strip(), fontsize=8.5, va="top", family="monospace")
        fig.text(0.04, 0.66, text, fontsize=7, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.errorbar(sz, s, se, fmt="o", color="k", label="per elevation bin")
        x = np.linspace(0, max(sz) * 1.1, 50)
        ax.plot(x, hub.params[0] + hub.params[1] * x, color="tab:blue", label="Huber s = a + b sin z")
        ax.plot(x, k * x, color="tab:orange", ls="--", label="s = k sin z (lateral gravity)")
        ax.axhline(1.0, color="tab:green", ls=":", label="s = 1 (camera-fixed)")
        ax.set_xlabel("sin z (z = zenith angle), dimensionless")
        ax.set_ylabel("scale of the bin's rotator curves on all pairs, dimensionless")
        ax.set_title("Corner rotator-curve scale against sin(zenith angle)")
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)
        cmap = plt.get_cmap("viridis")
        for js in ([5, 6, 7, 8], [4, 9, 10, 11]):
            fig, axs = plt.subplots(4, 4, figsize=(11, 8.5), sharex=True, sharey="row")
            for ri, j in enumerate(js):
                for k_, raft in enumerate(RAFTS):
                    i = cols.index(f"z{j}_{raft}")
                    for b, r in enumerate(rows):
                        axs[ri, k_].plot(PF.KNOTS, r["F"][i], "o-", ms=2, lw=1, color=cmap(b / (len(rows) - 1)),
                                         label=f"El {r['lo']:.0f}-{r['hi']:.0f} deg")
                    axs[ri, k_].axhline(0, color="0.7", lw=0.5)
                    if ri == 0:
                        axs[ri, k_].set_title(raft)
                    if k_ == 0:
                        axs[ri, k_].set_ylabel(f"Z{j} change [µm]")
                    if ri == 3:
                        axs[ri, k_].set_xlabel("camera rotator angle [deg]")
            axs[0, 0].legend(fontsize=5)
            fig.suptitle("Corner deviation (total - Batoid) vs camera rotator angle by elevation bin "
                         "(OCS, zero at 0 deg)", fontsize=12)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print("wrote", run.path / "pattern_elevation.pdf")


if __name__ == "__main__":
    main()
