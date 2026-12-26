"""Step 3d: is the rotator-dependent corner pattern stable in time?

Fits the `pattern_frame.py` rotator curves of the corner deviation (total - Batoid, OCS) from
the rotator pairs of ``visit_pairs_lut v23post-cells-10_10pt-az`` separately for the pointing
epochs A2, B and C, and by month, and compares them: rms of each curve, rms of the
differences, and the cosine between epochs. Pairs are at most 5 min apart, so a slow drift
cancels inside a pair; a change between epochs is a change of the rotator dependence itself.
Prints a table and writes ``pattern_epochs.pdf``. Run from the repository root::

    python aos/astro_state/code/pattern_epochs.py
"""
import sys
from pathlib import Path

import numpy as np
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

EPOCHS = {"A2 20260420-20260520": (20260420, 20260520), "B 20260601-20260714": (20260601, 20260714),
          "C 20261026-20261219": (20261026, 20261219)}


def main():
    vc = vr.variant_config(PF.V)
    zk = list(vc["zk_noll"])
    p = vpl.load_table("pairs", PF.V)
    q = p[p.kind == "rotator"].reset_index(drop=True)
    vis = np.unique(np.r_[q.visit_id_1, q.visit_id_2])
    ccd = cwfs_science.load_table("ccd_visits", vc["cwfs_variant"])
    ccd = ccd[ccd.visit.isin(vis)]
    tab = PF.wide(ccd, "dev_OCS", zk)
    cols = list(tab.columns)
    rot = ccd.groupby("visit").rot_tel_pos.median()
    groups = dict(EPOCHS)
    for m in sorted(set(q.day_obs // 100)):
        groups[f"month {m}"] = (m * 100 + 1, m * 100 + 31)
    cur, n = {}, {}
    for lab, (a, b) in groups.items():
        g = q[(q.day_obs >= a) & (q.day_obs <= b)]
        if len(g) < 1500:
            continue
        th1, th2 = rot.reindex(g.visit_id_1).to_numpy(), rot.reindex(g.visit_id_2).to_numpy()
        cur[lab], n[lab] = PF.curves(tab, g, th1, th2), len(g)
    rms = lambda x: np.sqrt(np.mean(x[:, PF.FREE] ** 2))  # noqa: E731
    labs = list(cur)
    lines = [f"rotator pairs by epoch and month (groups with at least 1500 pairs); curves as pattern_frame, "
             f"OCS, 60 corner terms x 16 knots"]
    lines.append(f"{'group':<24}{'pairs':>7}{'rms curve [µm]':>16}{'median error [µm]':>19}")
    for lab in labs:
        F, E = cur[lab]
        lines.append(f"{lab:<24}{n[lab]:>7d}{rms(F):>16.4f}{np.median(E[:, PF.FREE]):>19.4f}")
    lines += ["", "between groups: rms of the curve difference [µm] / cosine (dimensionless)"]
    for i, a in enumerate(labs):
        for b in labs[i + 1:]:
            Fa, Fb = cur[a][0][:, PF.FREE].ravel(), cur[b][0][:, PF.FREE].ravel()
            lines.append(f"  {a:<22} vs {b:<22} {np.sqrt(np.mean((Fa - Fb) ** 2)):.4f} / "
                         f"{Fa @ Fb / np.linalg.norm(Fa) / np.linalg.norm(Fb):+.3f}")
    text = "\n".join(lines)
    print(text)
    run = study_run("aos/astro_state", "pattern_epochs")
    (run.path / "summary.txt").write_text(text + "\n")
    with PdfPages(run.path / "pattern_epochs.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.96, "Rotator-dependent corner pattern by epoch", fontsize=14, va="top")
        fig.text(0.04, 0.90, __doc__.split("Prints")[0].strip(), fontsize=8.5, va="top", family="monospace")
        fig.text(0.04, 0.70, text, fontsize=6.5, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        for js in ([5, 6, 7, 8], [4, 9, 10, 11]):
            fig, ax = plt.subplots(4, 4, figsize=(11, 8.5), sharex=True, sharey="row")
            for r, j in enumerate(js):
                for k, raft in enumerate(RAFTS):
                    i = cols.index(f"z{j}_{raft}")
                    for lab, col in zip(EPOCHS, ["tab:blue", "tab:orange", "tab:green"]):
                        if lab in cur:
                            F, E = cur[lab]
                            ax[r, k].errorbar(PF.KNOTS, F[i], E[i], fmt="o-", ms=2.5, lw=1, color=col, label=lab)
                    ax[r, k].axhline(0, color="0.7", lw=0.5)
                    if r == 0:
                        ax[r, k].set_title(raft)
                    if k == 0:
                        ax[r, k].set_ylabel(f"Z{j} change [µm]")
                    if r == 3:
                        ax[r, k].set_xlabel("camera rotator angle [deg]")
            ax[0, 0].legend(fontsize=6)
            fig.suptitle("Corner deviation (total - Batoid) vs camera rotator angle by epoch (OCS, zero at 0 deg)",
                         fontsize=12)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print("wrote", run.path / "pattern_epochs.pdf")


if __name__ == "__main__":
    main()
