"""Step 3c test 3: the joint fit on the hexapod S-matrix test blocks.

Each S-matrix test block steps one hexapod DOF by a known Trim over 4-9 FAM triplets. Per
triplet, the in-focus leg gives the corner wavefront (``smatrix_ladders d14s`` ``cwfs_z``:
raft mean of the in-focus CWFS medians, OCS, from ``d14s-fam_infocus``) and the RubinTV
plate solve (``value_added`` pointing of the ``acq`` exposure). No collimation offset was
sent in 2025, so Δp = Δp^RTV.

Everything is centred on its block mean: the corner wavefront (which removes the
intrinsic), the pointing (which removes the TPOINT zero point and its slow error) and the
Trim. A scheme then recovers the centred state x̂', and the test is whether it follows the
commanded step: for the stepped DOF i the slope of x̂'_i on Trim_i should be 1, and the slope
of every other DOF on Trim_i should be 0. Schemes and weights as `joint_state.py`.

The block BLOCK-T378 20250513 seq 539-553 (``z11_sensitivity``) moves M2 dz and camera dz
together, opposite, and is left out.

Run from the repository root::

    python aos/astro_state/code/test_blocks.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from joint_state import (DOF_NAMES, DOF_UNITS, ZK_NOLL, estimator,  # noqa: E402
                         setup)

from rubinwork import visit_pairs as VP  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import smatrix_ladders  # noqa: E402
from rubinwork.products.value_added import reader as va  # noqa: E402

SCHEMES = [("22/12 wf, unweighted", 12, False, False),
           ("22/12 wf", 12, False, True),
           ("22/12 wf+pt", 12, True, True),
           ("22/14 wf", 14, False, True),
           ("22/14 wf+pt", 14, True, True)]
COLORS = ["#7f7f7f", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
SKIP = {"20250513_539"}                 # M2 dz and camera dz stepped together
# The DOF whose leakage matters most for each stepped DOF: its partner in the decenter pair.
PARTNER = {1: 6, 2: 7, 3: 8, 4: 9, 6: 1, 7: 2, 8: 3, 9: 4, 0: 5, 5: 0}


def load_blocks():
    L = smatrix_ladders.load("ladders", "d14s")
    T = smatrix_ladders.load("triplets", "d14s")
    Z = smatrix_ladders.load("cwfs_z", "d14s")
    L = L[(L.dof < 10) & ~L.ladder_id.isin(SKIP)]
    T = T[T.ladder.isin(L.ladder)].drop(columns=["ladder_id"], errors="ignore").merge(
        L[["ladder", "ladder_id", "dof", "block"]], on=["ladder", "block"])
    Z = Z[Z.frame == "OCS"]
    zw = Z.pivot_table(index=["day_obs", "seq_num"], columns=["corner", "j"], values="z_um")
    want = [(r, j) for r in VP.RAFTS for j in ZK_NOLL]
    zw = zw.reindex(columns=pd.MultiIndex.from_tuples(want)).dropna()
    T = T.merge(pd.DataFrame({"day_obs": [k[0] for k in zw.index],
                              "extra_seq": [k[1] for k in zw.index],
                              "row": range(len(zw))}), on=["day_obs", "extra_seq"])
    T["acq_id"] = T.day_obs.astype("int64") * 100000 + T.acq_seq
    v = va.visits((int(T.day_obs.min()), int(T.day_obs.max())),
                  columns=["pointing_dxel_arcsec", "pointing_del_arcsec", "colloff_ca_arcsec"])
    T = T.merge(v.rename(columns={"visit_id": "acq_id"}), on="acq_id", how="inner")
    T = T[T.pointing_del_arcsec.notna()]
    return T.reset_index(drop=True), zw.to_numpy(float)


def huber_slope(x, y):
    if np.ptp(x) == 0 or len(x) < 3:
        return np.nan, np.nan
    f = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
    return f.params[1], f.bse[1]


def main():
    run = study_run("aos/astro_state", "test_blocks")
    A, Q, w, V, C = setup()
    T, zall = load_blocks()
    if (T.colloff_ca_arcsec.fillna(0) != 0).any():
        raise RuntimeError("a test-block triplet has a collimation offset; Δp^coll needed")
    z = zall[T.row.to_numpy()]
    dp = T[["pointing_dxel_arcsec", "pointing_del_arcsec"]].to_numpy(float)
    trim = T[[f"dof{k}" for k in range(10)]].to_numpy(float)
    # Centre on the block mean.
    g = T.ladder_id.to_numpy()
    for lid in np.unique(g):
        m = g == lid
        z[m] -= z[m].mean(0)
        dp[m] -= dp[m].mean(0)
        trim[m] -= trim[m].mean(0)

    L = [f"Hexapod S-matrix test blocks, smatrix_ladders d14s: {T.ladder_id.nunique()} blocks, "
         f"{len(T)} triplets with an in-focus corner wavefront and a RubinTV plate solve; "
         "centred per block.",
         "Pointing check: Huber slope of the centred Δp on P·Trim, all triplets "
         "(dimensionless; 1 if the pointing follows the commanded hexapod move):"]
    pt_pred = trim @ Q[:, :10].T
    for a, an in enumerate(("cross-el", "el")):
        s_, e_ = huber_slope(pt_pred[:, a], dp[:, a])
        L.append(f"  {an}: {s_:.3f} ± {e_:.3f}; residual nMAD {nmad(dp[:, a] - pt_pred[:, a]):.2f} "
                 "arcsec")

    rows = []
    rec = {}
    for label, n, pt, wt in SCHEMES:
        M_wf, M_pt = estimator(A, Q, w, V, C, n, pt, wt)
        dev = (np.hstack([z, dp]) @ M_pt.T) if pt else z @ M_wf.T
        xh = -dev[:, :10]
        rec[label] = xh
        for i in sorted(T.dof.unique()):
            m = (T.dof == i).to_numpy()
            for k in range(10):
                s_, e_ = huber_slope(trim[m, i], xh[m, k])
                rows.append(dict(scheme=label, stepped=DOF_NAMES[i], dof=DOF_NAMES[k],
                                 slope=s_, err=e_, n=int(m.sum()),
                                 unit=f"{DOF_UNITS[k]}/{DOF_UNITS[i]}"))
    res = pd.DataFrame(rows)
    res.to_csv(run.path / "slopes.csv", index=False)

    L += ["", "Slope of the recovered DOF on the commanded Trim of the stepped DOF, pooled over "
          "its blocks (stepped: should be 1; partner in the decenter pair: should be 0):"]
    for i in sorted(T.dof.unique()):
        p = PARTNER[i]
        nm, pn = DOF_NAMES[i], DOF_NAMES[p]
        L.append(f"  {nm} ({int((T.dof == i).sum())} triplets):")
        for label, *_ in SCHEMES:
            r = res[(res.scheme == label) & (res.stepped == nm)].set_index("dof")
            L.append(f"    {label:22s} {nm} {r.slope[nm]:+.3f} ± {r.err[nm]:.3f}; {pn} "
                     f"{r.slope[pn]:+.3g} ± {r.err[pn]:.2g} {r.unit[pn]}")
    text = "\n".join(L)
    print(text)
    (run.path / "summary.txt").write_text(text + "\n")
    make_pdf(run.path / "test_blocks.pdf", text, T, trim, rec, res)


def make_pdf(path, text, T, trim, rec, res):
    steps = sorted(T.dof.unique())
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.02, 0.98, text, va="top", family="monospace", fontsize=6)
        pdf.savefig(fig)
        plt.close(fig)
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.92, "Joint fit on the hexapod S-matrix test blocks", fontsize=15,
                 weight="bold")
        fig.text(0.06, 0.86,
                 "Each S-matrix test block steps one hexapod DOF by a known Trim. Per FAM\n"
                 "triplet, the in-focus leg's corner wavefront and RubinTV plate solve go through\n"
                 "each recovery scheme, after centring everything on its block mean. The next page\n"
                 "shows, per stepped DOF, the slope of the recovered stepped DOF on its Trim (1 is\n"
                 "right) and of its partner in the M2-against-camera decenter pair (0 is right);\n"
                 "then the recovered stepped and partner DOF against the Trim, per scheme.",
                 va="top", fontsize=11)
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(2, 1, figsize=(11, 8.5))
        x = np.arange(len(steps))
        wd = 0.8 / len(SCHEMES)
        for k, ((label, *_), c) in enumerate(zip(SCHEMES, COLORS)):
            r = res[res.scheme == label]
            own = [r[(r.stepped == DOF_NAMES[i]) & (r.dof == DOF_NAMES[i])].slope.iloc[0]
                   for i in steps]
            par = [r[(r.stepped == DOF_NAMES[i]) & (r.dof == DOF_NAMES[PARTNER[i]])].slope.iloc[0]
                   * (1.0 if DOF_UNITS[i] == DOF_UNITS[PARTNER[i]] else np.nan) for i in steps]
            axs[0].bar(x - 0.4 + wd * (k + 0.5), own, wd, color=c, label=label)
            axs[1].bar(x - 0.4 + wd * (k + 0.5), par, wd, color=c, label=label)
        axs[0].axhline(1, color="0.4", lw=0.8)
        axs[1].axhline(0, color="0.4", lw=0.8)
        for ax in axs:
            ax.set_xticks(x, [DOF_NAMES[i] for i in steps])
        axs[0].set(ylabel="recovered / commanded (dimensionless)",
                   title="Slope of the recovered stepped DOF on its commanded Trim")
        axs[1].set(ylabel="partner per stepped (same units)",
                   title="Slope of the partner DOF (decenter pair) on the stepped Trim; "
                         "tilts against decenters left blank")
        axs[0].legend(fontsize=7, ncol=3)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        for i in steps:
            m = (T.dof == i).to_numpy()
            p = PARTNER[i]
            fig, axs = plt.subplots(1, 2, figsize=(11, 5))
            for ax, k in zip(axs, (i, p)):
                for (label, *_), c in zip(SCHEMES, COLORS):
                    ax.scatter(trim[m, i], rec[label][m, k], s=12, color=c, label=label)
                lim = np.nanmax(np.abs(trim[m, i])) * 1.15
                if k == i:
                    ax.plot([-lim, lim], [-lim, lim], color="0.5", lw=0.8)
                ax.axhline(0, color="0.7", lw=0.6)
                ax.set(xlabel=f"commanded {DOF_NAMES[i]} Trim, block-centred [{DOF_UNITS[i]}]",
                       ylabel=f"recovered {DOF_NAMES[k]}, block-centred [{DOF_UNITS[k]}]",
                       title=f"{DOF_NAMES[i]} test blocks: recovered {DOF_NAMES[k]}")
            axs[0].legend(fontsize=7)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
