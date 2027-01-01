"""Does the spherical (Z11) deviation vary with elevation, and is any left after the MIW?

Corner sensors, science visits 20260420-20261219 (cwfs_science ``d14-sparse_ext20261219``):
Z11 deviation = zk_OCS - Batoid intrinsic per half-chip (SW0 extra-focal, SW1 intra-focal),
corner = mean of the two halves, "all" = mean of the four corners [µm]. Against elevation:

1. binned medians per 5 deg of elevation, per half-chip side and for the corner mean;
2. Huber slope on elevation over all visits and within night (both less the night median),
   with Pearson r and Spearman rho;
3. the elevation pairs of ``visit_pairs_lut v23post-cells-10_10pt-az``: Huber slope of the
   pair change in Z11 on the change in elevation (slow drifts cancel);
4. per band, the median deviation (the Batoid intrinsic is per band).

After the MIW: for i-band visits (the MIW is an i-band build), m = MIW - Batoid at each
half-chip (``miw d14s-A_50_34_i_fsm_sparse_with22``, the free 9-bin split, read at the true
OCS position as `miw_corner_rot.miw_true`), and the deviation left, dev - m. The MIW is
static, so it shifts the level only and cannot change an elevation slope.

FAM full field (``fam_tables d14-sparse``, k = 1-3 DZ fit relative to Batoid): the
field-constant Z11, DZ(k1, Z11), against elevation, same fits.

Run: python aos/astro_state/code/z11_elevation.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import pearsonr, spearmanr

from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products import catalog, value_added, visit_pairs_lut as vpl

sys.path.insert(0, str(Path(__file__).parent))
import miw_corner_rot as MR  # noqa: E402

CWFS = "d14-sparse_ext20261219"
DAY_OBS = (20260420, 20261219)
LUT = "v23post-cells-10_10pt-az"
RAFTS = ["R00", "R04", "R40", "R44"]
EL_BINS = np.arange(25, 91, 5)


def huber(y, x):
    m = np.isfinite(y) & np.isfinite(x)
    r = sm.RLM(y[m], sm.add_constant(x[m]), M=sm.robust.norms.HuberT()).fit()
    return r.params[1], r.bse[1], pearsonr(x[m], y[m])[0], spearmanr(x[m], y[m])[0], int(m.sum())


def load_corners():
    p = catalog.path("cwfs_science", CWFS)
    cols = ["visit", "day_obs", "detector", "raft", "band", "alt", "rot_tel_pos", "n_donuts", "thx_CCS_median",
            "thy_CCS_median", "zk_OCS_median_z11", "zk_intrinsic_OCS_median_z11"]
    t = pq.read_table(p / "ccd_visits.parquet", columns=cols).to_pandas()
    t = t[(t.day_obs >= DAY_OBS[0]) & (t.day_obs <= DAY_OBS[1]) & (t.n_donuts >= 3)].copy()
    t["dev"] = t.zk_OCS_median_z11 - t.zk_intrinsic_OCS_median_z11
    t["side"] = t.detector.str[-3:]
    va = value_added.visits(day_obs_range=DAY_OBS, columns=["visit_id"])
    va = value_added.join_consdb(va, groups=("meta",))
    sci = set(va.visit_id[va.img_type == "science"])
    return t[t.visit.isin(sci)].copy()


def main():
    run = study_run("aos/astro_state", "z11_elevation")
    t = load_corners()
    el_unit = "deg" if t.alt.abs().max() > 3 else "rad"
    t["el"] = t.alt if el_unit == "deg" else np.degrees(t.alt)
    wide = t.pivot_table(index=["visit", "day_obs", "band", "el"], columns=["raft", "side"], values="dev")
    side_mean = {s: wide.xs(s, axis=1, level="side").mean(axis=1) for s in ("SW0", "SW1")}
    corner_all = wide.T.groupby(level="raft").mean().T.mean(axis=1)
    vis = wide.index.to_frame(index=False)
    series = {"SW0 (extra), 4-corner mean": side_mean["SW0"].to_numpy(),
              "SW1 (intra), 4-corner mean": side_mean["SW1"].to_numpy(),
              "SW0+SW1, 4-corner mean": corner_all.to_numpy()}
    L = [f"Science visits with corner Z11: {len(vis)} (count), elevation from cwfs_science alt [{el_unit}]", ""]
    L.append("1-2. Z11 deviation relative to Batoid [µm]: median, nMAD; Huber slope on elevation [µm per 10 deg] "
             "all visits / within night; Pearson r, Spearman rho (all)")
    el = vis.el.to_numpy()
    night = vis.day_obs.to_numpy()
    fits = {}
    for k, y in series.items():
        b, e, r, rho, n = huber(y, el)
        yw = y - pd.Series(y).groupby(night).transform("median").to_numpy()
        ew = el - pd.Series(el).groupby(night).transform("median").to_numpy()
        bw, ebw, rw, rhow, nw = huber(yw, ew)
        fits[k] = (b, e, bw, ebw)
        L.append(f"   {k:28s} median {np.nanmedian(y):+.4f}, nMAD {nmad(y[np.isfinite(y)]):.4f}; slope "
                 f"{10 * b:+.4f} ± {10 * e:.4f} / within night {10 * bw:+.4f} ± {10 * ebw:.4f}; r {r:+.3f}, "
                 f"rho {rho:+.3f}, n {n}")
    # binned medians
    binned = {}
    for k, y in series.items():
        idx = np.digitize(el, EL_BINS)
        binned[k] = [(EL_BINS[i - 1] + 2.5, np.nanmedian(y[idx == i]), (idx == i).sum())
                     for i in range(1, len(EL_BINS)) if (idx == i).sum() >= 100]
    L.append("   binned medians (elevation bin centre [deg]: SW0+SW1 4-corner mean Z11 [µm], n): "
             + "; ".join(f"{c:.0f}: {m:+.4f} ({n})" for c, m, n in binned["SW0+SW1, 4-corner mean"]))
    # 3. elevation pairs
    pairs = vpl.load_table("pairs", LUT)
    pe = pairs[pairs.kind == "elevation"]
    zmap = pd.Series(corner_all.to_numpy(), index=vis.visit.to_numpy())
    dz = zmap.reindex(pe.visit_id_2).to_numpy() - zmap.reindex(pe.visit_id_1).to_numpy()
    b, e, r, rho, n = huber(dz, pe.d_el_deg.to_numpy())
    L += ["", f"3. Elevation pairs: change in 4-corner mean Z11 on change in elevation: {10 * b:+.4f} ± {10 * e:.4f} µm "
          f"per 10 deg; Pearson r {r:+.3f}, Spearman rho {rho:+.3f}, n {n}; median |Δel| "
          f"{np.median(np.abs(pe.d_el_deg)):.1f} deg"]
    # 4. per band
    L += ["", "4. Per band: median 4-corner mean Z11 deviation [µm] (n): " + "; ".join(
        f"{bd} {np.nanmedian(corner_all[vis.band.to_numpy() == bd]):+.4f} ({(vis.band == bd).sum()})"
        for bd in sorted(vis.band.dropna().unique()))]
    # After the MIW: i band
    ti = t[t.band == "i"].copy()
    pos = t.groupby("detector")[["thx_CCS_median", "thy_CCS_median"]].median()
    xc = pos.thx_CCS_median.reindex(ti.detector).to_numpy()
    yc = pos.thy_CCS_median.reindex(ti.detector).to_numpy()
    dec9 = MR.decomp(MR.MIW9)
    mi, _, _ = MR.miw_true(dec9, np.hypot(xc, yc), np.arctan2(yc, xc), ti.rot_tel_pos.to_numpy(float), [11])
    ti["m"] = mi[:, 0] - ti.zk_intrinsic_OCS_median_z11.to_numpy()
    ti["left"] = ti.dev - ti.m
    L += ["", "After the MIW (i band, per half-chip; m = MIW - Batoid) [µm]: median dev / m / dev - m"]
    for (r_, s_), g in ti.groupby(["raft", "side"]):
        L.append(f"   {r_} {s_}: {g.dev.median():+.4f} / {g.m.median():+.4f} / {g.left.median():+.4f} (n {len(g)})")
    cm = ti.groupby("visit")[["dev", "m", "left"]].mean()
    L.append(f"   all half-chips, per-visit mean: {cm.dev.median():+.4f} / {cm.m.median():+.4f} / {cm.left.median():+.4f}"
             f"; nMAD of dev - m {nmad(cm.left.dropna()):.4f} (n {len(cm)})")
    # FAM full field
    fp = catalog.path("fam_tables", "d14-sparse")
    f = pq.read_table(fp / "fits.parquet", columns=["day_obs", "seq_num", "alt", "band", "z1toz3_z11_c1",
                                                     "z1toz3_bad_fit"]).to_pandas()
    f = f[~f.z1toz3_bad_fit.astype(bool)]
    f["el"] = np.degrees(f.alt) if f.alt.abs().max() < 3 else f.alt
    bf, ef, rf, rhof, nf = huber(f.z1toz3_z11_c1.to_numpy(float), f.el.to_numpy(float))
    fw = f.z1toz3_z11_c1 - f.groupby("day_obs").z1toz3_z11_c1.transform("median")
    few = f.el - f.groupby("day_obs").el.transform("median")
    bfw, efw, *_ = huber(fw.to_numpy(float), few.to_numpy(float))
    L += ["", f"FAM full field, DZ(k1, Z11) relative to Batoid: median {f.z1toz3_z11_c1.median():+.4f} µm, nMAD "
          f"{nmad(f.z1toz3_z11_c1):.4f}, elevation {f.el.min():.0f}-{f.el.max():.0f} deg; slope {10 * bf:+.4f} ± "
          f"{10 * ef:.4f} µm per 10 deg (within night {10 * bfw:+.4f} ± {10 * efw:.4f}); r {rf:+.3f}, rho {rhof:+.3f}, "
          f"n {nf}"]
    text = "\n".join(L)
    print(text)
    (run.path / "z11_elevation.txt").write_text(text + "\n")
    with PdfPages(run.path / "z11_elevation.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.97, "Spherical (Z11) deviation against elevation, corners and FAM", fontsize=13, va="top")
        fig.text(0.04, 0.93, __doc__.split("Run:")[0], fontsize=7.2, va="top", family="monospace")
        import textwrap
        fig.text(0.04, 0.50, "\n".join(textwrap.fill(l, 165, subsequent_indent="      ") for l in L),
                 fontsize=6.2, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(11, 8.5))
        for k in series:
            c, m, _ = zip(*binned[k])
            axs[0].plot(c, m, "o-", label=k)
        axs[0].axhline(0, color="0.7", lw=0.8)
        axs[0].set_xlabel("elevation [deg]")
        axs[0].set_ylabel("Z11 deviation relative to Batoid, binned median [µm]")
        axs[0].set_title("Corner Z11 against elevation, science visits")
        axs[0].legend(fontsize=7)
        idx = np.digitize(f.el, EL_BINS)
        fb = [(EL_BINS[i - 1] + 2.5, f.z1toz3_z11_c1[idx == i].median()) for i in range(1, len(EL_BINS))
              if (idx == i).sum() >= 20]
        axs[1].plot(*zip(*fb), "o-", color="k")
        axs[1].axhline(0, color="0.7", lw=0.8)
        axs[1].set_xlabel("elevation [deg]")
        axs[1].set_ylabel("DZ(k1, Z11) relative to Batoid, binned median [µm]")
        axs[1].set_title("FAM field-constant Z11 against elevation")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", run.path / "z11_elevation.pdf")


if __name__ == "__main__":
    main()
