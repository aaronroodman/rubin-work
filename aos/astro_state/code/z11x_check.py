"""Plan 3h steps 1-3: what extra-focal Z11 changes in the FAM tables, the MIW and the corners.

1. FAM: field-constant DZ(k1, Z11) of ``fam_tables d14-sparse`` (side mean) against
   ``d14-sparse-z11x`` (extra side), relative to Batoid [µm]: level, scatter and the Huber
   slopes on intra and extra blur (visit medians of the donut table's per-side blur),
   over all visits and within night.
2. MIW: the d14s and d14sx 9-bin builds. The Z11 map (``intrinsic_split_maps``, OCS part) of
   each 5-bin split, median and spread over the field and the new minus old; and the
   mode-8 amplitude (M2 dz / Cam dz pair, as `mode8_iq.amplitude`) of the per-visit
   50/34 states (``dz_fits.parquet``).
3. Corners, science visits (cwfs_science ``d14-sparse_ext20261219``): the corner Z11
   deviation as the LUT used it (mean of SW0 and SW1, minus Batoid) against the extra-
   focal form (SW0 minus Batoid minus m, m = new MIW - i-band Batoid at the corner, as
   ``visit_pairs_lut`` ``corner_z11``): level, scatter, and Huber slopes on mean blur,
   elevation [per 10 deg] and rotator angle [per 10 deg], with Pearson r and Spearman rho.

Run: python aos/astro_state/code/z11x_check.py
"""
import sys
import textwrap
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
from rubinwork.products import catalog
from rubinwork.products.visit_pairs_lut.builders.build import corner_z11_correction
from rubinwork import visit_pairs as VP

sys.path.insert(0, str(Path(__file__).parent))
import fam_corner_astig as FC  # noqa: E402
import mode8_iq as M8  # noqa: E402

FAM = {"side mean": ("d14-sparse", "20261203"), "extra Z11": ("d14-sparse-z11x", "20270102")}
MIW9 = {"side mean": ("d14s-A_50_34_i_fsm_sparse_with22", "20261203"),
        "extra Z11": ("d14sx-A_50_34_i_fsm_sparse_with22", "20270102")}
MIW5 = {"side mean": ("d14s-A_50_34_i_fsm_with22_5rot", "20261203"),
        "extra Z11": ("d14sx-A_50_34_i_fsm_with22_5rot", "20270102")}
CWFS = "d14-sparse_ext20261219"
DAY_OBS = (20260420, 20261219)
ZK = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]


def huber(y, X):
    X = np.asarray(X, float).reshape(len(y), -1)
    m = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    r = sm.RLM(y[m], sm.add_constant(X[m]), M=sm.robust.norms.HuberT()).fit()
    return r.params[1:], r.bse[1:], m


def fam_blur(variant, build):
    pf = pq.ParquetFile(catalog.path("fam_tables", variant, build) / "donuts.parquet")
    rows = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["day_obs", "seq_num", "blur_intra", "blur_extra"])
        rows.append((t["day_obs"][0].as_py(), t["seq_num"][0].as_py(),
                     np.median(t["blur_intra"].to_numpy()), np.median(t["blur_extra"].to_numpy())))
    return pd.DataFrame(rows, columns=["day_obs", "seq_num", "bi", "be"])


def main():
    run = study_run("aos/astro_state", "z11x_check")
    L = ["Plan 3h steps 1-3: extra-focal Z11", ""]
    # 1. FAM
    blur = fam_blur(*FAM["side mean"])
    L.append("1. FAM DZ(k1, Z11) relative to Batoid [µm]: median, nMAD; Huber on intra blur, extra blur "
             "[µm per arcsec], all / within night")
    fam = {}
    for lab, (v, b) in FAM.items():
        f = pq.read_table(catalog.path("fam_tables", v, b) / "fits.parquet",
                          columns=["day_obs", "seq_num", "z1toz3_z11_c1", "z1toz3_bad_fit"]).to_pandas()
        f = f[~f.z1toz3_bad_fit.astype(bool)].merge(blur, on=["day_obs", "seq_num"])
        fam[lab] = f
        y = f.z1toz3_z11_c1.to_numpy(float)
        p, e, _ = huber(y, f[["bi", "be"]].to_numpy(float))
        w = f.assign(**{c: f[c] - f.groupby("day_obs")[c].transform("median") for c in ("z1toz3_z11_c1", "bi", "be")})
        pw, ew, _ = huber(w.z1toz3_z11_c1.to_numpy(float), w[["bi", "be"]].to_numpy(float))
        L.append(f"   {lab:10s} median {np.median(y):+.4f}, nMAD {nmad(y):.4f}, n {len(y)}; intra blur "
                 f"{p[0]:+.4f} ± {e[0]:.4f}, extra blur {p[1]:+.4f} ± {e[1]:.4f} / within night "
                 f"{pw[0]:+.4f} ± {ew[0]:.4f}, {pw[1]:+.4f} ± {ew[1]:.4f}")
    # 2. MIW
    L += ["", "2. MIW, 5-bin split Z11 map (OCS part) [µm]: median over the field, and 5-95 pct range"]
    maps = {}
    for lab, (v, b) in MIW5.items():
        mp = pd.read_parquet(catalog.path("miw", v, b) / "intrinsic_split_maps.parquet", columns=["thx_deg", "thy_deg", "Z11_OCS"])
        maps[lab] = mp
        q = np.nanpercentile(mp.Z11_OCS, [5, 50, 95])
        L.append(f"   {lab:10s} median {q[1]:+.4f}, 5-95 pct {q[0]:+.4f} to {q[2]:+.4f}")
    dm = maps["extra Z11"].merge(maps["side mean"], on=["thx_deg", "thy_deg"], suffixes=("_new", "_old"))
    dd = dm.Z11_OCS_new - dm.Z11_OCS_old
    L.append(f"   new - old: median {np.nanmedian(dd):+.4f}, nMAD {nmad(dd.dropna()):.4f}, 5-95 pct "
             f"{np.nanpercentile(dd, 5):+.4f} to {np.nanpercentile(dd, 95):+.4f} (n {dd.notna().sum()} grid points)")
    A, w, V, s = M8.basis()
    L.append("   mode-8 amplitude of the per-visit 50/34 FAM states [µm of M2 dz]: median, nMAD")
    names = [f"dof_{n}" for n in FC.NAMES[:10]]
    for lab, (v, b) in MIW9.items():
        root = catalog.path("miw", v, b) / "build"
        st = pd.concat([pd.read_parquet(p / "dz_fits.parquet", columns=["bad_fit"] + names) for p in sorted(root.glob("rot_*"))])
        st = st[~st.bad_fit.astype(bool)]
        a8 = M8.amplitude(st[names].to_numpy(float), w, V)
        L.append(f"   {lab:10s} {np.median(a8):+.1f}, nMAD {nmad(a8):.1f}, n {len(a8)}")
    # 3. Corners
    ccd = pq.read_table(catalog.path("cwfs_science", CWFS) / "ccd_visits.parquet",
                        columns=["visit", "day_obs", "detector", "raft", "band", "alt", "rot_tel_pos", "n_donuts",
                                 "blur_median", "zk_OCS_median_z11", "zk_intrinsic_OCS_median_z11"]).to_pandas()
    ccd = ccd[(ccd.day_obs >= DAY_OBS[0]) & (ccd.day_obs <= DAY_OBS[1]) & (ccd.n_donuts >= 3)]
    vis = ccd.visit.unique()
    old = VP.corner_deviation(ccd, vis, zk_noll=[11])
    corr, info = corner_z11_correction(ccd, vis, [11], {"side": "extra", "miw": "@".join(MIW5["extra Z11"])})
    new = (old - corr.reindex(index=old.index, columns=old.columns)).dropna()
    meta = ccd.groupby("visit").agg(day_obs=("day_obs", "first"), el=("alt", "first"), rot=("rot_tel_pos", "median"),
                                    blur=("blur_median", "mean"))
    L += ["", f"3. Corner Z11 deviation, science visits [µm]; m = new MIW - i-band Batoid at rotator 0 per corner: "
          + ", ".join(f"{r} {x:+.4f}" for r, x in info["m_rot0_um"].items())]
    res = {}
    for lab, z in (("LUT form (side mean - Batoid)", old.loc[new.index]), ("extra form (SW0 - Batoid - m)", new)):
        y = z.mean(axis=1)
        d = meta.reindex(y.index)
        res[lab] = (y, d)
        parts = [f"median {y.median():+.4f}, nMAD {nmad(y):.4f}"]
        for x, scale, unit in (("blur", 1.0, "per arcsec of mean blur"), ("el", 10.0, "per 10 deg of elevation"),
                               ("rot", 10.0, "per 10 deg of rotator")):
            p, e, m = huber(y.to_numpy(float), d[x].to_numpy(float) / scale)
            parts.append(f"{p[0]:+.4f} ± {e[0]:.4f} {unit} (r {pearsonr(d[x][m], y[m])[0]:+.3f}, "
                         f"rho {spearmanr(d[x][m], y[m])[0]:+.3f})")
        L.append(f"   {lab:32s} " + "; ".join(parts) + f"; n {len(y)}")
        L.append("      per corner median: " + ", ".join(f"{r} {z[f'z11_{r}'].median():+.4f}" for r in VP.RAFTS))
    text = "\n".join(L)
    print(text)
    (run.path / "z11x_check.txt").write_text(text + "\n")
    with PdfPages(run.path / "z11x_check.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.97, "Plan 3h steps 1-3: extra-focal Z11 in the FAM tables, the MIW and the corners",
                 fontsize=13, va="top")
        fig.text(0.04, 0.93, textwrap.dedent(__doc__.split("Run:")[0]), fontsize=7.2, va="top", family="monospace")
        fig.text(0.04, 0.55, "\n".join(textwrap.fill(l, 165, subsequent_indent="         ") for l in L),
                 fontsize=6, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(11, 8.5))
        edges = np.arange(0.6, 2.01, 0.1)
        for lab, f in fam.items():
            bm = (f.bi + f.be) / 2
            idx = np.digitize(bm, edges)
            b = [((edges[i - 1] + edges[i]) / 2, f.z1toz3_z11_c1[idx == i].median()) for i in range(1, len(edges))
                 if (idx == i).sum() >= 20]
            axs[0].plot(*zip(*b), "o-", label=lab)
        axs[0].set_xlabel("FAM mean blur, (intra + extra) / 2 [arcsec]")
        axs[0].set_ylabel("FAM DZ(k1, Z11) relative to Batoid, binned median [µm]")
        axs[0].set_title("FAM field-constant Z11 against blur")
        axs[0].legend(fontsize=8)
        for lab, (y, d) in res.items():
            idx = np.digitize(d.blur, edges)
            b = [((edges[i - 1] + edges[i]) / 2, np.median(y[idx == i])) for i in range(1, len(edges))
                 if (idx == i).sum() >= 100]
            axs[1].plot(*zip(*b), "o-", label=lab)
        axs[1].axhline(0, color="0.7", lw=0.8)
        axs[1].set_xlabel("corner mean blur [arcsec]")
        axs[1].set_ylabel("corner Z11 deviation, 4-corner mean, binned median [µm]")
        axs[1].set_title("Corner Z11 deviation against blur, science visits")
        axs[1].legend(fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", run.path / "z11x_check.pdf")


if __name__ == "__main__":
    main()
