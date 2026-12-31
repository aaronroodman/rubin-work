"""Corner deviation as a function of exact position inside each CWFS half-chip.

Reads ``donuts.parquet`` from a ``chip_donuts`` run of this study. Per donut, the CCS
deviation (measured minus Batoid intrinsic, µm) is split into

- the visit's half-chip median (the optical state plus any per-corner offset), and
- the within-visit residual: donut minus its visit's half-chip median. The state and any
  constant offset cancel; what is left is structure across the chip.

Maps are binned medians at true CCS position, both halves of a corner in one panel. A
Huber plane fit per half-chip gives the residual's gradient [µm/mm], and a Huber fit of the
residual on the intrinsic's own within-visit spread gives a dimensionless scale error of
the intrinsic (a field-position or scale error in the intrinsic would show there).

Run: python aos/astro_state/code/chip_maps.py <chip_donuts run dir>
"""
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import binned_statistic_2d

from rubinwork.common import study_run
from rubinwork.common.utils import nmad

ZK = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15]
RAFTS = ["R00", "R04", "R40", "R44"]
MM_PER_DEG = 180.0      # 0.2 arcsec per 10 µm pixel
BIN_DEG = 0.012         # about 2.2 mm
MIN_N = 30              # donuts per bin


def huber(y, X):
    m = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    r = sm.RLM(y[m], X[m], M=sm.robust.norms.HuberT()).fit()
    return r.params, r.bse


def prepare(d):
    for side in ("dev", "intr"):
        for j in ZK:
            med = d.groupby(["visit", "det_name"])[f"{side}_z{j}"].transform("median")
            d[f"{side}res_z{j}"] = d[f"{side}_z{j}"] - med
    nv = d.groupby(["visit", "det_name"]).visit.transform("size")
    return d[nv >= 3].copy()


def stats_table(d):
    rows = []
    for det, g in d.groupby("det_name"):
        x = (g.thx_ccs - g.thx_ccs.median()).to_numpy() * MM_PER_DEG
        y = (g.thy_ccs - g.thy_ccs.median()).to_numpy() * MM_PER_DEG
        for j in ZK:
            res = g[f"devres_z{j}"].to_numpy(float)
            p, e = huber(res, np.column_stack([np.ones_like(x), x, y]))
            q, f = huber(res, np.column_stack([np.ones_like(x), g[f"intrres_z{j}"].to_numpy(float)]))
            ptp = (np.abs(p[1]) * np.ptp(x) + np.abs(p[2]) * np.ptp(y))
            rows.append(dict(det=det, z=j, n=len(g), offset=np.nanmedian(g[f"dev_z{j}"]),
                             noise=nmad(res), gx=p[1], egx=e[1], gy=p[2], egy=e[2],
                             plane_ptp=ptp, intr_ptp=np.nanpercentile(g[f"intr_z{j}"], 99)
                             - np.nanpercentile(g[f"intr_z{j}"], 1), scale=q[1], escale=f[1]))
    return pd.DataFrame(rows)


def binned(g, col):
    xe = np.arange(g.thx_ccs.min(), g.thx_ccs.max() + BIN_DEG, BIN_DEG)
    ye = np.arange(g.thy_ccs.min(), g.thy_ccs.max() + BIN_DEG, BIN_DEG)
    med = binned_statistic_2d(g.thx_ccs, g.thy_ccs, g[col], "median", bins=[xe, ye])
    cnt = binned_statistic_2d(g.thx_ccs, g.thy_ccs, g[col], "count", bins=[xe, ye])
    s = med.statistic.copy()
    s[cnt.statistic < MIN_N] = np.nan
    return xe, ye, s


def text_page(pdf, title, body):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.95, title, fontsize=15, va="top")
    fig.text(0.05, 0.89, body, fontsize=9, va="top", family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


def map_page(pdf, d, j, kind):
    col = f"devres_z{j}" if kind == "res" else f"dev_z{j}"
    maps = {r: [binned(d[d.det_name == f"{r}_{s}"], col) for s in ("SW0", "SW1")] for r in RAFTS}
    vals = np.concatenate([m[2][np.isfinite(m[2])] for r in RAFTS for m in maps[r]])
    if kind == "res":
        lim = np.nanpercentile(np.abs(vals), 99)
        vmin, vmax, cmap = -lim, lim, "RdBu_r"
    else:
        lim = np.nanpercentile(np.abs(vals), 99.5)
        vmin, vmax, cmap = -lim, lim, "RdBu_r"
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
    fig.subplots_adjust(hspace=0.32)
    for ax, r in zip(axs.flat, ["R40", "R44", "R00", "R04"]):
        for s, (xe, ye, st) in zip(("SW0", "SW1"), maps[r]):
            im = ax.pcolormesh(xe, ye, st.T, vmin=vmin, vmax=vmax, cmap=cmap, shading="flat")
            g = d[d.det_name == f"{r}_{s}"]
            ax.text(g.thx_ccs.median(), g.thy_ccs.median(), s, ha="center", va="center",
                    fontsize=9, color="0.2")
        ax.set_title(r, fontsize=12)
        ax.set_aspect("equal")
        ax.set_xlabel("thx CCS [deg]")
        ax.set_ylabel("thy CCS [deg]")
    what = ("Within-visit residual (donut minus its visit's half-chip median)" if kind == "res"
            else "Deviation (measured minus Batoid intrinsic)")
    fig.suptitle(f"Z{j} CCS: {what}, binned median per {BIN_DEG * MM_PER_DEG:.1f} mm bin", fontsize=13)
    fig.colorbar(im, ax=axs, shrink=0.8, label=f"Z{j} CCS [µm of wavefront]")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    src = Path(sys.argv[1])
    d = pd.read_parquet(src / "donuts.parquet")
    if "thx_CCS_deg" in d:
        d["thx_ccs"], d["thy_ccs"] = d.thx_CCS_deg, d.thy_CCS_deg
    else:  # 20261231_chip_donuts stored the Butler radians as thx_ccs
        d["thx_ccs"], d["thy_ccs"] = np.degrees(d.thx_ccs), np.degrees(d.thy_ccs)
    d = prepare(d)
    run = study_run("aos/astro_state", "chip_maps")
    st = stats_table(d)
    st.to_csv(run.path / "chip_stats.csv", index=False)
    pd.set_option("display.width", 200)
    tab = st.assign(**{c: st[c].round(4) for c in ["offset", "noise", "gx", "egx", "gy", "egy",
                                                     "plane_ptp", "intr_ptp", "scale", "escale"]})
    print(tab.to_string(index=False))
    n_vis, n_don = d.visit.nunique(), len(d)
    off = st.pivot(index="det", columns="z", values="offset")
    summary = textwrap.dedent(f"""\
        Question: is the corner offset c a per-corner offset of the measured wavefront that
        also varies with position inside the wavefront CCDs?

        Data: {n_don} donuts (count) from {n_vis} visits (count), one visit in six of
        20260420-20261219, cwfs_science d14-sparse_ext20261219 collections, cwfs_science
        quality mask. SW0 is extra-focal, SW1 intra-focal. Positions and Zernikes in CCS.

        Per donut: deviation = measured minus Batoid intrinsic [µm]. Within-visit residual =
        deviation minus the median over that visit's donuts on the same half-chip. The state
        and any constant per-corner offset cancel in the residual.

        Median deviation per half-chip [µm of wavefront]:
        """) + off.round(3).to_string() + textwrap.dedent(f"""

        Columns of the per-half-chip fit table (chip_stats.csv): noise = nMAD of the donut
        residual [µm]; gx, gy = Huber plane gradient of the residual [µm/mm] with errors;
        plane_ptp = plane change across the donuts' extent [µm]; intr_ptp = 1-99 pct range of
        the intrinsic over the chip [µm]; scale = Huber slope of the deviation residual on the
        intrinsic residual (dimensionless; 0 if the intrinsic's variation across the chip is
        right).
        """)
    with PdfPages(run.path / "chip_maps.pdf") as pdf:
        text_page(pdf, "Corner deviation inside the wavefront CCDs", summary)
        text_page(pdf, "Per-half-chip fits", tab[["det", "z", "noise", "gx", "egx", "gy", "egy",
                                                   "plane_ptp", "intr_ptp", "scale", "escale"]]
                  .to_string(index=False))
        text_page(pdf, "Maps", textwrap.dedent("""\
            Two pages per Zernike, the four corners at their true CCS positions with both
            half-chips in each panel.

            First page: the deviation itself, binned median. It holds the per-corner offset
            plus the state averaged over the sample, so a step between SW0 and SW1 is the
            intra/extra difference.

            Second page: the within-visit residual, binned median. Zero everywhere if the
            deviation is constant across each half-chip within a visit. Color range is the
            99th percentile of |binned median|, shared by the four panels.

            Bins with fewer than 30 donuts (count) are blank."""))
        for j in ZK:
            map_page(pdf, d, j, "dev")
            map_page(pdf, d, j, "res")
    print("wrote", run.path / "chip_maps.pdf")


if __name__ == "__main__":
    main()
