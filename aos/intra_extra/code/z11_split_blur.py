"""Corner Z11 (and Z14) intra/extra split against blur, elevation and rotator angle.

cwfs_science ``d14-sparse_ext20261219``, science visits 20260420-20261219. Per visit and corner
sensor: the split ΔZ = Z(SW1, intra-focal) - Z(SW0, extra-focal), each the half-chip median of
zk_OCS minus its Batoid intrinsic [µm]; the mean blur (SW0 + SW1) / 2 and the blur difference
SW1 - SW0 (half-chip median Danish blur [arcsec]). "Corner mean" averages the four corners.

1. the split per corner and per band;
2. Huber fits of the split, and of each side alone, on mean blur, on blur difference, and on
   both, over all visits and within night (both sides less the night median); Pearson r and
   Spearman rho for the one-variable fits;
3. the same against elevation and camera rotator angle, with both blur terms as controls;
4. Z14 alongside;
5. FAM (``fam_tables d14-sparse``, intra and extra fitted as pairs, so no per-side Z11): the
   paired field-constant DZ(k1, Z11) on intra and extra blur.

Run: python aos/intra_extra/code/z11_split_blur.py
"""
import textwrap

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
from rubinwork.products import catalog, value_added

CWFS = "d14-sparse_ext20261219"
DAY_OBS = (20260420, 20261219)
RAFTS = ["R00", "R04", "R40", "R44"]


def load():
    p = catalog.path("cwfs_science", CWFS)
    cols = ["visit", "day_obs", "detector", "raft", "band", "alt", "rot_tel_pos", "n_donuts", "blur_median"]
    for j in (11, 14):
        cols += [f"zk_OCS_median_z{j}", f"zk_intrinsic_OCS_median_z{j}"]
    t = pq.read_table(p / "ccd_visits.parquet", columns=cols).to_pandas()
    t = t[(t.day_obs >= DAY_OBS[0]) & (t.day_obs <= DAY_OBS[1]) & (t.n_donuts >= 3)].copy()
    va = value_added.visits(day_obs_range=DAY_OBS, columns=["visit_id"])
    va = value_added.join_consdb(va, groups=("meta",))
    t = t[t.visit.isin(set(va.visit_id[va.img_type == "science"]))].copy()
    for j in (11, 14):
        t[f"z{j}"] = t[f"zk_OCS_median_z{j}"] - t[f"zk_intrinsic_OCS_median_z{j}"]
    t["side"] = t.detector.str[-3:]
    w = t.pivot_table(index=["visit", "day_obs", "band", "alt", "rot_tel_pos", "raft"], columns="side",
                      values=["z11", "z14", "blur_median"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    out = w[["visit", "day_obs", "band", "alt", "rot_tel_pos", "raft"]].copy()
    for j in (11, 14):
        out[f"dz{j}"] = w[f"z{j}_SW1"] - w[f"z{j}_SW0"]
        out[f"z{j}_intra"], out[f"z{j}_extra"] = w[f"z{j}_SW1"], w[f"z{j}_SW0"]
    out["blur_mean"] = (w.blur_median_SW0 + w.blur_median_SW1) / 2
    out["blur_diff"] = w.blur_median_SW1 - w.blur_median_SW0
    out["el"] = out.alt if out.alt.abs().max() > 3 else np.degrees(out.alt)
    return out.dropna(subset=["dz11", "blur_mean", "blur_diff"])


def huber(y, X):
    X = np.atleast_2d(np.asarray(X, float).T).T if np.ndim(X) == 1 else np.asarray(X, float)
    m = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    r = sm.RLM(y[m], sm.add_constant(X[m]), M=sm.robust.norms.HuberT()).fit()
    return r.params[1:], r.bse[1:], int(m.sum())


def within(df, cols):
    return df.assign(**{c: df[c] - df.groupby("day_obs")[c].transform("median") for c in cols})


def corr(y, x):
    m = np.isfinite(y) & np.isfinite(x)
    return pearsonr(x[m], y[m])[0], spearmanr(x[m], y[m])[0]


def fmt(b, e, unit):
    return ", ".join(f"{x:+.4f} ± {s:.4f}" for x, s in zip(b, e)) + f" {unit}"


def binned(x, y, edges):
    idx = np.digitize(x, edges)
    return [((edges[i - 1] + edges[i]) / 2, np.nanmedian(y[idx == i]), (idx == i).sum())
            for i in range(1, len(edges)) if (idx == i).sum() >= 100]


def main():
    run = study_run("aos/intra_extra", "z11_split_blur")
    d = load()
    cm = d.groupby(["visit", "day_obs", "band", "el", "rot_tel_pos"])[
        ["dz11", "dz14", "z11_intra", "z11_extra", "z14_intra", "z14_extra", "blur_mean", "blur_diff"]].mean().reset_index()
    L = [f"{cm.visit.nunique()} science visits (count), {len(d)} visit-corner rows (count)", ""]
    L.append("1. Split ΔZ = intra (SW1) - extra (SW0), relative to Batoid [µm]: median, nMAD per corner")
    for j in (11, 14):
        L.append(f"   Z{j}: " + "; ".join(f"{r} {d[d.raft == r][f'dz{j}'].median():+.4f} ({nmad(d[d.raft == r][f'dz{j}'].dropna()):.4f})"
                                      for r in RAFTS)
                 + f"; corner mean {cm[f'dz{j}'].median():+.4f} ({nmad(cm[f'dz{j}'].dropna()):.4f})")
    L.append("   per band, corner-mean ΔZ11 median [µm] (n): " + "; ".join(
        f"{b} {cm[cm.band == b].dz11.median():+.4f} ({(cm.band == b).sum()})" for b in sorted(cm.band.dropna().unique())))
    L.append(f"   blur [arcsec]: mean blur median {cm.blur_mean.median():.3f} (nMAD {nmad(cm.blur_mean):.3f}); "
             f"blur difference intra - extra median {cm.blur_diff.median():+.3f} (nMAD {nmad(cm.blur_diff):.3f})")
    L += ["", "2. Huber fits on blur, corner mean [µm per arcsec]; one-variable fits also give Pearson r, Spearman rho"]
    fitres = {}
    for y in ("dz11", "z11_intra", "z11_extra", "dz14"):
        for how, df in (("all", cm), ("within night", within(cm, [y, "blur_mean", "blur_diff", "el", "rot_tel_pos"]))):
            yy = df[y].to_numpy(float)
            b1, e1, _ = huber(yy, df.blur_mean.to_numpy(float))
            b2, e2, _ = huber(yy, df.blur_diff.to_numpy(float))
            b3, e3, n = huber(yy, df[["blur_mean", "blur_diff"]].to_numpy(float))
            r1, s1 = corr(yy, df.blur_mean.to_numpy(float))
            r2, s2 = corr(yy, df.blur_diff.to_numpy(float))
            fitres[(y, how)] = (b3, e3)
            L.append(f"   {y:10s} {how:12s} mean blur {fmt(b1, e1, '')}(r {r1:+.3f}, rho {s1:+.3f}); blur diff "
                     f"{fmt(b2, e2, '')}(r {r2:+.3f}, rho {s2:+.3f}); both: {fmt(b3, e3, '')}; n {n}")
    L += ["", "   per corner, all visits, both blur terms [µm per arcsec], ΔZ11:"]
    for r in RAFTS:
        g = d[d.raft == r]
        b, e, n = huber(g.dz11.to_numpy(float), g[["blur_mean", "blur_diff"]].to_numpy(float))
        L.append(f"   {r}: mean blur {b[0]:+.4f} ± {e[0]:.4f}, blur diff {b[1]:+.4f} ± {e[1]:.4f} (n {n})")
    L += ["", "3. Elevation and rotator angle, corner mean, with both blur terms as controls "
          "[µm per 10 deg of elevation; µm per 10 deg of rotator angle]:"]
    for y in ("dz11", "z11_intra", "z11_extra", "dz14"):
        for how, df in (("all", cm), ("within night", within(cm, [y, "blur_mean", "blur_diff", "el", "rot_tel_pos"]))):
            X = np.column_stack([df.el / 10, df.rot_tel_pos / 10, df.blur_mean, df.blur_diff])
            b, e, n = huber(df[y].to_numpy(float), X)
            re, se = corr(df[y].to_numpy(float), df.el.to_numpy(float))
            rr, sr = corr(df[y].to_numpy(float), df.rot_tel_pos.to_numpy(float))
            L.append(f"   {y:10s} {how:12s} elevation {b[0]:+.4f} ± {e[0]:.4f} (r {re:+.3f}, rho {se:+.3f}); rotator "
                     f"{b[1]:+.4f} ± {e[1]:.4f} (r {rr:+.3f}, rho {sr:+.3f}); n {n}")
    # 5. FAM
    fp = catalog.path("fam_tables", "d14-sparse")
    f = pq.read_table(fp / "fits.parquet", columns=["day_obs", "seq_num", "z1toz3_z11_c1", "z1toz3_bad_fit"]).to_pandas()
    v = pq.read_table(fp / "visits.parquet", columns=["day_obs", "seq_num", "median_blur_intra_arcsec",
                                                      "median_blur_extra_arcsec"]).to_pandas()
    f = f[~f.z1toz3_bad_fit.astype(bool)].merge(v, on=["day_obs", "seq_num"])
    f["bm"] = (f.median_blur_intra_arcsec + f.median_blur_extra_arcsec) / 2
    f["bd"] = f.median_blur_intra_arcsec - f.median_blur_extra_arcsec
    b, e, n = huber(f.z1toz3_z11_c1.to_numpy(float), f[["bm", "bd"]].to_numpy(float))
    L += ["", f"5. FAM paired DZ(k1, Z11), relative to Batoid: on mean blur {b[0]:+.4f} ± {e[0]:.4f}, on blur difference "
          f"{b[1]:+.4f} ± {e[1]:.4f} µm per arcsec (n {n}); FAM blur difference median {f.bd.median():+.3f} arcsec"]
    text = "\n".join(L)
    print(text)
    (run.path / "z11_split_blur.txt").write_text(text + "\n")
    with PdfPages(run.path / "z11_split_blur.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.97, "Corner Z11 intra/extra split against blur, elevation and rotator angle", fontsize=13, va="top")
        fig.text(0.04, 0.93, textwrap.dedent(__doc__.split("Run:")[0]), fontsize=7.2, va="top", family="monospace")
        fig.text(0.04, 0.60, "\n".join(textwrap.fill(l, 170, subsequent_indent="      ") for l in L),
                 fontsize=5.5, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        for j in (11, 14):
            fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
            specs = [("blur_mean", np.arange(0.6, 2.01, 0.1), "mean blur (SW0 + SW1) / 2 [arcsec]"),
                     ("blur_diff", np.arange(-0.3, 0.81, 0.05), "blur difference intra - extra [arcsec]"),
                     ("el", np.arange(25, 91, 5), "elevation [deg]"),
                     ("rot_tel_pos", np.arange(-90, 91, 10), "camera rotator angle rotTelPos [deg]")]
            for ax, (x, edges, lab) in zip(axs.flat, specs):
                for key, name in ((f"dz{j}", "split intra - extra"), (f"z{j}_intra", "intra (SW1)"),
                                  (f"z{j}_extra", "extra (SW0)")):
                    bb = binned(cm[x].to_numpy(float), cm[key].to_numpy(float), edges)
                    if bb:
                        c, m, _ = zip(*bb)
                        ax.plot(c, m, "o-", ms=4, label=name)
                ax.axhline(0, color="0.7", lw=0.8)
                ax.set_xlabel(lab)
                ax.set_ylabel(f"Z{j} relative to Batoid, binned median [µm]")
            axs[0, 0].legend(fontsize=8)
            fig.suptitle(f"Corner-mean Z{j}, intra, extra and their split, against blur, elevation and rotator angle",
                         fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            pdf.savefig(fig)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 8.5))
        xlo, xhi = np.nanpercentile(cm.blur_diff, [1, 99])
        ylo, yhi = np.nanpercentile(cm.dz11, [1, 99])
        hb = ax.hexbin(cm.blur_diff, cm.dz11, gridsize=70, extent=(xlo, xhi, ylo, yhi), bins="log")
        fig.colorbar(hb, ax=ax, label="visits [count, log]")
        ax.set_xlabel("blur difference intra - extra, corner mean [arcsec]")
        ax.set_ylabel("Z11 split intra - extra, corner mean [µm]")
        ax.set_title("Corner Z11 split against the intra - extra blur difference, science visits")
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", run.path / "z11_split_blur.pdf")


if __name__ == "__main__":
    main()
