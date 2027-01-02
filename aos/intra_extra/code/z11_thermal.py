"""Corner Z11 (intra, extra and their split) against thermal telemetry.

Corner data as `z11_split_blur.py` (cwfs_science ``d14-sparse_ext20261219``, science visits,
corner mean of four corners, relative to Batoid, µm), 20260420-20261212 (value_added
coverage). Thermal quantities [deg C], as the ``cwfs_blur_intra_extra`` study defined them:
camera body (value_added ``cam_AverageTemp``) - M1M3 air, M1M3 quadratic-in-radius
(``m1m3_thermal_r2`` ``m1m3_r2_coeff_c``), camera air - M1M3 air, truss - M1M3 air, M1M3
glass - air, M2 air - outside, and outside air (ConsDB transformed EFD through
``value_added.join_consdb``; M1M3 air is TS1-A above the mirror).

1. Each target against each quantity: Huber slope [µm or arcsec per deg C], Pearson r,
   Spearman rho, over all visits and within night.
2. The blur study's three-quantity Huber model (camera body - M1M3 air, M1M3 quadratic,
   camera air - M1M3 air) per target, scored out of fold with 5 folds of whole nights: the
   held-out residual nMAD against that of a constant model.
3. For the Z11 targets: held-out nMAD of thermal alone, blur alone (mean blur, blur
   difference) and both, and the thermal coefficients with blur in the fit.
4. Nightly medians of each target against the thermal model's prediction.

Run: python aos/intra_extra/code/z11_thermal.py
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
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold

from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products import value_added

sys.path.insert(0, str(Path(__file__).parent))
import z11_split_blur as SB  # noqa: E402

DAY_OBS = (20260420, 20261212)
FEATURES = {"cam_body_minus_m1m3_air": "camera body - M1M3 air", "m1m3_r2_coeff_c": "M1M3 quadratic-in-radius",
            "cam_air_minus_m1m3_air": "camera air - M1M3 air", "truss_minus_m1m3_air": "truss - M1M3 air",
            "m1m3_glass_minus_air": "M1M3 glass - air", "m2_air_minus_outside": "M2 air - outside",
            "outside_temp": "outside air"}
THERMAL3 = ["cam_body_minus_m1m3_air", "m1m3_r2_coeff_c", "cam_air_minus_m1m3_air"]
TARGETS = {"z11_intra": ("Z11 intra (SW1)", "µm"), "z11_extra": ("Z11 extra (SW0)", "µm"),
           "dz11": ("Z11 split intra - extra", "µm"), "blur_diff": ("blur difference intra - extra", "arcsec"),
           "blur_mean": ("mean blur", "arcsec")}


def load():
    d = SB.load()
    cm = d.groupby(["visit", "day_obs", "band", "el", "rot_tel_pos"])[
        ["dz11", "z11_intra", "z11_extra", "blur_mean", "blur_diff"]].mean().reset_index()
    cm = cm[(cm.day_obs >= DAY_OBS[0]) & (cm.day_obs <= DAY_OBS[1])]
    v = value_added.visits(day_obs_range=DAY_OBS, columns=["visit_id", "cam_AverageTemp"])
    v = value_added.join_consdb(v, groups=("thermal",))
    r2 = value_added.m1m3_thermal_r2(day_obs_range=DAY_OBS, columns=["visit_id", "m1m3_r2_coeff_c", "m1m3_mean_temp_c"])
    v = v.merge(r2, on="visit_id", how="left")
    v["cam_body_minus_m1m3_air"] = v.cam_AverageTemp - v.m1m3_air_temp
    v["cam_air_minus_m1m3_air"] = v.cam_air_temp - v.m1m3_air_temp
    v["truss_minus_m1m3_air"] = v.truss_temp_mean_c - v.m1m3_air_temp
    v["m1m3_glass_minus_air"] = v.m1m3_mean_temp_c - v.m1m3_air_temp
    v["m2_air_minus_outside"] = v.m2_air_temp - v.outside_temp
    return cm.merge(v[["visit_id"] + list(FEATURES)], left_on="visit", right_on="visit_id")


def huber(y, X):
    X = np.asarray(X, float).reshape(len(y), -1)
    m = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    r = sm.RLM(y[m], sm.add_constant(X[m]), M=sm.robust.norms.HuberT()).fit()
    return r.params, r.bse, m


def within(df, cols):
    return df.assign(**{c: df[c] - df.groupby("day_obs")[c].transform("median") for c in cols})


def heldout(df, y, cols, n_folds=5):
    """Out-of-fold residual nMAD for a Huber model on `cols` (whole nights held out) and for a constant."""
    d = df.dropna(subset=[y] + cols)
    pred, const = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for tr, te in GroupKFold(n_folds).split(d, groups=d.day_obs):
        a, b = d.iloc[tr], d.iloc[te]
        p, _, _ = huber(a[y].to_numpy(float), a[cols].to_numpy(float))
        pred[te] = p[0] + b[cols].to_numpy(float) @ p[1:]
        const[te] = np.median(a[y])
    yy = d[y].to_numpy(float)
    return nmad(yy - pred), nmad(yy - const), len(d), d.assign(pred=pred)


def main():
    run = study_run("aos/intra_extra", "z11_thermal")
    d = load()
    d = d.dropna(subset=THERMAL3 + ["dz11"]).reset_index(drop=True)
    L = [f"{len(d)} science visits (count) with corner Z11 and the three thermal quantities, "
         f"{d.day_obs.nunique()} nights (count), {DAY_OBS[0]}-{DAY_OBS[1]}", ""]
    L.append("1. One quantity at a time: Huber slope [target unit per deg C], Pearson r, Spearman rho; all / within night")
    dw = within(d, list(TARGETS) + list(FEATURES))
    for t, (tl, tu) in TARGETS.items():
        parts = []
        for f, fl in FEATURES.items():
            p, e, m = huber(d[t].to_numpy(float), d[f].to_numpy(float))
            pw, ew, mw = huber(dw[t].to_numpy(float), dw[f].to_numpy(float))
            r = pearsonr(d[f][m], d[t][m])[0]
            rho = spearmanr(d[f][m], d[t][m])[0]
            rw = spearmanr(dw[f][mw], dw[t][mw])[0]
            parts.append(f"{fl}: {p[1]:+.4f} ± {e[1]:.4f} (r {r:+.2f}, rho {rho:+.2f}) / {pw[1]:+.4f} (rho {rw:+.2f})")
        L.append(f"   {tl} [{tu}]:")
        L += [f"      {x}" for x in parts]
    L += ["", "2. Three-quantity thermal model (camera body - M1M3 air, M1M3 quadratic, camera air - M1M3 air), "
          "5 folds by night: held-out residual nMAD / constant-model nMAD [target unit] (fraction of nMAD removed)"]
    preds = {}
    for t, (tl, tu) in TARGETS.items():
        a, c, n, dd = heldout(d, t, THERMAL3)
        preds[t] = dd
        p, e, _ = huber(d[t].to_numpy(float), d[THERMAL3].to_numpy(float))
        L.append(f"   {tl:32s} {a:.4f} / {c:.4f} {tu} ({1 - a / c:.2f}); coefficients per deg C "
                 + ", ".join(f"{x:+.4f} ± {s:.4f}" for x, s in zip(p[1:], e[1:])) + f"; n {n}")
    L += ["", "3. Z11: held-out residual nMAD [µm] for thermal alone, blur alone (mean, difference), both; and the "
          "thermal coefficients with blur in the fit [µm per deg C]"]
    for t in ("z11_intra", "dz11", "z11_extra"):
        a_t, c0, _, _ = heldout(d, t, THERMAL3)
        a_b, _, _, _ = heldout(d, t, ["blur_mean", "blur_diff"])
        a_tb, _, _, _ = heldout(d, t, THERMAL3 + ["blur_mean", "blur_diff"])
        p, e, _ = huber(d[t].to_numpy(float), d[THERMAL3 + ["blur_mean", "blur_diff"]].to_numpy(float))
        L.append(f"   {TARGETS[t][0]:28s} constant {c0:.4f}; thermal {a_t:.4f}; blur {a_b:.4f}; both {a_tb:.4f}; "
                 "thermal with blur: " + ", ".join(f"{x:+.4f} ± {s:.4f}" for x, s in zip(p[1:4], e[1:4]))
                 + f"; blur terms {p[4]:+.4f} ± {e[4]:.4f}, {p[5]:+.4f} ± {e[5]:.4f} µm per arcsec")
    L += ["", "4. Nightly medians, target against the thermal model's out-of-fold prediction: Spearman rho, Pearson r "
          "(n nights)"]
    nightly = {}
    for t, (tl, tu) in TARGETS.items():
        g = preds[t].groupby("day_obs")[[t, "pred"]].median()
        g = g[preds[t].groupby("day_obs").size() >= 30]
        nightly[t] = g
        L.append(f"   {tl:32s} rho {spearmanr(g[t], g.pred)[0]:+.3f}, r {pearsonr(g[t], g.pred)[0]:+.3f} (n {len(g)})")
    text = "\n".join(L)
    print(text)
    (run.path / "z11_thermal.txt").write_text(text + "\n")
    with PdfPages(run.path / "z11_thermal.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.97, "Corner Z11 intra, extra and split against thermal telemetry", fontsize=13, va="top")
        fig.text(0.04, 0.93, textwrap.dedent(__doc__.split("Run:")[0]), fontsize=7, va="top", family="monospace")
        fig.text(0.04, 0.62, "\n".join(textwrap.fill(l, 175, subsequent_indent="         ") for l in L),
                 fontsize=4.9, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(2, 2, figsize=(11, 8.5))
        edges = np.arange(-3, 3.01, 0.25)
        x = d.cam_body_minus_m1m3_air.to_numpy(float)
        idx = np.digitize(x, edges)
        for ax, t in zip(axs.flat, ("z11_intra", "z11_extra", "dz11", "blur_diff")):
            y = d[t].to_numpy(float)
            b = [((edges[i - 1] + edges[i]) / 2, np.nanmedian(y[idx == i])) for i in range(1, len(edges))
                 if (idx == i).sum() >= 100]
            lo, hi = np.nanpercentile(x, [1, 99])
            ylo, yhi = np.nanpercentile(y, [1, 99])
            ax.hexbin(x, y, gridsize=60, extent=(lo, hi, ylo, yhi), bins="log", cmap="Greys")
            ax.plot(*zip(*b), "o-", color="tab:red", ms=4, label="binned median")
            ax.set_xlim(lo, hi)
            ax.set_xlabel("camera body - M1M3 air [deg C]")
            ax.set_ylabel(f"{TARGETS[t][0]} [{TARGETS[t][1]}]")
            ax.legend(fontsize=8)
        fig.suptitle("Corner-mean Z11 and blur difference against camera body - M1M3 air, science visits", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
        for ax, t in zip(axs, ("z11_intra", "dz11", "blur_diff")):
            g = nightly[t]
            days = pd.to_datetime(g.index.astype(str))
            ax.plot(days, g[t], "o", ms=3, label="nightly median, measured")
            ax.plot(days, g.pred, "-", lw=1, label="thermal model, out of fold")
            ax.set_ylabel(f"{TARGETS[t][0]} [{TARGETS[t][1]}]", fontsize=8)
            ax.legend(fontsize=7)
        axs[-1].set_xlabel("night")
        fig.suptitle("Nightly medians against the three-quantity thermal model", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", run.path / "z11_thermal.pdf")


if __name__ == "__main__":
    main()
