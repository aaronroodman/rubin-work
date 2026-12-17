"""Direct ΔLUT maps (median per-visit need per bin) against the visit-pair cell-fit ΔLUT.

Reads ``dlut_maps`` (22/12 and Camera 5/5, three LUT epochs) and ``visit_pairs_lut
v23post-cells-extrap140``. The cell-fit ΔLUT is evaluated at each bin's mean (El, RotAng) less its
value at the anchor bin's mean, so both are zero in the same place. The AOS FWHM of a
hexapod DOF vector is the median over the field of the 22/12 sensitivity's wavefront
(arcsec). Run from the repo root: ``python aos/dlut_direct/code/compare.py``; writes
``summary.csv`` and ``dlut_direct.pdf`` into a ``compare`` run.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import dlut_maps, visit_dof  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402

CELLS = "v23post-cells-extrap140"
EPOCHS = ["old", "v23pre", "v23post"]
EPOCH_COLOR = {"old": "#2A6FDB", "v23pre": "#1B9E77", "v23post": "#D62728"}
# (label, unit, display scale) per DOF; tilts shown in 10⁻³ deg.
DOF = {0: ("M2 dz", "µm", 1.0), 1: ("M2 dx", "µm", 1.0), 2: ("M2 dy", "µm", 1.0),
       3: ("M2 rx", "10⁻³ deg", 1e3), 4: ("M2 ry", "10⁻³ deg", 1e3),
       5: ("Cam dz", "µm", 1.0), 6: ("Cam dx", "µm", 1.0), 7: ("Cam dy", "µm", 1.0),
       8: ("Cam rx", "10⁻³ deg", 1e3), 9: ("Cam ry", "10⁻³ deg", 1e3)}
HEX_AXIS = {0: "z", 1: "x", 2: "y", 3: "u", 4: "v"}
DOF22 = list(range(17)) + list(range(30, 35))
EL_CUTS = [-60.0, -30.0, 0.0, 30.0, 60.0]   # RotAng bin centres for the cuts vs El [deg]
ROT_CUTS = [30.0, 40.0, 50.0, 60.0, 70.0, 80.0]  # El bin centres for the cuts vs RotAng [deg]


def cells_delta(co, dof, e, t):
    """Cell-fit ΔLUT(e, t) of one hexapod DOF, relative to (70, 0) [µm, deg]."""
    hexa = "camera" if dof >= 5 else "m2"
    d = co[(co.hexapod == hexa) & (co.axis == HEX_AXIS[dof % 5]) & (co.i + co.j > 0)]
    e, t = np.asarray(e, float), np.asarray(t, float)
    return sum(r.coeff * (e ** r.i * t ** r.j - 70.0 ** r.i * 0.0 ** r.j)
               for r in d.itertuples())


def fwhm_tools():
    """22/12 sensitivity of the 10 hexapod DOF and an AOS FWHM function [arcsec]."""
    from lsst.ts.intrinsic.wavefront.ofc_svd import build_ofc_svd
    from lsst.ts.wep.utils import convertZernikesToPsfWidth
    from rubinwork.bounce import analysis, legs
    from rubinwork.common.utils import repo_root
    from rubinwork.products.bounce_aba import reader
    from rubinwork.products.fitted_smatrix import reader as fsm_reader

    variant = "d14s-batoid-22_12"
    afw = analysis._aos_fwhm()
    cfg = legs.resolve_config(*reader.mi_keys(variant),
                              analysis_config=repo_root() / "aos" / "analysis_config.yaml")
    kr = cfg["focal_k_range"]
    s22 = build_ofc_svd(list(cfg["pupil_j_range"]), int(min(kr)), int(max(kr)), 12,
                        n_dof=DOF22, ofc_normalization_yaml=cfg["ofc_normalization_yaml"],
                        ofc_config_dir=str(fsm_reader.ofc_config_dir(
                            *reader.fitted_smatrix(variant))))
    grid = afw.fp_grid()
    B = afw.focal_basis(s22, s22.iZs, grid)
    S = s22.estimator.sensitivity()[:, [DOF22.index(d) for d in range(10)]]

    def fwhm(dof10):
        v = np.nan_to_num(np.asarray(dof10, float))
        z = ((S @ v) @ B.T).reshape(len(grid), len(s22.iZs))
        return float(np.nanmedian(afw.zj_to_fwhm(z, s22.iZs, convertZernikesToPsfWidth)))

    return fwhm


def with_cells(m, co):
    """Add the cell-fit ΔLUT at each bin mean, anchored at the anchor bin's mean."""
    out = []
    for d, g in m.groupby("dof"):
        a = g[g.anchor].iloc[0]
        c = cells_delta(co, d, g.el_mean, g.rot_mean) - cells_delta(co, d, a.el_mean,
                                                                    a.rot_mean)
        out.append(g.assign(cells=np.asarray(c, float)))
    m = pd.concat(out, ignore_index=True)
    m = m.assign(diff=m.dlut - m.cells, pull=(m.dlut - m.cells) / m.dlut_err)
    # The anchor bin's noise is a common offset of every bin; diff_c frees one constant
    # per DOF (the error-weighted mean of diff over the other bins).
    w = np.where(m.anchor, 0.0, 1.0 / m.dlut_err ** 2)
    off = (m.assign(wd=w * m["diff"], w=w).groupby("dof")[["wd", "w"]].sum()
           .pipe(lambda t: t.wd / t.w))
    return m.assign(offset=m.dof.map(off), diff_c=m["diff"] - m.dof.map(off))


def grid(m, col, el_e, rot_e):
    z = np.full((len(el_e) - 1, len(rot_e) - 1), np.nan)
    i = np.searchsorted(el_e, m.el_lo.to_numpy())
    j = np.searchsorted(rot_e, m.rot_lo.to_numpy())
    z[i, j] = m[col].to_numpy()
    return z


def map_page(pdf, cols, title, el_e, rot_e, note):
    """One row per DOF, one column per (label, frame, column); one colour scale per row."""
    dofs = sorted(set().union(*(set(f.dof) for _, f, _ in cols)))
    fig, axes = plt.subplots(len(dofs), len(cols), figsize=(11, 8.5), squeeze=False,
                             sharex=True, sharey=True)
    for r, d in enumerate(dofs):
        lab, unit, sc = DOF[d]
        vals = np.concatenate([f[f.dof == d][c].to_numpy() * sc for _, f, c in cols])
        lim = np.nanpercentile(np.abs(vals), 99) or 1.0
        for k, (name, f, c) in enumerate(cols):
            ax = axes[r, k]
            z = grid(f[f.dof == d], c, el_e, rot_e) * sc
            im = ax.pcolormesh(rot_e, el_e, z, cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set_facecolor("0.85")
            if r == 0:
                ax.set_title(name, fontsize=10)
            if k == 0:
                ax.set_ylabel(f"{lab}\nEl (deg)", fontsize=9)
            if r == len(dofs) - 1:
                ax.set_xlabel("RotAng (deg)", fontsize=9)
            ax.tick_params(labelsize=7)
        cb = fig.colorbar(im, ax=axes[r, :].tolist(), pad=0.01, fraction=0.03)
        cb.set_label(unit, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=8, wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def cut_page(pdf, m, dofs, along, title, note, extra=None):
    """Direct ΔLUT points (±1σ) and cell-fit lines, along El per RotAng bin or vice versa."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 8.5))
    axes = axes.ravel()
    centres = EL_CUTS if along == "el" else ROT_CUTS
    colors = plt.cm.RdBu_r(np.linspace(0.05, 0.95, len(centres))) if along == "el" \
        else plt.cm.viridis(np.linspace(0, 0.9, len(centres)))
    for ax, d in zip(axes, dofs):
        lab, unit, sc = DOF[d]
        g = m[m.dof == d]
        for c, col in zip(centres, colors):
            if along == "el":
                s = g[(g.rot_lo < c) & (g.rot_hi > c)].sort_values("el_mean")
                x = s.el_mean
            else:
                s = g[(g.el_lo < c) & (g.el_hi > c)].sort_values("rot_mean")
                x = s.rot_mean
            if s.empty:
                continue
            ax.errorbar(x, s.dlut * sc, s.dlut_err * sc, fmt="o", ms=3, color=col, lw=0.8,
                        label=f"{'RotAng' if along == 'el' else 'El'} {c:+.0f}"
                        if along == "el" else f"El {c:.0f}")
            ax.plot(x, s.cells * sc, "-", color=col, lw=1.3)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_title(lab, fontsize=11)
        ax.set_ylabel(unit, fontsize=9)
        ax.set_xlabel("El (deg)" if along == "el" else "RotAng (deg)", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes[len(dofs):]:
        ax.set_axis_off()
    h, lbl = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, lbl, loc="center", fontsize=9, frameon=False,
                    title="points: direct; lines: cell fit")
    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


def epoch_cut_page(pdf, maps, co, dofs, title, note):
    """Direct ΔLUT vs El in the RotAng bin at 0, per epoch, with the cell fit."""
    fig, axes = plt.subplots(2, 5, figsize=(11, 8.5) if len(dofs) > 6 else (11, 6))
    for ax, d in zip(axes.ravel(), dofs):
        lab, unit, sc = DOF[d]
        for ep in EPOCHS:
            g = maps[ep]
            s = g[(g.dof == d) & (g.rot_lo < 0) & (g.rot_hi > 0)].sort_values("el_mean")
            ax.errorbar(s.el_mean, s.dlut * sc, s.dlut_err * sc, fmt="o-", ms=3, lw=0.8,
                        color=EPOCH_COLOR[ep], label=ep)
        s = maps["v23post"]
        s = s[(s.dof == d) & (s.rot_lo < 0) & (s.rot_hi > 0)].sort_values("el_mean")
        ax.plot(s.el_mean, s.cells * sc, "k-", lw=1.3, label="cell fit (v23post pairs)")
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_title(lab, fontsize=10)
        ax.set_ylabel(unit, fontsize=8)
        ax.set_xlabel("El (deg)", fontsize=8)
        ax.tick_params(labelsize=7)
    h, lbl = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, lbl, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=4, fontsize=8,
               frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.text(0.5, 0.005, note, ha="center", va="bottom", fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    pdf.savefig(fig)
    plt.close(fig)


def text_page(pdf, title, lines, mono=None):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.95, title, fontsize=16, weight="bold", va="top")
    fig.text(0.05, 0.89, "\n\n".join(lines), fontsize=10.5, va="top", wrap=True)
    if mono is not None:
        fig.text(0.05, 0.45, mono, fontsize=8, va="top", family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


def fwhm_table(m, fwhm, dofs):
    """Per bin: AOS FWHM of the direct ΔLUT and of direct − cell fit [arcsec]."""
    rows = []
    for key, g in m.groupby(["el_lo", "rot_lo"]):
        g = g.set_index("dof")
        if not set(dofs) <= set(g.index):
            continue
        v_d, v_x, v_c = np.zeros(10), np.zeros(10), np.zeros(10)
        for d in dofs:
            v_d[d], v_x[d], v_c[d] = g.loc[d, "dlut"], g.loc[d, "diff"], g.loc[d, "diff_c"]
        r = g.iloc[0]
        rows.append({"el_lo": key[0], "el_hi": r.el_hi, "rot_lo": key[1], "rot_hi": r.rot_hi,
                     "n": int(g.n.min()), "fwhm_direct": fwhm(v_d), "fwhm_diff": fwhm(v_x),
                     "fwhm_diff_c": fwhm(v_c)})
    return pd.DataFrame(rows)


def thermal_scatter(cfg):
    """Within-bin nMAD of the dz need with and without the thermal correction [µm]."""
    el_e, rot_e = np.asarray(cfg["el_edges"]), np.asarray(cfg["rot_edges"])
    rows = []
    for vd, sets in (("d14s-22_12", {"M2 dz": [0], "Cam dz": [5], "M2 dz + Cam dz": [0, 5]}),
                     ("d14s-cam5_5", {"Cam dz": [5]})):
        v = visit_dof.load_table("visits", vd)
        for ep in EPOCHS:
            w = v[(v.epoch == ep) & v.thermal_ok & ~(v.lut_offset_night & (ep != "old"))]
            b = np.digitize(w.el_deg, el_e) * 100 + np.digitize(w.rot_deg, rot_e)
            for lab, ks in sets.items():
                y = sum(w[f"need_dof{k}"] for k in ks).to_numpy()
                t = sum(w[f"thermal_dof{k}"] for k in ks).to_numpy()

                def within(x):
                    r = x - pd.Series(x).groupby(b).transform("median").to_numpy()
                    return float(1.4826 * np.median(np.abs(r)))
                rows.append({"epoch": ep, "scheme": vd.split("-")[1], "dof": lab,
                             "visits": len(w), "nmad_no_thermal": within(y),
                             "nmad_thermal": within(y - t)})
    return pd.DataFrame(rows)


def dz_sum_maps(cfg, co):
    """Per bin, the median of M2 dz + Cam dz (22/12, need − thermal), anchored, with the
    cell-fit sum at the bin means [µm]."""
    el_e, rot_e = np.asarray(cfg["el_edges"]), np.asarray(cfg["rot_edges"])
    v = visit_dof.load_table("visits", "d14s-22_12")
    w = v[(v.epoch == "v23post") & v.thermal_ok & ~v.lut_offset_night]
    y = (w.need_dof0 + w.need_dof5 - w.thermal_dof0 - w.thermal_dof5).to_numpy()
    g = pd.DataFrame({"i": np.digitize(w.el_deg, el_e) - 1, "j": np.digitize(w.rot_deg, rot_e) - 1,
                      "y": y, "el": w.el_deg.to_numpy(), "rot": w.rot_deg.to_numpy()})
    t = g.groupby(["i", "j"]).agg(n=("y", "size"), median=("y", "median"),
                                  el_mean=("el", "mean"), rot_mean=("rot", "mean")).reset_index()
    t = t[(t.n >= int(cfg["min_visits"])) & (t.i >= 0) & (t.i < len(el_e) - 1)
          & (t.j >= 0) & (t.j < len(rot_e) - 1)]
    ai, aj = np.digitize(cfg["anchor"][0], el_e) - 1, np.digitize(cfg["anchor"][1], rot_e) - 1
    a = t[(t.i == ai) & (t.j == aj)].iloc[0]
    cs = sum(cells_delta(co, d, t.el_mean, t.rot_mean) - cells_delta(co, d, a.el_mean, a.rot_mean)
             for d in (0, 5))
    return t.assign(dof=0, el_lo=el_e[t.i], rot_lo=rot_e[t.j], dlut=t["median"] - a["median"],
                    cells=np.asarray(cs, float)).assign(diff=lambda x: x.dlut - x.cells)


def main():
    run = study_run("aos/dlut_direct", "compare_" + CELLS.replace("v23post-", "").replace("-", "_"))
    co = vpl.load_table("delta_coeffs", CELLS)
    cfg = dlut_maps.variant_config("v23post-22_12")
    el_e, rot_e = np.asarray(cfg["el_edges"]), np.asarray(cfg["rot_edges"])
    maps = {(ep, s): with_cells(dlut_maps.load_table("maps", f"{ep}-{s}"), co)
            for ep in EPOCHS for s in ("22_12", "cam5_5")}
    m22, m5 = maps[("v23post", "22_12")], maps[("v23post", "cam5_5")]
    fwhm = fwhm_tools()
    f22 = fwhm_table(m22, fwhm, list(range(10)))
    f22c = fwhm_table(m22, fwhm, list(range(5, 10)))
    f5 = fwhm_table(m5, fwhm, list(range(5, 10)))

    rows = []
    for (ep, s), m in maps.items():
        for d, g in m.groupby("dof"):
            w = g[~g.anchor]
            rows.append({"epoch": ep, "scheme": s, "dof": DOF[d][0], "unit": DOF[d][1],
                         "n_bins": len(w), "n_visits": int(w.n.sum()),
                         "rms_direct": float(np.sqrt(np.mean(w.dlut ** 2)) * DOF[d][2]),
                         "rms_cells": float(np.sqrt(np.mean(w.cells ** 2)) * DOF[d][2]),
                         "rms_diff": float(np.sqrt(np.mean(w["diff"] ** 2)) * DOF[d][2]),
                         "offset": float(w.offset.iloc[0] * DOF[d][2]),
                         "rms_diff_c": float(np.sqrt(np.mean(w.diff_c ** 2)) * DOF[d][2]),
                         "median_err": float(np.median(w.dlut_err) * DOF[d][2]),
                         "nmad_pull": float(1.4826 * np.median(np.abs(w.pull - w.pull.median())))})
    # Columns: rms over bins of the direct and cell-fit ΔLUT and of their difference, the
    # free constant and the rms after it; median bin error; nmad of the pulls.
    summ = pd.DataFrame(rows)
    summ.to_csv(run.path / "summary.csv", index=False, float_format="%.4g")
    f22.to_csv(run.path / "fwhm_v23post_22_12.csv", index=False, float_format="%.4g")
    f5.to_csv(run.path / "fwhm_v23post_cam5_5.csv", index=False, float_format="%.4g")
    fw = pd.DataFrame([{"comparison": n, "bins": len(t),
                        "median_fwhm_direct": t.fwhm_direct.median(),
                        "median_fwhm_diff": t.fwhm_diff.median(),
                        "median_fwhm_diff_c": t.fwhm_diff_c.median(),
                        "p90_fwhm_diff_c": t.fwhm_diff_c.quantile(0.9)}
                       for n, t in (("22/12, 10 hexapod DOF", f22),
                                    ("22/12, Camera DOF only", f22c),
                                    ("Camera 5/5", f5))])

    nv = {ep: dlut_maps.load_table("maps", f"{ep}-22_12").groupby("dof").n.sum().max()
          for ep in EPOCHS}
    note_maps = ("Bins 5 deg El x 10 deg RotAng, ≥ 30 visits; grey: no bin. Direct: median "
                 "need per bin less the anchor bin (67.5-72.5 deg El, −5 to 5 deg RotAng). "
                 "Cell fit: visit_pairs_lut v23post-cells-extrap140 at the bin mean less at the anchor "
                 "bin mean. M2 dz, Cam dz: need − thermal prediction, thermal_ok visits only.")
    pd.set_option("display.width", 200)
    with PdfPages(run.path / "dlut_direct.pdf") as pdf:
        text_page(pdf, "ΔLUT direct from per-visit DOF against the visit-pair cell fit", [
            "Question: does binning each science visit's 22/12 hexapod DOF directly in "
            "elevation (El) and camera rotator angle (RotAng) reproduce the ΔLUT from the "
            "visit-pair cell fit?",
            "Per visit (visit_dof): need = R(Dev) + Π(Trim + ΔLUT used), against the nominal "
            "v23 LUT, in 22 DOF / 12 modes (all 10 hexapod DOF) and in the Camera hexapod "
            "5 DOF / 5 modes. M2 dz and Cam dz are corrected by the thermal focus prediction "
            "(thermal LUT, projected the same way); visits without truss temperature are "
            "left out of those two DOF only (truss temperature is missing before "
            "2025-10 in ConsDB).",
            "Per bin (dlut_maps): median need, less the median of the anchor bin; errors "
            "from 200 resamples of nights, the anchor resampled with each bin.",
            "Epochs as the pair studies: old 20250415-20251208, v23pre 20251209-20260418, "
            "v23post 20260420-20261114; LUT-offset nights dropped in the v23 epochs. "
            f"Visits per epoch (most of any DOF): {nv}.",
            "AOS FWHM: median over the field of the wavefront the hexapod DOF make through "
            "the 22/12 sensitivity [arcsec].",
        ], mono="AOS FWHM per bin, v23post (arcsec):\n" + fw.round(3).to_string(index=False)
           + "\n\nPer DOF over bins (rms in the DOF unit; nmad_pull of (direct − cell fit) / "
             "direct error, dimensionless):\n"
           + summ[summ.epoch == "v23post"].drop(columns="epoch").round(3).to_string(index=False))

        text_page(pdf, "Maps", [
            "Per DOF: the direct ΔLUT, the cell-fit ΔLUT and direct − cell fit, one colour "
            "scale per row (99th percentile of |value|). v23post, 22/12 for both hexapods, "
            "then the Camera in 5/5. Then the thermal correction of M2 dz and Cam dz."])
        for s, mm, dofs, name in (("22/12", m22, range(5, 10), "Camera hexapod"),
                                  ("22/12", m22, range(5), "M2 hexapod"),
                                  ("Camera 5/5", m5, range(5, 10), "Camera hexapod")):
            f = mm[mm.dof.isin(dofs)]
            map_page(pdf, [("direct", f, "dlut"), ("cell fit", f, "cells"),
                           ("direct − cell fit", f, "diff"),
                           ("direct − cell fit − constant", f, "diff_c")],
                     f"ΔLUT of the {name} DOF, v23post, {s}: direct, cell fit, differences",
                     el_e, rot_e, note_maps)
        th = m22[m22.thermal_corrected].copy()
        for c in ("median_uncorrected", "thermal_median"):
            a = th[th.anchor].set_index("dof")[c]
            th[c] = th[c] - th.dof.map(a)
        ts = thermal_scatter(cfg)
        ts.to_csv(run.path / "thermal_scatter.csv", index=False, float_format="%.4g")
        text_page(pdf, "Thermal correction of focus", [
            "Within-bin scatter (nMAD about each bin's median) of the dz need, without and "
            "with the thermal prediction subtracted, thermal_ok visits. In 22/12 M2 dz and "
            "Cam dz are nearly degenerate: the correction takes the focus (their sum) from "
            "about 300 µm to about 45 µm, but each alone stays noisy, so their split, not "
            "focus, limits the single-DOF dz maps. The Camera 5/5 Cam dz carries the focus "
            "and is corrected as well as the sum."],
            mono="Within-bin nMAD (µm):\n" + ts.round(0).to_string(index=False))
        dzs = dz_sum_maps(cfg, co)
        map_page(pdf, [("direct", dzs, "dlut"), ("cell fit", dzs, "cells"),
                       ("direct − cell fit", dzs, "diff")],
                 "M2 dz + Cam dz, v23post, 22/12 (need − thermal): direct, cell fit, difference",
                 el_e, rot_e, "Median per bin of the per-visit sum, less the anchor bin; "
                 "no errors on this page. DOF label: M2 dz row shows the sum.")
        map_page(pdf, [("need, no thermal correction", th, "median_uncorrected"),
                       ("thermal prediction", th, "thermal_median"),
                       ("need − thermal (the direct ΔLUT)", th, "dlut")],
                 "M2 dz and Cam dz, v23post, 22/12: thermal correction, each less its anchor bin",
                 el_e, rot_e, "Medians per bin of the thermal_ok visits, each less its anchor "
                 "bin value. Thermal prediction: thermal_focus thermal LUT, its v-mode 1 DOF "
                 "projected into 22/12.")

        text_page(pdf, "Cuts", [
            "Points: the direct ΔLUT of single bins (±1σ, night resampling). Lines: the cell "
            "fit at the same bin means. Along El: the 10-deg RotAng bins centred at −60, "
            "−30, 0, +30, +60 deg. Along RotAng: the 5-deg El bins centred at 30 to 80 deg."])
        cut_page(pdf, m22, list(range(5, 10)), "el",
                 "Camera hexapod ΔLUT vs. El by RotAng bin, v23post, 22/12", note_maps)
        cut_page(pdf, m22, list(range(5)), "el",
                 "M2 hexapod ΔLUT vs. El by RotAng bin, v23post, 22/12", note_maps)
        cut_page(pdf, m22, list(range(5, 10)), "rot",
                 "Camera hexapod ΔLUT vs. RotAng by El bin, v23post, 22/12", note_maps)
        cut_page(pdf, m5, list(range(5, 10)), "rot",
                 "Camera hexapod ΔLUT vs. RotAng by El bin, v23post, Camera 5/5", note_maps)

        text_page(pdf, "Epochs", [
            "The direct ΔLUT of the three LUT epochs, against the nominal v23 LUT, so the old "
            "epoch includes its LUT's difference from v23. 22/12. Maps per DOF, one colour "
            "scale per row; then along El in the RotAng bin at 0 deg with the cell fit "
            "(from v23post pairs)."])
        for dofs, name in ((range(5, 10), "Camera hexapod"), (range(5), "M2 hexapod")):
            map_page(pdf, [(ep, maps[(ep, "22_12")][maps[(ep, "22_12")].dof.isin(dofs)], "dlut")
                           for ep in EPOCHS],
                     f"Direct ΔLUT of the {name} DOF by LUT epoch, 22/12", el_e, rot_e,
                     note_maps)
        epoch_cut_page(pdf, {ep: maps[(ep, "22_12")] for ep in EPOCHS}, co, list(range(10)),
                       "Direct ΔLUT vs. El in the RotAng bin −5 to 5 deg, by epoch, 22/12",
                       note_maps)

        text_page(pdf, "AOS FWHM", [
            "Per bin, the AOS FWHM of the direct ΔLUT (the size of the correction) and of "
            "direct − cell fit (what the cell fit misses against the direct map), v23post, "
            "and of direct − cell fit less one constant per DOF (the error-weighted mean "
            "difference), which removes the anchor bin's noise and any constant offset. "
            "One colour scale (viridis) per row."])
        fig, axes = plt.subplots(3, 3, figsize=(11, 8.5), sharex=True, sharey=True)
        for r, (name, t) in enumerate((("22/12, 10 hexapod DOF", f22),
                                       ("22/12, Camera DOF only", f22c),
                                       ("Camera 5/5", f5))):
            hi = np.nanpercentile(np.r_[t.fwhm_direct, t.fwhm_diff], 99)
            for k, (c, lab) in enumerate((("fwhm_direct", "direct ΔLUT"),
                                          ("fwhm_diff", "direct − cell fit"),
                                          ("fwhm_diff_c", "less a constant"))):
                ax = axes[r, k]
                im = ax.pcolormesh(rot_e, el_e, grid(t, c, el_e, rot_e), cmap="viridis",
                                   vmin=0, vmax=hi)
                ax.set_facecolor("0.85")
                ax.set_title(f"{name}:\n{lab}", fontsize=9)
                ax.set_ylabel("El (deg)", fontsize=9)
                ax.tick_params(labelsize=7)
            fig.colorbar(im, ax=axes[r, :].tolist(), pad=0.01, fraction=0.03).set_label(
                "AOS FWHM (arcsec)", fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("RotAng (deg)", fontsize=9)
        fig.suptitle("AOS FWHM of the direct ΔLUT and of direct − cell fit, v23post",
                     fontsize=12)
        pdf.savefig(fig)
        plt.close(fig)
    print(fw.round(3).to_string(index=False))
    print(summ.round(3).to_string(index=False))
    print(run.path)


if __name__ == "__main__":
    main()
