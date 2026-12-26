"""Figures of a ``visit_pairs_lut`` variant: the ΔLUT fits in bins and cells, the ΔLUT
in the hexapod polynomial basis, and the proposed LUT.

Every ``fig_*`` function takes the variant and the output directory as keywords and writes
its PNGs there::

    from rubinwork.products.visit_pairs_lut import figures

    figures.fig_lut_v24(variant="v23post-cells-extrap140", out_dir=run.path)

The binning and chaining helpers (`chain_curve`, `el_bin_slopes`, `rot_cells`,
`delta_model`) and `scheme_fwhm_tools` are also used without the figures.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EL_BINS = [(25, 35), (35, 45), (45, 55), (55, 65), (65, 75)]


ROT_BINS = [(-90, -30), (-30, -5), (-5, 20), (20, 90)]


def chain_curve(slopes, quantity, x, x0):
    """Integrate per-bin slopes from 0 at x0; error from the bins in quadrature."""
    t = slopes[slopes.quantity == quantity].sort_values("lo")
    val = np.zeros_like(x, float)
    var = np.zeros_like(x, float)
    for r in t.itertuples():
        # overlap of [x0, x] with the bin, signed
        a = np.clip(np.minimum(x, x0), r.lo, r.hi)
        b = np.clip(np.maximum(x, x0), r.lo, r.hi)
        length = (b - a) * np.sign(x - x0)
        val += r.slope * length
        var += (r.err * length) ** 2
    return val, np.sqrt(var)


def dof_info(i):
    """(label, unit, scale, bounce name) of DOF index i."""
    hexa = {0: "dz", 1: "dx", 2: "dy", 3: "rx", 4: "ry"}
    if i < 10:
        who, k = ("M2", i) if i < 5 else ("Cam", i - 5)
        tilt = hexa[k] in ("rx", "ry")
        return (f"{who} {hexa[k]}", "10⁻³ deg" if tilt else "µm", 1e3 if tilt else 1.0,
                f"{who}_{hexa[k]}")
    if i <= 16:
        return f"M1M3 mode {i - 9}", "µm", 1.0, f"B1_{i - 9}"
    return f"M2 mode {i - 29}", "µm", 1.0, f"B2_{i - 29}"


# Validated for colour-vision deficiency over all pairs; no orange next to red.
BIN_COLORS = ["#2A6FDB", "#1B9E77", "#D62728", "#7B3FA0", "#B8860B"]


def style_panel(ax, title, unit, xlabel):
    ax.axhline(0, color="0.75", lw=0.6)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel(unit, fontsize=8.5)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.tick_params(labelsize=7.5, length=2)
    ax.grid(color="0.93", lw=0.5)


def finish(fig, axes, out, ref_x=None, top=0.86, legend_y=0.985, *, out_dir):
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, fontsize=8.5, loc="upper center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, legend_y))
    fig.savefig(out_dir / out)
    print(out_dir / out)


def scheme_label(kind, *, variant):
    """'22/12', '10/8', 'Camera 5/5': the recovery of a pair kind in VPL_VARIANT."""
    from rubinwork.products import visit_pairs_lut as vpl

    sc = vpl.variant_config(variant)[f"{kind}_scheme"]
    n_dof = {"standard_22": "22", "hexapod_10": "10", "camera_hexapod_5": "Camera 5"}
    pt = " + pointing" if sc.get("pointing") else ""
    return f"{n_dof.get(sc['dof_set'], sc['dof_set'])}/{sc['n_modes']}{pt}"


ROT_CELL_DEG = 10


ROT_VISIT_MAX_DEG = 79.5  # largest |camera rotator angle| of any pair visit


def rotator_pairs(*, variant):
    """The visit_pairs_lut rotator pairs (Camera 5/5), with mean rotator and elevation."""
    from rubinwork.products import visit_pairs_lut as vpl

    p = vpl.load_table("pairs", variant)
    p = p[p.kind == "rotator"]
    return p.assign(rmid=0.5 * (p.rot_1_deg + p.rot_2_deg),
                    emid=0.5 * (p.el_1_deg + p.el_2_deg))


def rot_cell_width(lo):
    """Rotator cell width (deg) for an elevation band: 20 below 45 deg, where Camera 5/5
    rotator pairs are few, else ROT_CELL_DEG."""
    return 20 if lo < 45 else ROT_CELL_DEG


def rot_cells(pairs, dof, lo, hi, min_pairs=50):
    """Per rotator cell in one elevation band: Huber slope of Δneed on ΔRot (with ΔEl),
    formal errors. Only cells contiguous with rotator 0 are kept, since chaining across a
    missing cell would count it as zero slope."""
    import statsmodels.api as sm

    w = rot_cell_width(lo)
    rows = []
    for r0 in range(-80, 80, w):
        c = pairs[(pairs.emid >= lo) & (pairs.emid < hi) & (pairs.rmid >= r0)
                  & (pairs.rmid < r0 + w)]
        y = c[f"d_need_dof{dof}"].to_numpy()
        ok = np.isfinite(y)
        if ok.sum() < min_pairs:
            continue
        X = sm.add_constant(np.column_stack([c.d_rot_deg[ok], c.d_el_deg[ok]]))
        f = sm.RLM(y[ok], X, M=sm.robust.norms.HuberT()).fit()
        rows.append({"quantity": "q", "lo": r0, "hi": r0 + w,
                     "slope": f.params[1], "err": f.bse[1], "n": int(ok.sum())})
    sl = pd.DataFrame(rows)
    if sl.empty:
        return None
    keep = []
    edge = 0
    while not (r := sl[sl.hi == edge]).empty:  # down from rotator 0
        edge = int(r.lo.iloc[0])
        keep.append(edge)
    edge = 0
    while not (r := sl[sl.lo == edge]).empty:  # up from rotator 0
        keep.append(edge)
        edge = int(r.hi.iloc[0])
    sl = sl[sl.lo.isin(keep)].sort_values("lo").reset_index(drop=True)
    if len(sl) < 3:
        return None
    return sl


def shade_no_visits(ax):
    for x0, x1 in ((-90, -ROT_VISIT_MAX_DEG), (ROT_VISIT_MAX_DEG, 90)):
        ax.axvspan(x0, x1, color="0.88", lw=0, zorder=0)


CAM_AXIS = {5: "z", 6: "x", 7: "y", 8: "u", 9: "v"}


HEX_AXIS = {**{d - 5: a for d, a in CAM_AXIS.items()}, **CAM_AXIS}


def vpl_tables(*, variant):
    from rubinwork.products import visit_pairs_lut as vpl
    return (vpl.load_table("delta_coeffs", variant),
            vpl.load_table("delta_cov", variant))


def delta_model(co, cv, dof, e, t, e0=70.0, t0=0.0):
    """ΔLUT(e, t) - ΔLUT(e0, t0) for a hexapod DOF (0-9), and its error; e, t in deg."""
    hexa, axis = ("camera" if dof >= 5 else "m2"), HEX_AXIS[dof]
    d = co[(co.hexapod == hexa) & (co.axis == axis) & (co.i + co.j > 0)]
    terms = list(zip(d.i, d.j))
    e, t = np.broadcast_arrays(np.asarray(e, float), np.asarray(t, float))
    X = np.stack([e ** i * t ** j for i, j in terms], -1)
    X0 = np.array([e0 ** i * t0 ** j for i, j in terms])
    C = cv[(cv.hexapod == hexa) & (cv.axis == axis)].pivot_table(
        index=["i_a", "j_a"], columns=["i_b", "j_b"], values="cov").loc[terms, terms].values
    D = X - X0
    return D @ d.coeff.values, np.sqrt(np.einsum("...i,ij,...j->...", D, C, D))


POLY_MAP_PAIRS = {"fig_poly_maps.png": (6, 9), "fig_poly_maps_cam_dy_rx.png": (7, 8),
                  "fig_poly_maps_m2_dx_ry.png": (1, 4), "fig_poly_maps_m2_dy_rx.png": (2, 3)}


def fig_poly_maps(*, variant, out_dir):
    for name, dofs in POLY_MAP_PAIRS.items():
        poly_map(dofs, name, variant=variant, out_dir=out_dir)


def poly_map(dofs, out_name, *, variant, out_dir):
    """ΔLUT maps over (rotator, elevation) for two hexapod DOF."""
    co, cv = vpl_tables(variant=variant)
    e = np.linspace(25, 85, 121)
    t = np.linspace(-90, 90, 181)
    E, T = np.meshgrid(e, t, indexing="ij")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), dpi=200)
    for ax, dof in zip(axes, dofs):
        lab, unit, scale, name = dof_info(dof)
        v = delta_model(co, cv, dof, E, T)[0] * scale
        # Colour scale from the rotator range science visits use, not the extrapolation.
        vmax = np.abs(v[np.abs(T) <= ROT_VISIT_MAX_DEG]).max()
        im = ax.pcolormesh(T, E, v, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto",
                           rasterized=True)
        from matplotlib.ticker import MaxNLocator
        levels = MaxNLocator(10, symmetric=True).tick_values(-vmax, vmax)
        cs = ax.contour(T, E, v, levels=levels[np.abs(levels) < vmax], colors="k",
                        linewidths=0.5)
        ax.clabel(cs, fontsize=7, fmt="%g")
        ax.plot([0], [70], marker="+", color="k", ms=9, mew=1.5)
        for x0, x1 in ((-90, -ROT_VISIT_MAX_DEG), (ROT_VISIT_MAX_DEG, 90)):
            ax.axvspan(x0, x1, color="0.8", alpha=0.8, lw=0, zorder=3)
        ax.set_xlabel("camera rotator angle (deg)", fontsize=10.5)
        ax.set_ylabel("elevation (deg)", fontsize=10.5)
        ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
        ax.tick_params(labelsize=9.5, length=2)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(f"Δ{lab} ({unit})", fontsize=10)
        cb.ax.tick_params(labelsize=9)
        ax.set_title(f"{lab}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / out_name)
    plt.close(fig)
    print(out_dir / out_name)


def scheme_fwhm_tools():
    """22/12, 10/10 and 10/8 SVDs on the bounce DZ grid, the 22-DOF sensitivity (µm of
    wavefront per µm or deg) and an AOS FWHM function (arcsec, median over the field)."""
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
    cdir = str(fsm_reader.ofc_config_dir(*reader.fitted_smatrix(variant)))
    kr = cfg["focal_k_range"]

    def svd(dofs, n):
        return build_ofc_svd(list(cfg["pupil_j_range"]), int(min(kr)), int(max(kr)), n,
                             n_dof=dofs, ofc_normalization_yaml=cfg["ofc_normalization_yaml"],
                             ofc_config_dir=cdir)

    s22 = svd(DOF22, 12)
    grid = afw.fp_grid()
    B = afw.focal_basis(s22, s22.iZs, grid)

    def fwhm(dW):
        z = (np.asarray(dW, float) @ B.T).reshape(len(grid), len(s22.iZs))
        return float(np.nanmedian(afw.zj_to_fwhm(z, s22.iZs, convertZernikesToPsfWidth)))

    return {"s22": s22, "s10": svd(list(range(10)), 10), "s8": svd(list(range(10)), 8),
            "S": s22.estimator.sensitivity(), "fwhm": fwhm, "residual": afw.residual_dW}


DOF22 = list(range(17)) + list(range(30, 35))


def fig_m2_by_rot(*, variant, out_dir):
    """Binned fits: M2 dx, ry, dy, rx vs. elevation from the elevation pairs (22/12),
    chained from 70 deg, in bands of mean rotator angle; the ΔLUT fit (elevation
    terms only) binned the same way."""
    from rubinwork.products import visit_pairs_lut as vpl

    co, cv = vpl_tables(variant=variant)
    pe = vpl.load_table("pairs", variant)
    pe = pe[pe.kind == "elevation"]
    pe = pe.assign(emid=pe.el_1_deg + 0.5 * pe.d_el_deg,
                   rmid=pe.rot_1_deg + 0.5 * pe.d_rot_deg)
    e2, r2 = (pe.el_1_deg + pe.d_el_deg).to_numpy(), (pe.rot_1_deg + pe.d_rot_deg).to_numpy()
    e = np.linspace(25, 75, 101)
    fig, axes = plt.subplots(1, 4, figsize=(9.6, 3.4), dpi=200)
    for ax, dof in zip(axes, (1, 4, 2, 3)):
        lab, unit, scale, name = dof_info(dof)
        for (lo, hi), color in zip(ROT_BINS, BIN_COLORS):
            sub = pe[(pe.rmid >= lo) & (pe.rmid < hi)]
            sl = el_bin_slopes(sub, sub[f"d_need_dof{dof}"].to_numpy())
            v, err = chain_curve(sl, "q", e, 70.0)
            ax.fill_between(e, (v - err) * scale, (v + err) * scale, color=color, alpha=0.15,
                            lw=0)
            ax.plot(e, v * scale, color=color, lw=1.5,
                    label=f"rotator {lo} to {hi} deg" if dof == 1 else None)
        v = chain_curve(el_bin_slopes(pe, pe[f"d_need_dof{dof}"].to_numpy()), "q", e, 70.0)[0]
        ax.plot(e, v * scale, color="k", lw=2.0, label="all rotator angles" if dof == 1 else None)
        pred = (delta_model(co, cv, dof, e2, r2)[0]
                - delta_model(co, cv, dof, pe.el_1_deg.to_numpy(), pe.rot_1_deg.to_numpy())[0])
        vf = chain_curve(el_bin_slopes(pe, pred), "q", e, 70.0)[0]
        ax.plot(e, vf * scale, color="k", lw=1.4, ls="--",
                label="ΔLUT fit, binned the same way" if dof == 1 else None)
        style_panel(ax, lab, unit, "elevation (deg)")
        ax.set_xticks([30, 50, 70])
    fig.tight_layout(rect=(0, 0, 1, 0.74), w_pad=0.8)
    fig.text(0.5, 0.995, "Binned fits: elevation pairs "
             f"({scheme_label('elevation', variant=variant)}) in bins "
             "of mean elevation, chained from 70 deg, by mean rotator angle", ha="center", va="top", fontsize=10,
             weight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.93))
    fig.savefig(out_dir / "fig_m2_by_rot.png")
    plt.close(fig)
    print(out_dir / "fig_m2_by_rot.png")


def el_bin_slopes(pairs, y):
    """Per elevation bin (mean El of the pair): Huber slope of y on ΔEl (with ΔRot),
    formal errors."""
    import statsmodels.api as sm

    rows = []
    for lo, hi in EL_BINS:
        m = (pairs.emid >= lo) & (pairs.emid < hi) & np.isfinite(y)
        X = sm.add_constant(np.column_stack([pairs.d_el_deg[m], pairs.d_rot_deg[m]]))
        f = sm.RLM(y[m], X, M=sm.robust.norms.HuberT()).fit()
        rows.append({"quantity": "q", "lo": lo, "hi": hi, "slope": f.params[1],
                     "err": f.bse[1]})
    return pd.DataFrame(rows)


def fig_poly_proj(*, variant, out_dir):
    """Binned fits, chained head to tail, against the ΔLUT fit. Top: elevation
    pairs, the fit's predictions put through the same binning. Bottom: rotator pairs in
    elevation bands, the fit at each band centre."""
    from matplotlib.lines import Line2D
    from rubinwork.products import visit_pairs_lut as vpl

    co, cv = vpl_tables(variant=variant)
    pe = vpl.load_table("pairs", variant)
    pe = pe[pe.kind == "elevation"]
    pe = pe.assign(emid=pe.el_1_deg + 0.5 * pe.d_el_deg)
    e2, r2 = pe.el_1_deg + pe.d_el_deg, pe.rot_1_deg + pe.d_rot_deg
    pairs = rotator_pairs(variant=variant)
    bands = EL_BINS[1:]
    colors = BIN_COLORS[1:]
    fig, axes = plt.subplots(2, 5, figsize=(9.4, 6.2), dpi=200)
    e = np.linspace(25, 75, 101)
    centres = np.array([0.5 * (lo + hi) for lo, hi in EL_BINS])
    for ax, dof in zip(axes[0], CAM_AXIS):
        lab, unit, scale, name = dof_info(dof)
        meas = el_bin_slopes(pe, pe[f"d_need_dof{dof}"].to_numpy())
        pred = (delta_model(co, cv, dof, e2.to_numpy(), r2.to_numpy())[0]
                - delta_model(co, cv, dof, pe.el_1_deg.to_numpy(), pe.rot_1_deg.to_numpy())[0])
        fitb = el_bin_slopes(pe, pred)
        vm, em = chain_curve(meas, "q", centres, 70.0)
        ax.errorbar(centres, vm * scale, em * scale, fmt="o", ms=4, color="0.15", lw=0.9,
                    zorder=3)
        ax.plot(e, chain_curve(fitb, "q", e, 70.0)[0] * scale, color="#2A6FDB", lw=1.6)
        style_panel(ax, lab, unit, "elevation (deg)")
        ax.set_xticks([30, 50, 70])
    for ax, dof in zip(axes[1], CAM_AXIS):
        lab, unit, scale, name = dof_info(dof)
        shade_no_visits(ax)
        yspan = []
        t = np.linspace(-90, 90, 181)
        for (lo, hi), color in zip(bands, colors):
            sl = rot_cells(pairs, dof, lo, hi)
            if sl is None:
                continue
            mid = 0.5 * (sl.lo + sl.hi)
            vm, em = chain_curve(sl, "q", mid.to_numpy(), 0.0)
            ax.errorbar(mid, vm * scale, em * scale, fmt="o", ms=3, color=color, lw=0.8,
                        label=f"elevation {lo}–{hi} deg" if dof == 5 else None)
            m = delta_model(co, cv, dof, 0.5 * (lo + hi), t, e0=0.5 * (lo + hi), t0=0.0)[0]
            inside = (t >= sl.lo.min()) & (t <= sl.hi.max())
            ax.plot(t[inside], m[inside] * scale, color=color, lw=1.4)
            yspan += [(vm - em) * scale, (vm + em) * scale, m[inside] * scale]
            for side in (t <= sl.lo.min(), t >= sl.hi.max()):
                ax.plot(t[side], m[side] * scale, color=color, lw=1.2, ls="--")
        style_panel(ax, lab, unit, "camera rotator angle (deg)")
        ax.set_xlim(-90, 90)
        ax.set_xticks([-90, 0, 90])
        # Zoom to the data and the fit over it; the extrapolated ends may run off.
        if yspan:
            y = np.concatenate(yspan)
            pad = 0.15 * (y.max() - y.min())
            ax.set_ylim(y.min() - pad, y.max() + pad)
    fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=8.0, w_pad=0.6)
    top = [Line2D([], [], color="0.15", marker="o", ls="none", ms=4),
           Line2D([], [], color="#2A6FDB", lw=1.6)]
    fig.legend(top, ["binned fits, chained from 70 deg",
                     "ΔLUT fit, binned the same way"],
               fontsize=8.5, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.965))
    fig.text(0.5, 0.995, "Elevation pairs "
             f"({scheme_label('elevation', variant=variant)}), bins of mean "
             "elevation", ha="center",
             va="top", fontsize=10.5, weight="bold")
    y_mid = 0.5 * (axes[0, 0].get_position().y0 + axes[1, 0].get_position().y1)
    fig.text(0.5, y_mid + 0.03, "Rotator pairs "
             f"({scheme_label('rotator', variant=variant)}), cells of mean "
             "elevation × mean rotator angle", ha="center", va="center", fontsize=10.5, weight="bold")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    handles += [Line2D([], [], color="0.3", lw=1.4), Line2D([], [], color="0.3", lw=1.2,
                                                             ls="--")]
    labels += ["ΔLUT fit at the band centre", "beyond the rotator-pair cells"]
    fig.legend(handles, labels, fontsize=8, loc="center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, y_mid - 0.012))
    fig.savefig(out_dir / "fig_poly_proj.png")
    plt.close(fig)
    print(out_dir / "fig_poly_proj.png")


def fig_lut_v24(*, variant, out_dir):
    from numpy.polynomial.polynomial import polyval2d
    from rubinwork.common import hexapod_lut

    co, cv = vpl_tables(variant=variant)
    base = hexapod_lut.load_config()["camera_config"]["elevation_rotation_coeffs"]
    e = np.linspace(25, 85, 121)
    t = np.linspace(-90, 90, 181)
    fig, axes = plt.subplots(2, 5, figsize=(9.4, 3.9), dpi=200)
    for c, dof in enumerate(CAM_AXIS):
        lab, unit, scale, name = dof_info(dof)
        c0 = np.asarray(base[hexapod_lut.AXES.index(CAM_AXIS[dof])], float)
        for row, (x, ee, tt, xlabel) in enumerate((
                (e, e, np.zeros_like(e), "elevation (deg), rotator 0"),
                (t, np.full_like(t, 70.0), t, "rotator (deg), elevation 70"))):
            ax = axes[row, c]
            v23 = polyval2d(ee, tt, c0)
            d, err = delta_model(co, cv, dof, ee, tt)
            ax.plot(x, v23 * scale, color="#2A6FDB", lw=1.6, label="v23 LUT")
            ax.fill_between(x, (v23 + d - err) * scale, (v23 + d + err) * scale,
                            color="#E8710A", alpha=0.25, lw=0)
            ax.plot(x, (v23 + d) * scale, color="#E8710A", lw=1.6,
                    label="v23 + ΔLUT (v23 post pairs)")
            style_panel(ax, lab, unit, xlabel)
            ax.axhline(0, color="0.85", lw=0.5)
            if row == 1:
                ax.set_xticks([-90, 0, 90])
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.6, w_pad=0.6)
    finish(fig, list(axes.ravel()), "fig_lut_v24.png", out_dir=out_dir)


def fig_fit_cells(*, variant, out_dir):
    """The cells of the ΔLUT cell fit (visit_pairs_lut table ``cells``), with pairs per
    cell. Left: elevation-pair cells; right: rotator-pair cells."""
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    from rubinwork.products import visit_pairs_lut as vpl

    from matplotlib.lines import Line2D

    cells = vpl.load_table("cells", variant)
    if "source" not in cells:
        cells = cells.assign(source="measured")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), dpi=200, sharey=True)
    norm = LogNorm(50, 5000)
    cmap = plt.get_cmap("Blues")
    for ax, kind, dof, title in zip(
            axes, ("elevation", "rotator"), (6, 6),
            (f"Elevation-pair cells ({scheme_label('elevation', variant=variant)}): slope on El",
             f"Rotator-pair cells ({scheme_label('rotator', variant=variant)}): slope on RotAng")):
        c = cells[(cells.kind == kind) & (cells.dof == dof)]
        for r in c.itertuples():
            w = r.rot_hi - r.rot_lo
            ax.add_patch(Rectangle((r.rot_lo, r.el_lo), w, r.el_hi - r.el_lo,
                                   facecolor="w" if r.source == "extrapolated"
                                   else cmap(norm(min(max(r.n, 50), 5000))),
                                   edgecolor="k", lw=0.6,
                                   hatch={"extrapolated": "////", "copied": "..."}.get(
                                       r.source)))
            narrow = w <= 10  # counts clear of the + at the cell's mean
            ax.text(r.rot_lo + (2.2 if narrow else w / 2),
                    (r.el_lo + r.el_hi) / 2 if narrow else r.el_hi - 1.2, str(r.n),
                    ha="center", va="center" if narrow else "top", fontsize=6.0,
                    rotation=90 if narrow else 0, color="w" if r.n > 1500 else "k")
        m = c.source == "measured"
        ax.plot(c.rot[m], c.el[m], "+", color="#D62728", ms=4, mew=0.8)
        ax.plot(c.rot[c.source == "copied"], c.el[c.source == "copied"], "x",
                color="#D62728", ms=3.5, mew=0.8)
        ax.plot(c.rot[c.source == "extrapolated"], c.el[c.source == "extrapolated"], "D",
                mfc="w", mec="#D62728", ms=3.5, mew=0.9)
        # Pairs used: measured cells, and each spread wide cell once.
        n_pairs = int(c.n[m].sum() + c[c.source == "copied"].drop_duplicates(
            ["el_lo", "el"]).n.sum())
        ax.set_xlim(-90, 90)
        ax.set_ylim(25, 85)
        ax.set_xticks([-80, -40, 0, 40, 80])
        ax.set_yticks([25, 35, 45, 55, 65, 75, 85])
        ax.set_xlabel("mean camera rotator angle (deg)", fontsize=10)
        ax.set_title(f"{title}\n{len(c)} cells, {n_pairs:,} pairs", fontsize=10.5)
        ax.tick_params(labelsize=9, length=2)
        shade_no_visits(ax)
    axes[0].set_ylabel("mean elevation (deg)", fontsize=10)
    sm_ = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm_, ax=axes, fraction=0.03, pad=0.02).set_label("pairs per cell",
                                                                     fontsize=9)
    if (cells.source != "measured").any():
        from matplotlib.patches import Patch
        handles = [Line2D([], [], color="#D62728", marker="+", ls="none", ms=5),
                   Patch(facecolor="w", edgecolor="k", hatch="////"),
                   Patch(facecolor=cmap(0.3), edgecolor="k", hatch="...")]
        fig.legend(handles, ["measured: slope at the cell's mean (+)",
                             "extrapolated from the nearest full cells (◇)",
                             "wide cell copied into 20-deg cells (×)"],
                   loc="lower center", ncol=3, fontsize=8, frameon=False,
                   bbox_to_anchor=(0.45, -0.07))
    out = out_dir / "fig_fit_cells.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


# Panel layout of the five-DOF figures: top dz, dx, dy; bottom rx, ry under dx, dy; the
# bottom-left slot holds the legend.
FIVE_SLOTS = {0: (0, 0), 1: (0, 1), 2: (0, 2), 3: (1, 1), 4: (1, 2)}


def five_panel_figure(figsize=(9.4, 5.4)):
    fig, axes = plt.subplots(2, 3, figsize=figsize, dpi=200)
    axes[1, 0].set_axis_off()
    return fig, axes


def rot_band_colors(n):
    """Ordered colours for rotator bands, negative blue to positive red, no pale centre."""
    cmap = plt.get_cmap("RdBu_r")
    lo = np.linspace(0.02, 0.36, n // 2)
    return [cmap(x) for x in np.concatenate([lo, 1.0 - lo[::-1]])]


def el_band_colors(n):
    cmap = plt.get_cmap("viridis")
    return [cmap(x) for x in np.linspace(0.0, 0.88, n)]


def chained_cells(c, x0):
    """Chain one band's cell slopes (columns lo, hi, slope, err) from 0 at x0, at the cell
    centres reached without a gap; returns centres, values, errors."""
    sl = c.assign(quantity="q").sort_values("lo")
    lo, hi = sl.lo.to_numpy(), sl.hi.to_numpy()
    mid = 0.5 * (lo + hi)
    keep = []
    for m in mid:
        a, b = min(m, x0), max(m, x0)
        inside = (hi > a) & (lo < b)
        covered = np.sum(np.minimum(hi[inside], b) - np.maximum(lo[inside], a))
        keep.append(abs(covered - (b - a)) < 1e-6)
    mid = mid[np.array(keep, bool)]
    v, e = chain_curve(sl, "q", mid, x0)
    return mid, v, e


def cells_figure(kind, dofs, out_name, title, absolute=False, *, variant, out_dir):
    """Step 1 and step 2 of the ΔLUT cell fit: the cell slopes chained head to tail per band
    (points), and the fitted ΔLUT anchored the same way at the band's mean angle (lines).

    ``absolute`` (elevation cells only): both are 0 only at (70 deg, 0 deg). Each band's
    points are shifted by its value at (70 deg, band mean RotAng), the rotator-pair cell
    slopes of the 65-75 deg El band chained from 0 at RotAng 0 (error in quadrature); the
    lines are ΔLUT(El, band mean) − ΔLUT(70, 0)."""
    from matplotlib.lines import Line2D
    from rubinwork.products import visit_pairs_lut as vpl

    co, cv = vpl_tables(variant=variant)
    all_cells = vpl.load_table("cells", variant)
    cells = all_cells[all_cells.kind == kind]
    by_el = kind == "elevation"
    band_cols = ["rot_lo", "rot_hi"] if by_el else ["el_lo", "el_hi"]
    bands = sorted({tuple(b) for b in cells[band_cols].to_numpy()})
    colors = rot_band_colors(len(bands)) if by_el else el_band_colors(len(bands))
    fig, axes = five_panel_figure()
    for k, dof in enumerate(dofs):
        ax = axes[FIVE_SLOTS[k]]
        lab, unit, scale, _ = dof_info(dof)
        for b, ((b0, b1), color) in enumerate(zip(bands, colors)):
            c = cells[(cells.dof == dof) & (cells[band_cols[0]] == b0)]
            if c.empty:
                continue
            if by_el:
                c = c.rename(columns={"el_lo": "lo", "el_hi": "hi"})
                x0, mean = 70.0, float(np.average(c.rot, weights=c.n))
            else:
                c = c.rename(columns={"rot_lo": "lo", "rot_hi": "hi"})
                x0, mean = 0.0, float(np.average(c.el, weights=c.n))
            mid, v, e = chained_cells(c, x0)
            if absolute:
                rc = all_cells[(all_cells.kind == "rotator") & (all_cells.dof == dof)
                               & (all_cells.el_lo == 65)]
                off, off_e = chain_curve(rc.rename(columns={"rot_lo": "lo", "rot_hi": "hi"})
                                         .assign(quantity="q"), "q", np.array([mean]), 0.0)
                v, e = v + off[0], np.hypot(e, off_e[0])
            jitter = (b - (len(bands) - 1) / 2) * (0.5 if by_el else 0.8)
            src = c.get("source", pd.Series("measured", index=c.index))
            centre = 0.5 * (c.lo + c.hi).to_numpy()
            filled = np.array([(src.to_numpy()[np.isclose(centre, x)] != "measured").any()
                               for x in mid], bool)
            for sel, mfc in ((~filled, color), (filled, "w")):
                if sel.any():
                    ax.errorbar(mid[sel] + jitter, v[sel] * scale, e[sel] * scale, fmt="o",
                                ms=2.8, lw=0.7, color=color, mfc=mfc, mew=0.8, zorder=3)
            x = np.linspace(mid.min(), mid.max(), 60) if len(mid) > 1 else mid
            if by_el:
                f = delta_model(co, cv, dof, x, np.full_like(x, mean), e0=x0,
                                t0=0.0 if absolute else mean)[0]
            else:
                f = delta_model(co, cv, dof, np.full_like(x, mean), x, e0=mean, t0=x0)[0]
            ax.plot(x, f * scale, color=color, lw=1.2, zorder=2)
        style_panel(ax, lab, unit, "elevation (deg)" if by_el else
                    "camera rotator angle (deg)")
        if not by_el:
            shade_no_visits(ax)
            ax.set_xlim(-90, 90)
            ax.set_xticks([-90, -45, 0, 45, 90])
    word = "RotAng" if by_el else "El"
    handles = [Line2D([], [], color=c, marker="o", ms=3, lw=1.2) for c in colors]
    labels = [f"{word} {b0:g} to {b1:g} deg" for b0, b1 in bands]
    handles += [Line2D([], [], color="0.3", marker="o", ms=3, ls="none"),
                Line2D([], [], color="0.3", lw=1.2)]
    labels += ["cell slopes, chained (step 1)" + (",\n0 only at (70, 0) deg" if absolute
                                                   else ""), "ΔLUT fit (step 2)"]
    if "source" in cells and (cells.source != "measured").any():
        handles.insert(-1, Line2D([], [], color="0.3", marker="o", mfc="w", ms=3, ls="none"))
        labels.insert(-1, "open: filled cell (extrapolated\nor copied)")
    axes[1, 0].legend(handles, labels, loc="center", fontsize=7.5, frameon=False,
                      title=f"bands of mean {word}", title_fontsize=8.5)
    fig.tight_layout(h_pad=1.2, w_pad=0.8)  # the slide title names the figure
    fig.savefig(out_dir / out_name)
    plt.close(fig)
    print(out_dir / out_name)


def fig_cells_cam_el(*, variant, out_dir):
    cells_figure("elevation", [5, 6, 7, 8, 9], "fig_cells_cam_el.png",
                 "Camera hexapod vs. elevation, in bands of rotator angle; 0 at 70 deg",
                 variant=variant, out_dir=out_dir)


def fig_cells_cam_el_abs(*, variant, out_dir):
    cells_figure("elevation", [5, 6, 7, 8, 9], "fig_cells_cam_el_abs.png",
                 "Camera hexapod vs. elevation, in bands of rotator angle; 0 at (70, 0) deg",
                 absolute=True, variant=variant, out_dir=out_dir)


def fig_cells_m2_el(*, variant, out_dir):
    cells_figure("elevation", [0, 1, 2, 3, 4], "fig_cells_m2_el.png",
                 "M2 hexapod vs. elevation, in bands of rotator angle; 0 at 70 deg",
                 variant=variant, out_dir=out_dir)


def fig_cells_cam_rot(*, variant, out_dir):
    cells_figure("rotator", [5, 6, 7, 8, 9], "fig_cells_cam_rot.png",
                 "Camera hexapod vs. rotator angle, in bands of elevation; 0 at 0 deg",
                 variant=variant, out_dir=out_dir)


def lut_map_axes(ax, T, E, v, vmin, vmax, cmap, levels):
    im = ax.pcolormesh(T, E, v, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto",
                       rasterized=True)
    cs = ax.contour(T, E, v, levels=levels, colors="k", linewidths=0.5)
    ax.clabel(cs, fontsize=6.5, fmt="%g")
    for x0, x1 in ((-90, -ROT_VISIT_MAX_DEG), (ROT_VISIT_MAX_DEG, 90)):
        ax.axvspan(x0, x1, color="0.8", alpha=0.8, lw=0, zorder=3)
    ax.set_xticks([-90, -45, 0, 45, 90])
    ax.tick_params(labelsize=7.5, length=2)
    return im


def fig_dlut_cam_maps(*, variant, out_dir):
    """The five Camera ΔLUT maps over (rotator angle, elevation), 0 at (0, 70) deg."""
    from matplotlib.ticker import MaxNLocator

    co, cv = vpl_tables(variant=variant)
    E, T = np.meshgrid(np.linspace(25, 85, 121), np.linspace(-90, 90, 181), indexing="ij")
    fig, axes = five_panel_figure((9.4, 5.6))
    for k, dof in enumerate(CAM_AXIS):
        ax = axes[FIVE_SLOTS[k]]
        lab, unit, scale, _ = dof_info(dof)
        v = delta_model(co, cv, dof, E, T)[0] * scale
        vmax = np.abs(v[np.abs(T) <= ROT_VISIT_MAX_DEG]).max()
        levels = MaxNLocator(8, symmetric=True).tick_values(-vmax, vmax)
        im = lut_map_axes(ax, T, E, v, -vmax, vmax, "RdBu_r", levels[np.abs(levels) < vmax])
        ax.plot([0], [70], marker="+", color="k", ms=8, mew=1.4)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(unit, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        ax.set_title(f"Δ{lab}", fontsize=11, fontweight="bold")
        ax.set_xlabel("camera rotator angle (deg)", fontsize=8.5)
        ax.set_ylabel("elevation (deg)", fontsize=8.5)
    axes[1, 0].text(0.5, 0.5, "+: ΔLUT = 0 at\nelevation 70 deg,\nrotator 0 deg\n\ngrey: "
                    "|rotator| > 79.5 deg,\nbeyond every\nscience visit", ha="center",
                    va="center", fontsize=9, transform=axes[1, 0].transAxes)
    fig.tight_layout(h_pad=1.0, w_pad=0.6)
    fig.savefig(out_dir / "fig_dlut_cam_maps.png")
    plt.close(fig)
    print(out_dir / "fig_dlut_cam_maps.png")


def m2_lut_figure(out_name, with_v23, *, variant, out_dir):
    """M2 vs. elevation: the ΔLUT (with_v23 False) or v23 and v23 + ΔLUT (True)."""
    from matplotlib.lines import Line2D
    from numpy.polynomial.polynomial import polyval2d
    from rubinwork.common import hexapod_lut

    co, cv = vpl_tables(variant=variant)
    base = hexapod_lut.load_config()["m2_config"]["elevation_rotation_coeffs"]
    e = np.linspace(25, 85, 121)
    z = np.zeros_like(e)
    fig, axes = five_panel_figure((9.4, 5.0))
    for k, dof in enumerate(range(5)):
        ax = axes[FIVE_SLOTS[k]]
        lab, unit, scale, _ = dof_info(dof)
        d, err = delta_model(co, cv, dof, e, z)
        if with_v23:
            v23 = polyval2d(e, z, np.asarray(base[hexapod_lut.AXES.index(HEX_AXIS[dof])],
                                             float))
            ax.plot(e, v23 * scale, color="#2A6FDB", lw=1.6)
            ax.fill_between(e, (v23 + d - err) * scale, (v23 + d + err) * scale,
                            color="#E8710A", alpha=0.25, lw=0)
            ax.plot(e, (v23 + d) * scale, color="#E8710A", lw=1.6)
        else:
            ax.fill_between(e, (d - err) * scale, (d + err) * scale, color="#2A6FDB",
                            alpha=0.25, lw=0)
            ax.plot(e, d * scale, color="#2A6FDB", lw=1.6)
            ax.plot([70], [0], marker="+", color="k", ms=8, mew=1.4)
        style_panel(ax, lab if with_v23 else f"Δ{lab}", unit, "elevation (deg)")
    if with_v23:
        handles = [Line2D([], [], color="#2A6FDB", lw=1.6),
                   Line2D([], [], color="#E8710A", lw=1.6)]
        labels = ["v23 LUT", "v23 + ΔLUT"]
    else:
        handles = [Line2D([], [], color="#2A6FDB", lw=1.6),
                   Line2D([], [], color="k", marker="+", ls="none", ms=8)]
        labels = ["ΔLUT, band: ±1σ", "ΔLUT = 0 at 70 deg"]
    axes[1, 0].legend(handles, labels, loc="center", fontsize=9, frameon=False)
    fig.tight_layout(h_pad=1.0, w_pad=0.8)
    fig.savefig(out_dir / out_name)
    plt.close(fig)
    print(out_dir / out_name)


def fig_dlut_m2(*, variant, out_dir):
    m2_lut_figure("fig_dlut_m2.png", with_v23=False, variant=variant, out_dir=out_dir)


def fig_lut_m2(*, variant, out_dir):
    m2_lut_figure("fig_lut_m2.png", with_v23=True, variant=variant, out_dir=out_dir)


def fig_lut_cam_maps(*, variant, out_dir):
    """Per Camera DOF, maps of the v23 LUT and v23 + ΔLUT on one colour scale."""
    from matplotlib.ticker import MaxNLocator
    from numpy.polynomial.polynomial import polyval2d
    from rubinwork.common import hexapod_lut

    co, cv = vpl_tables(variant=variant)
    base = hexapod_lut.load_config()["camera_config"]["elevation_rotation_coeffs"]
    E, T = np.meshgrid(np.linspace(25, 85, 121), np.linspace(-90, 90, 181), indexing="ij")
    for dof, axis in CAM_AXIS.items():
        lab, unit, scale, name = dof_info(dof)
        v23 = polyval2d(E, T, np.asarray(base[hexapod_lut.AXES.index(axis)], float)) * scale
        new = v23 + delta_model(co, cv, dof, E, T)[0] * scale
        seen = np.abs(T) <= ROT_VISIT_MAX_DEG
        vmin = min(v23[seen].min(), new[seen].min())
        vmax = max(v23[seen].max(), new[seen].max())
        levels = MaxNLocator(10).tick_values(vmin, vmax)
        levels = levels[(levels > vmin) & (levels < vmax)]
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), dpi=200)
        for ax, v, title in zip(axes, (v23, new), ("v23 LUT", "v23 + ΔLUT")):
            im = lut_map_axes(ax, T, E, v, vmin, vmax, "viridis", levels)
            ax.set_title(f"{lab}: {title}", fontsize=12, fontweight="bold")
            ax.set_xlabel("camera rotator angle (deg)", fontsize=10)
            ax.set_ylabel("elevation (deg)", fontsize=10)
        cb = fig.colorbar(im, ax=axes, pad=0.02, fraction=0.04)
        cb.set_label(f"{lab} ({unit})", fontsize=10)
        out = out_dir / f"fig_lut_map_{name.lower()}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(out)
