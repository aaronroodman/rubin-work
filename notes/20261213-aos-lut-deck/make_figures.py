"""Figures for the AOS LUT deck, read from the products through the catalog.

Writes PNGs to ``figures/`` in the deck folder under the data root; ``build_deck.py``
places them on the slides.

Run: ``python notes/20261213-aos-lut-deck/make_figures.py fig04``
"""

import pathlib
import sys

import galsim
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rubinwork.products import catalog

OUT = pathlib.Path(
    "/sdf/group/rubin/u/roodman/LSST/rubin-work/notes/20261213-aos-lut-deck/figures")
NOLL = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]
K_FIELD = range(1, 7)
PREFIX = "z1toz6"

# One 70 -> 40 deg bounce leg: BLOCK-T720 on 20260419, A then B.
NIGHT = 20260419
SEQ_A, SEQ_B = 347, 350


def fam_tables(day_obs, seqs):
    path = catalog.path("fam_tables", "d14-sparse")
    filt = [("day_obs", "=", day_obs), ("seq_num", "in", list(seqs))]
    donuts = pd.read_parquet(path / "donuts.parquet", filters=filt,
                             columns=["seq_num", "used", "thx_OCS", "thy_OCS",
                                      "zk_deviation_OCS"])
    fits = pd.read_parquet(path / "fits.parquet", filters=filt)
    visits = pd.read_parquet(path / "visits.parquet", filters=filt)
    return donuts, fits.set_index("seq_num"), visits.set_index("seq_num")


def dz_field(fit_row, j):
    """Field Zernike of pupil term j from the DZ fit; field angle in rad (OCS)."""
    coefs = [0.0] + [fit_row[f"{PREFIX}_z{j}_c{k}"] for k in K_FIELD]
    return galsim.zernike.Zernike(coefs, R_outer=fit_row[f"{PREFIX}_z{j}_scale"])


def fig04():
    donuts, fits, visits = fam_tables(NIGHT, [SEQ_A, SEQ_B])
    j_show = 7
    jj = NOLL.index(j_show)
    rows = []
    for seq in (SEQ_A, SEQ_B):
        d = donuts[(donuts.seq_num == seq) & donuts.used]
        zk = np.stack(d.zk_deviation_OCS.values)[:, jj]
        dz = np.array([[fits.loc[seq, f"{PREFIX}_z{j}_c{k}"] for j in NOLL]
                       for k in K_FIELD])
        rows.append((seq, d, zk, dz))

    allz = np.concatenate([r[2] for r in rows])
    zlo, zhi = np.percentile(allz, [1, 99])
    # DZ(1,7) is the largest term; a percentile range would clip it.
    dzmax = max(np.abs(r[3]).max() for r in rows)

    fig = plt.figure(figsize=(9.4, 3.9), dpi=200)
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 0.05, 0.42, 1.9], wspace=0.08,
                          hspace=0.18, left=0.085, right=0.895, top=0.88, bottom=0.115)
    grid = np.linspace(-0.032, 0.032, 241)
    gx, gy = np.meshgrid(grid, grid)
    # Clip the map to the field the donuts cover, so both panels show the same area.
    r_donut = max(np.hypot(r[1].thx_OCS, r[1].thy_OCS).max() for r in rows)
    inside = np.hypot(gx, gy) <= r_donut
    for i, (seq, d, zk, dz) in enumerate(rows):
        elev = np.rad2deg(visits.loc[seq, "alt"])
        ax1 = fig.add_subplot(gs[i, 0])
        sc = ax1.scatter(np.rad2deg(d.thx_OCS), np.rad2deg(d.thy_OCS), c=zk, s=2.0,
                         cmap="viridis", vmin=zlo, vmax=zhi, rasterized=True,
                         linewidths=0)
        ax2 = fig.add_subplot(gs[i, 1])
        model = np.where(inside, dz_field(fits.loc[seq], j_show)(gx, gy), np.nan)
        ax2.pcolormesh(np.rad2deg(gx), np.rad2deg(gy), model, cmap="viridis",
                       vmin=zlo, vmax=zhi, shading="auto", rasterized=True)
        resid = zk - dz_field(fits.loc[seq], j_show)(d.thx_OCS.values, d.thy_OCS.values)
        nmad = 1.4826 * np.median(np.abs(resid - np.median(resid)))
        ax2.text(0.985, 0.985, f"donut − fit\nσ = {nmad:.3f} µm",
                 transform=ax2.transAxes, fontsize=6.5, ha="right", va="top")
        print(f"seq {seq}: DZ(1,{j_show}) = {dz[0, jj]:+.3f} um, nMAD {nmad:.3f} um, "
              f"{len(d)} donuts")
        for ax in (ax1, ax2):
            ax.set_aspect("equal")
            ax.set_xlim(-2.05, 2.05)
            ax.set_ylim(-2.05, 2.05)
            ax.tick_params(labelsize=8, length=2)
            if i == 0:
                ax.set_xticklabels([])
        ax2.set_yticklabels([])
        ax1.set_ylabel(f"{'AB'[i]}: elev. {elev:.0f} deg, seq {seq}\nthy OCS (deg)",
                       fontsize=9)
        if i == 1:
            ax1.set_xlabel("thx OCS (deg)", fontsize=9)
            ax2.set_xlabel("thx OCS (deg)", fontsize=9)
        else:
            ax1.set_title(f"1. Z{j_show} per donut", fontsize=10)
            ax2.set_title(f"2. Z{j_show} DZ fit, k = 1–6", fontsize=10)

        ax3 = fig.add_subplot(gs[i, 4])
        im = ax3.imshow(dz, cmap="RdBu_r", vmin=-dzmax, vmax=dzmax, aspect="auto")
        ax3.set_yticks(range(len(K_FIELD)), [str(k) for k in K_FIELD], fontsize=8)
        ax3.set_xticks(range(len(NOLL)), [str(j) for j in NOLL], fontsize=8)
        ax3.tick_params(length=2)
        ax3.set_ylabel("field k", fontsize=9)
        ax3.set_title(f"{'AB'[i]}: elev. {elev:.0f} deg", fontsize=9, loc="right")
        ax3.add_patch(plt.Rectangle((jj - 0.5, -0.5), 1, len(K_FIELD), fill=False,
                                    lw=1.0, ec="k"))
        if i == 0:
            ax3.set_title("3. Double Zernikes DZ(k, j)", fontsize=10, loc="left")
            ax3.set_xticklabels([])
        else:
            ax3.set_xlabel("pupil Noll j", fontsize=9)

    cax = fig.add_subplot(gs[:, 2])
    cb = fig.colorbar(sc, cax=cax)
    cb.ax.tick_params(labelsize=8)
    cb.set_label(f"Z{j_show} deviation (µm of wavefront)", fontsize=9)
    cax2 = fig.add_axes([0.905, 0.115, 0.012, 0.765])
    cb2 = fig.colorbar(im, cax=cax2)
    cb2.ax.tick_params(labelsize=8)
    cb2.set_label("DZ(k, j) (µm of wavefront)", fontsize=9)
    fig.suptitle(f"BLOCK-T720 {NIGHT}: Z{j_show} per donut (Danish), its DZ fit, and all DZ terms; "
                 "Danish 1.4 sparse, batoid intrinsic subtracted", fontsize=8.5)
    OUT.mkdir(exist_ok=True)
    out = OUT / "fig04_donuts_to_dz.png"
    fig.savefig(out)
    print(out)


COLOR_A, COLOR_B = "#0097A7", "#E8710A"


BOUNCE_VARIANT = "d14s-batoid-22_12"


def bounce_leg(night):
    """The night's T720 visits as `bounce_aba` selects them, with their DZ fits.

    Returns all T720 fits rows with ``setting`` 'A', 'B' or 'cut' (fails the product's
    visit cuts), ``t_min`` from the first visit, and the A–B–A weight matrix over the
    A and B rows in sequence order.
    """
    from rubinwork.bounce import aba, analysis, legs
    from rubinwork.common.utils import repo_root
    from rubinwork.products.bounce_aba import reader

    vc = reader.variant_config(BOUNCE_VARIANT)
    cfg = legs.resolve_config(*reader.mi_keys(BOUNCE_VARIANT),
                              analysis_config=repo_root() / "aos" / "analysis_config.yaml")
    prod, pvar = reader.fits_input(BOUNCE_VARIANT)
    ft = analysis.load_fit_table(catalog.path(prod, pvar) / "fits.parquet", cfg,
                                 min_detectors=int(vc["min_detectors"]))
    bounce = next(x for x in cfg["bounces"] if x["name"] == vc["bounce"])
    vis = aba.leg_tables(ft, bounce, cfg["fit_prefix"], [night])[0]
    vis = vis[vis.setting.isin(["A", "B"])].drop_duplicates("seq_num")

    path = catalog.path("fam_tables", "d14-sparse")
    fits = pd.read_parquet(path / "fits.parquet", filters=[("day_obs", "=", night)])
    fits = fits[fits.science_program.str.contains("T720")].sort_values("seq_num")
    fits["t_min"] = (fits.mjd - fits.mjd.min()) * 1440.0
    fits["setting"] = fits.seq_num.map(dict(zip(vis.seq_num, vis.setting))).fillna("cut")
    used = fits[fits.setting != "cut"]
    M = aba.aba_matrix(used[["setting", "t_min"]])
    return fits.reset_index(drop=True), used.reset_index(drop=True), M


def leg_delta(night):
    d = pd.read_parquet(catalog.path("bounce_aba", BOUNCE_VARIANT) / "aba_dz.parquet")
    return d[d.night == night]


def plot_settings(ax, t_min, y, setting, size=16):
    """A, B and cut visits with one marker style each."""
    for key, kw in (("A", dict(marker="o", color=COLOR_A, label="A: elevation 70 deg")),
                    ("B", dict(marker="s", color=COLOR_B, label="B: elevation 40 deg")),
                    ("cut", dict(marker="s", facecolors="none", edgecolors="0.55",
                                 label="B failing the visit cuts"))):
        m = setting == key
        if m.any():
            ax.scatter(t_min[m], y[m], s=size, zorder=3, linewidths=0.9, **kw)


def fig05():
    fits, used, M = bounce_leg(NIGHT)
    t_min = fits.t_min.values
    setting = fits.setting.values
    terms = [(1, 4), (1, 7), (2, 5)]

    fig, axes = plt.subplots(len(terms), 1, figsize=(9.4, 3.9), dpi=200, sharex=True)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.885, bottom=0.12, hspace=0.12)
    for ax, (k, j) in zip(axes, terms):
        y = fits[f"{PREFIX}_z{j}_c{k}"].values
        gap = np.argmax(np.diff(t_min))
        for seg in (slice(0, gap + 1), slice(gap + 1, None)):
            ax.plot(t_min[seg], y[seg], color="0.75", lw=0.8, zorder=1)
        plot_settings(ax, t_min, y, setting)
        steps = M @ used[f"{PREFIX}_z{j}_c{k}"].values
        sig = 1.4826 * np.median(np.abs(steps - np.median(steps)))
        # The sequence has a gap with no T720 visits; the label sits in it.
        x_gap = 0.5 * (t_min[gap] + t_min[gap + 1])
        ax.text(x_gap, 0.5, f"B − A interpolated\nmedian {np.median(steps):+.3f} µm\n"
                f"σ = {sig:.3f} µm, {len(steps)} steps",
                transform=ax.get_xaxis_transform(), ha="center", va="center",
                fontsize=6.5, bbox=dict(fc="white", ec="none", pad=1.0))
        lo, hi = y.min(), y.max()
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.set_ylabel(f"DZ({k},{j}) (µm)", fontsize=9)
        ax.tick_params(labelsize=8, length=2)
        ax.grid(axis="y", color="0.92", lw=0.5)
        print(f"DZ({k},{j}): A range {np.ptp(y[setting == 'A']):.3f} um, median step "
              f"{np.median(steps):+.3f} um, sigma {sig:.3f} um, n {len(steps)}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    axes[-1].set_xlabel("time since first visit (min)", fontsize=9)
    fig.suptitle(f"BLOCK-T720 {NIGHT}: DZ(1,4), DZ(1,7) and DZ(2,5) per visit through one "
                 "70/40 deg bounce sequence; Danish 1.4 sparse, batoid intrinsic subtracted",
                 fontsize=8, y=0.995)
    out = OUT / "fig05_dz_sequence.png"
    fig.savefig(out)
    print(out)


def aba_figure(k, j, right, name):
    """A–B–A for one DZ term on the NIGHT sequence; right panel 'median' or 'pull'."""
    fits, used, M = bounce_leg(NIGHT)
    delta = leg_delta(NIGHT)
    col = f"{PREFIX}_z{j}_c{k}"
    y, t = used[col].values, used.t_min.values
    steps = M @ y
    b_rows = np.argmax(M > 0, axis=1)
    row = delta[(delta.k == k) & (delta.j == j)].iloc[0]

    fig = plt.figure(figsize=(9.4, 3.9), dpi=200)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.75, 0.08, 1.0], height_ratios=[1.3, 1],
                          left=0.075, right=0.915, top=0.86, bottom=0.12, hspace=0.1,
                          wspace=0.05)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    a_m = used.setting.values == "A"
    ax1.plot(t[a_m], y[a_m], color=COLOR_A, lw=0.9, ls="--", zorder=1,
             label="A interpolated in time")
    for i, b in enumerate(b_rows):
        ax1.plot([t[b], t[b]], [y[b] - steps[i], y[b]], color=COLOR_B, lw=1.2, zorder=2)
    plot_settings(ax1, fits.t_min.values, fits[col].values, fits.setting.values)
    ax1.set_ylabel(f"DZ({k},{j}) (µm)", fontsize=9)
    ax1.tick_params(labelsize=8, length=2, labelbottom=False)
    ax1.grid(axis="y", color="0.92", lw=0.5)
    ax1.set_title(f"DZ({k},{j}) per visit; bars: B − A interpolated to each B",
                  fontsize=9, loc="left")

    ax2.axhspan(row.delta - row.err, row.delta + row.err, color=COLOR_B, alpha=0.15, lw=0)
    ax2.axhline(row.delta, color=COLOR_B, lw=1.0)
    ax2.axhline(0, color="0.6", lw=0.6)
    ax2.scatter(t[b_rows], steps, s=18, marker="s", color=COLOR_B, zorder=3)
    ax2.text(0.5, 0.92, f"median {row.delta:+.3f} ± {row.err:.3f} µm, "
             f"{len(steps)} triplets", transform=ax2.transAxes, ha="center", va="top",
             fontsize=8, bbox=dict(fc="white", ec="none", pad=1.0))
    ax2.set_ylabel(f"ΔDZ({k},{j}) (µm)", fontsize=9)
    ax2.set_xlabel("time since first visit (min)", fontsize=9)
    ax2.tick_params(labelsize=8, length=2)
    ax2.grid(axis="y", color="0.92", lw=0.5)
    lo = min(steps.min(), row.delta - row.err, 0)
    hi = max(steps.max(), row.delta + row.err, 0)
    ax2.set_ylim(lo - 0.15 * (hi - lo), hi + 0.45 * (hi - lo))

    if right == "median":
        ax3 = fig.add_subplot(gs[:, 2])
        piv = delta.pivot(index="k", columns="j", values="delta").loc[list(K_FIELD), NOLL]
        vmax = np.abs(piv.values).max()
        im = ax3.imshow(piv.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax3.set_yticks(range(len(K_FIELD)), [str(x) for x in K_FIELD], fontsize=8)
        ax3.set_xticks(range(len(NOLL)), [str(x) for x in NOLL], fontsize=7)
        ax3.tick_params(length=2)
        ax3.add_patch(plt.Rectangle((NOLL.index(j) - 0.5, k - 1.5), 1, 1, fill=False,
                                    lw=1.2, ec="k"))
        ax3.set_xlabel("pupil Noll j", fontsize=9)
        ax3.set_ylabel("field k", fontsize=9)
        ax3.set_title(f"ΔDZ(k, j): median over {len(steps)} triplets", fontsize=9,
                      loc="left")
        cax = fig.add_axes([0.925, 0.12, 0.012, 0.74])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        cb.set_label("ΔDZ(k, j) (µm of wavefront)", fontsize=9)
    else:
        # Night-to-night: the same 40 deg step on each T720 night that has one.
        all_d = pd.read_parquet(catalog.path("bounce_aba", BOUNCE_VARIANT) / "aba_dz.parquet")
        all_d = all_d[all_d.leg == "Elev=40"]
        nights = sorted(all_d.night.unique())
        sub = gs[:, 1:].subgridspec(2, 1, hspace=0.12)
        for r, (kk, jj) in enumerate(((k, j), (2, 5))):
            ax = fig.add_subplot(sub[r, 0])
            d = all_d[(all_d.k == kk) & (all_d.j == jj)].set_index("night").loc[nights]
            x = np.arange(len(nights))
            ax.axhline(0, color="0.6", lw=0.6)
            ax.errorbar(x, d.delta, d.err, fmt="s", ms=5, color=COLOR_B, capsize=3, lw=1)
            ax.set_xlim(-0.5, len(nights) - 0.5)
            hi = max(0.0, (d.delta + d.err).max())
            lo = min(0.0, (d.delta - d.err).min())
            ax.set_ylim(lo - 0.12 * (hi - lo), hi + 0.12 * (hi - lo))
            ax.set_xticks(x, [f"{str(n)[:4]}-{str(n)[4:6]}-{str(n)[6:]}" for n in nights]
                          if r == 1 else [])
            ax.tick_params(labelsize=8, length=2)
            ax.yaxis.tick_right()
            ax.yaxis.set_label_position("right")
            ax.set_ylabel(f"ΔDZ({kk},{jj}) (µm)", fontsize=9)
            ax.grid(axis="y", color="0.92", lw=0.5)
            spread = d.delta.std(ddof=1) / abs(d.delta.mean())
            above = d.delta.mean() < 0  # label in the half away from the points
            ax.text(0.03, 0.9 if above else 0.1, f"night-to-night rms / mean {spread:.2f}",
                    transform=ax.transAxes, fontsize=7.5, va="top" if above else "bottom")
            if r == 0:
                ax.set_title("Same 40 deg step on each night", fontsize=9, loc="left")
            print(f"DZ({kk},{jj}) nights", d.delta.round(3).tolist(),
                  d.err.round(3).tolist(), f"rms/mean {spread:.2f}")

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"BLOCK-T720 {NIGHT}, 40 deg against 70 deg: A–B–A change in DZ({k},{j}); "
                 "Danish 1.4 sparse, batoid intrinsic subtracted", fontsize=8.5, y=0.995)
    out = OUT / name
    fig.savefig(out)
    print(out, f"delta {row.delta:+.4f} err {row.err:.4f} n {len(steps)}",
          f"median of steps {np.median(steps):+.4f}")


def fig06():
    aba_figure(2, 5, "median", "fig06_aba_dz25.png")


def fig06b():
    aba_figure(1, 7, "nights", "fig06b_aba_dz17.png")


def fig07():
    from rubinwork.bounce import aba, legs
    from rubinwork.common.utils import repo_root
    from rubinwork.products.bounce_aba import reader
    from rubinwork.products.fitted_smatrix import reader as fsm_reader

    cfg = legs.resolve_config(*reader.mi_keys(BOUNCE_VARIANT),
                              analysis_config=repo_root() / "aos" / "analysis_config.yaml")
    ofc_dir = fsm_reader.ofc_config_dir(*reader.fitted_smatrix(BOUNCE_VARIANT))
    svd = aba.make_recovery("22_12", cfg, ofc_config_dir=ofc_dir).svd
    sig = np.asarray(svd.Sigma, float).ravel()
    n_keep = int(svd.n_keep_eff)
    mode = np.arange(1, len(sig) + 1)

    fig, ax = plt.subplots(figsize=(4.1, 3.0), dpi=200)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.88, bottom=0.16)
    ax.axvspan(0.5, n_keep + 0.5, color=COLOR_A, alpha=0.08, lw=0)
    ax.scatter(mode[:n_keep], sig[:n_keep], s=26, color=COLOR_A, zorder=3,
               label=f"kept: {n_keep} modes")
    ax.scatter(mode[n_keep:], sig[n_keep:], s=26, facecolors="none", edgecolors="0.45",
               linewidths=1.0, zorder=3, label=f"set to zero: {len(sig) - n_keep} modes")
    ax.set_yscale("log")
    ax.set_xlim(0.3, len(sig) + 0.7)
    ax.set_xticks([1, 5, 10, 12, 15, 20, 22])
    ax.set_xlabel("v-mode (DOF combination)", fontsize=10)
    ax.set_ylabel("singular value (normalized)", fontsize=10)
    ax.tick_params(labelsize=9, length=2)
    ax.grid(axis="y", which="major", color="0.92", lw=0.5)
    ax.legend(fontsize=9, loc="upper right", frameon=False)
    ax.set_title("Singular values of the 22-DOF sensitivity matrix", fontsize=10)
    out = OUT / "fig07_singular_values.png"
    fig.savefig(out)
    print(out, np.round(sig, 3).tolist())


def bounce_state(variant):
    st = pd.read_parquet(catalog.path("bounce_aba", variant) / "aba_state.parquet")
    return st[st.kind == "dof"]


CAM_DOF = [("Cam_dx", "Cam dx (µm)", 1.0), ("Cam_dy", "Cam dy (µm)", 1.0),
           ("Cam_rx", "Cam rx (10⁻³ deg)", 1e3), ("Cam_ry", "Cam ry (10⁻³ deg)", 1e3)]
ELEV_VARIANTS = {"FAM": ["d14s-batoid-22_12"], "in-focus CWFS": ["d14s-cwfs-22_12"]}
ROT_VARIANTS = {"FAM": ["d14s-batoid-T724-cam_5_5", "d14sr-batoid-T724multi-cam_5_5"],
                "in-focus CWFS": ["d14s-cwfs-T724-cam_5_5", "d14sr-cwfs-T724multi-cam_5_5"]}
SOURCE_STYLE = {"FAM": dict(marker="o", color=COLOR_A, dx=-1.0),
                "in-focus CWFS": dict(marker="s", color=COLOR_B, dx=1.0)}


def fig09():
    fig, axes = plt.subplots(2, 4, figsize=(9.4, 3.9), dpi=200)
    fig.subplots_adjust(left=0.10, right=0.99, top=0.86, bottom=0.12, wspace=0.45,
                        hspace=0.42)
    for row, (variants, xcol, xlabel, ref) in enumerate((
            (ELEV_VARIANTS, "b_elev_deg", "elevation (deg)", 70.0),
            (ROT_VARIANTS, "b_rot_deg", "camera rotator angle (deg)", 0.0))):
        for src, names in variants.items():
            st = pd.concat([bounce_state(v) for v in names])
            sty = SOURCE_STYLE[src]
            for c, (dof, label, scale) in enumerate(CAM_DOF):
                ax = axes[row, c]
                d = st[st.name == dof]
                ax.errorbar(d[xcol] + sty["dx"], d.delta * scale, d.err * scale,
                            fmt=sty["marker"], ms=3.5, color=sty["color"], lw=0.8,
                            capsize=0, label=src if (row, c) == (0, 0) else None)
        for c, (dof, label, scale) in enumerate(CAM_DOF):
            ax = axes[row, c]
            ax.scatter([ref], [0], marker="o", s=22, facecolors="none", edgecolors="k",
                       zorder=4, label="A: reference" if (row, c) == (0, 0) else None)
            ax.axhline(0, color="0.75", lw=0.6)
            ax.set_ylabel(label, fontsize=8.5)
            ax.set_xlabel(xlabel, fontsize=8.5)
            ax.tick_params(labelsize=7.5, length=2)
            ax.grid(color="0.93", lw=0.5)
            if row == 0:
                ax.set_xlim(25, 80)
            else:
                ax.set_xlim(-72, 72)
                ax.set_xticks([-60, -30, 0, 30, 60])
    for row, text in enumerate(("Elevation (T720)", "Rotator (T724)")):
        box = axes[row, 0].get_position()
        fig.text(0.012, 0.5 * (box.y0 + box.y1), text, fontsize=9, ha="left",
                 va="center", rotation=90, fontweight="bold")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.95))
    fig.suptitle("Camera hexapod ΔDOF, B against A, per night and leg: FAM and in-focus "
                 "CWFS; elevation 22/12, rotator Camera 5/5", fontsize=8.5, y=0.995)
    out = OUT / "fig09_bounce_dof.png"
    fig.savefig(out)
    print(out)


def leg_fwhm(variant):
    """FWHM (arcsec, median over the focal plane) of each leg's ΔDZ, its fit and residual."""
    from lsst.ts.wep.utils import convertZernikesToPsfWidth
    from rubinwork.bounce import aba, analysis, legs
    from rubinwork.common.utils import repo_root
    from rubinwork.products.bounce_aba import reader
    from rubinwork.products.fitted_smatrix import reader as fsm_reader

    afw = analysis._aos_fwhm()
    grid = afw.fp_grid()
    vc = reader.variant_config(variant)
    cfg = legs.resolve_config(*reader.mi_keys(variant),
                              analysis_config=repo_root() / "aos" / "analysis_config.yaml")
    rec = aba.make_recovery(vc["scheme"], cfg, ofc_config_dir=fsm_reader.ofc_config_dir(
        *reader.fitted_smatrix(variant)))
    d = pd.read_parquet(catalog.path("bounce_aba", variant) / "aba_dz.parquet")
    xcol = "b_elev_deg" if "b_elev_deg" in d else "b_rot_deg"
    rows = []
    for (night, leg), g in d.groupby(["night", "leg"]):
        x = g[xcol].iloc[0]
        g = g.set_index(["k", "j"]).reindex(rec.svd.kj_grid)
        f = {c: afw.fp_fwhm(rec.svd, rec.svd.iZs, g[c].values, grid,
                            convertZernikesToPsfWidth) for c in ("delta", "resid")}
        rows.append({"night": night, "leg": leg, "b_deg": x, **f})
    return pd.DataFrame(rows)


def fig10():
    elev = leg_fwhm("d14s-batoid-22_12")
    rot = pd.concat([leg_fwhm(v) for v in ROT_VARIANTS["FAM"]])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3), dpi=200, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.83, bottom=0.15, wspace=0.08)
    for ax, t, ref, xlabel in ((axes[0], elev, 70.0, "elevation of B (deg); A = 70 deg"),
                               (axes[1], rot, 0.0, "camera rotator angle of B (deg); "
                                                   "A = 0 deg")):
        ax.scatter(t.b_deg, t.delta, s=30, color=COLOR_B, marker="s", zorder=3,
                   label="ΔDZ measured")
        ax.scatter(t.b_deg, t.resid, s=30, facecolors="none", edgecolors="0.4",
                   marker="s", zorder=3, label="residual after the DOF fit")
        ax.scatter([ref], [0], s=30, facecolors="none", edgecolors="k", zorder=4,
                   label="A: reference")
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.tick_params(labelsize=8.5, length=2)
        ax.grid(color="0.93", lw=0.5)
        ax.set_ylim(0, 0.32)
    axes[0].set_xlim(25, 80)
    axes[1].set_xlim(-72, 72)
    axes[1].set_xticks([-60, -30, 0, 30, 60])
    axes[0].set_ylabel("AOS FWHM of the change (arcsec)", fontsize=9.5)
    axes[0].set_title("Elevation bounce (T720), 22 DOF / 12 modes", fontsize=9.5,
                      loc="left")
    axes[1].set_title("Rotator bounce (T724), Camera hexapod 5 DOF / 5 modes",
                      fontsize=9.5, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.985))
    out = OUT / "fig10_bounce_fwhm.png"
    fig.savefig(out)
    print(out)
    print(pd.concat([elev, rot]).round(3).to_string())


if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()[name]()
