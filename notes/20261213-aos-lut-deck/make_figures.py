"""Figures for the AOS LUT deck, read from the products through the catalog.

Writes PNGs to ``figures/`` in the deck folder under the data root; ``build_deck.py``
places them on the slides.

Run: ``python notes/20261213-aos-lut-deck/make_figures.py fig04``
"""

import os
import pathlib
import sys

import galsim
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rubinwork.products import catalog

# LUT_DECK_OUT and LUT_DECK_VPL_VARIANT let a study redraw the ΔLUT figures for another
# visit_pairs_lut variant without touching the deck's own figures.
OUT = pathlib.Path(os.environ.get(
    "LUT_DECK_OUT", "/sdf/group/rubin/u/roodman/LSST/rubin-work/notes/20261213-aos-lut-deck/figures"))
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


def fig_sv_hex10():
    """Singular values of the 10 hexapod DOF, as the visit_pairs_lut 10/8 recovery uses."""
    from rubinwork.products.fitted_smatrix import reader as fsm_reader

    se = fsm_reader.state_estimator("sparse_with22", "20261114", dof_set="hexapod_10",
                                    n_modes=8)
    sig = np.asarray(se.S, float).ravel()
    n_keep = 8
    mode = np.arange(1, len(sig) + 1)
    fig, ax = plt.subplots(figsize=(5.0, 3.6), dpi=200)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.90, bottom=0.14)
    ax.axvspan(0.5, n_keep + 0.5, color=COLOR_A, alpha=0.08, lw=0)
    ax.scatter(mode[:n_keep], sig[:n_keep], s=34, color=COLOR_A, zorder=3,
               label=f"kept: {n_keep} modes")
    ax.scatter(mode[n_keep:], sig[n_keep:], s=34, facecolors="none", edgecolors="0.45",
               linewidths=1.2, zorder=3, label=f"set to zero: {len(sig) - n_keep} modes")
    ax.annotate("M2 dz against Cam dz", (8, sig[7]), (4.2, 0.075), fontsize=9.5,
                arrowprops=dict(arrowstyle="-", color="0.5", lw=0.7))
    ax.text(9.55, sig[8] * 0.72, "M2 dx, dy, tilt\nagainst\nCam dx, dy", fontsize=9,
            ha="center", va="top")
    ax.set_yscale("log")
    ax.set_ylim(0.008, 40)
    ax.set_xlim(0.3, len(sig) + 0.7)
    ax.set_xticks(mode)
    ax.set_xlabel("v-mode (DOF combination)", fontsize=11)
    ax.set_ylabel("singular value (normalized)", fontsize=11)
    ax.tick_params(labelsize=10, length=2)
    ax.grid(axis="y", which="major", color="0.92", lw=0.5)
    ax.legend(fontsize=10, loc="upper right", frameon=False)
    ax.set_title("Singular values of the 10 hexapod DOF", fontsize=12)
    out = OUT / "fig_sv_hex10.png"
    fig.savefig(out)
    print(out, np.round(sig, 4).tolist())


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



def leg_fwhm(variant, hexapod_only=False):
    """FWHM (arcsec, median over the focal plane) of each leg's ΔDZ, its fit and residual.

    ``hexapod_only`` adds the residual after a fit with the 10 hexapod DOF and 10 or 8
    modes (columns ``resid_10_10``, ``resid_10_8``): the projection residual, which is how
    the stored 22/12 residual is made.
    """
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
    hex_svd = {}
    if hexapod_only:
        from lsst.ts.intrinsic.wavefront.ofc_svd import build_ofc_svd
        kr = cfg["focal_k_range"]
        for n in (10, 8):
            hex_svd[f"resid_10_{n}"] = build_ofc_svd(
                list(cfg["pupil_j_range"]), int(min(kr)), int(max(kr)), n,
                n_dof=list(range(10)), ofc_normalization_yaml=cfg["ofc_normalization_yaml"],
                ofc_config_dir=str(fsm_reader.ofc_config_dir(*reader.fitted_smatrix(variant))))
    rows = []
    for (night, leg), g in d.groupby(["night", "leg"]):
        x = g[xcol].iloc[0]
        g = g.set_index(["k", "j"]).reindex(rec.svd.kj_grid)
        f = {c: afw.fp_fwhm(rec.svd, rec.svd.iZs, g[c].values, grid,
                            convertZernikesToPsfWidth) for c in ("delta", "resid")}
        for c, sv in hex_svd.items():
            f[c] = afw.fp_fwhm(rec.svd, rec.svd.iZs,
                               afw.residual_dW(sv, np.nan_to_num(g["delta"].values)), grid,
                               convertZernikesToPsfWidth)
        rows.append({"night": night, "leg": leg, "b_deg": x, **f})
    return pd.DataFrame(rows)


def fig10():
    elev = leg_fwhm("d14s-batoid-22_12", hexapod_only=True)
    rot = pd.concat([leg_fwhm(v) for v in ROT_VARIANTS["FAM"]])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), dpi=200, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.92, bottom=0.14, wspace=0.08)
    for ax, t, ref, xlabel, scheme in (
            (axes[0], elev, 70.0, "elevation of B (deg); A = 70 deg", "22/12"),
            (axes[1], rot, 0.0, "camera rotator angle of B (deg); A = 0 deg", "5/5")):
        ax.scatter(t.b_deg, t.delta, s=30, color=COLOR_B, marker="s", zorder=3,
                   label="ΔDZ measured")
        ax.scatter(t.b_deg, t.resid, s=30, facecolors="none", edgecolors="0.35",
                   marker="s", zorder=3, label=f"residual after the {scheme} DOF fit")
        if "resid_10_10" in t:
            ax.scatter(t.b_deg, t.resid_10_10, s=34, facecolors="none", edgecolors="#2A6FDB",
                       linewidths=1.2, marker="D", zorder=3,
                       label="residual after the 10/10 hexapod fit")
            ax.scatter(t.b_deg, t.resid_10_8, s=14, color="#1B9E77", marker="o", zorder=4,
                       label="residual after the 10/8 hexapod fit")
        ax.scatter([ref], [0], s=30, facecolors="none", edgecolors="k", zorder=4,
                   label="A: reference")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.tick_params(labelsize=9, length=2)
        ax.grid(color="0.93", lw=0.5)
        ax.set_ylim(0, 0.33)
        ax.legend(fontsize=8.5, loc="upper right" if scheme == "22/12" else "upper center",
                  frameon=False)
    axes[0].set_xlim(25, 80)
    axes[1].set_xlim(-72, 72)
    axes[1].set_xticks([-60, -30, 0, 30, 60])
    axes[0].set_ylabel("AOS FWHM of the change (arcsec)", fontsize=10)
    axes[0].set_title("Elevation bounce (T720)", fontsize=11, loc="left")
    axes[1].set_title("Rotator bounce (T724)", fontsize=11, loc="left")
    out = OUT / "fig10_bounce_fwhm.png"
    fig.savefig(out)
    print(out)
    print(pd.concat([elev, rot]).round(3).to_string())


# ---- science visit pairs: study run tables (aos/elevation_pairs, aos/rotator_pairs) ----
STUDY = pathlib.Path("/sdf/group/rubin/u/roodman/LSST/rubin-work/studies/aos")
EL_RUN = "elevation_pairs/20261209_bins5_d14s_22_12_dt5min_del2p5_noaz_{}_proj"
ROT_RUN = "rotator_pairs/20261209_bins4_d14s_cam_5_5_dt5min_drot2to15_del5_{}"
CROSS_RUN = STUDY / "rotator_pairs/20261213_cross_term_22_12"
# Epoch colours, the same on every slide (validated for colour-vision deficiency).
EPOCH_COLOR = {"old": "#2A6FDB", "v23pre": "#1B9E77", "v23post": "#D62728"}
EPOCHS = [("old", "old LUT", EPOCH_COLOR["old"]),
          ("v23pre", "v23, pre 2026-04-19", EPOCH_COLOR["v23pre"]),
          ("v23post", "v23, post 2026-04-19", EPOCH_COLOR["v23post"])]
EL_BINS = [(25, 35), (35, 45), (45, 55), (55, 65), (65, 75)]
ROT_BINS = [(-90, -30), (-30, -5), (-5, 20), (20, 90)]
CAM = [(5, "Cam dz", "µm", 1.0), (6, "Cam dx", "µm", 1.0), (7, "Cam dy", "µm", 1.0),
       (8, "Cam rx", "10⁻³ deg", 1e3), (9, "Cam ry", "10⁻³ deg", 1e3)]


def bin_slopes(epoch, kind):
    if kind == "elevation":
        t = pd.read_csv(STUDY / EL_RUN.format(epoch) / "slopes_bins.csv")
        names = {f"{lo}-{hi}": (lo, hi) for lo, hi in EL_BINS}
        err = "slope_err_cl"
    else:
        t = pd.read_csv(STUDY / ROT_RUN.format(epoch) / "slopes.csv")
        names = {f"{lo}-{hi}": (lo, hi) for lo, hi in ROT_BINS}
        err = "slope_err_cl"
    t = t[t["sample"].isin(names)].copy()
    t["lo"] = t["sample"].map(lambda x: names[x][0])
    t["hi"] = t["sample"].map(lambda x: names[x][1])
    t["err"] = t[err]
    return t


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


def cross_model(epoch, dof, e_deg, t_deg, fit="joint"):
    """Joint elevation x rotator model, relative to (70 deg, 0 deg), with its error."""
    co = pd.read_csv(CROSS_RUN / "coefficients.csv")
    r = co[(co.epoch == epoch) & (co.dof == dof) & (co.fit == fit)].iloc[0]
    c = np.array([r.p1, r.p2, r.q1, r.q2, r.r1, r.r2])
    cov = np.array([float(x) for x in r["cov"].split(";")]).reshape(6, 6)

    def basis(e, t):
        e, t = np.broadcast_arrays(np.deg2rad(e), np.deg2rad(t))
        return np.stack([np.sin(e), np.cos(e), np.cos(t), np.sin(t),
                         np.cos(e) * np.cos(t), np.cos(e) * np.sin(t)], -1)

    B = basis(e_deg, t_deg) - basis(70.0, 0.0)
    return B @ c, np.sqrt(np.einsum("...i,ij,...j->...", B, cov, B)), r


def pair_hexbin(ax, x, y, slope, intercept, xlabel, ylabel, scale):
    y = y * scale
    lo, hi = np.nanpercentile(y, [1, 99])
    xl = np.nanpercentile(np.abs(x), 99.5)
    hb = ax.hexbin(x, y, gridsize=45, extent=(-xl, xl, lo, hi), bins="log",
                   cmap="Blues", mincnt=1, linewidths=0)
    xx = np.array([-xl, xl])
    ax.plot(xx, (intercept + slope * xx) * scale, color=COLOR_B, lw=1.6)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.tick_params(labelsize=8, length=2)
    return hb





def fig16():
    e = np.linspace(25, 85, 121)
    t = np.linspace(-90, 90, 181)
    E, T = np.meshgrid(e, t, indexing="ij")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.85, bottom=0.15, wspace=0.35)
    for ax, (dof, label, unit, scale) in zip(axes, [CAM[1], CAM[4]]):
        v = cross_model("v23post", dof, E, T)[0] * scale
        vmax = np.abs(v).max()
        im = ax.pcolormesh(T, E, v, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto",
                           rasterized=True)
        from matplotlib.ticker import MaxNLocator
        levels = MaxNLocator(10, symmetric=True).tick_values(-vmax, vmax)
        cs = ax.contour(T, E, v, levels=levels[np.abs(levels) < vmax], colors="k",
                        linewidths=0.5)
        ax.clabel(cs, fontsize=6.5, fmt="%.0f" if scale == 1.0 else "%.1f")
        ax.plot([0, 0], [30, 75], color=COLOR_B, lw=2.2, label="elevation bounce")
        ax.plot([-60, 60], [70, 70], color=COLOR_A, lw=2.2, label="rotator bounce")
        ax.set_xlabel("camera rotator angle (deg)", fontsize=9)
        ax.set_ylabel("elevation (deg)", fontsize=9)
        ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
        ax.tick_params(labelsize=8, length=2)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(f"{label} needed ({unit})", fontsize=8.5)
        cb.ax.tick_params(labelsize=7.5)
        ax.set_title(f"{label}, relative to 70 deg elevation and 0 deg rotator",
                     fontsize=9, loc="left")
    axes[0].legend(fontsize=7.5, loc="lower left", frameon=True, framealpha=0.85)
    fig.suptitle("Joint elevation × rotator model fit to both pair sets, v23 post "
                 "2026-04-19 (137,643 pairs)", fontsize=9)
    out = OUT / "fig16_cross_term_maps.png"
    fig.savefig(out)
    pulls = pd.read_csv(CROSS_RUN / "cell_pulls.csv")
    pulls = pulls[pulls.epoch == "v23post"]
    for dof in (6, 9):
        q = pulls[pulls.dof == dof].pull.dropna()
        print(out, dof, f"cells {len(q)} chi2/dof {np.sum(q**2):.0f}/{len(q)}",
              f"median |pull| {np.median(np.abs(q)):.2f}")


def bounce_points(variants, xcol):
    st = pd.concat([bounce_state(v) for v in variants])
    return st, xcol


def fig_pairs_vs_bounce(kind, out_name):
    # Cam dz is left out: in 22/12 it is degenerate with M2 dz, so the joint model's
    # Cam dz is not a Camera-only quantity.
    dofs = CAM[1:]
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 3.0), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.78, bottom=0.18, wspace=0.42)
    if kind == "elevation":
        x = np.linspace(25, 78, 107)
        sl = bin_slopes("v23post", "elevation")
        variants, xcol, x0 = ELEV_VARIANTS, "b_elev_deg", 70.0
        model_args = lambda xx: (xx, 0.0)
        xlabel, title = "elevation (deg)", "Elevation: pairs and bounce"
    else:
        x = np.linspace(-70, 70, 141)
        sl = bin_slopes("v23post", "rotator")
        variants, xcol, x0 = ROT_VARIANTS, "b_rot_deg", 0.0
        model_args = lambda xx: (70.0, xx)
        xlabel, title = "camera rotator angle (deg)", "Rotator: pairs and bounce"
    for ax, (dof, label, unit, scale) in zip(axes, dofs):
        v, err = chain_curve(sl, f"dof{dof}", x, x0)
        ax.fill_between(x, (v - err) * scale, (v + err) * scale, color=EPOCH_COLOR["v23post"],
                        alpha=0.18, lw=0)
        ax.plot(x, v * scale, color=EPOCH_COLOR["v23post"], lw=1.4, label="pairs, chained (v23 post)")
        m = cross_model("v23post", dof, *model_args(x))[0]
        ax.plot(x, m * scale, color=EPOCH_COLOR["v23post"], lw=1.0, ls="--",
                label="pairs, joint El × Rot model")
        for src, names in variants.items():
            st = pd.concat([bounce_state(vv) for vv in names])
            d = st[st.name == f"Cam_{label.split()[1]}"]
            sty = SOURCE_STYLE[src]
            ax.errorbar(d[xcol] + sty["dx"], d.delta * scale, d.err * scale,
                        fmt=sty["marker"], ms=3.5, color=sty["color"], lw=0.8,
                        label=f"bounce, {src}")
        ax.axhline(0, color="0.75", lw=0.6)
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel(f"{label} ({unit})", fontsize=8.5)
        ax.tick_params(labelsize=7.5, length=2)
        ax.grid(color="0.93", lw=0.5)
        if kind != "elevation":
            ax.set_xticks([-60, 0, 60])
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(f"{title}: Camera hexapod DOF relative to the A position; pairs v23 post "
                 "2026-04-19, bounce per night", fontsize=8.5, y=0.995)
    out = OUT / out_name
    fig.savefig(out)
    print(out)


def fig17():
    fig_pairs_vs_bounce("elevation", "fig17_elevation_pairs_vs_bounce.png")


def fig18():
    fig_pairs_vs_bounce("rotator", "fig18_rotator_pairs_vs_bounce.png")


def fig19():
    e = np.linspace(25, 85, 121)
    t = np.linspace(-90, 90, 181)
    E, T = np.meshgrid(e, t, indexing="ij")
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 2.9), dpi=200)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.80, bottom=0.17, wspace=0.35)
    for ax, (dof, label, unit, scale) in zip(axes, CAM[1:]):
        v = cross_model("v23post", dof, E, T)[0] * scale
        vmax = np.abs(v).max()
        im = ax.pcolormesh(T, E, v, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto",
                           rasterized=True)
        ax.set_xticks([-90, 0, 90])
        ax.tick_params(labelsize=7.5, length=2)
        ax.set_xlabel("rotator (deg)", fontsize=8.5)
        if ax is axes[0]:
            ax.set_ylabel("elevation (deg)", fontsize=8.5)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.3, aspect=12)
        cb.ax.tick_params(labelsize=6.5)
        ax.set_title(f"Δ {label} ({unit})", fontsize=9)
    fig.suptitle("Proposed Camera hexapod LUT change: the joint model from v23 post pairs, "
                 "added to the v23 LUT; 0 at 70 deg elevation, 0 deg rotator", fontsize=8.5)
    out = OUT / "fig19_proposed_lut.png"
    fig.savefig(out)
    print(out)


# ---- 22-DOF groups (round 2 of the deck, 2026-12-15) ----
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


GROUPS = {"cam": [5, 6, 7, 8, 9], "m2hex": [0, 1, 2, 3, 4],
          "m1m3": list(range(10, 17)), "m2modes": list(range(30, 35))}
# Validated for colour-vision deficiency over all pairs; no orange next to red.
BIN_COLORS = ["#2A6FDB", "#1B9E77", "#D62728", "#7B3FA0", "#B8860B"]
ROT_ROW = {"FAM": ["d14s-batoid-T724-cam_5_5", "d14sr-batoid-T724multi-cam_5_5"],
           "in-focus CWFS": ["d14s-cwfs-T724-cam_5_5", "d14sr-cwfs-T724multi-cam_5_5"]}


def panel_grid(n_panels, n_rows_extra=0, height=3.9):
    ncol = {5: 3, 10: 5, 7: 4, 8: 4, 4: 2}.get(n_panels, 4)
    nrow = int(np.ceil(n_panels / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(9.4, height), dpi=200, squeeze=False)
    for ax in axes.ravel()[n_panels:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:n_panels]


def style_panel(ax, title, unit, xlabel):
    ax.axhline(0, color="0.75", lw=0.6)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel(unit, fontsize=8.5)
    ax.set_xlabel(xlabel, fontsize=8.5)
    ax.tick_params(labelsize=7.5, length=2)
    ax.grid(color="0.93", lw=0.5)


def plot_bounce(ax, variants, dof, xcol, sources=("FAM", "in-focus CWFS"), label=True):
    lab, unit, scale, name = dof_info(dof)
    for src in sources:
        st = pd.concat([bounce_state(v) for v in variants[src]])
        d = st[st.name == name]
        sty = SOURCE_STYLE[src]
        ax.errorbar(d[xcol] + sty["dx"], d.delta * scale, d.err * scale, fmt=sty["marker"],
                    ms=3.5, color=sty["color"], lw=0.8, label=f"bounce, {src}" if label
                    else None)


def finish(fig, axes, out, ref_x=None, top=0.86, legend_y=0.985):
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, fontsize=8.5, loc="upper center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, legend_y))
    fig.savefig(OUT / out)
    print(OUT / out)


def fig_bounce_group(group, out, rotator_row=False):
    dofs = GROUPS[group]
    n = len(dofs) * (2 if rotator_row else 1)
    fig, axes = panel_grid(n, height=4.4)
    for i, dof in enumerate(dofs):
        lab, unit, scale, name = dof_info(dof)
        ax = axes[i]
        plot_bounce(ax, ELEV_VARIANTS, dof, "b_elev_deg", label=(i == 0))
        ax.scatter([70], [0], s=22, facecolors="none", edgecolors="k", zorder=4,
                   label="A: reference" if i == 0 else None)
        style_panel(ax, lab, unit, "elevation (deg)")
        ax.set_xlim(25, 80)
        if rotator_row:
            ax = axes[len(dofs) + i]
            plot_bounce(ax, ROT_ROW, dof, "b_rot_deg", label=False)
            ax.scatter([0], [0], s=22, facecolors="none", edgecolors="k", zorder=4)
            style_panel(ax, lab, unit, "camera rotator angle (deg)")
            ax.set_xlim(-72, 72)
            ax.set_xticks([-60, 0, 60])
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.6, w_pad=0.8)
    finish(fig, axes, out)


def fig09():
    fig_bounce_group("cam", "fig09_bounce_dof.png", rotator_row=True)


def fig_bounce_m2hex():
    fig_bounce_group("m2hex", "fig_bounce_m2hex.png")


def fig_bounce_m1m3():
    fig_bounce_group("m1m3", "fig_bounce_m1m3.png")


def fig_bounce_m2modes():
    fig_bounce_group("m2modes", "fig_bounce_m2modes.png")


def fig_bounce_dz():
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 4.0), dpi=200)
    for ax, dof in zip(axes[:2], (0, 5)):
        lab, unit, scale, name = dof_info(dof)
        plot_bounce(ax, ELEV_VARIANTS, dof, "b_elev_deg", label=(dof == 0))
        ax.scatter([70], [0], s=22, facecolors="none", edgecolors="k", zorder=4,
                   label="A: reference" if dof == 0 else None)
        style_panel(ax, f"{lab} vs. elevation", unit, "elevation (deg)")
        ax.set_xlim(25, 80)
    ax = axes[2]
    plot_bounce(ax, ROT_ROW, 5, "b_rot_deg", label=False)
    ax.scatter([0], [0], s=22, facecolors="none", edgecolors="k", zorder=4)
    style_panel(ax, "Cam dz vs. rotator", "µm", "camera rotator angle (deg)")
    ax.set_xticks([-60, -30, 0, 30, 60])
    fig.tight_layout(rect=(0, 0, 1, 0.88), w_pad=1.5)
    finish(fig, axes, "fig_bounce_dz.png")


def median_dots(ax, x, y, scale, edges):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    idx = np.digitize(x, edges)
    xs, ys, es = [], [], []
    for b in range(1, len(edges)):
        m = idx == b
        if m.sum() < 30:
            continue
        v = y[m] * scale
        med = np.median(v)
        xs.append(np.median(x[m]))
        ys.append(med)
        es.append(1.4826 * np.median(np.abs(v - med)) / np.sqrt(m.sum()) * 1.2533)
    ax.errorbar(xs, ys, es, fmt="o", ms=3.5, color="k", lw=0.8, zorder=5,
                label="median per Δ bin")


def pair_fit_figure(kind, lo, hi, dofs, out):
    if kind == "elevation":
        pairs = pd.read_parquet(STUDY / EL_RUN.format("v23post") / "pairs_bins.parquet")
        pairs["mid"] = 0.5 * (pairs.el_1_deg + pairs.el_2_deg)
        xcol, xlabel = "d_el_deg", "Δ elevation within the pair (deg)"
        edges = np.arange(-27, 28, 2.0)
    else:
        pairs = pd.read_parquet(STUDY / ROT_RUN.format("v23post") / "pairs.parquet")
        pairs["mid"] = 0.5 * (pairs.rot_1_deg + pairs.rot_2_deg)
        xcol, xlabel = "d_rot_deg", "Δ camera rotator angle within the pair (deg)"
        edges = np.arange(-15, 16, 1.5)
    sel = pairs[(pairs.mid >= lo) & (pairs.mid < hi)]
    sl = bin_slopes("v23post", kind)
    sl = sl[sl.lo == lo]
    fig, axes = plt.subplots(1, len(dofs), figsize=(9.4, 3.3), dpi=200)
    for ax, dof in zip(axes, dofs):
        lab, unit, scale, name = dof_info(dof)
        r = sl[sl.quantity == f"dof{dof}"].iloc[0]
        x = sel[xcol].values
        y = sel[f"d_need_dof{dof}"].values
        hb = pair_hexbin(ax, x, y, r.slope, r.intercept, xlabel, f"Δ {lab} ({unit})",
                         scale)
        median_dots(ax, x, y, scale, edges)
        su = "10⁻³ deg/deg" if scale != 1.0 else "µm/deg"
        ax.set_title(f"{lab}\n{r.slope * scale:+.3g} ± {r.err * scale:.2g} {su}",
                     fontsize=10.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.92, 0.9), w_pad=1.2)
    cax = fig.add_axes([0.94, 0.17, 0.012, 0.65])
    cb = fig.colorbar(hb, cax=cax)
    cb.set_label("pairs per cell", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    handles, labels = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([], [], color=COLOR_B, lw=1.6))
    labels.append("robust linear fit (Huber)")
    fig.legend(handles, labels, fontsize=8.5, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.47, 1.0))
    fig.savefig(OUT / out)
    print(OUT / out, len(sel), sel.day_obs.nunique())


def fig13():
    pair_fit_figure("elevation", 45, 55, [6, 7, 9], "fig13_elevation_pairs.png")


def fig14():
    pair_fit_figure("rotator", -5, 20, [6, 7], "fig14_rotator_pairs.png")


def fig_chain_demo():
    dof = 6
    lab, unit, scale, name = dof_info(dof)
    pairs = pd.read_parquet(STUDY / EL_RUN.format("v23post") / "pairs_bins.parquet")
    pairs["mid"] = 0.5 * (pairs.el_1_deg + pairs.el_2_deg)
    sl = bin_slopes("v23post", "elevation")
    sl = sl[sl.quantity == f"dof{dof}"].sort_values("lo")
    fig = plt.figure(figsize=(9.4, 3.9), dpi=200)
    gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 0.15, 2.4], left=0.06, right=0.98,
                          top=0.83, bottom=0.12, wspace=0.35, hspace=0.75)
    slots = [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)]
    for (lo, hi), color, slot in zip(EL_BINS, BIN_COLORS, slots):
        ax = fig.add_subplot(gs[slot])
        sel = pairs[(pairs.mid >= lo) & (pairs.mid < hi)]
        r = sl[sl.lo == lo].iloc[0]
        x, y = sel.d_el_deg.values, sel[f"d_need_dof{dof}"].values * scale
        ok = np.isfinite(y)
        x, y = x[ok], y[ok]
        ylo, yhi = np.percentile(y, [1, 99])
        ax.hexbin(x, y, gridsize=25, extent=(-25, 25, ylo, yhi), bins="log", cmap="Greys",
                  mincnt=1, linewidths=0)
        xx = np.array([-25, 25])
        ax.plot(xx, (r.intercept + r.slope * xx) * scale, color=color, lw=2)
        ax.set_title(f"{lo}–{hi} deg\n{r.slope:+.1f} µm/deg", fontsize=8.5, color=color,
                     fontweight="bold")
        ax.tick_params(labelsize=6.5, length=2)
        if slot[1] == 0:
            ax.set_ylabel(f"Δ {lab} ({unit})", fontsize=7.5)
        if slot[0] == 1:
            ax.set_xlabel("Δ elevation (deg)", fontsize=7.5)
    ax = fig.add_subplot(gs[:, 4])
    ax.set_position([0.62, 0.12, 0.36, 0.76])
    e = np.linspace(25, 75, 201)
    v, err = chain_curve(sl, f"dof{dof}", e, 70.0)
    ax.fill_between(e, v - err, v + err, color="0.85", lw=0)
    for (lo, hi), color in zip(EL_BINS, BIN_COLORS):
        m = (e >= lo) & (e <= hi)
        ax.plot(e[m], v[m], color=color, lw=3)
    ax.scatter([70], [0], s=60, facecolors="white", edgecolors="k", zorder=5,
               label="anchor: 0 at 70 deg")
    for edge in (35, 45, 55, 65):
        ax.axvline(edge, color="0.85", lw=0.6, ls=":")
    ax.axhline(0, color="0.75", lw=0.6)
    ax.set_xlabel("elevation (deg)", fontsize=9)
    ax.set_ylabel(f"{lab} needed, relative to 70 deg ({unit})", fontsize=9)
    ax.tick_params(labelsize=8, length=2)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    ax.set_title("Bin slopes joined head to tail", fontsize=11, fontweight="bold")
    fig.text(0.24, 0.955, f"Fit per elevation bin, {lab}, v23 post", fontsize=11,
             fontweight="bold", ha="center")
    fig.savefig(OUT / "fig_chain_demo.png")
    print(OUT / "fig_chain_demo.png")


def fig_epochs_group(group, out, rotator_row=False):
    dofs = GROUPS[group]
    n = len(dofs) * (2 if rotator_row else 1)
    fig, axes = panel_grid(n, height=4.4)
    e = np.linspace(25, 75, 101)
    t = np.linspace(-70, 70, 141)
    for epoch, elabel, color in EPOCHS:
        sl_e = bin_slopes(epoch, "elevation")
        sl_r = bin_slopes(epoch, "rotator") if rotator_row else None
        for i, dof in enumerate(dofs):
            lab, unit, scale, name = dof_info(dof)
            rows = [(axes[i], sl_e, e, 70.0)]
            if rotator_row:
                rows.append((axes[len(dofs) + i], sl_r, t, 0.0))
            for ax, sl, x, x0 in rows:
                v, err = chain_curve(sl, f"dof{dof}", x, x0)
                ax.fill_between(x, (v - err) * scale, (v + err) * scale, color=color,
                                alpha=0.18, lw=0)
                ax.plot(x, v * scale, color=color, lw=1.4, label=elabel if i == 0 else None)
    for i, dof in enumerate(dofs):
        lab, unit, scale, name = dof_info(dof)
        style_panel(axes[i], lab, unit, "elevation (deg)")
        if rotator_row:
            style_panel(axes[len(dofs) + i], lab, unit, "camera rotator angle (deg)")
            axes[len(dofs) + i].set_xticks([-60, 0, 60])
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.6, w_pad=0.8)
    finish(fig, axes, out)


def fig15():
    fig_epochs_group("cam", "fig15_pairs_by_epoch.png", rotator_row=True)


def fig_epochs_m2hex():
    fig_epochs_group("m2hex", "fig_epochs_m2hex.png")


def fig_epochs_m1m3():
    fig_epochs_group("m1m3", "fig_epochs_m1m3.png")


def fig_epochs_m2modes():
    fig_epochs_group("m2modes", "fig_epochs_m2modes.png")


def fig_cmp_group(group, out, rotator_row=False):
    dofs = GROUPS[group]
    n = len(dofs) * (2 if rotator_row else 1)
    fig, axes = panel_grid(n, height=4.4)
    e = np.linspace(25, 78, 107)
    t = np.linspace(-70, 70, 141)
    sl_e = bin_slopes("v23post", "elevation")
    sl_r = bin_slopes("v23post", "rotator")
    for i, dof in enumerate(dofs):
        lab, unit, scale, name = dof_info(dof)
        rows = [(axes[i], sl_e, e, 70.0, ELEV_VARIANTS, "b_elev_deg", "elevation (deg)")]
        if rotator_row:
            rows.append((axes[len(dofs) + i], sl_r, t, 0.0, ROT_ROW, "b_rot_deg",
                         "camera rotator angle (deg)"))
        for ax, sl, x, x0, variants, xcol, xlabel in rows:
            v, err = chain_curve(sl, f"dof{dof}", x, x0)
            ax.fill_between(x, (v - err) * scale, (v + err) * scale, color=EPOCH_COLOR["v23post"],
                            alpha=0.18, lw=0)
            ax.plot(x, v * scale, color=EPOCH_COLOR["v23post"], lw=1.4,
                    label="visit pairs, v23 post" if i == 0 else None)
            plot_bounce(ax, variants, dof, xcol, sources=("FAM",), label=(i == 0))
            style_panel(ax, lab, unit, xlabel)
            if x0 == 0.0:
                ax.set_xticks([-60, 0, 60])
    fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.6, w_pad=0.8)
    finish(fig, axes, out)


def fig_cmp_cam():
    fig_cmp_group("cam", "fig_cmp_cam.png", rotator_row=True)


def fig_cmp_m2hex():
    fig_cmp_group("m2hex", "fig_cmp_m2hex.png")


def fig_cmp_m1m3():
    fig_cmp_group("m1m3", "fig_cmp_m1m3.png")


def fig_cmp_m2modes():
    fig_cmp_group("m2modes", "fig_cmp_m2modes.png")


def scheme_label(kind):
    """'22/12', '10/8', 'Camera 5/5': the recovery of a pair kind in VPL_VARIANT."""
    from rubinwork.products import visit_pairs_lut as vpl

    sc = vpl.variant_config(VPL_VARIANT)[f"{kind}_scheme"]
    n_dof = {"standard_22": "22", "hexapod_10": "10", "camera_hexapod_5": "Camera 5"}
    pt = " + pointing" if sc.get("pointing") else ""
    return f"{n_dof.get(sc['dof_set'], sc['dof_set'])}/{sc['n_modes']}{pt}"


ROT_CELL_DEG = 10
ROT_VISIT_MAX_DEG = 79.5  # largest |camera rotator angle| of any pair visit


def rotator_pairs():
    """The visit_pairs_lut rotator pairs (Camera 5/5), with mean rotator and elevation."""
    from rubinwork.products import visit_pairs_lut as vpl

    p = vpl.load_table("pairs", VPL_VARIANT)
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


def rot_by_el_figure(dofs, out):
    """Two Camera DOF against rotator angle, chained per elevation band."""
    pairs = rotator_pairs()
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), dpi=200)
    for ax, dof in zip(axes, dofs):
        lab, unit, scale, name = dof_info(dof)
        shade_no_visits(ax)
        for (lo, hi), color in zip(EL_BINS, BIN_COLORS):
            sl = rot_cells(pairs, dof, lo, hi)
            if sl is None:
                continue
            tt = np.linspace(sl.lo.min(), sl.hi.max(), 161)
            v, err = chain_curve(sl, "q", tt, 0.0)
            ax.fill_between(tt, (v - err) * scale, (v + err) * scale, color=color,
                            alpha=0.15, lw=0)
            ax.plot(tt, v * scale, color=color, lw=1.8, label=f"elevation {lo}–{hi} deg")
        style_panel(ax, f"{lab} vs. rotator, by elevation", unit,
                    "camera rotator angle (deg)")
        ax.set_xlim(-90, 90)
        ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    fig.tight_layout(rect=(0, 0, 1, 0.82), w_pad=2)
    fig.text(0.5, 0.995, f"Binned fits: rotator pairs ({scheme_label('rotator')}) in cells "
             "of mean elevation × mean rotator angle, chained from 0 deg", ha="center", va="top", fontsize=10,
             weight="bold")
    finish(fig, axes, out, legend_y=0.93)


def fig_rot_by_el():
    rot_by_el_figure((6, 9), "fig_rot_by_el.png")


def fig_rot_by_el2():
    rot_by_el_figure((7, 8), "fig_rot_by_el_dy_rx.png")


# ---- the ΔLUT in the hexapod polynomial basis (visit_pairs_lut product) ----
VPL_VARIANT = os.environ.get("LUT_DECK_VPL_VARIANT", "v23post-cells-extrap140")
CAM_AXIS = {5: "z", 6: "x", 7: "y", 8: "u", 9: "v"}
HEX_AXIS = {**{d - 5: a for d, a in CAM_AXIS.items()}, **CAM_AXIS}


def vpl_tables():
    from rubinwork.products import visit_pairs_lut as vpl
    return (vpl.load_table("delta_coeffs", VPL_VARIANT),
            vpl.load_table("delta_cov", VPL_VARIANT))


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


def fig_poly_maps():
    for name, dofs in POLY_MAP_PAIRS.items():
        poly_map(dofs, name)


def poly_map(dofs, out_name):
    """ΔLUT maps over (rotator, elevation) for two hexapod DOF."""
    co, cv = vpl_tables()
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
    fig.savefig(OUT / out_name)
    plt.close(fig)
    print(OUT / out_name)


def fig_pair_equation():
    """The per-pair equation of the ΔLUT fit, GIF for the slide."""
    from PIL import Image

    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(8.0, 0.9), dpi=300)
    fig.text(0.5, 0.5, r"$\mathrm{DOF}_2-\mathrm{DOF}_1\;=\;\sum_{(i,\,j)}\;c_{ij}\,\left("
             r"\mathrm{El}_2^{\,i}\,\mathrm{RotAng}_2^{\,j}\;-\;"
             r"\mathrm{El}_1^{\,i}\,\mathrm{RotAng}_1^{\,j}\right)$",
             fontsize=22, ha="center", va="center")
    png = OUT / "fig_pair_equation.png"
    fig.savefig(png, facecolor="white")
    plt.close(fig)
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    out = OUT / "fig_pair_equation.gif"
    Image.open(png).convert("L").convert("P", palette=Image.ADAPTIVE).save(out)
    print(out)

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


def fig_pairs_scheme_fwhm(n_draw=100):
    """Elevation pairs: AOS FWHM of the 22/12 ΔDOF as a wavefront, and what is left after
    the hexapod part of 22/12 and after the best 10/10 and 10/8 hexapod fits."""
    tools = scheme_fwhm_tools()
    S, fwhm, resid = tools["S"], tools["fwhm"], tools["residual"]
    hexa = [DOF22.index(d) for d in range(10)]
    mirror = [i for i in range(len(DOF22)) if i not in hexa]
    sl = bin_slopes("v23post", "elevation")
    e = np.arange(25, 75.01, 2.5)
    rng = np.random.default_rng(3)

    def curves(table):
        D = np.column_stack([chain_curve(table, f"dof{d}", e, 70.0)[0] for d in DOF22])
        out = {"total": [], "hex22": [], "r10": [], "r8": []}
        for x in D:
            dW = S @ x
            out["total"].append(fwhm(dW))
            out["hex22"].append(fwhm(S[:, mirror] @ x[mirror]))
            out["r10"].append(fwhm(resid(tools["s10"], dW)))
            out["r8"].append(fwhm(resid(tools["s8"], dW)))
        return {k: np.array(v) for k, v in out.items()}

    central = curves(sl)
    draws = []
    for _ in range(n_draw):
        t = sl.copy()
        t["slope"] = t.slope + rng.standard_normal(len(t)) * t.err
        draws.append(curves(t))
    fig, ax = plt.subplots(figsize=(7.4, 3.9), dpi=200)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.95, bottom=0.13)
    lines = [("total", "ΔDOF (22/12) as wavefront: the change to correct", COLOR_B, "-"),
             ("hex22", "left after the hexapod part of 22/12", "0.35", "-"),
             ("r10", "left after the best 10/10 hexapod fit", "#2A6FDB", "--"),
             ("r8", "left after the best 10/8 hexapod fit", "#1B9E77", ":")]
    for key, lab, color, ls in lines:
        lo, hi = np.percentile([d[key] for d in draws], [16, 84], axis=0)
        ax.fill_between(e, lo, hi, color=color, alpha=0.15, lw=0)
        ax.plot(e, central[key], color=color, ls=ls, lw=2.2, label=lab)
    ax.scatter([70], [0], s=30, facecolors="none", edgecolors="k", zorder=4,
               label="A: reference, 70 deg")
    ax.set_xlabel("elevation (deg); A = 70 deg", fontsize=11)
    ax.set_ylabel("AOS FWHM of the change (arcsec)", fontsize=11)
    ax.set_xlim(24, 76)
    ax.set_ylim(0, None)
    ax.tick_params(labelsize=10, length=2)
    ax.grid(color="0.93", lw=0.5)
    ax.legend(fontsize=9.5, loc="upper right", frameon=False)
    gap = max(np.max(np.abs(central[a] - central[b]))
              for a, b in (("hex22", "r10"), ("hex22", "r8"), ("r10", "r8")))
    print(f"largest difference between hexapod-only residuals: {gap:.4f} arcsec")
    out = OUT / "fig_pairs_scheme_fwhm.png"
    fig.savefig(out)
    plt.close(fig)
    tab = pd.DataFrame({"el_deg": e, **{k: central[k] for k in central}})
    tab.to_csv(OUT / "pairs_scheme_fwhm.csv", index=False)
    print(out)
    print(tab.round(4).to_string(index=False))


def fig_pairs_grid():
    """Left: the rotator-pair cells of the rotator-curve slides, with counts. Right: all
    pairs of the ΔLUT fit by mean rotator and mean elevation."""
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    from rubinwork.products import visit_pairs_lut as vpl

    rot = rotator_pairs()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=200)
    ax = axes[0]
    norm = LogNorm(10, 2000)
    cmap = plt.get_cmap("Blues")
    for lo, hi in EL_BINS:
        w = rot_cell_width(lo)
        used = rot_cells(rot, 6, lo, hi)
        used = set() if used is None else set(used.lo)
        for r0 in range(-80, 80, w):
            n = int(((rot.emid >= lo) & (rot.emid < hi) & (rot.rmid >= r0)
                     & (rot.rmid < r0 + w)).sum())
            ok = r0 in used
            ax.add_patch(Rectangle((r0, lo), w, hi - lo, facecolor=cmap(norm(max(n, 10)))
                                   if ok else "0.93", edgecolor="k" if ok else "0.7",
                                   lw=0.8 if ok else 0.4))
            ax.text(r0 + w / 2, (lo + hi) / 2, str(n), ha="center", va="center",
                    fontsize=6.5, rotation=90 if w == 10 else 0,
                    color="w" if ok and n > 600 else "k")
    ax.set_xlim(-90, 90)
    ax.set_ylim(25, 75)
    ax.set_xticks([-80, -60, -40, -20, 0, 20, 40, 60, 80])
    ax.set_yticks([25, 35, 45, 55, 65, 75])
    ax.set_xlabel("mean camera rotator angle (deg)", fontsize=10)
    ax.set_ylabel("mean elevation (deg)", fontsize=10)
    ax.set_title("Rotator-pair cells (Camera 5/5)", fontsize=12)
    ax.tick_params(labelsize=9, length=2)
    shade_no_visits(ax)
    ax = axes[1]
    p = vpl.load_table("pairs", VPL_VARIANT)
    rm = 0.5 * (p.rot_1_deg + p.rot_2_deg)
    em = 0.5 * (p.el_1_deg + p.el_2_deg)
    hb = ax.hexbin(rm, em, gridsize=(36, 12), extent=(-90, 90, 25, 85), bins="log",
                   cmap="Blues", mincnt=1)
    shade_no_visits(ax)
    ax.plot([0], [70], marker="+", color="k", ms=10, mew=1.6)
    ax.set_xlim(-90, 90)
    ax.set_ylim(25, 85)
    ax.set_xticks([-90, -60, -30, 0, 30, 60, 90])
    ax.set_xlabel("mean camera rotator angle (deg)", fontsize=10)
    ax.set_title("All pairs in the ΔLUT fit", fontsize=12)
    ax.tick_params(labelsize=9, length=2)
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("pairs per cell", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.tight_layout(w_pad=1.5)
    out = OUT / "fig_pairs_grid.png"
    fig.savefig(out)
    plt.close(fig)
    print(out)


def fig_m2_by_rot():
    """Binned fits: M2 dx, ry, dy, rx vs. elevation from the elevation pairs (22/12),
    chained from 70 deg, in bands of mean rotator angle; the ΔLUT fit (elevation
    terms only) binned the same way."""
    from matplotlib.lines import Line2D
    from rubinwork.products import visit_pairs_lut as vpl

    co, cv = vpl_tables()
    pe = vpl.load_table("pairs", VPL_VARIANT)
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
    fig.text(0.5, 0.995, f"Binned fits: elevation pairs ({scheme_label('elevation')}) in bins "
             "of mean elevation, chained from 70 deg, by mean rotator angle", ha="center", va="top", fontsize=10,
             weight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 0.93))
    fig.savefig(OUT / "fig_m2_by_rot.png")
    plt.close(fig)
    print(OUT / "fig_m2_by_rot.png")


def fig_poly_equation():
    """The ΔLUT polynomial as a typeset equation, GIF for the slide."""
    from PIL import Image

    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(8.0, 1.25), dpi=300)
    fig.text(0.5, 0.66, r"$\Delta\mathrm{LUT}(\mathrm{El},\,\mathrm{RotAng})\;=\;"
             r"\sum_{(i,\,j)}\;c_{ij}\;\mathrm{El}^{\,i}\;\mathrm{RotAng}^{\,j}$",
             fontsize=22, ha="center", va="center")
    fig.text(0.5, 0.17, r"$\Delta\mathrm{LUT}(70^\circ,\,0^\circ)\;=\;0,\qquad"
             r"\mathrm{El},\ \mathrm{RotAng}\ \mathrm{in\ deg}$",
             fontsize=17, ha="center", va="center")
    png = OUT / "fig_poly_equation.png"
    fig.savefig(png, facecolor="white")
    plt.close(fig)
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    out = OUT / "fig_poly_equation.gif"
    Image.open(png).convert("L").convert("P", palette=Image.ADAPTIVE).save(out)
    print(out)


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


def fig_poly_proj():
    """Binned fits, chained head to tail, against the ΔLUT fit. Top: elevation
    pairs, the fit's predictions put through the same binning. Bottom: rotator pairs in
    elevation bands, the fit at each band centre."""
    from matplotlib.lines import Line2D
    from rubinwork.products import visit_pairs_lut as vpl

    co, cv = vpl_tables()
    pe = vpl.load_table("pairs", VPL_VARIANT)
    pe = pe[pe.kind == "elevation"]
    pe = pe.assign(emid=pe.el_1_deg + 0.5 * pe.d_el_deg)
    e2, r2 = pe.el_1_deg + pe.d_el_deg, pe.rot_1_deg + pe.d_rot_deg
    pairs = rotator_pairs()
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
    fig.text(0.5, 0.995, f"Elevation pairs ({scheme_label('elevation')}), bins of mean "
             "elevation", ha="center",
             va="top", fontsize=10.5, weight="bold")
    y_mid = 0.5 * (axes[0, 0].get_position().y0 + axes[1, 0].get_position().y1)
    fig.text(0.5, y_mid + 0.03, f"Rotator pairs ({scheme_label('rotator')}), cells of mean "
             "elevation × mean rotator angle", ha="center", va="center", fontsize=10.5, weight="bold")
    handles, labels = axes[1, 0].get_legend_handles_labels()
    handles += [Line2D([], [], color="0.3", lw=1.4), Line2D([], [], color="0.3", lw=1.2,
                                                             ls="--")]
    labels += ["ΔLUT fit at the band centre", "beyond the rotator-pair cells"]
    fig.legend(handles, labels, fontsize=8, loc="center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, y_mid - 0.012))
    fig.savefig(OUT / "fig_poly_proj.png")
    plt.close(fig)
    print(OUT / "fig_poly_proj.png")


def fig_lut_v24():
    from numpy.polynomial.polynomial import polyval2d
    from rubinwork.common import hexapod_lut

    co, cv = vpl_tables()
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
    finish(fig, list(axes.ravel()), "fig_lut_v24.png")


def fig_cell_equation():
    """The cell fit of the ΔLUT: the polynomial, its slopes, and the χ² against the cell
    slopes; GIF for the slide."""
    from PIL import Image

    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(10.4, 3.0), dpi=300)
    lines = [
        (0.86, r"$\Delta\mathrm{LUT}_i\;=\;F_i(\mathrm{El},\,\mathrm{RotAng})\;=\;"
               r"\sum_{m,\,n}\;c_{mn}\,\mathrm{El}^{\,m}\,\mathrm{RotAng}^{\,n}$"),
        (0.55, r"$\frac{\partial F_i}{\partial\,\mathrm{El}}\;=\;\sum_{m,\,n}\;m\,c_{mn}\,"
               r"\mathrm{El}^{\,m-1}\,\mathrm{RotAng}^{\,n}\qquad\qquad"
               r"\frac{\partial F_i}{\partial\,\mathrm{RotAng}}\;=\;\sum_{m,\,n}\;n\,c_{mn}\,"
               r"\mathrm{El}^{\,m}\,\mathrm{RotAng}^{\,n-1}$"),
        (0.17, r"$\chi^2\;=\sum_{k\;\in\;\mathrm{El\;cells}}\frac{\left[\,(d\mathrm{DOF}_i/d"
               r"\mathrm{El})_k\,-\,(\partial F_i/\partial\mathrm{El})_k\,\right]^2}"
               r"{\sigma_k^2+f_{\mathrm{El}}^2}\;+\sum_{k\;\in\;\mathrm{Rot\;cells}}\frac{\left["
               r"\,(d\mathrm{DOF}_i/d\mathrm{RotAng})_k\,-\,(\partial F_i/\partial\mathrm{RotAng}"
               r")_k\,\right]^2}{\sigma_k^2+f_{\mathrm{Rot}}^2}$")]
    for y, text in lines:
        fig.text(0.5, y, text, fontsize=18, ha="center", va="center")
    png = OUT / "fig_cell_equation.png"
    fig.savefig(png, facecolor="white")
    plt.close(fig)
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    out = OUT / "fig_cell_equation.gif"
    Image.open(png).convert("L").convert("P", palette=Image.ADAPTIVE).save(out)
    print(out)


def fig_fit_cells():
    """The cells of the ΔLUT cell fit (visit_pairs_lut table ``cells``), with pairs per
    cell. Left: elevation-pair cells; right: rotator-pair cells."""
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    from rubinwork.products import visit_pairs_lut as vpl

    from matplotlib.lines import Line2D

    cells = vpl.load_table("cells", VPL_VARIANT)
    if "source" not in cells:
        cells = cells.assign(source="measured")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.1), dpi=200, sharey=True)
    norm = LogNorm(50, 5000)
    cmap = plt.get_cmap("Blues")
    for ax, kind, dof, title in zip(
            axes, ("elevation", "rotator"), (6, 6),
            (f"Elevation-pair cells ({scheme_label('elevation')}): slope on El",
             f"Rotator-pair cells ({scheme_label('rotator')}): slope on RotAng")):
        c = cells[(cells.kind == kind) & (cells.dof == dof)]
        for r in c.itertuples():
            w = r.rot_hi - r.rot_lo
            filled = r.source != "measured"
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
    out = OUT / "fig_fit_cells.png"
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


def cells_figure(kind, dofs, out_name, title, absolute=False):
    """Step 1 and step 2 of the ΔLUT cell fit: the cell slopes chained head to tail per band
    (points), and the fitted ΔLUT anchored the same way at the band's mean angle (lines).

    ``absolute`` (elevation cells only): both are 0 only at (70 deg, 0 deg). Each band's
    points are shifted by its value at (70 deg, band mean RotAng), the rotator-pair cell
    slopes of the 65-75 deg El band chained from 0 at RotAng 0 (error in quadrature); the
    lines are ΔLUT(El, band mean) − ΔLUT(70, 0)."""
    from matplotlib.lines import Line2D
    from rubinwork.products import visit_pairs_lut as vpl

    co, cv = vpl_tables()
    all_cells = vpl.load_table("cells", VPL_VARIANT)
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
    fig.savefig(OUT / out_name)
    plt.close(fig)
    print(OUT / out_name)


def fig_cells_cam_el():
    cells_figure("elevation", [5, 6, 7, 8, 9], "fig_cells_cam_el.png",
                 "Camera hexapod vs. elevation, in bands of rotator angle; 0 at 70 deg")


def fig_cells_cam_el_abs():
    cells_figure("elevation", [5, 6, 7, 8, 9], "fig_cells_cam_el_abs.png",
                 "Camera hexapod vs. elevation, in bands of rotator angle; 0 at (70, 0) deg",
                 absolute=True)


def fig_cells_m2_el():
    cells_figure("elevation", [0, 1, 2, 3, 4], "fig_cells_m2_el.png",
                 "M2 hexapod vs. elevation, in bands of rotator angle; 0 at 70 deg")


def fig_cells_cam_rot():
    cells_figure("rotator", [5, 6, 7, 8, 9], "fig_cells_cam_rot.png",
                 "Camera hexapod vs. rotator angle, in bands of elevation; 0 at 0 deg")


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


def fig_dlut_cam_maps():
    """The five Camera ΔLUT maps over (rotator angle, elevation), 0 at (0, 70) deg."""
    from matplotlib.ticker import MaxNLocator

    co, cv = vpl_tables()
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
    fig.savefig(OUT / "fig_dlut_cam_maps.png")
    plt.close(fig)
    print(OUT / "fig_dlut_cam_maps.png")


def m2_lut_figure(out_name, with_v23):
    """M2 vs. elevation: the ΔLUT (with_v23 False) or v23 and v23 + ΔLUT (True)."""
    from matplotlib.lines import Line2D
    from numpy.polynomial.polynomial import polyval2d
    from rubinwork.common import hexapod_lut

    co, cv = vpl_tables()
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
    fig.savefig(OUT / out_name)
    plt.close(fig)
    print(OUT / out_name)


def fig_dlut_m2():
    m2_lut_figure("fig_dlut_m2.png", with_v23=False)


def fig_lut_m2():
    m2_lut_figure("fig_lut_m2.png", with_v23=True)


def fig_lut_cam_maps():
    """Per Camera DOF, maps of the v23 LUT and v23 + ΔLUT on one colour scale."""
    from matplotlib.ticker import MaxNLocator
    from numpy.polynomial.polynomial import polyval2d
    from rubinwork.common import hexapod_lut

    co, cv = vpl_tables()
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
        out = OUT / f"fig_lut_map_{name.lower()}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(out)


def fig_cell_method():
    """Slide 32 body, typeset: the three steps of the cell fit and its equations."""
    from PIL import Image

    rc = {"mathtext.fontset": "cm", "font.family": "serif", "font.serif": ["cmr10"],
          "axes.formatter.use_mathtext": True}
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(9.4, 3.95), dpi=300)
        dof, el, rot = r"\mathrm{DOF}_i", r"\mathrm{El}", r"\mathrm{RotAng}"
        lines = [
            (0.955, r"$\bullet$  Elevation slopes: bin the elevation pairs in cells $k$ of "
                    rf"$({el},\,{rot})$. In each, a robust fit of $\Delta{dof}$ against "
                    rf"$\Delta{el}$ gives"),
            (0.885, rf"    $(d{dof}/d{el})_k$, with ${dof}$ from Trim $+$ "
                    r"$\mathrm{SVD}_{22/12}(Z_\mathrm{deviation})$"),
            (0.795, r"$\bullet$  Rotator slopes: bin the rotator pairs in cells $k$ of "
                    rf"$({el},\,{rot})$. In each, a robust fit of $\Delta{dof}$ against "
                    rf"$\Delta{rot}$ gives"),
            (0.725, rf"    $(d{dof}/d{rot})_k$, with ${dof}$ from Trim $+$ "
                    r"$\mathrm{SVD}_{5/5}(Z_\mathrm{deviation})$"),
            (0.635, r"$\bullet$  Fit: $\Delta\mathrm{LUT}$ for each $\mathrm{DOF}_i$ is a "
                    rf"polynomial $F_i({el},\,{rot})$. Its slopes, at each cell's mean "
                    rf"$({el},\,{rot})$, are fit to"),
            (0.565, r"    the slopes above, with error floors $f$ set so "
                    r"$\chi^2/\mathrm{dof} = 1$:")]
        for y, text in lines:
            fig.text(0.01, y, text, fontsize=12.5, ha="left", va="center")
        eqs = [
            (0.465, rf"$\Delta\mathrm{{LUT}}_i\;=\;F_i({el},\,{rot})\;=\;\sum_{{m,\,n}}\;"
                    rf"c_{{mn}}\,{el}^{{\,m}}\,{rot}^{{\,n}}$"),
            (0.305, rf"$\frac{{\partial F_i}}{{\partial\,{el}}}\;=\;\sum_{{m,\,n}}\;m\,c_{{mn}}\,"
                    rf"{el}^{{\,m-1}}\,{rot}^{{\,n}}\qquad\qquad"
                    rf"\frac{{\partial F_i}}{{\partial\,{rot}}}\;=\;\sum_{{m,\,n}}\;n\,c_{{mn}}\,"
                    rf"{el}^{{\,m}}\,{rot}^{{\,n-1}}$"),
            (0.105, rf"$\chi^2\;=\sum_{{k\;\in\;\mathrm{{El\;cells}}}}\frac{{\left[\,(d{dof}/d"
                    rf"{el})_k\,-\,(\partial F_i/\partial{el})_k\,\right]^2}}"
                    rf"{{\sigma_k^2+f_{{\mathrm{{El}}}}^2}}\;+\sum_{{k\;\in\;\mathrm{{Rot\;cells}}}}"
                    rf"\frac{{\left[\,(d{dof}/d{rot})_k\,-\,(\partial F_i/\partial{rot})_k\,"
                    rf"\right]^2}}{{\sigma_k^2+f_{{\mathrm{{Rot}}}}^2}}$")]
        for y, text in eqs:
            fig.text(0.5, y, text, fontsize=12.5, ha="center", va="center")
        png = OUT / "fig_cell_method.png"
        fig.savefig(png, facecolor="white")
        plt.close(fig)
    out = OUT / "fig_cell_method.gif"
    Image.open(png).convert("L").convert("P", palette=Image.ADAPTIVE).save(out)
    print(out)


DIRECT_PDF = STUDY / "dlut_direct/20261217_compare_cells_extrap140/dlut_direct.pdf"


def fig_dlut_direct_pages():
    """Pages 15 (Camera direct ΔLUT by epoch) and 3 (Camera direct vs. cell fit, v23post,
    22/12) of the aos/dlut_direct study PDF, as PNGs trimmed of their white margins."""
    import fitz
    from PIL import Image, ImageChops

    doc = fitz.open(DIRECT_PDF)
    for page, name in ((15, "fig_direct_cam_epochs.png"), (3, "fig_direct_cam_vs_cells.png")):
        png = OUT / name
        doc[page - 1].get_pixmap(dpi=200).save(png)
        im = Image.open(png).convert("RGB")
        ink = np.asarray(ImageChops.difference(im, Image.new("RGB", im.size, "white"))
                         .convert("L")) > 16
        rows = np.flatnonzero(ink.any(axis=1))
        # Bands of inked rows split by white gaps; the first is the page's suptitle and the
        # last its footnote, which the slide title and speaker notes replace.
        bands = np.split(rows, np.flatnonzero(np.diff(rows) > 20) + 1)
        top, bottom = bands[1][0], bands[-2][-1] + 1
        cols = np.flatnonzero(ink[top:bottom].any(axis=0))
        im.crop((cols[0], top, cols[-1] + 1, bottom)).save(png)
        print(png, [(b[0], b[-1]) for b in bands])


SLEW_IQ_PDF = STUDY / "slew_iq/20261218_slew_iq/slew_iq.pdf"


def fig_slew_iq_summary():
    """Page 2 (summary) of the aos/slew_iq study PDF, trimmed of its margins and suptitle."""
    import fitz
    from PIL import Image, ImageChops

    png = OUT / "fig_slew_iq_summary.png"
    fitz.open(SLEW_IQ_PDF)[1].get_pixmap(dpi=200).save(png)
    im = Image.open(png).convert("RGB")
    ink = np.asarray(ImageChops.difference(im, Image.new("RGB", im.size, "white"))
                     .convert("L")) > 16
    rows = np.flatnonzero(ink.any(axis=1))
    bands = np.split(rows, np.flatnonzero(np.diff(rows) > 20) + 1)
    top, bottom = bands[1][0], rows[-1] + 1
    cols = np.flatnonzero(ink[top:bottom].any(axis=0))
    im.crop((cols[0], top, cols[-1] + 1, bottom)).save(png)
    print(png, [(b[0], b[-1]) for b in bands])

if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()[name]()
