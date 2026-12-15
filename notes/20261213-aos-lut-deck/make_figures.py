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
                          hspace=0.18, left=0.075, right=0.905, top=0.89, bottom=0.10)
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
                 transform=ax2.transAxes, fontsize=5, ha="right", va="top")
        print(f"seq {seq}: DZ(1,{j_show}) = {dz[0, jj]:+.3f} um, nMAD {nmad:.3f} um, "
              f"{len(d)} donuts")
        for ax in (ax1, ax2):
            ax.set_aspect("equal")
            ax.set_xlim(-2.05, 2.05)
            ax.set_ylim(-2.05, 2.05)
            ax.tick_params(labelsize=6, length=2)
            if i == 0:
                ax.set_xticklabels([])
        ax2.set_yticklabels([])
        ax1.set_ylabel(f"{'AB'[i]}: elev. {elev:.0f} deg, seq {seq}\nthy OCS (deg)",
                       fontsize=7)
        if i == 1:
            ax1.set_xlabel("thx OCS (deg)", fontsize=7)
            ax2.set_xlabel("thx OCS (deg)", fontsize=7)
        else:
            ax1.set_title(f"1. Z{j_show} per donut (Danish)", fontsize=8)
            ax2.set_title(f"2. Z{j_show} from DZ fit, k = 1–6", fontsize=8)

        ax3 = fig.add_subplot(gs[i, 4])
        im = ax3.imshow(dz, cmap="RdBu_r", vmin=-dzmax, vmax=dzmax, aspect="auto")
        ax3.set_yticks(range(len(K_FIELD)), [str(k) for k in K_FIELD], fontsize=6)
        ax3.set_xticks(range(len(NOLL)), [str(j) for j in NOLL], fontsize=6)
        ax3.tick_params(length=2)
        ax3.set_ylabel("field k", fontsize=7)
        ax3.text(1.0, 1.02, f"{'AB'[i]}: elev. {elev:.0f} deg, seq {seq}", fontsize=7,
                 ha="right", va="bottom", transform=ax3.transAxes)
        ax3.add_patch(plt.Rectangle((jj - 0.5, -0.5), 1, len(K_FIELD), fill=False,
                                    lw=1.0, ec="k"))
        if i == 0:
            ax3.set_title("3. Double Zernike DZ(k, j) (µm)", fontsize=8, loc="left")
            ax3.set_xticklabels([])
        else:
            ax3.set_xlabel("pupil Noll j", fontsize=7)

    cax = fig.add_subplot(gs[:, 2])
    cb = fig.colorbar(sc, cax=cax)
    cb.ax.tick_params(labelsize=6)
    cb.set_label(f"Z{j_show} deviation (µm of wavefront)", fontsize=7)
    cax2 = fig.add_axes([0.92, 0.10, 0.012, 0.79])
    cb2 = fig.colorbar(im, cax=cax2)
    cb2.ax.tick_params(labelsize=6)
    cb2.set_label("DZ(k, j) (µm of wavefront)", fontsize=7)
    fig.suptitle(f"BLOCK-T720 {NIGHT}: Z{j_show} per donut, its DZ fit, and all DZ terms; "
                 "Danish 1.4 sparse, batoid intrinsic subtracted", fontsize=8.5)
    OUT.mkdir(exist_ok=True)
    out = OUT / "fig04_donuts_to_dz.png"
    fig.savefig(out)
    print(out)


COLOR_A, COLOR_B = "#0097A7", "#E8710A"


def aba_steps(values, is_b):
    """B minus the mean of its two neighbouring A visits, for each isolated B."""
    return np.array([values[i] - 0.5 * (values[i - 1] + values[i + 1])
                     for i in range(1, len(values) - 1)
                     if is_b[i] and not is_b[i - 1] and not is_b[i + 1]])


def fig05():
    path = catalog.path("fam_tables", "d14-sparse")
    fits = pd.read_parquet(path / "fits.parquet", filters=[("day_obs", "=", NIGHT)])
    fits = fits[fits.science_program.str.contains("T720")].sort_values("mjd")
    t_min = (fits.mjd.values - fits.mjd.values[0]) * 1440.0
    elev = np.rad2deg(fits.alt.values)
    is_b = elev < 55.0
    terms = [(1, 4), (1, 7), (2, 5)]

    fig, axes = plt.subplots(len(terms), 1, figsize=(9.4, 3.9), dpi=200, sharex=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.885, bottom=0.11, hspace=0.12)
    for ax, (k, j) in zip(axes, terms):
        y = fits[f"{PREFIX}_z{j}_c{k}"].values
        gap = np.argmax(np.diff(t_min))
        for seg in (slice(0, gap + 1), slice(gap + 1, None)):
            ax.plot(t_min[seg], y[seg], color="0.75", lw=0.8, zorder=1)
        ax.scatter(t_min[~is_b], y[~is_b], s=16, marker="o", color=COLOR_A, zorder=2,
                   label="A: elevation 70 deg")
        ax.scatter(t_min[is_b], y[is_b], s=16, marker="s", color=COLOR_B, zorder=2,
                   label="B: elevation 40 deg")
        steps = aba_steps(y, is_b)
        sig = 1.4826 * np.median(np.abs(steps - np.median(steps)))
        # The sequence has a gap with no T720 visits; the label sits in it.
        x_gap = 0.5 * (t_min[gap] + t_min[gap + 1])
        ax.text(x_gap, 0.5, f"B − neighbouring A\nmedian {np.median(steps):+.3f} µm\n"
                f"σ = {sig:.3f} µm, {len(steps)} steps",
                transform=ax.get_xaxis_transform(), ha="center", va="center",
                fontsize=6.5, bbox=dict(fc="white", ec="none", pad=1.0))
        lo, hi = y.min(), y.max()
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.set_ylabel(f"DZ({k},{j}) (µm)", fontsize=7)
        ax.tick_params(labelsize=6, length=2)
        ax.grid(axis="y", color="0.92", lw=0.5)
        print(f"DZ({k},{j}): A range {np.ptp(y[~is_b]):.3f} um, median step "
              f"{np.median(steps):+.3f} um, sigma {sig:.3f} um, n {len(steps)}")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    axes[-1].set_xlabel("time since first visit (min)", fontsize=7)
    fig.suptitle(f"BLOCK-T720 {NIGHT}: DZ(1,4), DZ(1,7) and DZ(2,5) per visit through one "
                 "70/40 deg bounce sequence; Danish 1.4 sparse, batoid intrinsic subtracted",
                 fontsize=8, y=0.995)
    out = OUT / "fig05_dz_sequence.png"
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()[name]()
