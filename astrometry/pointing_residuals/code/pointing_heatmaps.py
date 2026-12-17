"""Heat maps of the per-exposure pointing-model error against (El, Rot) and (El, Az).

Pointing error from the value-added database's ``pointing`` group (RubinTV's encoder-
derived minus plate-solved boresight); elevation, azimuth and camera rotator angle from
ConsDB. One PDF.

    python astrometry/pointing_residuals/code/pointing_heatmaps.py --first 20260601
"""
import argparse
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products.value_added import reader as va  # noqa: E402

COLS = ["pointing_dxel_arcsec", "pointing_del_arcsec", "pointing_dra_cosdec_arcsec",
        "rtv_delta_dec_arcsec", "rtv_delta_rot_arcsec"]
LABEL = {"pointing_dxel_arcsec": "cross-elevation error ΔA cos E",
         "pointing_del_arcsec": "elevation error ΔE",
         "pointing_dra_cosdec_arcsec": "ΔRA cos Dec",
         "rtv_delta_dec_arcsec": "ΔDec",
         "rtv_delta_rot_arcsec": "|ΔRot| (unsigned)"}
EL_EDGES = np.arange(20, 90.1, 5)
ROT_EDGES = np.arange(-90, 90.1, 10)
AZ_EDGES = np.arange(0, 360.1, 15)
MIN_N = 10            # exposures per cell
MAX_OFFSET = 300.0    # arcsec: larger total offsets are treated as failed solves
W, H = 11, 8.5


def load(first, last):
    v = va.visits((first, last), columns=COLS)
    v = v[v.pointing_del_arcsec.notna()]
    v = va.join_consdb(v, groups=("meta",))
    v = v[v.altitude_deg.notna() & v.rotator_angle_deg.notna() & v.azimuth_deg_consdb.notna()]
    v = v.assign(az360=np.mod(v.azimuth_deg_consdb, 360.0),
                 total=np.hypot(v.pointing_dxel_arcsec, v.pointing_del_arcsec))
    return v


def binned(v, col, xcol, xedges, ycol="altitude_deg", yedges=EL_EDGES):
    ix = np.digitize(v[xcol], xedges) - 1
    iy = np.digitize(v[ycol], yedges) - 1
    ok = (ix >= 0) & (ix < len(xedges) - 1) & (iy >= 0) & (iy < len(yedges) - 1)
    g = pd.DataFrame({"ix": ix[ok], "iy": iy[ok], "val": v[col].to_numpy()[ok]})
    med = np.full((len(yedges) - 1, len(xedges) - 1), np.nan)
    cnt = np.zeros_like(med)
    for (a, b), s in g.groupby(["ix", "iy"]).val:
        cnt[b, a] = len(s)
        if len(s) >= MIN_N:
            med[b, a] = np.median(s)
    return med, cnt


def heat(ax, z, xedges, yedges, vmin, vmax, cmap, label, xlabel):
    im = ax.pcolormesh(xedges, yedges, z, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("elevation [deg]")
    plt.colorbar(im, ax=ax, label=label)


def text_page(pdf, title, paras):
    fig = plt.figure(figsize=(W, H))
    fig.text(0.06, 0.94, title, fontsize=17, weight="bold", va="top")
    y = 0.885
    for p in paras:
        txt = (textwrap.fill(p[2:], 118, initial_indent="•  ", subsequent_indent="    ")
               if p.startswith("- ") else textwrap.fill(p, 120))
        fig.text(0.06, y, txt, fontsize=10.5, va="top")
        y -= 0.0215 * (txt.count("\n") + 1) + 0.016
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=20260601)
    ap.add_argument("--last", type=int, default=None)
    a = ap.parse_args()
    run = study_run("astrometry/pointing_residuals", f"heatmaps_from_{a.first}")
    v_all = load(a.first, a.last)
    bad = v_all.total > MAX_OFFSET
    v = v_all[~bad]
    by_type = v.img_type.value_counts().to_dict()
    nights = v.day_obs.nunique()

    stats = {c: (np.median(v[c]), nmad(v[c])) for c in COLS}
    with PdfPages(run.path / f"pointing_heatmaps_{a.first}.pdf") as pdf:
        text_page(pdf, "Pointing-model errors against elevation, rotator angle and azimuth", [
            f"Exposures with a plate solve, {v.day_obs.min()} to {v.day_obs.max()} "
            f"({nights} nights): {len(v)} used, {int(bad.sum())} dropped with a total offset "
            f"above {MAX_OFFSET:.0f} arcsec (failed solves). By image type: {by_type}.",
            "Quantity: RubinTV's pointing offset, the encoder-derived boresight (through the "
            "TPOINT model and the MTAOS collimation offset) minus the plate-solved one, from "
            "the value-added database's pointing group. Positive cross-elevation error means "
            "the model places the telescope at larger azimuth than it really points; positive "
            "elevation error, higher than it really points. The model in force is the "
            "2026-02-17 fit (IA -4.62, IE -171.13, CA +41.26, AN +2.40, AW +31.13, TF -46.13 "
            "arcsec); the MTAOS collimation offset has run since 2026-05-21, with signs set "
            "on 2026-06-01.",
            "Heat maps: median per cell, elevation 5 deg x camera rotator angle 10 deg or "
            f"azimuth 15 deg (north 0, east 90 deg); cells with fewer than {MIN_N} exposures "
            "are blank. Pairs of panels that are compared share a colour range (1-99 "
            "percentile of the cell medians).",
            "Overall median and nMAD [arcsec]: " + "; ".join(
                f"{LABEL[c]} {m:+.1f}, {s:.1f}" for c, (m, s) in stats.items()),
        ])

        for xcol, xedges, xlabel, tag in (
                ("rotator_angle_deg", ROT_EDGES, "camera rotator angle [deg]", "El, Rot"),
                ("az360", AZ_EDGES, "azimuth [deg, north 0, east 90]", "El, Az")):
            meds = {c: binned(v, c, xcol, xedges) for c in COLS}
            fig, axes = plt.subplots(2, 3, figsize=(W * 1.5, H * 1.05))
            pairs = [("pointing_dxel_arcsec", "pointing_del_arcsec"),
                     ("pointing_dra_cosdec_arcsec", "rtv_delta_dec_arcsec")]
            for row, pair in enumerate(pairs):
                vals = np.concatenate([meds[c][0][np.isfinite(meds[c][0])] for c in pair])
                lim = np.percentile(np.abs(vals), 99)
                for k, c in enumerate(pair):
                    heat(axes[row, k], meds[c][0], xedges, EL_EDGES, -lim, lim, "RdBu_r",
                         f"median {LABEL[c]} [arcsec]", xlabel)
                    axes[row, k].set_title(f"Median {LABEL[c]} [arcsec]", fontsize=11)
            r = meds["rtv_delta_rot_arcsec"][0]
            heat(axes[0, 2], r, xedges, EL_EDGES, 0, np.nanpercentile(r, 99), "viridis",
                 "median |ΔRot| [arcsec]", xlabel)
            axes[0, 2].set_title("Median |ΔRot| [arcsec], unsigned", fontsize=11)
            cnt = meds["pointing_del_arcsec"][1]
            heat(axes[1, 2], np.where(cnt > 0, cnt, np.nan), xedges, EL_EDGES, 0,
                 np.nanpercentile(cnt, 99), "Greys", "exposures per cell", xlabel)
            axes[1, 2].set_title("Exposures per cell", fontsize=11)
            fig.suptitle(f"Pointing error (encoder-derived minus plate-solved) vs {tag}, "
                         f"{v.day_obs.min()}-{v.day_obs.max()}", fontsize=14)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        nightly = v.groupby("day_obs")[["pointing_dxel_arcsec", "pointing_del_arcsec"]].median()
        t = pd.to_datetime(nightly.index.astype(str))
        fig, ax = plt.subplots(figsize=(W * 1.3, H * 0.55))
        ax.plot(t, nightly.pointing_dxel_arcsec, "o-", ms=3, color="#2a6fdb",
                label="cross-elevation ΔA cos E")
        ax.plot(t, nightly.pointing_del_arcsec, "o-", ms=3, color="#e8833a",
                label="elevation ΔE")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_ylabel("nightly median [arcsec]")
        ax.set_title("Nightly median pointing error [arcsec] (encoder-derived minus "
                     "plate-solved)")
        ax.legend()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    v[["visit_id", "day_obs", "seq_num", "img_type", "altitude_deg", "azimuth_deg_consdb",
       "rotator_angle_deg"] + COLS].to_parquet(run.path / "pointing_errors.parquet",
                                               index=False)
    run.write()
    print(f"wrote {run.path}: {len(v)} exposures, {nights} nights")
    for c, (m, s) in stats.items():
        print(f"  {LABEL[c]:32s} median {m:+7.1f}  nMAD {s:6.1f} arcsec")


if __name__ == "__main__":
    main()
