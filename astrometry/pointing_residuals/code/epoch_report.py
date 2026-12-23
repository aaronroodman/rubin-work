"""Pointing-model errors by epoch: maps, TPOINT fits, residuals, signed rotation, epoch C
before/after, trends over A1, B and C. One PDF.

Epochs as in ``rubinwork.tpoint.EPOCHS``. Reads the value-added ``pointing`` group, ConsDB
pointing, and this study's ``signed_rotation`` run (signed ΔRot from the Butler).

    python astrometry/pointing_residuals/code/epoch_report.py
"""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from pointing_heatmaps import AZ_EDGES, EL_EDGES, ROT_EDGES, binned, heat  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import catalog  # noqa: E402
from rubinwork.products.value_added import reader as va  # noqa: E402
from rubinwork.tpoint import EPOCHS, MODEL, TERMS, fit  # noqa: E402
from tpoint_fit import load  # noqa: E402
from epoch_c_and_trends import c_histograms, c_summary_pages, trend_pages  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from rubinwork.products.lut_astrometry.builders.build import (  # noqa: E402
    MTAOS_COLLIMATION_DOF, _git_yaml)

SIGNED_RUN = catalog.studies_root() / "astrometry" / "pointing_residuals" / \
    "20261217_signed_rotation" / "nights"
W, H = 11, 8.5
EVENTS = [("2026-02-17", "model fit loaded"), ("2026-04-19", "S-matrix normalization"),
          ("2026-05-21", "MTAOS collOffset on"), ("2026-06-01", "collOffset signs fixed")]


def text_page(pdf, title, paras, mono=None):
    import textwrap
    fig = plt.figure(figsize=(W, H))
    fig.text(0.06, 0.94, title, fontsize=17, weight="bold", va="top")
    y = 0.885
    for p in paras:
        txt = (textwrap.fill(p[2:], 118, initial_indent="•  ", subsequent_indent="    ")
               if p.startswith("- ") else textwrap.fill(p, 120))
        fig.text(0.06, y, txt, fontsize=10.5, va="top")
        y -= 0.0215 * (txt.count("\n") + 1) + 0.016
    if mono:
        fig.text(0.07, y, mono, fontsize=9.5, va="top", family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


def signed_rotation():
    files = glob.glob(str(SIGNED_RUN / "signed_rotation_*.parquet"))
    if not files:
        return pd.DataFrame(columns=["visit_id", "bt_delta_rot_signed_arcsec"])
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return d[["visit_id", "bt_delta_rot_signed_arcsec"]]


def maps_page(pdf, data, col, label, title, xcol, xedges, xlabel, lim, cmap="RdBu_r",
              vmin=None):
    fig, axes = plt.subplots(1, len(data), figsize=(W * 0.5 * (len(data) + 0.8), H * 0.55),
                             squeeze=False)
    axes = axes[0]
    for ax, (ep, v) in zip(axes, data.items()):
        med, cnt = binned(v, col, xcol, xedges)
        heat(ax, med, xedges, EL_EDGES, -lim if vmin is None else vmin, lim, cmap,
             f"median {label} [arcsec]", xlabel)
        ax.set_title(f"Epoch {ep}: {EPOCHS[ep][0]}-{EPOCHS[ep][1]}, n = {len(v)}", fontsize=10)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main():
    run = study_run("astrometry/pointing_residuals", "epoch_report")
    sr = signed_rotation()
    data, fits = {}, {}
    for ep, (a, b, _) in EPOCHS.items():
        v = load(a, b).merge(sr, on="visit_id", how="left")
        v = v.assign(az360=np.mod(v.azimuth_deg_consdb.astype(float), 360.0),
                     altitude_deg=v.altitude_deg.astype(float),
                     rotator_angle_deg=v.rotator_angle_deg.astype(float))
        p, e, rx, ry = fit(v)
        v = v.assign(res_xel=rx, res_el=ry)
        data[ep], fits[ep] = v, (p, e)
    allv = pd.concat(data.values())

    def cell_lim(cols, q=99):
        # A2's uncorrected Trim pointing would set the range for all; leave it out.
        meds = [binned(v, c, x, e)[0] for ep, v in data.items() if ep != "A2" for c in cols
                for x, e in (("az360", AZ_EDGES), ("rotator_angle_deg", ROT_EDGES))]
        return np.nanpercentile(np.abs(np.concatenate([m.ravel() for m in meds])), q)
    lim = cell_lim(["pointing_dxel_arcsec", "pointing_del_arcsec"])
    rlim = cell_lim(["res_xel", "res_el"])
    have_sr = allv.bt_delta_rot_signed_arcsec.notna()

    with PdfPages(run.path / "pointing_epochs.pdf") as pdf:
        tab = ["  term     loaded    " + "   ".join(f"Δ epoch {ep}     " for ep in EPOCHS)]
        for t in TERMS:
            tab.append(f"  {t:5s} {MODEL[t]:+9.2f}   " + "   ".join(
                f"{fits[ep][0][t]:+7.2f} ± {fits[ep][1][t]:4.2f}" for ep in EPOCHS))
        text_page(pdf, "Pointing-model errors by epoch, and TPOINT terms fit to them", [
            "Error r = encoder-derived boresight (TPOINT model plus the MTAOS collimation "
            "offset) minus plate-solved, per exposure, from RubinTV via the value-added "
            "pointing group; elevation E, azimuth A (north 0, east 90 deg) and camera rotator "
            "angle R from ConsDB. Total offsets above 300 arcsec are dropped as failed solves.",
            *[f"- Epoch {ep}, {a}-{b}: {d}; {len(data[ep])} exposures, "
              f"{data[ep].day_obs.nunique()} nights." for ep, (a, b, d) in EPOCHS.items()],
            "TPOINT fit: a change Δc of the TPOINT correction changes r by +Δc, so the "
            "changes that zero r satisfy r_xel = ΔCA + ΔIA cos E + ΔNPAE sin E + ΔAN sin A "
            "sin E + ΔAW cos A sin E and r_el = -ΔIE + ΔTF cos E + ΔAN cos A - ΔAW sin A, "
            "fit to both axes at once with a Huber robust fit. CA, IA and NPAE are partly "
            "degenerate over E = 20-85 deg; AN and AW are the best determined.",
            f"Signed rotation (Butler recomputation of RubinTV's ΔRot on R22_S11): "
            f"{int(have_sr.sum())} of {len(allv)} exposures; the visit summaries it needs "
            "exist only from 2026-10-29 (embargo retention). Colour ranges: 1-99 percentile "
            "of cell medians in A1, B and C; A2 saturates.",
            "Term changes [arcsec] (error from the robust fit, statistical only):",
        ], mono="\n".join(tab))

        fig, ax = plt.subplots(figsize=(W * 1.4, H * 0.6))
        h = va.visits((20250401, 20261217), columns=["pointing_dxel_arcsec",
                                                      "pointing_del_arcsec"])
        h = h[h.pointing_del_arcsec.notna()
              & (np.hypot(h.pointing_dxel_arcsec, h.pointing_del_arcsec) < 300)]
        n = h.groupby("day_obs")[["pointing_dxel_arcsec", "pointing_del_arcsec"]].median()
        t = pd.to_datetime(n.index.astype(str))
        ax.plot(t, n.pointing_dxel_arcsec, ".", ms=4, color="#2a6fdb",
                label="cross-elevation ΔA cos E")
        ax.plot(t, n.pointing_del_arcsec, ".", ms=4, color="#e8833a", label="elevation ΔE")
        ax.set_ylim(np.nanpercentile(n.to_numpy(), 1) - 10, np.nanpercentile(n.to_numpy(), 99) + 10)
        y0, y1 = ax.get_ylim()
        for d, lab in EVENTS:
            ax.axvline(pd.Timestamp(d), color="0.4", lw=0.8, ls="--")
            ax.text(pd.Timestamp(d), y1, " " + lab, fontsize=7, va="top", rotation=90)
        for ep, (a, b, _) in EPOCHS.items():
            ax.axvspan(pd.Timestamp(str(a)), pd.Timestamp(str(b)), color="0.9", zorder=0)
            ax.text(pd.Timestamp(str(a)), y0, f" {ep}", fontsize=9, va="bottom")
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_ylabel("nightly median error [arcsec]")
        ax.set_title("Nightly median pointing error r [arcsec], encoder-derived minus "
                     "plate-solved, 2025-04 to 2026-12 (epochs shaded)")
        ax.legend(fontsize=8, loc="lower left")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        nightly, night_terms, trend_lines = trend_pages(pdf, data)

        # Sign test: with no collimation offset applied, r should follow (+ca, -ce) of the
        # offset MTAOS would have sent for the Trim in force.
        mat = np.asarray(_git_yaml("v0.24.4", "MTAOS/v14/_init.yaml")
                         ["pointing_correction_matrix"], float)[:10]
        fig, axes = plt.subplots(1, 2, figsize=(W * 1.2, H * 0.6))
        sv = va.visits((20260420, 20260520), columns=["pointing_dxel_arcsec",
                       "pointing_del_arcsec"] + [f"dof{i}" for i in range(10)])
        sv = sv[sv.pointing_del_arcsec.notna() & sv.dof1.notna()
                & (np.hypot(sv.pointing_dxel_arcsec, sv.pointing_del_arcsec) < 300)]
        trim = np.zeros((len(sv), 10))
        trim[:, MTAOS_COLLIMATION_DOF] = sv[[f"dof{i}" for i in MTAOS_COLLIMATION_DOF]]
        ca, ce = (20.0 * trim @ mat).T
        for ax, x, y, xl, yl, pred in (
                (axes[0], ca, sv.pointing_dxel_arcsec.to_numpy(), "would-be collOffset ca",
                 "cross-elevation error r_xel", +1),
                (axes[1], ce, sv.pointing_del_arcsec.to_numpy(), "would-be collOffset ce",
                 "elevation error r_el", -1)):
            rr = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
            lo, hi = np.percentile(x, [0.5, 99.5]), np.percentile(y, [0.5, 99.5])
            ax.hexbin(x, y, gridsize=60, extent=(*lo, *hi), bins="log", cmap="Greys")
            xx = np.linspace(*lo, 10)
            ax.plot(xx, rr.params[0] + rr.params[1] * xx, color="#e8833a",
                    label=f"Huber slope {rr.params[1]:+.2f} (predicted {pred:+d})")
            ax.set_xlabel(f"{xl} [arcsec], from the Trim")
            ax.set_ylabel(f"{yl} [arcsec]")
            ax.legend(fontsize=8)
            ax.set_title(f"{yl} vs {xl}, 2026-04-20 to 05-20 (n = {len(sv)})", fontsize=10)
        fig.suptitle("Sign test: before the MTAOS collimation offset ran, the pointing error "
                     "follows the offset it would have sent", fontsize=12)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        vc = c_summary_pages(pdf, data["C"])
        c_histograms(pdf, vc)

        for col, label in (("pointing_dxel_arcsec", "cross-elevation error ΔA cos E"),
                           ("pointing_del_arcsec", "elevation error ΔE")):
            for xcol, xedges, xlabel in (("az360", AZ_EDGES, "azimuth [deg]"),
                                         ("rotator_angle_deg", ROT_EDGES,
                                          "camera rotator angle [deg]")):
                maps_page(pdf, data, col, label,
                          f"Median {label} [arcsec] vs elevation and {xlabel.split(' [')[0]}",
                          xcol, xedges, xlabel, lim)
        for col, label in (("res_xel", "cross-elevation residual after the fit"),
                           ("res_el", "elevation residual after the fit")):
            for xcol, xedges, xlabel in (("az360", AZ_EDGES, "azimuth [deg]"),
                                         ("rotator_angle_deg", ROT_EDGES,
                                          "camera rotator angle [deg]")):
                maps_page(pdf, data, col, label,
                          f"Median {label} [arcsec], each epoch's own TPOINT fit, vs "
                          f"elevation and {xlabel.split(' [')[0]}", xcol, xedges, xlabel, rlim)
        if have_sr.any():
            # Visit summaries survive only in the embargo repository's retention window.
            sdata = {ep: v[v.bt_delta_rot_signed_arcsec.notna()] for ep, v in data.items()
                     if v.bt_delta_rot_signed_arcsec.notna().sum() > 100}
            slim = np.percentile(np.abs(allv.bt_delta_rot_signed_arcsec.dropna()), 97)
            for xcol, xedges, xlabel in (("rotator_angle_deg", ROT_EDGES,
                                          "camera rotator angle [deg]"),
                                         ("az360", AZ_EDGES, "azimuth [deg]")):
                maps_page(pdf, sdata, "bt_delta_rot_signed_arcsec", "signed ΔRot",
                          f"Median signed ΔRot [arcsec] (raw WCS relative to plate-solved) vs "
                          f"elevation and {xlabel.split(' [')[0]}", xcol, xedges, xlabel, slim)

    rows = []
    for ep, v in data.items():
        p, e = fits[ep]
        rows.append({"epoch": ep, "n": len(v), **{f"d{t}": p[t] for t in TERMS},
                     **{f"d{t}_err": e[t] for t in TERMS},
                     "nmad_xel_before": nmad(v.pointing_dxel_arcsec),
                     "nmad_el_before": nmad(v.pointing_del_arcsec),
                     "nmad_xel_after": nmad(v.res_xel), "nmad_el_after": nmad(v.res_el),
                     "n_signed_rot": int(v.bt_delta_rot_signed_arcsec.notna().sum()),
                     "median_signed_rot": v.bt_delta_rot_signed_arcsec.median()})
    pd.DataFrame(rows).to_csv(run.path / "epoch_summary.csv", index=False, float_format="%.4g")
    nightly.to_csv(run.path / "nightly_medians.csv", float_format="%.4g")
    night_terms.to_csv(run.path / "night_terms.csv", float_format="%.4g")
    (run.path / "trends.txt").write_text("\n".join(trend_lines) + "\n")
    print("\n".join(trend_lines))
    run.write()
    print(f"wrote {run.path}")
    print(pd.DataFrame(rows)[["epoch", "n", "nmad_xel_before", "nmad_xel_after", "nmad_el_before",
                              "nmad_el_after", "n_signed_rot", "median_signed_rot"]].round(2)
          .to_string(index=False))


if __name__ == "__main__":
    main()
