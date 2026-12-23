"""TPOINT refit of epoch C, alone and with the v24 LUT change, for the pointing-model team.

One PDF and the per-exposure parquet it is made from (``epoch_c_data``); the standalone
notebook ``notebooks/epoch_c_tpoint_check.ipynb`` reproduces both fits and the plots from
that parquet alone.

    python astrometry/pointing_residuals/code/epoch_c_tpoint_report.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import epoch_c_data  # noqa: E402
from epoch_report import text_page  # noqa: E402
from pointing_heatmaps import AZ_EDGES, EL_EDGES, ROT_EDGES, binned, heat  # noqa: E402
from rotator_terms_fit import CHOSEN, SETS, fit  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.tpoint import EPOCHS, MODEL, TERMS  # noqa: E402

W, H = 11, 8.5
RTERMS = SETS[CHOSEN]
XEL, EL = "pointing_dxel_arcsec", "pointing_del_arcsec"
GREY, BLUE, ORANGE = "0.55", "#2a6fdb", "#e8833a"
AXES = (("az360", AZ_EDGES, "azimuth [deg, north 0, east 90]", "azimuth"),
        ("rotator_angle_deg", ROT_EDGES, "camera rotator angle [deg]", "rotator angle"))


def for_fit(v):
    return v.rename(columns={"azimuth_deg": "azimuth_deg_consdb"})


def mod_text(title, values):
    lines = [title, "S    0   0.0000    0.000   0.0000"]
    lines += [f"  {t:8s} {x:10.4f}" for t, x in values.items()]
    return "\n".join(lines + ["END"])


def lim_of(*meds, q=99):
    a = np.concatenate([m[np.isfinite(m)].ravel() for m in meds])
    return np.percentile(np.abs(a), q)


def maps_grid(pdf, v, rows, cols, title, lims=None):
    """rows: (label, [column per panel]); cols: panel titles; one colour range per row."""
    for xcol, xedges, xlabel, xname in AXES:
        fig, axes = plt.subplots(len(rows), len(cols), squeeze=False,
                                 figsize=(W * 0.42 * len(cols) + 1.5, H * 0.52 * len(rows)))
        for k, (lab, cs) in enumerate(rows):
            meds = [binned(v, c, xcol, xedges)[0] for c in cs]
            lim = lims[k] if lims else lim_of(*meds)
            for j, (m, ct) in enumerate(zip(meds, cols)):
                heat(axes[k, j], m, xedges, EL_EDGES, -lim, lim, "RdBu_r",
                     f"median {lab} [arcsec]", xlabel)
                axes[k, j].set_title(f"Median {lab} [arcsec], {ct}", fontsize=10)
        fig.suptitle(f"{title} vs elevation and {xname}", fontsize=12)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def histograms(pdf, v, rows, curves, title):
    fig, axes = plt.subplots(1, len(rows), figsize=(W * 1.3, H * 0.55))
    for ax, (lab, cs) in zip(axes, rows):
        data = [v[c].to_numpy(float) for c in cs]
        lo, hi = np.percentile(np.concatenate(data), [0.5, 99.5])
        bins = np.linspace(lo, hi, 90)
        for d, (name, col) in zip(data, curves):
            ax.hist(d, bins, histtype="step", lw=2, color=col,
                    label=f"{name}: median {np.median(d):+.1f}, nMAD {nmad(d):.1f}")
        ax.set_xlabel(f"{lab} [arcsec]")
        ax.set_ylabel("exposures per bin")
        ax.set_title(f"{lab} [arcsec]", fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def sign_test_page(pdf, sv):
    fig, axes = plt.subplots(1, 2, figsize=(W * 1.2, H * 0.6))
    out = []
    for ax, x, y, xl, yl, pred in (
            (axes[0], sv.ca_mtaos, sv[XEL], "would-be collOffset ca", "cross-elevation error r_xel", +1),
            (axes[1], sv.ce_mtaos, sv[EL], "would-be collOffset ce", "elevation error r_el", -1)):
        x, y = x.to_numpy(float), y.to_numpy(float)
        rr = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
        out.append(rr.params[1])
        lo, hi = np.percentile(x, [0.5, 99.5]), np.percentile(y, [0.5, 99.5])
        ax.hexbin(x, y, gridsize=60, extent=(*lo, *hi), bins="log", cmap="Greys")
        xx = np.linspace(*lo, 10)
        ax.plot(xx, rr.params[0] + rr.params[1] * xx, color=ORANGE,
                label=f"Huber slope {rr.params[1]:+.2f} (predicted {pred:+d})")
        ax.set_xlabel(f"{xl} [arcsec], from the Trim")
        ax.set_ylabel(f"{yl} [arcsec]")
        ax.legend(fontsize=8)
        ax.set_title(f"{yl} vs {xl}, {EPOCHS['A2'][0]}-{EPOCHS['A2'][1]} (n = {len(sv)})",
                     fontsize=10)
    fig.suptitle("Sign test: before the MTAOS collimation offset ran, the pointing error "
                 "follows the offset it would have sent", fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return out


def main():
    run = study_run("astrometry/pointing_residuals", "epoch_c_tpoint")
    t = epoch_c_data.build()
    epoch_c_data.write(t, run.path / "epoch_c_pointing.parquet")
    sv = t[t.epoch == "A2"]
    c = t[t.epoch == "C"].copy()
    c["az360"] = np.mod(c.azimuth_deg, 360.0)

    # Fit 1: epoch C as observed, TPOINT terms only.
    p1, e1, rx, ry = fit(for_fit(c), [])
    c["res_xel"], c["res_el"] = rx, ry

    # Fit 2: epoch C with the v24 change, TPOINT plus rotator terms.
    f = c[c.ca_v24.notna()].copy()
    f["fut_xel"] = f[XEL] + f.ca_v24
    f["fut_el"] = f[EL] - f.ce_v24
    ff = for_fit(f).assign(**{XEL: f.fut_xel, EL: f.fut_el})
    p0, e0, rx0, ry0 = fit(ff, [])
    p2, e2, rx2, ry2 = fit(ff, RTERMS)
    f["fut_xel_t"], f["fut_el_t"], f["fut_xel_r"], f["fut_el_r"] = rx0, ry0, rx2, ry2

    new1 = {k: MODEL[k] + p1[k] for k in TERMS}
    new2 = {**{k: MODEL[k] + p2[k] for k in TERMS}, **{k: p2[k] for k in RTERMS}}
    tab1 = ["  term    loaded     change          new"]
    tab1 += [f"  {k:5s} {MODEL[k]:+9.2f}  {p1[k]:+7.2f} ± {e1[k]:4.2f}  {new1[k]:+9.2f}"
             for k in TERMS]
    tab2 = ["  term    loaded     change          new"]
    tab2 += [f"  {k:5s} {MODEL[k]:+9.2f}  {p2[k]:+7.2f} ± {e2[k]:4.2f}  {new2[k]:+9.2f}"
             for k in TERMS]
    tab2 += [f"  {k:5s} {'':9s}  {'':16s}  {new2[k]:+9.2f} ± {e2[k]:.2f}" for k in RTERMS]
    stats = [("epoch C, before", c[XEL], c[EL]), ("epoch C, after TPOINT refit", rx, ry),
             ("C + v24, before", f.fut_xel, f.fut_el), ("C + v24, after TPOINT only", rx0, ry0),
             ("C + v24, after TPOINT + R terms", rx2, ry2)]
    tab3 = ["  case                               n    cross-el      elevation",
            "                                         median nMAD   median nMAD"]
    tab3 += [f"  {s:32s} {len(x):6d}  {np.median(x):+6.1f} {nmad(x):4.1f}   "
             f"{np.median(y):+6.1f} {nmad(y):4.1f}" for s, x, y in stats]

    with PdfPages(run.path / "epoch_c_tpoint.pdf") as pdf:
        text_page(pdf, "TPOINT refit of epoch C, alone and with the v24 hexapod LUT", [
            f"Data: {len(c)} exposures of epoch C ({EPOCHS['C'][0]}-{EPOCHS['C'][1]}, "
            f"{c.day_obs.nunique()} nights, MTAOS collimation offset on), model in force the "
            "2026-02-17 fit. Error r = encoder-derived boresight (TPOINT model plus the MTAOS "
            "collimation offset) minus plate-solved, per exposure, from RubinTV's pointing "
            "offsets; elevation E, azimuth A (north 0, east 90 deg) and physical rotator "
            "angle R from ConsDB. Total offsets above 300 arcsec are dropped.",
            "Fit: a change Δc of a TPOINT term changes r by +Δc (signs measured on sky: "
            "collOffset ca acts as +CA, ce as +IE). So r_xel = ΔCA + ΔIA cos E + ΔNPAE sin E "
            "+ ΔAN sin A sin E + ΔAW cos A sin E and r_el = -ΔIE + ΔTF cos E + ΔAN cos A - "
            "ΔAW sin A, both axes fit together with a Huber robust fit.",
            "v24: the new LUT moves into the LUT the hexapod motion the Trim now carries; "
            "MTAOS corrects pointing from the Trim only, so that part of the pointing is no "
            "longer corrected. Each exposure's future error is r + (ca_v24, -ce_v24), with "
            "(ca_v24, ce_v24) the collimation offset Batoid gives for the LUT change at its "
            f"(E, R). {len(f)} exposures lie inside that grid (E 25-80, R -80 to +80 deg).",
            "Rotator terms: Rubin's TCSpk (lsst-ts/tcspk_source_lsst_161203, PR #1) takes R "
            "from auxiliary reading 1 (MTPtg's rotator demand) as a variable of P and H "
            "terms. PSRn shifts left-right like CA, PZRn shifts zenith distance like TF: "
            "r_xel += PSRn R^n, r_el += PZRn R^n. TCSpk converts R as deg x (pi/2)/180, half "
            "the angle in radians (ptermg.c, DPI2 for DPI); the coefficients below assume the "
            "code as deployed. Checked by compiling the TCSpk term code.",
            "Sign test, page 3. Field rotation (ΔRot) is not a TPOINT quantity and is left out.",
        ])
        text_page(pdf, "Fitted terms and results [arcsec]", [
            "Fit 1, epoch C as observed, TPOINT terms (CA, IA and NPAE are partly degenerate "
            "over E = 20-85 deg):",
        ], mono="\n".join(tab1 + ["", "Fit 2, epoch C + v24, TPOINT plus rotator terms "
                                  "(R in half-radians, as TCSpk computes it):"] + tab2
                          + ["", "Error before and after [arcsec]:"] + tab3))
        text_page(pdf, "Proposed model files", [
            "TPOINT model format as read by tcsIntpm; both files load in the Rubin TCSpk "
            "build. Fit 1 is for the current LUT; fit 2 for the v24 LUT, to be loaded with it.",
        ], mono=mod_text("Epoch C refit, current LUT", new1) + "\n\n"
           + mod_text("Epoch C + v24 LUT, with rotator terms", new2))
        slopes = sign_test_page(pdf, sv)

        rows = [("cross-elevation error ΔA cos E", [XEL, "res_xel"]),
                ("elevation error ΔE", [EL, "res_el"])]
        maps_grid(pdf, c, rows, ["before", "after the TPOINT refit"],
                  f"Epoch C (n = {len(c)}): median error before and after the refit")
        histograms(pdf, c, rows, [("before", GREY), ("after the TPOINT refit", BLUE)],
                   f"Epoch C: error before and after the TPOINT refit (n = {len(c)})")

        el, rot, g = epoch_c_data.v24_grid()
        fig, axes = plt.subplots(2, 2, figsize=(W * 1.05, H * 1.05))
        ct = c[c.ca_mtaos.notna()]
        for j, (k, name) in enumerate((("ca", "ca"), ("ce", "ce"))):
            # The applied offset's constant part (the Trim's mean) is taken up by CA and IE.
            med = binned(ct.assign(d=ct[f"{k}_mtaos"] - ct[f"{k}_mtaos"].median()), "d",
                         "rotator_angle_deg", ROT_EDGES)[0]
            lim = lim_of(med, g[k])
            de, dr = np.diff(el)[0] / 2, np.diff(rot)[0] / 2
            im = axes[0, j].pcolormesh(np.r_[rot - dr, rot[-1] + dr], np.r_[el - de, el[-1] + de],
                                       g[k], cmap="RdBu_r", vmin=-lim, vmax=lim)
            plt.colorbar(im, ax=axes[0, j], label=f"{name}_v24 [arcsec]")
            axes[0, j].set_title(f"{name}_v24 [arcsec]: offset correcting the v24 change "
                                 "(Batoid)", fontsize=9)
            heat(axes[1, j], med, ROT_EDGES, EL_EDGES, -lim, lim, "RdBu_r",
                 f"median applied {name} minus its median [arcsec]",
                 "camera rotator angle [deg]")
            axes[1, j].set_title(f"Epoch C: median applied {name} minus "
                                 f"{ct[k + '_mtaos'].median():+.1f} [arcsec] (MTAOS)",
                                 fontsize=9)
            for a in axes[:, j]:
                a.set_xlabel("camera rotator angle [deg]")
                a.set_ylabel("elevation [deg]")
        fig.suptitle("The v24 change and the Trim-based correction it displaces, vs "
                     "elevation and rotator angle", fontsize=12)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        f["az360"] = np.mod(f.azimuth_deg, 360.0)
        rows2 = [("cross-elevation error ΔA cos E", ["fut_xel", "fut_xel_t", "fut_xel_r"]),
                 ("elevation error ΔE", ["fut_el", "fut_el_t", "fut_el_r"])]
        maps_grid(pdf, f, rows2, ["before", "after TPOINT only", "after TPOINT + R terms"],
                  f"Epoch C + v24 (n = {len(f)}): median error")
        fig, axes = plt.subplots(2, 2, figsize=(W * 1.15, H * 1.05))
        for k, (lab, col) in enumerate((("cross-elevation residual ΔA cos E", "fut_xel_r"),
                                        ("elevation residual ΔE", "fut_el_r"))):
            meds = [binned(f, col, x, e)[0] for x, e, _, _ in AXES]
            lim = lim_of(*meds)
            for j, ((_, xedges, xlabel, xname), m) in enumerate(zip(AXES, meds)):
                heat(axes[k, j], m, xedges, EL_EDGES, -lim, lim, "RdBu_r",
                     f"median {lab} [arcsec]", xlabel)
                axes[k, j].set_title(f"Median {lab} [arcsec] vs elevation and {xname}",
                                     fontsize=10)
        fig.suptitle(f"Epoch C + v24 (n = {len(f)}): residual after TPOINT + R terms, on its "
                     "own colour range", fontsize=12)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        histograms(pdf, f, rows2, [("before", GREY), ("after TPOINT only", ORANGE),
                                   ("after TPOINT + R terms", BLUE)],
                   f"Epoch C + v24: error before and after the fits (n = {len(f)})")

    summary = {"n_epoch_c": len(c), "n_epoch_c_v24": len(f), "n_sign_test": len(sv),
               "sign_test_slopes_xel_el": slopes, "fit1_change": p1, "fit1_err": e1,
               "fit1_new": new1, "fit2_change": p2, "fit2_err": e2, "fit2_new": new2,
               "fit2_tpoint_only_change": p0,
               "nmad": {s: [nmad(x), nmad(y)] for s, x, y in stats}}
    (run.path / "epoch_c_tpoint.json").write_text(json.dumps(summary, indent=1, default=float))
    for name, vals in (("epochC_refit", new1), ("epochC_v24_polyR", new2)):
        (run.path / f"model_{name}.mod").write_text(mod_text(name, vals) + "\n")
    print("\n".join(tab1 + [""] + tab2 + [""] + tab3))
    print(f"sign-test slopes {slopes[0]:+.2f}, {slopes[1]:+.2f}")
    run.write()
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
