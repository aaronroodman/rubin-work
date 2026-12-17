"""Report: the v24 hexapod LUT, its pointing change, and revised TPOINT terms. One PDF.

Reads the products ``lut_astrometry`` and ``pointing_model_delta``, this study's runs
(colloffset_check, sign_calibration, sign_from_mountstatus, el_only_fit), and one
collOffset step from the EFD.

    python astrometry/lut_v24_pointing/code/pointing_report.py
"""
import asyncio
import os
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import catalog, lut_astrometry, pointing_model_delta  # noqa: E402

LA = ("v24-cells-extrap140", "20261217")
PMD_BUILD = "20261217"
PMD_VARIANTS = ["v24-el4-visits", "v24-el4-uniform", "v24-el5-visits"]
RUNS = catalog.studies_root() / "astrometry" / "lut_v24_pointing"
STEP_EVENT = "2026-12-14T07:11:11.969723"      # a clean collOffset step (UTC)
MODEL = {"IA": -4.6218, "IE": -171.1259, "CA": 41.2552, "AN": 2.4016, "AW": 31.1278,
         "TF": -46.1338}

W, H = 11, 8.5


def text_page(pdf, title, paras, mono=None):
    """A page of wrapped paragraphs; ``mono`` is an optional preformatted block."""
    fig = plt.figure(figsize=(W, H))
    fig.text(0.06, 0.94, title, fontsize=17, weight="bold", va="top")
    y = 0.885
    for p in paras:
        if p.startswith("- "):
            txt = textwrap.fill(p[2:], 118, initial_indent="•  ", subsequent_indent="    ")
        else:
            txt = textwrap.fill(p, 120)
        fig.text(0.06, y, txt, fontsize=10.5, va="top")
        y -= 0.0215 * (txt.count("\n") + 1) + 0.016
    if mono:
        fig.text(0.07, y - 0.005, mono, fontsize=9.5, va="top", family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


def heat(ax, df, col, vmax, label, cmap="RdBu_r", vmin=None):
    p = df.pivot(index="el", columns="rot", values=col)
    im = ax.pcolormesh(p.columns, p.index, p.to_numpy(), cmap=cmap, shading="nearest",
                       vmin=-vmax if vmin is None else vmin, vmax=vmax)
    ax.set_xlabel("camera rotator angle [deg]")
    ax.set_ylabel("elevation [deg]")
    plt.colorbar(im, ax=ax, label=label)


def fetch_step(t_utc, window=15.0):
    from astropy.time import Time, TimeDelta
    from lsst_efd_client import EfdClient
    os.environ.setdefault("EFDAUTH", os.path.expanduser("~/.lsst/efdauth.json"))
    t0 = Time(t_utc, scale="utc")

    async def q():
        c = EfdClient("usdf_efd")
        lo, hi = t0 - TimeDelta(window, format="sec"), t0 + TimeDelta(window, format="sec")
        el = await c.select_time_series("lsst.sal.MTMount.elevation", ["demandPosition"], lo, hi)
        az = await c.select_time_series("lsst.sal.MTMount.azimuth", ["demandPosition"], lo, hi)
        return el, az
    return asyncio.run(q())


def detrend(df, t_event, gap=1.5):
    t = (df.index - pd.Timestamp(t_event, tz="UTC")).total_seconds().to_numpy()
    y = df.demandPosition.to_numpy() * 3600.0
    fit = (t < 0) | (t > gap)
    X = np.column_stack([np.ones_like(t), t, t ** 2, (t > 0).astype(float)])
    coef, *_ = np.linalg.lstsq(X[fit], y[fit], rcond=None)
    return t, y - X[:, :3] @ coef[:3], coef[3]


def main():
    run = study_run("astrometry/lut_v24_pointing", "pointing_report")
    s = lut_astrometry.load_table("summary", *LA)
    sens = lut_astrometry.load_table("sensitivity", *LA)
    terms = {v: pointing_model_delta.load_table("terms", v, PMD_BUILD) for v in PMD_VARIANTS}
    resid = pointing_model_delta.load_table("residual", "v24-el4-visits", PMD_BUILD)
    pman = {v: catalog.manifest("pointing_model_delta", v, PMD_BUILD)["config"]
            for v in PMD_VARIANTS}
    binned = pd.read_csv(RUNS / "20261217_colloffset_check" / "binned.csv")
    steps = pd.read_csv(RUNS / "20261217_sign_calibration" / "sign_calibration.csv")
    ms = pd.read_csv(RUNS / "20261217_sign_from_mountstatus" / "mountstatus.csv")
    elfit = pd.read_csv(RUNS / "20261217_el_only_fit" / "el_only_fit.csv")
    model_file = (catalog.path("pointing_model_delta", "v24-el4-visits", PMD_BUILD)
                  / "pointing_model.mod").read_text()
    t4 = terms["v24-el4-visits"].set_index("term")
    cfg4 = pman["v24-el4-visits"]

    with PdfPages(run.path / "lut_v24_pointing_model.pdf") as pdf:
        # 1. Summary.
        text_page(pdf, "v24 hexapod LUT: pointing change and revised TPOINT terms", [
            "Aaron Roodman, 2026-12-17. Study astrometry/lut_v24_pointing and "
            "astrometry/lut_v24_astrometry in the rubin-work repository.",
            "The question. The v24 hexapod look-up table (LUT) moves the M2 and Camera "
            "hexapods by a function of elevation (El) and camera rotator angle (Rot). That "
            "moves the image on the focal plane, i.e. the pointing. MTAOS corrects the "
            "pointing of the AOS Trim but not of the LUT, so the TPOINT model must take up "
            "the change. What change to the TPOINT terms does that need?",
            f"- Pointing change v23 -> v24 (batoid): cross-elevation (ca) {s.ca.min():.1f} to "
            f"{s.ca.max():+.1f} arcsec, elevation (ce) {s.ce.min():.1f} to {s.ce.max():+.1f} "
            "arcsec over El 25-80 deg, Rot -80 to +80 deg. Nearly all from the Camera hexapod, "
            "and mostly rotator-dependent. Zero at El 70, Rot 0 deg by construction.",
            "- Signs, measured on sky: a collOffset ca acts as +CA and ce as +IE.",
            f"- Revised terms without rotator terms (science-visit weighted): "
            f"ΔIA {t4.delta.IA:+.2f}, ΔIE {t4.delta.IE:+.2f}, ΔCA {t4.delta.CA:+.2f}, "
            f"ΔTF {t4.delta.TF:+.2f} arcsec; AN, AW unchanged. New model: IA {t4.new.IA:+.2f}, "
            f"IE {t4.new.IE:+.2f}, CA {t4.new.CA:+.2f}, AN {t4.new.AN:+.2f}, AW {t4.new.AW:+.2f}, "
            f"TF {t4.new.TF:+.2f} arcsec.",
            f"- These leave {cfg4['wrms_after']['ca']:.1f} arcsec rms in ca and "
            f"{cfg4['wrms_after']['ce']:.1f} arcsec rms in ce (from "
            f"{cfg4['wrms_before']['ca']:.1f} and {cfg4['wrms_before']['ce']:.1f}): the "
            "rotator-dependent part. Terms in the rotator angle would leave about 0.5 arcsec "
            "rms; MTPtg already passes the rotator angle to the model as auxiliary reading 1.",
            "Contents: 2 background and method; 3-5 the pointing change; 6-7 what MTAOS sent "
            "under v23; 8-9 the signs; 10-11 revised terms and what is left; 12 rotator terms, "
            "caveats, provenance.",
        ])

        # 2. Background and method.
        text_page(pdf, "Background and method", [
            "The LUT. The MTHexapod CSCs add a compensation offset to each commanded position: "
            "a polynomial in El and Rot per axis (x, y, z, u, v, w). v23 is ts_config_mttcs "
            "v0.24.2. v24 (visit_pairs_lut v23post-cells-extrap140) adds a ΔLUT fit to "
            "science-visit pairs, so that the AOS Trim needed after a slew is smaller. Only the "
            "elevation-rotation coefficients change. Hexapod DOF here: M2 and Camera dz, dx, dy "
            "[µm], Rx, Ry [deg]. The Camera hexapod DOF are applied in the Optical Coordinate "
            "System (OCS), not rotated with the camera (as ts_ofc does).",
            "Closed-loop pointing today. After each AOS correction, MTAOS (ts_mtaos v0.32.0) "
            "sends MTPtg (ts_pointing_common v3.5.0) the command collOffset (ca, ce) = "
            "20 arcsec/mm x M^T Trim, with M the 50x2 pointing_correction_matrix of "
            "ts_config_mttcs MTAOS/v14/_init.yaml (only M2 and Camera dx, dy, Rx, Ry enter). "
            "Its signs were set on sky on 2026-06-01. It has run since 2026-05-21. In the EFD, "
            "collOffset equals 20 x M^T Trim exactly for 26,796 science visits.",
            "Why the model must change. Write the boresight pointing error as "
            "M (LUT + Trim + s) + P0, with s the unmodelled flexure and P0 the mount terms. "
            "MTPtg corrects TPOINT(Az, El) + M Trim. What is left, M (LUT + s) + P0 - TPOINT, "
            "does not depend on the Trim. So a LUT change of ΔLUT changes it by M ΔLUT, and "
            "the TPOINT model must supply the collOffset that would correct M ΔLUT.",
            "Batoid. The ΔLUT is evaluated on El 25-80 deg (5 deg steps) x Rot -80 to +80 deg "
            "(10 deg steps), converted to hardware DOF d, and traced through batoid "
            "(LSST_r, 622 nm) at rotator angle 0. The hardware-to-batoid convention is that of "
            "the stored AOS sensitivity matrix: batoid DOF = -d, with dy and Ry negated again. "
            "Image positions are ray-bundle centroids on the detector on a 3x3 field grid "
            "(0, +-1 deg). The boresight shift times 20 arcsec/mm is the collOffset (ca, ce) "
            "MTAOS would send for that DOF change.",
            "Check of the convention. With it, batoid's boresight shift per DOF matches the "
            "deployed M in all 8 rows MTAOS uses, in sign, and in size within 0.1 % (M2, "
            "Camera translations) and 0.9 % (Camera Rx, Ry). Batoid and M then give the same "
            "pointing for the ΔLUT within 0.02 arcsec everywhere (next page).",
        ])

        # 3. Sign check against the deployed matrix.
        c = sens.dropna(subset=["mtaos_dx"]).set_index("dof")
        coll = [1, 2, 3, 4, 6, 7, 8, 9]
        names = ["M2 dx", "M2 dy", "M2 Rx", "M2 Ry", "Cam dx", "Cam dy", "Cam Rx", "Cam Ry"]
        fig, axes = plt.subplots(1, 2, figsize=(W, H * 0.7))
        scale = np.where(np.isin(coll, [3, 4, 8, 9]), 1e-4, 1.0)
        for ax, comp, lab in ((axes[0], "x", "x, giving ca"), (axes[1], "y", "y, giving ce")):
            xs = np.arange(len(coll))
            ax.bar(xs - 0.2, c.loc[coll, f"d{comp}"] * scale, 0.4, color="#2a6fdb",
                   label="batoid, stored-S convention")
            ax.bar(xs + 0.2, c.loc[coll, f"mtaos_d{comp}"] * scale, 0.4, color="#e8833a",
                   label="MTAOS pointing_correction_matrix (deployed)")
            ax.axhline(0, color="0.5", lw=0.8)
            ax.set_xticks(xs, names, rotation=45)
            ax.set_ylabel("boresight image shift [µm per µm; 1e4 µm per deg for Rx, Ry]")
            ax.set_title(f"Boresight image shift in {lab}, per unit hardware DOF")
            ax.legend(fontsize=8)
        fig.suptitle("Page 3. Batoid against the deployed MTAOS matrix", fontsize=13)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 4. Pointing maps.
        vmax = np.nanpercentile(np.abs(s[["ca", "ce"]].to_numpy()), 99.5)
        fig, axes = plt.subplots(2, 3, figsize=(W * 1.4, H))
        for row, comp in enumerate(("ca", "ce")):
            for ax, (col, who) in zip(axes[row], ((comp, "both hexapods"),
                                                  (f"{comp}_m2", "M2 hexapod only"),
                                                  (f"{comp}_cam", "Camera hexapod only"))):
                heat(ax, s, col, vmax, f"{comp} [arcsec]")
                ax.set_title(f"{comp} [arcsec]: {who}")
        fig.suptitle("Page 4. Pointing change v23 -> v24 as the correcting collOffset "
                     "(ca cross-elevation, ce elevation), batoid", fontsize=13)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 5. Versus rotator angle.
        fig, axes = plt.subplots(1, 2, figsize=(W * 1.3, H * 0.65), sharey=True)
        els = np.sort(s.el.unique())
        cm = plt.get_cmap("viridis")
        for ax, comp in zip(axes, ("ca", "ce")):
            for k, e in enumerate(els):
                tt = s[s.el == e].sort_values("rot")
                ax.plot(tt.rot, tt[comp], color=cm(k / (len(els) - 1)), lw=2, label=f"{e:.0f}")
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_xlabel("camera rotator angle [deg]")
            ax.set_ylabel(f"{comp} [arcsec]")
            ax.set_title(f"{comp} [arcsec] vs rotator angle, one line per elevation")
        axes[1].legend(title="elevation [deg]", fontsize=8, ncol=2)
        fig.suptitle("Page 5. The change is mostly in the rotator angle", fontsize=13)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 6-7. What MTAOS sent under v23.
        b = binned
        lines = []
        for comp in ("ca", "ce"):
            off = np.median(b[f"{comp}_trim"] - b[comp])
            r = b[f"{comp}_trim"] - b[comp] - off
            pr = np.corrcoef(b[comp], b[f"{comp}_trim"])[0, 1]
            lines.append(f"{comp}: constant {off:+.1f} arcsec, residual nMAD {nmad(r):.1f} arcsec, "
                         f"Pearson r {pr:+.2f} (n = {len(b)} cells)")
        text_page(pdf, "What MTAOS sent under v23", [
            "Under v23 the Trim carried, on average, what v24 puts into the LUT, and MTAOS sent "
            "its pointing as collOffset. Binned in (El, Rot), the median collOffset of science "
            "visits on the v23 LUT (2026-06-01 to 2026-12-16, 26,797 visits, cells with >= 30 "
            "visits) is compared with the ΔLUT pointing.",
            "- " + lines[0] + ". The rotator pattern is the same, somewhat smaller in the Trim.",
            "- " + lines[1] + ". The +72 arcsec constant is the Camera dy Trim (about -3.5 mm), "
            "which v24 leaves alone (ΔLUT is zero at El 70, Rot 0 deg). The Trim carries the rest "
            "of ce in Camera dy and M2 dy, Rx, which are nearly degenerate in the wavefront but "
            "not in pointing, so the ΔLUT ce need not match it.",
            "This does not change what the model needs: by page 2 the TPOINT change is M ΔLUT "
            "whatever the Trim does. It does say that after v24 the collOffsets MTAOS sends will "
            "shrink in ca by about the ΔLUT pattern.",
        ])
        fig, axes = plt.subplots(2, 2, figsize=(W * 1.2, H))
        for row, comp in enumerate(("ca", "ce")):
            off = np.median(b[f"{comp}_trim"] - b[comp])
            for ax, (val, lab) in zip(axes[row], ((b[comp], "ΔLUT pointing (batoid)"),
                                                  (b[f"{comp}_trim"] - off,
                                                   f"median collOffset under v23, less {off:+.1f}"))):
                heat(ax, b.assign(v=val), "v", vmax, f"{comp} [arcsec]")
                ax.set_title(f"{comp} [arcsec]: {lab}")
        fig.suptitle("Page 7. ΔLUT pointing vs the collOffset MTAOS sent under v23",
                     fontsize=13)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 8-9. Signs.
        clean = steps[steps.clean & (steps.kind == "collOffset")]
        g_a = (clean.step_az_cosE / clean.d1).median()
        g_e = (clean.step_el / clean.d2).median()
        text_page(pdf, "Signs: how collOffset relates to the TPOINT terms", [
            "In ts_pointing_common, collOffset (num = 0) sets uca, uce [arcsec]; the fast loop "
            "passes ga = uca + hca + gca and gb = uce + hce + gce (h: handset, g: guider) to "
            "tcsTrack. The manual (section 8) says corrections are subtracted from the desired "
            "position before commanding the mount, ΔA cos E is the cross-elevation correction "
            "and ΔE is positive up. Two on-sky measurements fix the rest.",
            f"- collOffset steps while tracking (TMA demand position, quadratic plus a step "
            f"fit over +-15 s): demand step per unit Δca {g_a:+.3f} in Az cos E, per unit Δce "
            f"{g_e:+.3f} in El (dimensionless), n = {len(clean)} clean steps of 250 (the rest "
            "fall in slews). Example on page 9.",
            "- MTPtg.mountStatus: encoder Az, El minus the observed place (astropy, with "
            "refraction) of the RA, Dec that TCSpk derives from the encoders through the "
            "inverse model, i.e. the model plus the collimation offsets. 442 tracking samples, "
            "2026-12-15 to 17. Fit with the term shapes; prediction is mount offset = "
            "-(TPOINT correction) with ΔA in the increasing-azimuth sense:",
            "Model in force (loaded 2026-06-12 00:52 UTC; the 2026-02-17 fit): IA -4.62, "
            "IE -171.13, CA +41.26, AN +2.40, AW +31.13, TF -46.13 arcsec. TF and the IE constant "
            "are degenerate here with the free refraction term (cot E) and unrecorded handset "
            "and guider offsets; the azimuth-dependent terms and CA are clean.",
            "Result: ca acts as +CA and ce as +IE. From the TPOINT formulas, term changes act as "
            "ca = ΔCA + ΔIA cos E + ΔNPAE sin E and ce = ΔIE - ΔTF cos E.",
        ], mono=(
            "  term (shape)                 fitted    predicted   [arcsec]\n"
            "  cross-el  CA (1)             +40.05     +41.26\n"
            "            AW (cos A sin E)   +29.09     +31.13\n"
            "            AN (sin A sin E)    +0.31      +2.40\n"
            "  elevation -IE (1)           +184.82    +171.13\n"
            "            -AW (sin A)        -26.62     -31.13\n"
            "            AN (cos A)          +4.82      +2.40\n"
            "            ce gain             -1.10      -1.00   (dimensionless)\n"
            "  residual nMAD: 7.97 cross-el, 5.71 elevation"))

        el, az = fetch_step(STEP_EVENT)
        te, ye, se = detrend(el, STEP_EVENT)
        ta, ya, sa = detrend(az, STEP_EVENT)
        ev = clean.iloc[(clean.time.str.startswith(STEP_EVENT[:19].replace("T", " "))).argmax()]
        cos_e = np.cos(np.deg2rad(el.demandPosition.mean()))
        fig, axes = plt.subplots(1, 3, figsize=(W * 1.4, H * 0.6))
        axes[0].plot(ta, ya * cos_e, ".", ms=3, color="#2a6fdb", label="Az cos E")
        axes[0].plot(te, ye, ".", ms=3, color="#e8833a", label="El")
        axes[0].axvline(0, color="0.5", lw=0.8)
        axes[0].set_xlabel(f"time from collOffset at {STEP_EVENT[:19]} UTC [s]")
        axes[0].set_ylabel("TMA demand less quadratic trend [arcsec]")
        axes[0].set_title(f"Δca {ev.d1:+.2f}, Δce {ev.d2:+.2f} arcsec: steps "
                          f"{sa * cos_e:+.2f}, {se:+.2f}", fontsize=10)
        axes[0].legend(fontsize=8)
        ok = ((np.abs(ms.dS - ms.dS.median()) < 5 * nmad(ms.dS))
              & (np.abs(ms.dE - ms.dE.median()) < 5 * nmad(ms.dE)))
        m = ms[ok]
        E, A = np.deg2rad(m.mountEl), np.deg2rad(m.a_obs)
        az_terms = (MODEL["CA"] + MODEL["IA"] * np.cos(E) + MODEL["AN"] * np.sin(A) * np.sin(E)
                    + MODEL["AW"] * np.cos(A) * np.sin(E))
        for sgn, colr, lab in ((+1, "#2a6fdb", "ca = +CA (adopted)"),
                               (-1, "#b0b0b0", "ca = -CA (azimuth terms reversed)")):
            pred = sgn * az_terms + m.ca
            pred = pred + np.median(m.dS - pred)
            axes[1].plot(pred, m.dS, ".", ms=3, color=colr,
                         label=f"{lab}: nMAD {nmad(m.dS - pred):.1f} arcsec")
        el_terms = (-MODEL["IE"] + MODEL["TF"] * np.cos(E) + MODEL["AN"] * np.cos(A)
                    - MODEL["AW"] * np.sin(A))
        for sgn, colr, lab in ((+1, "#e8833a", "ce = +IE (adopted)"),
                               (-1, "#b0b0b0", "ce = -IE")):
            pred = el_terms - sgn * m.ce
            X = np.column_stack([np.ones(len(m)), 1 / np.tan(E)])
            k, *_ = np.linalg.lstsq(X, m.dE - pred, rcond=None)
            pred = pred + X @ k
            axes[2].plot(pred, m.dE, ".", ms=3, color=colr,
                         label=f"{lab}: nMAD {nmad(m.dE - pred):.1f} arcsec")
        for ax, comp in ((axes[1], "cross-elevation dS = dA cos E"), (axes[2], "elevation dE")):
            lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), max(ax.get_xlim()[1], ax.get_ylim()[1])]
            ax.plot(lim, lim, color="0.4", lw=0.8)
            ax.set_xlabel("predicted from the loaded model + collOffset [arcsec]")
            ax.set_ylabel("measured: encoder - observed place [arcsec]")
            ax.set_title(f"mountStatus, {comp}", fontsize=10)
            ax.legend(fontsize=7.5, loc="upper left")
        axes[2].text(0.98, 0.02, "free constant and refraction (cot E) term", fontsize=7.5,
                     transform=axes[2].transAxes, ha="right")
        axes[1].text(0.98, 0.02, "free constant", fontsize=7.5, transform=axes[1].transAxes,
                     ha="right")
        fig.suptitle("Page 9. Sign measurements: a collOffset step (left); the loaded model "
                     "against mountStatus (middle, right)", fontsize=13)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 10-11. Revised terms.
        tab = ["  variant            weight    ΔIA      ΔIE      ΔCA     ΔNPAE    ΔTF    "
               " rms ca  rms ce   (arcsec)",
               "                                                                       "
               " before -> after"]
        for v in PMD_VARIANTS:
            d = terms[v].set_index("term").delta
            cf = pman[v]
            tab.append(f"  {v:18s} {cf['weight']:8s} {d.IA:+7.2f}  {d.IE:+7.2f}  {d.CA:+7.2f}  "
                       f"{d.get('NPAE', 0.0):+7.2f}  {d.TF:+7.2f}   "
                       f"{cf['wrms_before']['ca']:4.1f}->{cf['wrms_after']['ca']:4.1f}  "
                       f"{cf['wrms_before']['ce']:4.1f}->{cf['wrms_after']['ce']:4.1f}")
        tab += ["", "  Candidate model file (v24-el4-visits, pointing_model.mod):", ""]
        cap, *rest = model_file.strip().split("\n")
        tab += ["    " + ln for ln in textwrap.wrap(cap, 95)] + ["    " + ln for ln in rest]
        text_page(pdf, "Revised TPOINT terms, no rotator terms", [
            "Product pointing_model_delta (build 20261217) fits the ΔLUT collOffset grid with "
            "the term shapes above, by weighted least squares (the ΔLUT is a model, not data). "
            "Weights: science visits per (El +-2.5 deg, Rot +-5 deg) cell on the v23 LUT, "
            "2026-06-01 to 2026-12-16, or uniform on the grid. AN and AW do not change: the "
            "ΔLUT has no azimuth dependence.",
            "The weighting matters, because the rotator-dependent part, which these terms "
            "cannot fit, is left in: ΔIA and ΔTF change by 20-30 % between visit and uniform "
            "weights, ΔCA and ΔIE by 2-5 arcsec (the constants are also what an IA/IE refit "
            "resets). NPAE adds nothing. Adopted: v24-el4-visits, weighted as the survey "
            "observes.",
        ], mono="\n".join(tab))

        fig, axes = plt.subplots(1, 3, figsize=(W * 1.4, H * 0.62))
        heat(axes[0], resid, "ca_resid", vmax, "ca [arcsec]")
        axes[0].set_title("ca [arcsec] left after the v24-el4-visits terms")
        heat(axes[1], resid, "ce_resid", vmax, "ce [arcsec]")
        axes[1].set_title("ce [arcsec] left after the v24-el4-visits terms")
        heat(axes[2], resid, "weight", resid.weight.max(), "science visits per cell",
             cmap="viridis", vmin=0)
        axes[2].set_title("Fit weight: science visits per cell")
        fig.suptitle("Page 11. What the elevation-only terms leave: the rotator-dependent part",
                     fontsize=13)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # 12. Rotator terms, caveats, provenance.
        rot = elfit[(elfit.terms == "rot2") & (elfit.weight == "visits")].iloc[0]
        text_page(pdf, "Rotator terms, caveats and provenance", [
            "Rotator terms. ts_pointing_common fast_process.cpp passes the rotator angle [deg] to "
            "tcsPup as auxiliary reading 1 (aux[0]), so TPOINT auxiliary-reading terms can carry "
            "it. Shapes (1, cos E) x (1, sin R, cos R, sin 2R, cos 2R) fit the ΔLUT to "
            f"{rot.ca_rms_after:.1f} arcsec rms in ca and {rot.ce_rms_after:.1f} in ce "
            f"(visit-weighted; max {rot.ca_maxabs_after:.1f} and {rot.ce_maxabs_after:.1f}). "
            "Not yet written as TPOINT terms. An alternative with no model change: MTAOS sends "
            "collOffset from Trim + (LUT - LUT_v23) instead of the Trim alone.",
            "- The pointing change assumes M (the deployed matrix, equal to batoid here) is "
            "right. Its signs were set on sky; its sizes come from the optical model.",
            "- The step gains rest on 3 clean steps. The mountStatus fit agrees in sign with "
            "CA, AW and AN in both axes and the ce gain; IA (+1.03 fitted, -4.62 loaded, arcsec) "
            "and TF are degenerate with the constants and refraction there. Its ca gain (+0.48) "
            "is degenerate with the CA constant over three nights and is not used.",
            "- The ΔLUT is zero at El 70, Rot 0 deg. Any constant the LUT change implies "
            "elsewhere is in ΔCA and ΔIE, which nightly IA/IE fits reset.",
            "- The model in force is the 2026-02-17 fit. A 2026-06-11 IA/IE refit was loaded "
            "for 3 hours and reverted.",
            "Provenance. Products: lut_astrometry v24-cells-extrap140@20261217, "
            "pointing_model_delta v24-el4-visits / v24-el4-uniform / v24-el5-visits@20261217 "
            "(rubinwork/products/). Study code: astrometry/lut_v24_pointing/code/ "
            "(colloffset_check.py, sign_calibration.py, sign_from_mountstatus.py, "
            "el_only_fit.py, this report pointing_report.py) and "
            "astrometry/lut_v24_astrometry/code/. Inputs: ts_config_mttcs v0.24.2 (LUT), v0.24.4 "
            "(MTAOS matrix); value_added; ConsDB; EFD (MTPtg, MTMount).",
        ])

    run.write()
    print(f"wrote {run.path / 'lut_v24_pointing_model.pdf'}")


if __name__ == "__main__":
    main()
