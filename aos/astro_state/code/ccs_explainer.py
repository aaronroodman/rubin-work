"""Plan 3e: a step-by-step explanation of the camera-fixed corner term c = median CCS offset.

Rebuilds, from the products, what ``visit_pairs_lut v23post-cells-10_10pt-az-ccs-med`` does
and plots each step:

1. the corner deviation (total − Batoid) of the sample visits, in OCS and in CCS;
2. why a constant fixed to the camera gives a rotator-dependent OCS wavefront, and the
   measured median OCS deviation per rotator-angle bin against R(θ)c + d;
3. c, the per-corner median of the CCS deviation, and its values;
4. the correction R(θ)c against the rotator curves of the pair differences;
5. the change in the recovered hexapod need per rotator angle, before and after;
6. the deck camera ΔLUT page, before and after;
7. what it does not do.

Writes ``ccs_explainer.pdf``. Run from the repository root::

    python aos/astro_state/code/ccs_explainer.py
"""
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pattern_frame as PF  # noqa: E402

from rubinwork import joint_state as JS, visit_pairs as VP  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import catalog, cwfs_science, visit_pairs_lut as vpl  # noqa: E402
from rubinwork.products.visit_pairs_lut import reader as vr  # noqa: E402
from rubinwork.products.visit_pairs_lut.builders import build as B  # noqa: E402

BASE = "v23post-cells-10_10pt-az"
MED = BASE + "-ccs-med"
OUT = Path(__file__).resolve().parents[1] / "output"
RAFTS = VP.RAFTS
SHOW = (5, 6, 7, 8)
BINS = np.arange(-80.0, 80.1, 10.0)


def text_page(pdf, title, body):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.92, title, fontsize=17, va="top", weight="bold")
    y = 0.84
    for para in body:
        for line in textwrap.wrap(para, 105) or [""]:
            fig.text(0.06, y, line, fontsize=11.5, va="top")
            y -= 0.032
        y -= 0.018
    pdf.savefig(fig)
    plt.close(fig)


def deck_page(pdf_path, label_start):
    """Render the deck page 'Camera Hexapod DOF vs. Elevation, 0 at (70, 0)' of a variant."""
    import fitz
    d = fitz.open(pdf_path)
    for i in range(len(d)):
        t = d[i].get_text()
        if "Camera Hexapod DOF vs. Elevation, 0 at (70, 0)" in t and label_start in t and "LUT v24" not in t[:300]:
            pix = d[i].get_pixmap(dpi=110)
            return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    return None


def main():
    vc = vr.variant_config(MED)
    zk = list(vc["zk_noll"])
    pairs_idx = JS.spin_pairs(zk)
    # The builder's sample: science visits with a pointing datum and a full corner deviation.
    sci = B.science_visits(vc["day_obs"], pointing=True)
    pointing, _, _ = B.pointing_datum(sci, vc["pointing"])
    sci = sci[sci.visit_id.isin(pointing.index)]
    ccd = cwfs_science.load_table("ccd_visits", vc["cwfs_variant"])
    z = VP.corner_deviation(ccd, sci.visit_id.to_numpy(), zk_noll=zk)
    theta_all = ccd[ccd.visit.isin(z.index)].groupby("visit").rot_tel_pos.median()
    z = z[z.index.isin(theta_all.index) & z.index.isin(pointing.index)]
    th = theta_all.reindex(z.index).to_numpy(float)
    Z = z.to_numpy(float)
    c = JS.corner_ccs_median(Z, th, zk)
    man = json.load(open(catalog.path("visit_pairs_lut", MED) / "manifest.json"))["config"]["corner_ccs_result"]
    c_build = np.array([man["c_um"][r][f"z{zk[i]}"][0] for r in RAFTS for ia, ib, _m in pairs_idx for i in (ia, ib)])
    # CCS deviation per visit, spin pairs only.
    blk = JS._rotation_blocks(zk, th)
    Zc = Z.copy()
    nz = len(zk)
    for k in range(4):
        for p, (ia, ib, _m) in enumerate(pairs_idx):
            o = Z[:, [k * nz + ia, k * nz + ib]]
            Zc[:, [k * nz + ia, k * nz + ib]] = np.einsum("nji,nj->ni", blk[:, p], o)
    Rc = JS.corner_ccs_rotate(c, th, zk)                     # R(θ)c per visit, OCS
    d_ocs = np.median(Z - Rc, axis=0)                          # the OCS-fixed remainder
    ci = {f"z{j}_{r}": i for i, (r, j) in enumerate([(r, j) for r in RAFTS for j in zk])}

    run = study_run("aos/astro_state", "ccs_explainer")
    pdf_path = run.path / "ccs_explainer.pdf"
    with PdfPages(pdf_path) as pdf:
        text_page(pdf, "The camera-fixed corner term: c = median CCS offset", [
            "What this is. The corner wavefront sensors (CWFS) measure a wavefront that changes with the camera "
            "rotator angle in a way no hexapod motion reproduces. It biased the 10/10 + pointing LUT: M2 dz and Cam dz "
            "traded about ±190 µm against each other from rotator angle 0 to ±70 deg. The fix tested here: each corner "
            "carries a constant wavefront offset that is fixed to the camera, and that offset is subtracted before the "
            "state is recovered.",
            "In one sentence: for each corner and each astigmatism, coma, trefoil ... Zernike pair, take every visit's "
            "measured corner deviation, rotate it into the camera frame (CCS), take the median over all visits, and "
            "call that c. Then, for every visit, rotate c back to the telescope frame (OCS) at that visit's rotator "
            "angle and subtract it from the measured deviation. Nothing is fitted.",
            f"Sample. The visits of visit_pairs_lut {MED}: science visits 20260420-20261219 with a pointing datum "
            f"and all four corners measured, n = {len(z)} visits. Corner deviation = measured corner Zernikes minus "
            "the Batoid design intrinsic, OCS, µm of wavefront (cwfs_science d14-sparse_ext20261219).",
            "Result. The dz trade drops from M2 dz −194 / Cam dz +185 µm to −8 / +9 µm in rotator pairs, and from "
            "−227 / +206 to −43 / +32 µm in elevation pairs. The Cam dz rotator-cell floor drops from 3.15 to "
            "1.02 µm/deg. The M2 rotator split of deck slide 36 is unchanged.",
            "Frames. OCS: Observatory Coordinate System, fixed to the telescope. CCS: Camera Coordinate System, "
            "turning with the camera rotator. A Zernike pair of azimuthal order m (astigmatism m = 2, coma m = 1, "
            "trefoil m = 3 ...) rotates by m × (rotator angle) between the two frames; Z4, Z11 and Z22 (m = 0) do "
            "not rotate.",
            f"Check: the c computed here equals the c stored in the build to {np.abs(c - c_build).max():.1e} µm."])

        # Step 1.
        text_page(pdf, "Step 1: the corner data, in the telescope frame and in the camera frame", [
            "Each visit gives, for each of the 4 corners, 15 Zernike coefficients of the wavefront minus the design "
            "intrinsic. The next page shows the astigmatism pair (Z5, Z6) and the coma pair (Z7, Z8) of every visit, "
            "as 2-D histograms, once as measured in OCS and once rotated into CCS with the visit's rotator angle.",
            "What to look for. Every corner sits away from zero: a steady astigmatism of 0.3-0.4 µm and coma of "
            "0.1-0.4 µm that the design intrinsic does not predict. The red cross is the CCS median, which becomes c.",
            "What this page cannot show. In principle a camera-fixed offset clusters in CCS and smears in OCS. Here "
            "the visit-to-visit scatter (the optical state changes from visit to visit, the AOS loop corrects it, the "
            "measurement has noise) is 0.1-0.3 µm, as large as the offsets, so the clouds are about equally wide in both "
            "frames: the panel titles give the spread, nMAD of the distance from the median, and the astigmatism is "
            "even a little wider in CCS at R04 and R44 (0.29 and 0.27 µm against 0.21 µm), while the coma is a "
            "little tighter in CCS. The frame test is done with the rotator dependence instead: step 2 on the "
            "visits, step 4 on the pairs."])
        fig, axs = plt.subplots(4, 4, figsize=(11, 8.5))
        for prow, (ja, jb) in enumerate(((5, 6), (7, 8))):
            for f, (frame, A) in enumerate((("OCS", Z), ("CCS", Zc))):
                row = prow * 2 + f
                for k, r in enumerate(RAFTS):
                    x, y = A[:, ci[f"z{ja}_{r}"]], A[:, ci[f"z{jb}_{r}"]]
                    lim = np.nanpercentile(np.r_[Z[:, ci[f"z{ja}_{r}"]], Z[:, ci[f"z{jb}_{r}"]],
                                                 Zc[:, ci[f"z{ja}_{r}"]], Zc[:, ci[f"z{jb}_{r}"]]], [1, 99])
                    ax = axs[row, k]
                    ax.hexbin(x, y, gridsize=40, extent=(lim[0], lim[1], lim[0], lim[1]), bins="log", cmap="viridis")
                    mx, my = np.median(x), np.median(y)
                    spread = nmad(np.hypot(x - mx, y - my))
                    if frame == "CCS":
                        ax.plot(mx, my, "r+", ms=12, mew=2)
                    ax.set_title(f"{r} {frame} Z{ja}/Z{jb}: nMAD {spread:.3f} µm", fontsize=8)
                    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
                    ax.tick_params(labelsize=6)
                    if k == 0:
                        ax.set_ylabel(f"Z{jb} [µm]", fontsize=8)
                    ax.set_xlabel(f"Z{ja} [µm]", fontsize=7)
        fig.suptitle("Corner deviation (total − Batoid) per visit: Z5 vs Z6 and Z7 vs Z8, OCS and CCS "
                     f"(n = {len(z)} visits; red +: CCS median = c)", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Step 2.
        text_page(pdf, "Step 2: a camera-fixed constant looks like a rotator-dependent wavefront in OCS", [
            "The state recovery works in OCS, because the sensitivity matrix is fixed to the telescope. A constant "
            "offset c fixed to the camera appears in OCS rotated by the rotator angle θ: an astigmatism pair turns by "
            "2θ, a coma pair by θ. So in OCS its two components trace sine and cosine curves as the rotator turns, "
            "even though nothing in the camera changed.",
            "The next page tests this directly on the visits. Points: the median measured OCS deviation in each "
            "10 deg bin of rotator angle, for Z5-Z8 at each corner. Line: R(θ)c + d, where R(θ)c is the camera-fixed "
            "offset rotated to OCS and d is one constant per term, the median of what is left (anything fixed to the "
            "telescope, such as the average misalignment). There is no fit: c comes from step 3, d is a median.",
            "What it shows. The line follows the points closely for R00 Z6, R40 Z6 and R04 Z7 and Z8; roughly for "
            "R00 Z5 and Z7, R40 Z7 and Z8, and R44 Z5 and Z7; poorly for R04 Z5 and Z6, R00 Z8 and the ends of "
            "R40 Z5. So a camera-fixed offset is a large part of the rotator dependence of these single visits, "
            "not all of it.",
            "Why exact agreement is not expected here. These are single visits, not pairs: each also carries the "
            "optical state the AOS loop left at that rotator angle (the summit Trim turns with the rotator, Cam dx "
            "about +1000 sin θ µm), elevation and time. The pairs remove most of that, which is why step 4 is the "
            "cleaner test."])
        fig, axs = plt.subplots(4, 4, figsize=(11, 8.5), sharex=True)
        centers = 0.5 * (BINS[1:] + BINS[:-1])
        tline = np.linspace(-80, 80, 161)
        Rline = JS.corner_ccs_rotate(c, tline, zk)
        for ri, j in enumerate(SHOW):
            for k, r in enumerate(RAFTS):
                i = ci[f"z{j}_{r}"]
                med = [np.median(Z[(th >= a) & (th < b), i]) if np.sum((th >= a) & (th < b)) > 50 else np.nan
                       for a, b in zip(BINS[:-1], BINS[1:])]
                ax = axs[ri, k]
                ax.plot(centers, med, "ko", ms=4, label="measured median per bin")
                ax.plot(tline, Rline[:, i] + d_ocs[i], color="tab:red", label="R(θ)c + d")
                ax.axhline(d_ocs[i], color="0.6", lw=0.7, ls=":", label="d alone")
                if ri == 0:
                    ax.set_title(r)
                if k == 0:
                    ax.set_ylabel(f"Z{j} OCS [µm]")
                if ri == 3:
                    ax.set_xlabel("camera rotator angle [deg]")
        axs[0, 0].legend(fontsize=6)
        fig.suptitle("Median OCS corner deviation per 10 deg rotator bin, against a camera-fixed offset rotated to OCS",
                     fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Step 3.
        rows = []
        for k, r in enumerate(RAFTS):
            for p, (ia, ib, m) in enumerate(pairs_idx):
                i = (k * len(pairs_idx) + p) * 2
                rows.append((r, f"Z{zk[ia]}/Z{zk[ib]}", m, c[i], c[i + 1], np.hypot(c[i], c[i + 1])))
        text_page(pdf, "Step 3: computing c", [
            "For each corner and each Zernike pair with m > 0 (Z5/Z6, Z7/Z8, Z9/Z10, Z14/Z15, Z20/Z21, Z27/Z28), "
            "every visit's OCS pair is rotated into CCS with that visit's rotator angle (the same rotation as "
            "rubinwork.common.frames.ccs_to_ocs_zk, checked against the cwfs_science OCS and CCS columns to "
            "0.001-0.003 µm). c is the median over the visits, one number per coefficient: 4 corners × 6 pairs × 2 "
            "= 48 numbers (rubinwork.joint_state.corner_ccs_median).",
            "The median rather than a fit: an earlier version fitted c to the pair differences with the state "
            "eliminated (variants -ccs and -ccs-nopt). That fit is degenerate: a constant camera-fixed coma "
            "rotating in OCS looks almost exactly like a camera decenter turning with the rotator, so the fit traded "
            "the two and returned coma of 1.0-1.3 µm, larger than any measured offset. The median uses the absolute "
            "level, which the pairs cannot see, and has no such freedom.",
            "The next page lists c. The astigmatism (0.29-0.39 µm) and coma (0.12-0.38 µm) are the steady offsets "
            "seen in step 1; the higher pairs are 0.01-0.05 µm."])
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.06, 0.93, "c: the camera-fixed corner offset, median CCS deviation [µm of wavefront]",
                 fontsize=14, va="top")
        hdr = f"{'corner':<8}{'pair':<10}{'m':>3}{'c_a [µm]':>12}{'c_b [µm]':>12}{'amplitude [µm]':>17}"
        lines = [hdr, "-" * len(hdr)] + [f"{r:<8}{pn:<10}{m:>3}{a:>+12.3f}{b:>+12.3f}{amp:>17.3f}"
                                         for r, pn, m, a, b, amp in rows]
        fig.text(0.06, 0.86, "\n".join(lines), fontsize=8.5, va="top", family="monospace")
        fig.text(0.55, 0.86, "c_a, c_b: the lower and higher Noll coefficient of the pair, CCS.\n"
                             "amplitude: sqrt(c_a² + c_b²).\nm: azimuthal order; the pair rotates by m θ.\n\n"
                             f"Visits: {len(z)}.",
                 fontsize=10, va="top")
        pdf.savefig(fig)
        plt.close(fig)

        # Step 4.
        curves = np.load(OUT / "20261226_pattern_frame" / "curves.npz")
        FO, EO = curves["F_OCS"], curves["E_OCS"]
        ccols = [str(x) for x in curves["cols"]]
        Fc = (JS.corner_ccs_rotate(c, PF.KNOTS, zk) - JS.corner_ccs_rotate(c, [0.0], zk)).T
        left = np.sum(((FO - Fc)[:, PF.FREE] / EO[:, PF.FREE]) ** 2) / np.sum((FO[:, PF.FREE] / EO[:, PF.FREE]) ** 2)
        text_page(pdf, "Step 4: the correction, against the rotator dependence the pairs see", [
            "The LUT is fitted from visit pairs: two visits a few minutes apart, at nearly the same elevation and "
            "different rotator angles (rotator pairs), or the reverse (elevation pairs). What matters for a pair is "
            "the change of the corner wavefront between its two visits.",
            "Points on the next page: the measured change of the OCS corner deviation with rotator angle, fitted "
            "from the 48,440 rotator pairs (pattern_frame.py: a curve with knots every 10 deg, zero at 0 deg). "
            "Red line: the change the camera-fixed offset alone predicts, R(θ)c − R(0)c. Nothing is fitted.",
            f"Subtracting R(θ)c from every visit leaves {left:.2f} of the curves' chi2 (dimensionless; chi2 after over "
            "chi2 before, with the curves' Huber errors). A hexapod state alone, by comparison, could only reduce it "
            "to 0.65. What is left after subtracting R(θ)c is for the state recovery to explain."])
        fig, axs = plt.subplots(4, 4, figsize=(11, 8.5), sharex=True, sharey="row")
        for ri, j in enumerate(SHOW):
            for k, r in enumerate(RAFTS):
                i = ccols.index(f"z{j}_{r}")
                ax = axs[ri, k]
                ax.errorbar(PF.KNOTS, FO[i], EO[i], fmt="o", ms=3, color="k", label="measured (rotator pairs)")
                ax.plot(PF.KNOTS, Fc[i], color="tab:red", lw=1.5, label="R(θ)c − R(0)c")
                ax.axhline(0, color="0.7", lw=0.5)
                if ri == 0:
                    ax.set_title(r)
                if k == 0:
                    ax.set_ylabel(f"Z{j} change [µm]")
                if ri == 3:
                    ax.set_xlabel("camera rotator angle [deg]")
        axs[0, 0].legend(fontsize=6)
        fig.suptitle("Change of the OCS corner deviation with rotator angle (zero at 0 deg): measured, and "
                     "the camera-fixed offset's prediction", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Step 5.
        need = {}
        for v in (BASE, MED):
            p = vpl.load_table("pairs", v)
            parts = []
            for e in ("1", "2"):
                t = p[[f"visit_id_{e}"] + [f"need_dof{k}_{e}" for k in range(10)]].copy()
                t.columns = ["visit_id"] + [f"need_dof{k}" for k in range(10)]
                parts.append(t)
            per = pd.concat(parts).drop_duplicates("visit_id").set_index("visit_id")
            q = p[p.kind == "rotator"].reset_index(drop=True)
            th1 = theta_all.reindex(q.visit_id_1).to_numpy()
            th2 = theta_all.reindex(q.visit_id_2).to_numpy()
            F, E = PF.curves(per[[f"need_dof{k}" for k in (0, 1, 2, 5, 6, 7)]], q, th1, th2)
            need[v] = (F, E)
        names = ["M2 dz", "M2 dx", "M2 dy", "Cam dz", "Cam dx", "Cam dy"]
        f0, f5 = need[BASE][0][0], need[BASE][0][3]
        g0, g5 = need[MED][0][0], need[MED][0][3]
        i70 = int(np.argmin(np.abs(PF.KNOTS - 70)))
        ends = "; ".join(f"{nm} {need[BASE][0][n][0]:+.0f} / {need[BASE][0][n][-1]:+.0f} -> "
                         f"{need[MED][0][n][0]:+.0f} / {need[MED][0][n][-1]:+.0f}"
                         for n, nm in enumerate(names))
        text_page(pdf, "Step 5: effect on the recovered hexapod state", [
            "Each visit's corner deviation, after subtracting R(θ)c, goes through the same 10/10 + pointing "
            "recovery as before. The next page shows how the recovered need (the hexapod DOF needed beyond the "
            "LUT, here Π(Trim) + dev) changes with rotator angle, fitted from the rotator pairs the same way as "
            "step 4, before (black) and after (red).",
            f"M2 dz and Cam dz: before, they move in opposite directions (at +70 deg M2 dz {f0[i70]:+.0f}, Cam dz "
            f"{f5[i70]:+.0f} µm), a despace the recovery used to absorb the rotating astigmatism and coma. After, "
            f"they stay within about ±60 µm (M2 dz {g0[i70]:+.0f}, Cam dz {g5[i70]:+.0f} µm at +70 deg).",
            "The decenters still follow the rotator, before and after. Change at rotator −80 / +80 deg, before -> "
            f"after [µm]: {ends}. M2 dy at the ends drops most; M2 dx and the camera decenters keep most of their "
            "rotator dependence. M2 following the rotator is unphysical, but in this LUT recipe it does not enter "
            "the LUT: the M2 terms come from the elevation cells only, and the rotator cells set the camera terms."])
        fig, axs = plt.subplots(2, 3, figsize=(11, 7.5), sharex=True)
        for n, ax in enumerate(axs.ravel()):
            for v, col, lab in ((BASE, "k", "before (10/10pt-az)"), (MED, "tab:red", "after (ccs median)")):
                F, E = need[v]
                ax.errorbar(PF.KNOTS, F[n], E[n], fmt="o-", ms=3, lw=1, color=col, label=lab)
            ax.axhline(0, color="0.7", lw=0.5)
            ax.set_title(f"{names[n]} need change")
            ax.set_ylabel("µm")
            ax.set_xlabel("camera rotator angle [deg]")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle("Change of the recovered hexapod need with rotator angle, from the rotator pairs (zero at 0 deg)",
                     fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Step 6.
        before = deck_page(OUT / "20261225_lut_10_10_az" / "lut_10_10_az.pdf", "10/10 + pointing, azimuth terms removed")
        after = deck_page(OUT / "20261228_lut_10_10_az_ccs_med" / "lut_10_10_az_ccs_med.pdf", "camera-fixed corner term")
        text_page(pdf, "Step 6: effect on the LUT fit", [
            "The pairs then go through the unchanged LUT procedure (v24 recipe): Huber slopes per elevation × rotator "
            "cell, chained into the DOF against elevation per rotator band, and fitted with the LUT polynomial.",
            "The next two pages are the deck's camera page (ΔLUT fit: Camera hexapod DOF against elevation, zero at "
            "El 70 deg, RotAng 0 deg), before and after. Before, the Cam dz points spread from about 0 to +250 µm "
            "across rotator bands and the LUT fit (lines) missed them, which is the inconsistency first seen on this "
            "page. After, they span about ±40 µm and the fit follows them. Cam dx and Cam dy keep their shape. "
            "The rotator-cell floor "
            "(the extra scatter per cell that brings chi2/dof to 1) drops for Cam dz from 3.15 to 1.02 µm/deg and for "
            "Cam dx from 2.83 to 2.44 µm/deg."])
        for img, lab in ((before, "before: 10/10 + pointing, azimuth removed"),
                         (after, "after: with the camera-fixed corner term c = median CCS offset")):
            fig = plt.figure(figsize=(11, 8.5))
            if img is not None:
                ax = fig.add_axes([0.02, 0.02, 0.96, 0.9])
                ax.imshow(img)
                ax.axis("off")
            fig.suptitle(f"Deck camera ΔLUT page, {lab}", fontsize=13)
            pdf.savefig(fig)
            plt.close(fig)

        # Step 7.
        text_page(pdf, "Step 7: what it does not do, and caveats", [
            "M2 rotator split (deck slide 36) is unchanged: M2 dx from El 70 to 40 deg spreads over about 910 µm across "
            "rotator bands, against 167 µm in v24. That split comes from elevation pairs, where the rotator barely "
            "moves (median 1.1 deg), so R(θ)c is the same at both visits and cancels. It needs another explanation.",
            "Only the m > 0 pairs are corrected. A camera-fixed part of Z4, Z11 or Z22 does not rotate, cancels in "
            "every pair and cannot be told apart from a constant state.",
            "The median CCS deviation is not purely camera-fixed. It also holds the average of anything telescope-fixed, "
            "rotated into CCS and averaged over the visits' rotator angles. With angles spread over ±80 deg most of "
            "that averages out, but not all of it; step 2 shows how well R(θ)c + d follows the data.",
            "What c is physically is open. It does not scale with elevation (study Log 2026-12-27), so it is not camera "
            "gravity. It is not in the Measured Intrinsic Wavefront (MIW), whose camera-fixed part is only Z4, and "
            "the FAM cannot measure the camera frame at the corner positions. It may be an intrinsic of the corner "
            "sensors themselves, which would make it a candidate for a corner camera-fixed intrinsic."])
    print("wrote", pdf_path)


if __name__ == "__main__":
    main()
