"""Evaluation PDF for one visit_pairs_lut variant, against the current deck variant.

Reuses the deck's figure functions pointed at ``VARIANT``, adds a ΔLUT comparison and the
wf_score.py scores, and writes one PDF with a text page before each group of plots.

Run: ``python notes/20261213-aos-lut-deck/wf_eval.py [VARIANT]`` (after wf_score.py); writes
``<variant>_evaluation.pdf`` to the deck figures directory.
"""
import pathlib
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import make_figures as M  # noqa: E402
from rubinwork.products import catalog  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402

VARIANT = sys.argv[1] if len(sys.argv) > 1 else "v23post-wf10_8"
REFERENCE = "v23post-el22_12-rot5_5"
FIGDIR = M.OUT
# Variant-specific notes for the summary page and the binned-fit section.
NOTES = {
    "v23post-wf10_8": {
        "summary": "Note: the Camera DOF of the rotator pairs here are 10/8 recoveries, which "
                   "carry large near-degenerate M2 motion; compare their wavefront, not the DOF.",
        "binned": "Along near-degenerate directions (M2 dx/ry against Cam dx, M2 dz against "
                  "Cam dz) the wavefront fit may split motion differently from the binned DOF; "
                  "a DOF mismatch there need not be a wavefront mismatch. In 10/8 the rotator "
                  "pairs show Cam dz to about +300 µm at ±80 deg rotator (the M2 dz / Cam dz "
                  "mode), which no term can follow."},
    "v23post-2step": {
        "summary": "The M2 DOF shown for the pairs are the step-2 data: the M2 5/5 recovery "
                   "less the M2 projection of the fitted Camera ΔLUT change.",
        "binned": "M2 panels show the step-2 data: what is left for M2 after the Camera ΔLUT."},
}


def text_page(pdf, title, lines, mono=None):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.95, title, fontsize=16, weight="bold", va="top")
    fig.text(0.05, 0.89, "\n".join(lines), fontsize=10.5, va="top", wrap=True)
    if mono is not None:
        fig.text(0.05, 0.50, mono, fontsize=8, va="top", family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


def image_page(pdf, png, title):
    img = plt.imread(png)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.90])
    ax.imshow(img)
    ax.set_axis_off()
    fig.text(0.5, 0.97, title, ha="center", va="top", fontsize=13, weight="bold")
    pdf.savefig(fig)
    plt.close(fig)


def compare_figure(out):
    """Both ΔLUTs, all 10 hexapod DOF: vs. elevation at rotator 0, vs. rotator at 50 deg."""
    tabs = {v: (vpl.load_table("delta_coeffs", v), vpl.load_table("delta_cov", v))
            for v in (REFERENCE, VARIANT)}
    colors = {REFERENCE: "#2A6FDB", VARIANT: "#D62728"}
    e = np.linspace(25, 85, 121)
    t = np.linspace(-80, 80, 161)
    fig, axes = plt.subplots(4, 5, figsize=(11, 8.0), dpi=150)
    for row, (dofs, xlab) in enumerate(((range(5, 10), "el"), (range(5, 10), "rot"),
                                        (range(0, 5), "el"), (range(0, 5), "rot"))):
        for ax, dof in zip(axes[row], dofs):
            lab, unit, scale, _ = M.dof_info(dof)
            for v, (co, cv) in tabs.items():
                if xlab == "el":
                    x, (d, err) = e, M.delta_model(co, cv, dof, e, np.zeros_like(e))
                else:
                    x, (d, err) = t, M.delta_model(co, cv, dof, np.full_like(t, 50.0), t)
                ax.fill_between(x, (d - err) * scale, (d + err) * scale, color=colors[v],
                                alpha=0.2, lw=0)
                ax.plot(x, d * scale, color=colors[v], lw=1.4, label=v if dof == 5 else None)
            M.style_panel(ax, lab, unit, "elevation (deg), rotator 0" if xlab == "el"
                          else "rotator (deg), elevation 50")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2,
               fontsize=9, frameon=False)
    fig.savefig(out)
    plt.close(fig)


def score_figure(out):
    s = pd.read_csv(FIGDIR / "wf_score.csv")
    cands = [c for c in s.columns if c.startswith("v23post")]
    colors = ["#2A6FDB", "#1B9E77", "#D62728", "#7B3FA0"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
    for ax, kind in zip(axes, ("elevation", "rotator")):
        t = s[s.pairs == kind].reset_index(drop=True)
        x = np.arange(len(t))
        ax.bar(x, t.needed, color="0.85", label="needed")
        for k, (c, col) in enumerate(zip(cands, colors)):
            ax.plot(x + (k - 1.5) * 0.18, t[c], "o", color=col, ms=4, label=f"left after {c}")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{b.replace(' deg', '')}\n{a:+.0f}" for b, a in
                            zip(t.band, t.at_deg)], fontsize=5.5, rotation=90)
        ax.set_title(f"{kind} pairs: band and {'elevation' if kind == 'elevation' else 'rotator'}"
                     " (deg)", fontsize=10)
        ax.grid(axis="y", color="0.93")
    axes[0].set_ylabel("AOS FWHM (arcsec)")
    axes[0].set_ylim(0, 0.5)
    axes[1].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    summ = vpl.load_table("fit_summary", VARIANT)
    ref = vpl.load_table("fit_summary", REFERENCE)
    build = catalog.manifest("visit_pairs_lut", VARIANT)["build"]
    score = pd.read_csv(FIGDIR / "wf_score.csv")
    cands = [c for c in score.columns if c.startswith("v23post")]
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="wf_eval_", dir="/tmp/claude_lo2"))
    M.OUT = tmp
    M.VPL_VARIANT = VARIANT
    M.fig_poly_maps()
    M.fig_poly_proj()
    M.fig_m2_by_rot()
    M.fig_lut_v24()
    compare_figure(tmp / "compare.png")
    score_figure(tmp / "score.png")
    out = FIGDIR / f"{VARIANT}_evaluation.pdf"
    with PdfPages(out) as pdf:
        text_page(pdf, f"visit_pairs_lut {VARIANT}@{build}: evaluation", [
            "Method: " + " ".join(vpl.variant_config(VARIANT)["description"].split()),
            "Night-clustered errors. Anchor (70, 0) deg.",
            f"Reference for comparison: {REFERENCE} (each axis fit alone to its needed DOF; "
            "elevation pairs 22/12, rotator pairs Camera 5/5).",
            "Score (wf_score.py): AOS FWHM left after each ΔLUT, measurement and prediction "
            "binned and chained the same way; measurement = 10/8 needs of every pair.",
            "Median left over all scored points (arcsec): " + ", ".join(
                f"{c} {score[c].median():.3f}" for c in cands) +
            f"; needed {score.needed.median():.3f}.",
            NOTES.get(VARIANT, {}).get("summary", ""),
        ], mono="Fit summary, this variant (µm or deg):\n" + summ[
            ["hexapod", "axis", "n_pairs", "n_terms", "constant", "nmad_resid"]].to_string(
            index=False) + "\n\nReference:\n" + ref[
            ["hexapod", "axis", "n_pairs", "n_terms", "constant", "nmad_resid"]].to_string(
            index=False))
        text_page(pdf, "1. Scores", [
            "AOS FWHM needed (grey bars) and left after each candidate ΔLUT (points), per "
            "rotator band for the elevation pairs (at 30, 40, 50, 60 deg elevation) and per "
            "elevation band for the rotator pairs (at -60, -30, +30, +60 deg rotator)."])
        image_page(pdf, tmp / "score.png", "AOS FWHM needed and left after each ΔLUT")
        text_page(pdf, "2. ΔLUT against the reference", [
            "Both ΔLUTs with 1-sigma bands, zero at (70, 0) deg. Rows: Camera vs. elevation "
            "at rotator 0; Camera vs. rotator at 50 deg; M2 vs. elevation; M2 vs. rotator "
            "(flat: elevation terms only).",
            "M2 and Camera may trade motion along near-degenerate directions with little "
            "optical effect; compare with the scores, not DOF alone."])
        image_page(pdf, tmp / "compare.png", f"ΔLUT: {REFERENCE} (blue), {VARIANT} (red)")
        text_page(pdf, "3. Binned fits against the simultaneous fit", [
            "Camera: top, elevation pairs in bins of mean elevation, the fit's predictions "
            "binned the same way; bottom, rotator pairs in cells of mean elevation x mean "
            "rotator, the fit at each band centre. The recovery of each pair set is in the "
            "panel titles.",
            NOTES.get(VARIANT, {}).get("binned", ""),
            "M2: elevation pairs by rotator band, with the fit binned the same way."])
        image_page(pdf, tmp / "fig_poly_proj.png", "Camera: binned fits and the fit")
        image_page(pdf, tmp / "fig_m2_by_rot.png", "M2: binned fits by rotator band and the fit")
        text_page(pdf, "4. ΔLUT maps", [
            "ΔLUT over elevation and camera rotator angle, + at the anchor; grey beyond "
            "79.5 deg rotator, the largest of any science visit."])
        for name in M.POLY_MAP_PAIRS:
            image_page(pdf, tmp / name, name.replace(".png", ""))
        text_page(pdf, "5. Proposed Camera LUT", [
            "v23 Camera hexapod LUT and v23 + ΔLUT of this variant, vs. elevation at rotator "
            "0 and vs. rotator at elevation 70 deg."])
        image_page(pdf, tmp / "fig_lut_v24.png", "v23 (blue) and v23 + ΔLUT (orange)")
    print(out)


if __name__ == "__main__":
    main()
