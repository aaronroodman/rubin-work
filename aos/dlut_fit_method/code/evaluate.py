"""Evaluate ΔLUT fit methods: scores and plots for visit_pairs_lut variants, one PDF.

For each variant named: its fit summary, its ΔLUT against the current deck variant, its
binned fits against the fit, its ΔLUT maps and the proposed Camera LUT; first, the scores
of every candidate (score.py). Reuses the deck's figure functions in
``notes/20261213-aos-lut-deck/make_figures.py``, pointed at each variant in turn.

Run from the repo root: ``python aos/dlut_fit_method/code/evaluate.py [VARIANT ...]``;
writes ``score.csv`` and ``dlut_fit_method_evaluation.pdf`` into an ``evaluation`` run
directory.
"""
import pathlib
import sys
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "notes" / "20261213-aos-lut-deck"))
import make_figures as M  # noqa: E402
import score as SC  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import catalog  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402

VARIANTS = sys.argv[1:] or ["v23post-cells-m2cam", "v23post-cells"]
REFERENCE = "v23post-el22_12-rot5_5"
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
    "v23post-cells": {
        "summary": "Two steps: a Huber slope per cell (dDOF/dEl from the 22/12 elevation pairs, "
                   "dDOF/dRotAng from the Camera 5/5 rotator pairs), then the polynomial's "
                   "derivatives fit to the slopes, weights 1/(σ² + floor²).",
        "binned": "The binned fits here are the deck's (chained bins and cells); the fit used "
                  "its own cells (product table cells)."},
    "v23post-cells-m2cam": {
        "summary": "As v23post-cells, but M2 (elevation-only) is fit first and, per elevation "
                   "pair, the Camera 5/5 recovery of the corner wavefront M2 makes beyond its "
                   "ΔLUT is added to the Camera change before the Camera cells are fit.",
        "binned": "Camera elevation points here are the 22/12 Camera DOF alone, before the M2 "
                  "transfer; the fit follows the transferred cells."},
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


def compare_figure(variant, out):
    """Both ΔLUTs, all 10 hexapod DOF: vs. elevation at rotator 0, vs. rotator at 50 deg."""
    tabs = {v: (vpl.load_table("delta_coeffs", v), vpl.load_table("delta_cov", v))
            for v in (REFERENCE, variant)}
    colors = {REFERENCE: "#2A6FDB", variant: "#D62728"}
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


def score_figure(s, out):
    cands = [c for c in s.columns if c.startswith("v23post")]
    colors = ["#2A6FDB", "#1B9E77", "#D62728", "#7B3FA0", "#B8860B", "#111111"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
    for ax, kind in zip(axes, ("elevation", "rotator")):
        t = s[s.pairs == kind].reset_index(drop=True)
        x = np.arange(len(t))
        ax.bar(x, t.needed, color="0.85", label="needed")
        for k, (c, col) in enumerate(zip(cands, colors)):
            ax.plot(x + (k - (len(cands) - 1) / 2) * 0.13, t[c], "o", color=col, ms=3.5,
                    label=f"left after {c}")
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


def variant_pages(pdf, variant, tmp):
    """The pages of one variant, figures drawn into ``tmp``."""
    summ = vpl.load_table("fit_summary", variant)
    build = catalog.manifest("visit_pairs_lut", variant)["build"]
    d = tmp / variant
    d.mkdir()
    M.OUT = d
    M.VPL_VARIANT = variant
    M.fig_poly_maps()
    M.fig_poly_proj()
    M.fig_m2_by_rot()
    M.fig_lut_v24()
    compare_figure(variant, d / "compare.png")
    cols = [c for c in ("hexapod", "axis", "n_pairs", "n_cells", "n_terms", "constant",
                        "nmad_resid", "floor_elevation", "chi2dof_elevation", "floor_rotator",
                        "chi2dof_rotator") if c in summ]
    text_page(pdf, f"{variant}@{build}", [
        "Method: " + " ".join(vpl.variant_config(variant)["description"].split()),
        "Night-clustered errors. Anchor (70, 0) deg.",
        NOTES.get(variant, {}).get("summary", ""),
        "Pages: ΔLUT against the reference; binned fits against the fit (Camera, then M2 "
        "by rotator band); ΔLUT maps; proposed Camera LUT.",
        NOTES.get(variant, {}).get("binned", ""),
        "Along near-degenerate directions M2 and Camera may trade motion with little "
        "optical effect; compare with the scores, not DOF alone.",
    ], mono="Fit summary (µm or deg; floors per deg):\n" +
       summ[cols].to_string(index=False, float_format="%.4g"))
    image_page(pdf, d / "compare.png", f"ΔLUT: {REFERENCE} (blue), {variant} (red)")
    image_page(pdf, d / "fig_poly_proj.png", f"{variant}: Camera, binned fits and the fit")
    image_page(pdf, d / "fig_m2_by_rot.png", f"{variant}: M2, binned fits by rotator band")
    for name in M.POLY_MAP_PAIRS:
        image_page(pdf, d / name, f"{variant}: " + name.replace(".png", ""))
    image_page(pdf, d / "fig_lut_v24.png", f"{variant}: v23 (blue) and v23 + ΔLUT (orange)")


def main():
    run = study_run("aos/dlut_fit_method", "evaluation")
    score = SC.score_table()
    score.to_csv(run.path / "score.csv", index=False)
    cands = [c for c in score.columns if c.startswith("v23post")]
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="dlut_eval_"))
    score_figure(score, tmp / "score.png")
    ref = vpl.load_table("fit_summary", REFERENCE)
    cols = ["hexapod", "axis", "n_pairs", "n_terms", "constant", "nmad_resid"]
    out = run.path / "dlut_fit_method_evaluation.pdf"
    with PdfPages(out) as pdf:
        text_page(pdf, "ΔLUT fit methods: evaluation", [
            "Question: which way of fitting the hexapod ΔLUT to the visit pairs leaves the "
            "least wavefront?",
            "Score (score.py): AOS FWHM left after each candidate ΔLUT, per rotator band for "
            "the elevation pairs (at 30, 40, 50, 60 deg) and per elevation band for the "
            "rotator pairs (at -60, -30, +30, +60 deg). The measurement is the 10/8 needed "
            f"DOF of every pair ({SC.MEASURE}); measurement and prediction are binned and "
            "chained the same way; the wavefront uses the fitted sensitivity matrix.",
            "Median AOS FWHM left over all scored points (arcsec): " + ", ".join(
                f"{c} {score[c].median():.3f}" for c in cands) +
            f"; needed {score.needed.median():.3f}.",
            "Candidates: " + "; ".join(
                f"{c}: " + " ".join(vpl.variant_config(c)["description"].split())
                for c in cands),
        ], mono=f"Reference fit summary, {REFERENCE} (µm or deg):\n" +
           ref[cols].to_string(index=False))
        text_page(pdf, "Scores", [
            "AOS FWHM needed (grey bars) and left after each candidate ΔLUT (points)."])
        image_page(pdf, tmp / "score.png", "AOS FWHM needed and left after each ΔLUT")
        for v in VARIANTS:
            variant_pages(pdf, v, tmp)
    pd.set_option("display.width", 220)
    print(score.round(3).to_string(index=False))
    print(out)


if __name__ == "__main__":
    main()
