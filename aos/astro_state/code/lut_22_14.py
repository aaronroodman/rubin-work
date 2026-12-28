"""Step 3d: the hexapod LUT from visit pairs recovered in 22/14 with pointing, against v24.

Draws the ΔLUT and LUT figures of the LUT deck
(`rubinwork.products.visit_pairs_lut.figures`) twice, for

- ``visit_pairs_lut v23post-cells-22_14pt``: elevation and rotator pairs, each visit
  recovered in 22 DOF / 14 modes from the corner wavefront and the pointing together
  (``rubinwork.joint_state``), 20260420-20261219 in pointing epochs A2, B, C;
- ``visit_pairs_lut v23post-cells-extrap140`` (LUT v24): elevation pairs in 22/12,
  rotator pairs in Camera 5/5, 20260420-20261114,

and puts each pair of figures, 22/14 first, into one PDF with a description page per
group. Same cells, cell filling, polynomial terms and v23 base in both; M2 has elevation
terms only in both. The figures come from the code that drew the deck's slides, so they match them.

``--variant`` picks another joint variant: ``v23post-cells-22_14pt-az`` (azimuth-dependent
pointing removed) or ``v23post-cells-10_10pt-az`` (10 hexapod DOF / 10 modes + pointing,
azimuth removed), or one of its ``-ccs`` variants (plan 3e). Run names: ``lut_22_14``,
``lut_22_14_az``, ``lut_10_10_az``, ``lut_10_10_az_ccs`` ...

Run from the repository root::

    python aos/astro_state/code/lut_22_14.py [--variant v23post-cells-22_14pt-az]
"""
import argparse
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import catalog  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402
from rubinwork.products.visit_pairs_lut import figures  # noqa: E402

NEW = "v23post-cells-22_14pt"
V24 = "v23post-cells-extrap140"
LABEL = {NEW: "22/14 + pointing",
         NEW + "-az": "22/14 + pointing, azimuth terms removed",
         "v23post-cells-10_10pt-az": "10/10 + pointing, azimuth terms removed",
         "v23post-cells-10_10pt-az-ccs": "10/10 + pointing, azimuth removed, camera-fixed corner term fitted",
         "v23post-cells-10_10pt-az-ccs-nopt": "10/10 + pointing, azimuth removed, camera-fixed corner term "
                                              "fitted without pointing",
         "v23post-cells-10_10pt-az-ccs-med": "10/10 + pointing, azimuth removed, camera-fixed corner term "
                                             "= median CCS offset",
         V24: "LUT v24: 22/12 elevation pairs, Camera 5/5 rotator pairs"}
CAM_MAPS = ["fig_lut_map_cam_dz", "fig_lut_map_cam_dx", "fig_lut_map_cam_dy",
            "fig_lut_map_cam_rx", "fig_lut_map_cam_ry"]

# (group title, group description, [(figure, deck slide title, what it shows)]).
GROUPS = [
    ("The cells",
     "The ΔLUT is the correction to the v23 hexapod LUT. Visit pairs (two science visits "
     "of one night under 5 min apart, same band) give the change in the DOF needed beyond "
     "the LUT, need = Π(Trim + ΔLUT applied) − x̂', between the two visits. Elevation pairs "
     "change El by at least 2.5 deg and the rotator by under 5 deg; rotator pairs change "
     "the rotator by 2-15 deg and El by under 5 deg. In each cell of mean El × mean rotator "
     "angle a Huber fit gives the slope of each DOF change on ΔEl (elevation cells) or ΔRot "
     "(rotator cells). Step 2 fits the derivatives of the ΔLUT polynomial (the MTHexapod "
     "El^i RotAng^j basis) to those slopes.\n\n"
     "In 22/14 + pointing, x̂' for each visit comes from the 60 corner Zernikes and the "
     "pointing offset together (σ_B = 0.1 arcsec per axis, the OGK corner covariance for "
     "the wavefront). The pointing datum is Δp = Δp^RTV + Δp^coll; its epoch zero point "
     "cancels in a pair.",
     [("fig_fit_cells", "ΔLUT Fit: the cells",
       "Pairs per cell. +: the cell's mean El and RotAng. Hatched: cells with 140 pairs "
       "or fewer, filled by linear extrapolation. Dotted: wide rotator cells below 35 deg "
       "copied into 20-deg cells.")]),
    ("M2 hexapod",
     "The M2 hexapod is fixed to the telescope, so a physical M2 sag should follow "
     "elevation only, mostly in the gravity plane (OCS y: dy and rx), and not the camera "
     "rotator. The v23 M2 LUT has no rotator terms, and the ΔLUT fit here has elevation "
     "terms only (as in v24), so the fitted line is one curve for every rotator band. The "
     "points are the data: the elevation-pair cell slopes of each band of mean rotator "
     "angle, chained head to tail from 0 at 70 deg. A spread of the bands is a rotator "
     "dependence of the M2 correction that the elevation-only fit leaves out.\n\n"
     "Slide 36 of the deck is the first figure of this group.",
     [("fig_cells_m2_el", "ΔLUT Fit: M2 Hexapod DOF vs. Elevation (deck slide 36)",
       "Points: El slopes of the elevation-pair cells, chained from 0 at 70 deg, one colour "
       "per band of mean RotAng (open: filled cells). Line: the ΔLUT fit (El terms only)."),
      ("fig_m2_by_rot", "Binned fits: M2 by rotator band",
       "M2 dx, ry, dy, rx vs. elevation from the elevation pairs in four bands of mean "
       "rotator angle (-90 to -30, -30 to -5, -5 to 20, 20 to 90 deg), Huber slopes in "
       "bins of mean El chained from 70 deg. Black: all rotator angles. Dashed: the ΔLUT "
       "fit binned the same way."),
      ("fig_dlut_m2", "ΔLUT: M2 Hexapod",
       "M2 ΔLUT vs. elevation, El terms only, 0 at 70 deg; band ±1σ."),
      ("fig_lut_m2", "Proposed LUT: M2 Hexapod",
       "v23 LUT (blue) and v23 + ΔLUT (orange, band ±1σ) vs. elevation; no rotator terms.")]),
    ("Camera hexapod",
     "The camera hexapod is fixed to the telescope, but the camera hangs below the "
     "rotator, so its correction can follow both elevation and rotator angle; the v23 "
     "camera LUT has rotator terms (Cam dx about 1.1 mm of 1st rotator harmonic). The "
     "camera ΔLUT here has the v23 terms of each axis.",
     [("fig_cells_cam_el", "ΔLUT Fit: Camera Hexapod DOF vs. Elevation",
       "Points: El slopes of the elevation-pair cells chained from 0 at 70 deg, one colour "
       "per band of mean RotAng. Lines: the ΔLUT fit at the band's mean RotAng."),
      ("fig_cells_cam_el_abs", "ΔLUT Fit: Camera Hexapod DOF vs. Elevation, 0 at (70, 0)",
       "As the previous figure, but 0 only at El 70 deg, RotAng 0 deg: each band is "
       "offset by its value at 70 deg from the rotator-pair cells of the 65-75 deg band."),
      ("fig_cells_cam_rot", "ΔLUT Fit: Camera Hexapod DOF vs. Rotator Angle",
       "Points: RotAng slopes of the rotator-pair cells chained from 0 at RotAng 0, one "
       "colour per band of mean El. Lines: the ΔLUT fit at the band's mean El. Grey: no "
       "data beyond |RotAng| 79.5 deg."),
      ("fig_dlut_cam_maps", "ΔLUT: Camera Hexapod",
       "Camera hexapod ΔLUT over elevation and rotator angle, 0 at (70 deg, 0 deg)."),
      ("fig_lut_v24", "Proposed LUT: v23 and v23 + ΔLUT",
       "Camera: v23 LUT (blue) and v23 + ΔLUT (orange). Top: vs. elevation at rotator 0. "
       "Bottom: vs. rotator at elevation 70 deg.")]
     + [(m, f"LUT map: Cam {m.split('_')[-1]}",
         "v23 LUT (left) and v23 + ΔLUT (right) over elevation and rotator angle, one "
         "colour scale.") for m in CAM_MAPS]),
]


def draw(variant, out):
    out.mkdir(parents=True, exist_ok=True)
    names = sorted({f for _, _, figs in GROUPS for f, _, _ in figs if f not in CAM_MAPS})
    for name in names + ["fig_lut_cam_maps"]:
        getattr(figures, name)(variant=variant, out_dir=out)


def text_page(pdf, title, body):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.93, title, fontsize=16, weight="bold", va="top")
    wrapped = "\n\n".join(textwrap.fill(p, 105) for p in body.split("\n\n"))
    fig.text(0.06, 0.86, wrapped, fontsize=11, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def figure_page(pdf, png, title, caption):
    img = mpimg.imread(png)
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.03, 0.12, 0.94, 0.76])
    ax.imshow(img)
    ax.set_axis_off()
    fig.text(0.5, 0.96, title, ha="center", va="top", fontsize=14, weight="bold")
    fig.text(0.04, 0.07, textwrap.fill(caption, 140), va="top", fontsize=9.5)
    pdf.savefig(fig)
    plt.close(fig)


def build_info(variant):
    path = catalog.path("visit_pairs_lut", variant)
    man = json.loads((path / "manifest.json").read_text())
    pairs = vpl.load_table("pairs", variant)
    return path.name, man.get("config", {}), pairs.kind.value_counts().to_dict()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", default=NEW, choices=[v for v in LABEL if v != V24])
    new = ap.parse_args(argv).variant
    tag = new.removeprefix("v23post-cells-").replace("pt", "").replace("-", "_")
    run = study_run("aos/astro_state", f"lut_{tag}")
    dirs = {v: run.path / f"figures_{v}" for v in (new, V24)}
    for v, d in dirs.items():
        draw(v, d)
    info = {v: build_info(v) for v in (new, V24)}
    lines = []
    for v in (new, V24):
        b, cfg, n = info[v]
        z = cfg.get("pointing_epoch_zero_arcsec")
        lines.append(
            f"{LABEL[v]}: visit_pairs_lut {v}@{b}, day_obs {cfg['day_obs'][0]}-"
            f"{cfg['day_obs'][1]}, {cfg['n_science_visits']} science visits, "
            f"{n.get('elevation', 0)} elevation and {n.get('rotator', 0)} rotator pairs."
            + (f" {cfg['n_pointing_visits']} visits with a usable pointing datum; epoch "
               "zero points (cross-el, el) " + "; ".join(
                   f"{k} {a:+.1f}, {e:+.1f} arcsec" for k, (a, e) in z.items()) + "."
               if z else ""))
    az = ("The azimuth-dependent pointing (sin A, cos A, sin 2A, cos 2A, alone and times "
          "sin E) was fitted per visit, with nightly constants and the LUT's El × RotAng "
          "polynomial as nuisance terms, and subtracted from the datum before the "
          "recovery.\n\n" if new.endswith("-az") else "")
    summary = ("What this is: the deck's ΔLUT and LUT figures redrawn for a ΔLUT fit whose "
               f"visit pairs are recovered in {LABEL[new]}, each followed by the "
               "same figure for LUT v24.\n\n" + az + "\n\n".join(lines) + "\n\n"
               "The two differ in the recovery (and so in Π, the part of the Trim the "
               "recovery sees), in the rotator pairs (22/14 + pointing on all 10 hexapod DOF "
               "here, Camera 5/5 in v24) and in the nights (here also 20261115-20261219, "
               "less the A2-B gap 20260521-20260531 and the shutdown). Cells, filling, "
               "polynomial terms and the v23 base are the same.\n\n"
               "Caveat: in elevation pairs the error of the TPOINT model in force changes "
               "between the two visits, so the El dependence of the M2-against-camera "
               "decenter pair, which the pointing sets in 22/14, partly carries TPOINT "
               "terms until the LUT and the pointing model are adjusted together.")
    (run.path / "summary.txt").write_text(summary + "\n")
    print(summary)
    pdf_name = f"lut_{tag}.pdf"
    with PdfPages(run.path / pdf_name) as pdf:
        text_page(pdf, "Hexapod ΔLUT from 22/14 + pointing visit pairs, against LUT v24",
                  summary)
        for gtitle, gtext, figs in GROUPS:
            text_page(pdf, gtitle, gtext)
            for name, title, caption in figs:
                for v in (new, V24):
                    figure_page(pdf, dirs[v] / f"{name}.png", f"{title} — {LABEL[v]}",
                                caption + f" visit_pairs_lut {v}@{info[v][0]}.")
    print("wrote", run.path / pdf_name)


if __name__ == "__main__":
    main()
