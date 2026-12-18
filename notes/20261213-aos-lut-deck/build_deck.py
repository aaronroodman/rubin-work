"""Draft slides into the AOS LUT deck, ``aos_lut_deck.pptx`` beside this script.

The deck goes back and forth with Aaron through git, so this edits it in place and only
the slides named on the command line. Each drafted slide gets its body text replaced;
Aaron's brief for that slide moves to the speaker notes.

Run: ``python notes/20261213-aos-lut-deck/build_deck.py bounce_cam pairs_chain`` (tags in
``ORDER``; ``all`` redrafts every slide). Each slide carries ``[slide: <tag>]`` in its notes,
so slides keep their identity when slides are added, removed or reordered.
"""

import argparse
import copy
import re
import pathlib

from pptx import Presentation
from pptx.opc.packuri import PackURI
from pptx.oxml.ns import qn
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

DECK = pathlib.Path(__file__).resolve().parent / "aos_lut_deck.pptx"
FIGURES = pathlib.Path(
    "/sdf/group/rubin/u/roodman/LSST/rubin-work/notes/20261213-aos-lut-deck/figures")
# Numbers and figures made by the aos/dlut_fit_method study (mode_iq.py): its newest run.
STUDY_OUT = pathlib.Path(__file__).resolve().parents[2] / "aos" / "dlut_fit_method" / "output"


def study_file(label, name):
    """``name`` in the newest ``<date>_<label>`` run of aos/dlut_fit_method."""
    runs = sorted(STUDY_OUT.glob(f"*_{label}"))
    if not runs:
        raise FileNotFoundError(f"no {label} run in {STUDY_OUT}")
    return runs[-1] / name

# Indents and spacing copied from Aaron's draft slides (EMU and 1/100 pt).
LEVEL_MARGIN = {0: 285750, 1: 742950, 2: 1200150}
LEVEL_INDENT = -285750
SPACE_AFTER = 400
LEVEL_SIZE_PT = {0: 16, 1: 13, 2: 12}
RUBIN_TEAL = RGBColor(0x00, 0x97, 0xA7)
ROW_SHADE = RGBColor(0xEE, 0xF6, 0xF7)
FONT = "Source Sans Pro"


def body_placeholder(slide):
    return next((s for s in slide.placeholders if s.placeholder_format.idx == 1), None)


def set_body(slide, items, size_pt=None):
    """Replace the body text with ``items``, a list of ``(level, text)``.

    Keeps the brief that was there in the speaker notes.
    """
    shape = body_placeholder(slide)
    brief = "\n".join(("    " * p.level) + p.text for p in shape.text_frame.paragraphs
                      if p.text.strip())
    notes = slide.notes_slide.notes_text_frame
    if brief and "Brief:" not in notes.text and not brief.startswith("To draft"):
        notes.text = "Brief: " + brief + ("\n\n" + notes.text if notes.text else "")

    tf = shape.text_frame
    tf.clear()
    sizes = size_pt or LEVEL_SIZE_PT
    for i, (level, text) in enumerate(items):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.level = level
        ppr = para._p.get_or_add_pPr()
        ppr.set("marL", str(LEVEL_MARGIN[level]))
        ppr.set("indent", str(LEVEL_INDENT))
        # tf.clear() keeps the first paragraph's pPr; a second spcAft makes PowerPoint
        # ask for a repair.
        for old in ppr.findall(qn("a:spcAft")):
            ppr.remove(old)
        spc = ppr.makeelement(qn("a:spcAft"), {})
        spc.append(spc.makeelement(qn("a:spcPts"), {"val": str(SPACE_AFTER)}))
        ppr.insert(0, spc)
        run = para.add_run()
        run.text = text
        run.font.size = Pt(sizes[level])


def set_body_height(slide, height_in):
    body_placeholder(slide).height = Inches(height_in)


def add_table(slide, rows, left_in, top_in, col_widths_in, size_pt=10, title=None):
    """Table with a teal header row; ``rows[0]`` is the header."""
    shapes = slide.shapes
    if title:
        box = shapes.add_textbox(Inches(left_in), Inches(top_in - 0.32),
                                 Inches(sum(col_widths_in) + 1.0), Inches(0.3))
        box.name = "table_title"
        box.text_frame.word_wrap = False
        box.text_frame.margin_left = Pt(0)
        run = box.text_frame.paragraphs[0].add_run()
        run.text = title
        run.font.size = Pt(size_pt + 1)
        run.font.bold = True
        run.font.name = FONT
    row_h = Pt(size_pt * 1.55)
    frame = shapes.add_table(len(rows), len(rows[0]), Inches(left_in), Inches(top_in),
                             Inches(sum(col_widths_in)), Emu(row_h * len(rows)))
    frame.name = "table"
    table = frame.table
    for j, w in enumerate(col_widths_in):
        table.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        table.rows[i].height = Emu(row_h)
        for j, value in enumerate(row):
            cell = table.cell(i, j)
            cell.margin_top = cell.margin_bottom = Pt(1)
            cell.margin_left = cell.margin_right = Pt(4)
            cell.fill.solid()
            cell.fill.fore_color.rgb = (RUBIN_TEAL if i == 0 else
                                        ROW_SHADE if i % 2 == 0 else RGBColor(255, 255, 255))
            para = cell.text_frame.paragraphs[0]
            para.text = str(value)
            run = para.runs[0]
            run.font.size = Pt(size_pt)
            run.font.bold = i == 0
            run.font.name = FONT
            run.font.color.rgb = RGBColor(255, 255, 255) if i == 0 else RGBColor(0, 0, 0)
    return table


def keep_brief_and_drop_body(slide):
    """Move the brief to the notes and remove the body placeholder (figure slides)."""
    if body_placeholder(slide) is None:  # redraft
        return
    set_body(slide, [(0, "")])
    shape = body_placeholder(slide)
    shape._element.getparent().remove(shape._element)


def add_figure(slide, name, left_in=0.3, top_in=1.0, width_in=9.4, replace=True):
    """Add a figure; by default remove every figure an earlier draft placed."""
    for shape in list(slide.shapes):
        # 13: picture.
        if replace and shape.shape_type == 13 and shape.name.startswith("fig"):
            shape._element.getparent().remove(shape._element)
    pic = slide.shapes.add_picture(str(FIGURES / name), Inches(left_in), Inches(top_in),
                                   width=Inches(width_in))
    pic.name = pathlib.Path(name).name
    return pic


def add_caption(slide, text, top_in, left_in=0.45, width_in=9.1, size_pt=12,
                height_in=0.35):
    for shape in list(slide.shapes):
        if shape.name == "caption":  # redraft
            shape._element.getparent().remove(shape._element)
    box = slide.shapes.add_textbox(Inches(left_in), Inches(top_in), Inches(width_in),
                                   Inches(height_in))
    box.name = "caption"
    box.text_frame.word_wrap = True
    run = box.text_frame.paragraphs[0].add_run()
    run.text = text
    run.font.size = Pt(size_pt)
    run.font.name = FONT
    return box


def remove_named(slide, prefix):
    for shape in list(slide.shapes):
        if shape.name.startswith(prefix):
            shape._element.getparent().remove(shape._element)


def add_flow(slide, labels, top_in, left_in=0.45, width_in=9.1, height_in=0.62,
             gap_in=0.32, size_pt=12):
    """A row of boxes joined by arrows; names start with 'flow' so a redraft replaces it."""
    remove_named(slide, "flow")
    n = len(labels)
    box_w = (width_in - gap_in * (n - 1)) / n
    for i, text in enumerate(labels):
        x = left_in + i * (box_w + gap_in)
        box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(top_in),
                                     Inches(box_w), Inches(height_in))
        box.name = f"flow_box{i}"
        box.fill.solid()
        box.fill.fore_color.rgb = ROW_SHADE
        box.line.color.rgb = RUBIN_TEAL
        box.line.width = Pt(1.25)
        box.shadow.inherit = False
        tf = box.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, m, Pt(3))
        for li, line in enumerate(text.split("\n")):
            para = tf.paragraphs[0] if li == 0 else tf.add_paragraph()
            para.alignment = PP_ALIGN.CENTER
            run = para.add_run()
            run.text = line
            run.font.size = Pt(size_pt)
            run.font.name = FONT
            run.font.bold = li == 0
            run.font.color.rgb = RGBColor(0x21, 0x21, 0x21)
        if i < n - 1:
            arrow = slide.shapes.add_shape(
                MSO_SHAPE.RIGHT_ARROW, Inches(x + box_w + 0.05),
                Inches(top_in + height_in / 2 - 0.1), Inches(gap_in - 0.1), Inches(0.2))
            arrow.name = f"flow_arrow{i}"
            arrow.fill.solid()
            arrow.fill.fore_color.rgb = RUBIN_TEAL
            arrow.line.fill.background()
            arrow.shadow.inherit = False


def prune_images(slide):
    """Drop image relationships the slide no longer references (left by redrafts)."""
    xml = slide._element.xml
    for r_id, rel in list(slide.part.rels.items()):
        if rel.reltype.endswith("/image") and f'"{r_id}"' not in xml:
            slide.part.drop_rel(r_id)


TAG_RE = re.compile(r"\[slide: ([a-z0-9_]+)\]")


def slide_tag(slide):
    if not slide.has_notes_slide:
        return None
    m = TAG_RE.search(slide.notes_slide.notes_text_frame.text)
    return m.group(1) if m else None


def set_tag(slide, tag):
    notes = slide.notes_slide.notes_text_frame
    text = TAG_RE.sub("", notes.text).rstrip()
    notes.text = (text + "\n\n" if text else "") + f"[slide: {tag}]"


def add_notes(slide, text):
    """Notes = the brief (kept from the first draft), ``text``, then the slide tag."""
    notes = slide.notes_slide.notes_text_frame
    tag = slide_tag(slide)
    brief = notes.text.split("\n\n")[0] if notes.text.startswith("Brief:") else ""
    notes.text = brief + "\n\n" + text if brief else text
    if tag:
        set_tag(slide, tag)


def slide_02_introduction(slide):
    set_body(slide, [
        (0, "AOS Look-Up Tables (LUTs) set the optics Degrees of Freedom (DOF) open loop positions"),
        (1, "Hexapod LUT: M2 and Camera positions vs. elevation, rotator angle, temperature"),
        (1, "M1M3 and M2 force LUTs: mirror figure vs. elevation, unchanged since LSSTCam began"),
        (1, "Closed-loop AOS (Trim) corrects what the LUT misses"),
        (1, "Hexapod LUT history: 2025 from on-sky data; Dec 2025 (v23) from laser tracking + "
            "Camera optical alignment + on-sky rotator and elevation scans"),
        (0, "Bounce Tests: BLOCK-T720 and BLOCK-T724"),
        (1, "FAM triplets alternate A and B: elevation 70 vs. 60–30 deg; rotator 0 vs. ±30, ±60 deg"),
        (1, "Controlled, but few nights and few angles"),
        (0, "Paired Science Visits"),
        (1, "Visits ≤ 5 min apart in one filter that change elevation or rotator angle"),
        (1, "Corner wavefront sensors give each visit's optical state; ~10⁵ pairs"),
    ], size_pt={0: 16, 1: 13})
    add_notes(slide, (
        "Sources: LUT history from Aaron (2026-12-08); mirror LUT unchanged and the "
        "hexapod LUT inputs from aos/elevation_pairs/elevation_pairs_equations.md; "
        "bounce legs from aos/analysis_config.yaml; pair cuts from "
        "aos/elevation_pairs and aos/rotator_pairs study.md. Elevation pairs: 236,799 "
        "over all epochs; rotator pairs: 88,793 in v23."))


def slide_03_bounce_samples(slide):
    set_body(slide, [
        (0, "FAM triplets (extra-focal, intra-focal, in-focus), each B between two A's"),
        (0, "Donuts fit by Danish, unpaired, sparse or dense mode, over the full focal "
            "plane"),
        (1, "Danish 1.3: dense Zernikes, Noll 4–19 and 22–26"),
        (1, "Danish 1.4: sparse Zernikes, Noll 4–11, 14, 15, 20–22, 27, 28 (results here)"),
    ])
    set_body_height(slide, 1.5)
    head = ["Night", "B", "n A", "n B", "n A–B–A"]
    t720 = [head,
            ["2026-04-18", "40 deg", 6, 6, 5],
            ["2026-04-19", "40 deg", 12, 10, 9],
            ["2026-05-13", "40 deg", 8, 8, 7],
            ["2026-07-09", "60 deg", 6, 4, 3],
            ["2026-07-11", "50 deg", 6, 6, 5],
            ["2026-07-13", "30 deg", 12, 5, 5],
            ["2026-07-13", "75 deg", 12, 6, 6]]
    t724 = [head,
            ["2026-04-20", "+60 deg", 12, 12, 11],
            ["2026-05-13", "+60 deg", 20, 19, 18],
            ["2026-12-05", "−60 deg", 19, 5, 5],
            ["2026-12-05", "−30 deg", 19, 6, 6],
            ["2026-12-05", "+30 deg", 19, 6, 6],
            ["2026-12-06", "+60 deg", 6, 6, 5]]
    widths = [1.0, 0.8, 0.55, 0.55, 0.8]
    add_table(slide, t720, 0.55, 2.95, widths,
              title="BLOCK-T720 elevation: A = 70 deg, rotator 0 deg")
    add_table(slide, t724, 5.15, 2.95, widths,
              title="BLOCK-T724 rotator: A = 0 deg, elevation 70 deg")
    add_notes(slide, (
        "Counts are visits passing the PSF blur cut (1.2 arcsec), from bounce_aba "
        "d14s-batoid-22_12, d14s-batoid-T724-cam_5_5 and d14sr-batoid-T724multi-cam_5_5 "
        "(aba_legs). On 2026-12-05 the 19 A visits are shared by the three legs. The "
        "2026-12-05 +60 deg visits fail the blur cut (1.27 to 1.51 arcsec), so +60 deg "
        "comes from 2026-12-06. BLOCK-T767 (thermal initial alignment) is not used as A."))


def set_title(slide, text):
    para = slide.shapes.title.text_frame.paragraphs[0]
    if para.runs:  # keep the first run's formatting, drop the rest
        para.runs[0].text = text
        for run in para.runs[1:]:
            run._r.getparent().remove(run._r)
    else:
        para.add_run().text = text


def slide_04_donuts_to_dz(slide):
    set_title(slide, "Bounce Test Data: Zernike Z7")
    keep_brief_and_drop_body(slide)
    add_figure(slide, "fig04_donuts_to_dz.png")
    add_notes(slide, (
        "One BLOCK-T720 70 to 40 deg step, 2026-04-19: A = seq 347 (70 deg, 3,385 "
        "donuts), B = seq 350 (40 deg, 3,183 donuts), filter i; both have donuts on all "
        "180 science CCDs. Top row A, bottom row B. 1: Danish fits each donut (unpaired) "
        "for 15 pupil Zernikes; shown is Z7 with the batoid v3.14 intrinsic subtracted, "
        "OCS. 2: per visit, each pupil Zernike j is fit over the field with field "
        "Zernikes k = 1 to 6; donut minus fit nMAD (σ on the slide) for Z7 is 0.028 µm "
        "(A) and 0.039 µm (B). 3: the DZ(k, j) coefficients, 6 by 15, are what the bounce analysis uses; "
        "the box marks j = 7. DZ(1,7) is +0.709 µm at 70 deg and +0.789 µm at 40 deg. "
        "Source: fam_tables d14-sparse; notes/20261213-aos-lut-deck/make_figures.py fig04."))


def slide_05_dz_sequence(slide):
    set_title(slide, "Bounce Test Data: Double Zernike Sequence")
    keep_brief_and_drop_body(slide)
    add_figure(slide, "fig05_dz_sequence.png", left_in=0.7, top_in=0.98, width_in=8.6)
    add_caption(slide, "DZ(2,5) steps cleanly; DZ(1,4) drifts 0.7 µm in A over 80 min, so "
                "each B is compared with its neighboring A visits",
                top_in=4.52, left_in=0.7, width_in=8.6, size_pt=14)
    add_notes(slide, (
        "BLOCK-T720 2026-04-19, all 24 visits (seq 273 to 356), filter i, alternating "
        "70 deg (A) and 40 deg (B) about every 2.8 min, with a 20 min gap after seq 306. "
        "Hollow: seq 276 (158 CCDs with enough donuts, cut at 160) and seq 294 (blur "
        "1.214 arcsec, cut at 1.2), dropped by bounce_aba. DZ per visit from the "
        "fam_tables d14-sparse k = 1 to 6 fit; fit errors are about 0.001 µm, smaller "
        "than the markers. B - A interpolated: each B minus the A visits before and "
        "after it, interpolated linearly in time, as in bounce_aba; 9 steps (seq 356 "
        "has no A after it); sigma is the nMAD of the steps. A range over the night: "
        "DZ(1,4) 0.714 µm, DZ(1,7) 0.177 µm, DZ(2,5) 0.066 µm. Source: "
        "notes/20261213-aos-lut-deck/make_figures.py fig05."))


ABA_CAPTION = ("To account for time variability, we find the change in Double Zernike as "
               "ΔDZ(k,j) = B − (A₁ + A₂)/2 for each A–B–A triplet, with the A visits "
               "interpolated in time, and use the median over all triplets. Errors come "
               "from Monte Carlo draws of the measured visit-to-visit noise.")


def slide_06_aba(slide):
    set_title(slide, "Bounce Test Analysis: A–B–A Differences")
    keep_brief_and_drop_body(slide)
    add_figure(slide, "fig06_aba_dz25.png", left_in=0.9, top_in=0.98, width_in=8.2)
    add_caption(slide, ABA_CAPTION, top_in=4.42, left_in=0.7, width_in=8.6, size_pt=13)
    add_notes(slide, (
        "Same 2026-04-19 sequence as slide 5. Top left: DZ(2,5) per visit; the dashed "
        "line joins the A visits, which are interpolated linearly in time to each B "
        "(weights 1/2 when the A visits are evenly spaced; seq 306 interpolates across "
        "the 20 min gap); the orange bars are B minus that interpolated A. Bottom left: "
        "the 9 triplet differences; their median is -0.166 ± 0.007 µm. The error is the "
        "standard deviation over Monte Carlo draws pushed through the same median: "
        "white noise on every DZ term, from the B - A pairs, correlated across terms "
        "(Ledoit-Wolf), plus a power-law drift term on DZ(1,4). Right: the median for "
        "all 90 DZ(k, j) terms, box at DZ(2,5); the largest are DZ(3,6) +0.180, DZ(2,5) "
        "-0.166, DZ(1,5) -0.157 and DZ(1,9) +0.145 µm. This ΔDZ is what is recovered into "
        "DOF (slide 8). Source: bounce_aba d14s-batoid-22_12 aba_dz; "
        "notes/20261213-aos-lut-deck/make_figures.py fig06."))


def slide_07_aba_dz17(slide):
    set_title(slide, "Bounce Test Analysis: Repeatability of DZ(1,7)")
    keep_brief_and_drop_body(slide)
    add_figure(slide, "fig06b_aba_dz17.png", left_in=0.9, top_in=0.98, width_in=8.2)
    add_caption(slide, "DZ(1,7) changes by +0.044 ± 0.011 µm on this night, 4 times its "
                "error, and by 0.044 to 0.085 µm over the three 40 deg nights "
                "(rms/mean 0.31, against 0.09 for DZ(2,5))",
                top_in=4.42, left_in=0.7, width_in=8.6, size_pt=13)
    add_notes(slide, (
        "Left: as slide 6, for DZ(1,7) on 2026-04-19; the 9 triplets scatter from +0.015 "
        "to +0.095 µm around the median +0.044 ± 0.011 µm (DZ(2,5): -0.166 ± 0.007 µm, "
        "25 times its error). Right: the 70 to 40 deg change on the three nights with a "
        "40 deg leg. DZ(1,7) +0.070 ± 0.014, +0.044 ± 0.011, +0.085 ± 0.012 µm; DZ(2,5) "
        "-0.147 ± 0.008, -0.166 ± 0.007, -0.138 ± 0.007 µm. rms/mean is the "
        "standard deviation over the three nights divided by the absolute mean "
        "(dimensionless). Neither term is consistent across nights within its errors "
        "(chi2/dof about 7/2 for DZ(1,7) and 8/2 for DZ(2,5)), but DZ(1,7) varies by a "
        "much larger fraction. Source: bounce_aba d14s-batoid-22_12 aba_dz; "
        "make_figures.py fig06b."))


def slide_09_bounce_dof(slide):
    set_title(slide, "Bounce Test Results: Camera Hexapod DOF")
    keep_brief_and_drop_body(slide)
    add_figure(slide, "fig09_bounce_dof.png", left_in=0.9, top_in=0.98, width_in=8.2)
    add_caption(slide, "FAM and in-focus CWFS agree in trend. Elevation: CWFS/FAM 0.94 "
                "for Cam dx, 0.62 to 0.74 for Cam dy, rx, ry. Rotator: CWFS is larger, "
                "1.24 for Cam dx and 1.54 for Cam dy.",
                top_in=4.42, left_in=0.7, width_in=8.6, size_pt=13)
    add_notes(slide, (
        "Each point is one (night, B position): the A-B-A ΔDZ of slide 6 recovered into "
        "DOF, B against A. Elevation: bounce_aba d14s-batoid-22_12 (FAM) and "
        "d14s-cwfs-22_12 (in-focus CWFS, corner sensors of the same FAM visits, linear "
        "corner recovery), 22 DOF / 12 modes. Rotator: d14s-batoid-T724-cam_5_5 and "
        "d14sr-batoid-T724multi-cam_5_5 (FAM) and their cwfs variants, Camera hexapod "
        "5 DOF / 5 modes; older nights 2026-04-20 and 2026-05-13 at +60 deg, multi-angle "
        "2026-12-05/06. Errors are the Monte Carlo errors of slide 6. CWFS/FAM is the "
        "median ratio over legs where both are above 3 sigma (dimensionless; "
        "aos/bounce run 20261213_bounce_report_fam_cwfs): elevation M2 dz 1.09, Cam dz "
        "1.06, Cam dx 0.94, Cam dy 0.62, Cam rx 0.74, Cam ry 0.67; rotator (5/5) Cam dx "
        "1.24, Cam dy 1.54, Cam ry 0.83. At 70 to 30 deg the FAM gives Cam dx -379 ± 42 "
        "µm and Cam ry +0.0019 deg; at 0 to +60 deg rotator Cam dx about +1050 µm. "
        "Tilts are plotted in 10^-3 deg. M2 dz and Cam dz are not separately measured "
        "(MC correlation about -0.99); only their sum is. Source: make_figures.py "
        "fig09."))


def slide_10_bounce_fwhm(slide):
    keep_brief_and_drop_body(slide)
    add_figure(slide, "fig10_bounce_fwhm.png", left_in=0.8, top_in=0.98, width_in=8.4)
    add_caption(slide, "Left uncorrected, the 70 to 30 deg change alone has a 0.29 arcsec "
                "AOS FWHM, widening a 0.70 arcsec PSF to 0.76 arcsec. The 22 DOF leave 0.01 "
                "to 0.06 arcsec; the hexapods alone (10/10 or 10/8) leave 0.03 to 0.10 "
                "arcsec.", top_in=4.3, left_in=0.7, width_in=8.6, size_pt=13)
    add_notes(slide, (
        "AOS FWHM: the PSF FWHM the wavefront change alone would add, from the ΔDZ "
        "evaluated on a focal-plane grid (0.35 deg steps), converted per point with "
        "ts_wep convertZernikesToPsfWidth and summed in quadrature over Zernikes, median "
        "over the field (aos/code/aos_fwhm.py, the repo's one definition). Filled: the "
        "measured A-B-A ΔDZ; hollow: the residual after the DOF fit (22/12 for "
        "elevation, Camera 5/5 for rotator). Elevation (arcsec): 30 deg 0.288, 40 deg "
        "0.134 / 0.144 / 0.136, 50 deg 0.184, 60 deg 0.075, 75 deg 0.048; residual "
        "0.009 to 0.055 (22/12); 0.032 to 0.099 after a 10 hexapod DOF fit with 10 or 8 "
        "modes (the two agree to 0.003), the projection residual (I - U U^T) ΔDZ, which "
        "reproduces the stored 22/12 residual exactly. Rotator: ±30 deg 0.157, -60 deg 0.229, +60 deg 0.231 to 0.260; "
        "residual 0.034 to 0.067. Quadrature with a 0.70 arcsec PSF: sqrt(0.70^2 + "
        "0.29^2) = 0.76 arcsec. The measured ΔDZ includes its noise, so small changes "
        "are biased up. In operations the closed loop removes much of this after the "
        "first visit; the LUT sets the open-loop start. Source: make_figures.py fig10."))


def fit_body(slide, left, top, width, height):
    body = body_placeholder(slide)
    body.left, body.top = Inches(left), Inches(top)
    body.width, body.height = Inches(width), Inches(height)


def figure_slide(slide, fig, caption, notes, title=None, width_in=8.6, top_in=0.98,
                 caption_top=None, size_pt=13, max_bottom_in=4.5, caption_height_in=0.35):
    """Figure centred under the title, caption below; shrunk to end by max_bottom_in."""
    from PIL import Image

    if title:
        set_title(slide, title)
    keep_brief_and_drop_body(slide)
    w, h = Image.open(FIGURES / fig).size
    width_in = min(width_in, (max_bottom_in - top_in) * w / h)
    add_figure(slide, fig, left_in=(10.0 - width_in) / 2, top_in=top_in, width_in=width_in)
    if caption_top is None:
        caption_top = top_in + width_in * h / w + 0.06
    remove_named(slide, "caption")
    if caption:
        add_caption(slide, caption, top_in=caption_top, left_in=0.7, width_in=8.6,
                    size_pt=size_pt, height_in=caption_height_in)
    add_notes(slide, notes)


def slide_11_pairs_method(slide):
    set_body(slide, [
        (0, "Consecutive science visits ≤ 5 min apart, same filter"),
        (0, "Elevation pairs: |ΔEl| ≥ 2.5 deg; 10 deg bins in midpoint elevation, "
            "25 to 75 deg"),
        (0, "Rotator pairs: 2 ≤ |ΔRot| < 15 deg, |ΔEl| < 5 deg; bins −90/−30/−5/+20/+90 "
            "deg"),
        (0, "Per bin: Huber fit of the change in needed DOF against ΔEl or ΔRot; errors "
            "clustered by night"),
        (0, "Bin slopes chained from 0 at 70 deg elevation or 0 deg rotator, as in the "
            "bounce"),
    ], size_pt={0: 14, 1: 12})
    fit_body(slide, 0.28, 1.06, 5.2, 3.9)
    rows = [["Epoch", "Nights", "Elev. pairs", "Rot. pairs"],
            ["old LUT", "Apr–Dec 2025", "63,019 (102)", "39,597 (114)"],
            ["v23 pre", "Dec 2025–Apr 2026", "69,006 (59)", "38,846 (71)"],
            ["v23 post", "Apr–Nov 2026", "106,907 (61)", "49,947 (60)"]]
    remove_named(slide, "table")
    t = add_table(slide, rows, 5.4, 1.55, [0.75, 1.6, 0.95, 0.95], size_pt=10,
                  title="Epochs: pairs (nights)")
    add_caption(slide, "v23: laser-tracker hexapod LUT from 2025-12-09. 2026-04-19: OFC "
                "normalization change, which changed the Trim.",
                top_in=2.65, left_in=5.4, width_in=4.25, size_pt=10)
    add_notes(slide, (
        "Pairs: aos/visit_pairs find_pairs on the cwfs_science d14-sparse_rso1224 corner "
        "visits, same band, Δt ≤ 5 min, no azimuth cut. Elevation pairs: |ΔEl| ≥ 2.5 deg, "
        "any rotator, five 10 deg bins of midpoint elevation from 25 to 75 deg (runs "
        "20261209_bins5_d14s_22_12_dt5min_del2p5_noaz_<epoch>_proj). Rotator pairs: "
        "2 ≤ |ΔRot| < 15 deg and |ΔEl| < 5 deg, four bins chosen for equal statistics, "
        "fit d(need) = a + b ΔRot + c ΔEl, Camera hexapod 5/5 (runs "
        "20261209_bins4_d14s_cam_5_5_dt5min_drot2to15_del5_<epoch>). Epochs: old "
        "2025-04-15 to 2025-12-08; v23 pre 2025-12-09 to 2026-04-18 (less the LUT-offset "
        "nights); v23 post 2026-04-19 to 2026-11-14. Pair counts are pairs in the bins. "
        "Errors: Huber with night-clustered sandwich errors; a night bootstrap gives "
        "0.86 to 1.24 times these."))


def slide_12_pairs_state(slide):
    add_flow(slide, ["Nominal LUT\nv23", "+ ΔLUT\nLUT used − nominal",
                     "+ Trim\nclosed-loop AOS", "+ R(Dev)\ncorner sensors"],
             top_in=1.08, size_pt=12)
    set_body(slide, [
        (0, "Ideal DOF = LUT + ΔLUT + Trim + R(Dev). The DOF needed beyond the LUT is "
            "ΔLUT + Trim + R(Dev)"),
        (0, "Trim: the correction the closed loop has already applied"),
        (0, "R(Dev): the DOF that would remove the deviation the 4 corner wavefront "
            "sensors still see"),
        (0, "ΔLUT: LUT used minus the nominal v23 LUT; zero from 2026-01, mm-size x, y "
            "terms on old-LUT nights"),
        (0, "Only the part of Trim + ΔLUT the 12 modes can see is kept, so all terms are "
            "measured alike"),
        (0, "A pair difference cancels whatever is constant over 5 min"),
    ], size_pt={0: 14, 1: 12})
    fit_body(slide, 0.28, 1.85, 9.4, 3.2)
    add_notes(slide, (
        "need = R(Dev) + Π(Trim + ΔLUT), the 'proj' form chosen 2026-12-09 "
        "(aos/elevation_pairs/elevation_pairs_equations.md section 2.3). R: 22/12 "
        "recovery (Camera 5/5 for the rotator pairs) of the corner-sensor deviation, "
        "Danish 1.4 sparse, fitted sensitivity matrix. Π = R S over the 22 Trim DOF: "
        "what the recovery would return for a wavefront made by that DOF change. Sign: "
        "the stored sensitivity matrix is minus the true one, so a Trim step d changes "
        "the wavefront by -S d; ideal DOF = LUT + Trim + R(Dev) with that convention. "
        "ΔLUT is value_added dlut_dof0..9, hexapod DOF only; the mirror LUT has not "
        "changed. Constant over a pair: intrinsic aberrations, sensor offsets, slow "
        "thermal drift (the thermal correction to dz over a pair is at most a few µm)."))


def slide_13_elev_pairs(slide):
    figure_slide(slide, "fig13_elevation_pairs.png",
                 "Each pair is one point; the Huber slope in each elevation bin is the "
                 "change needed per degree. At 45–55 deg: Cam dx +12.9 ± 1.3 µm/deg, "
                 "Cam dy −1.4 ± 0.9 µm/deg, Cam ry −0.031 ± 0.003 ×10⁻³ deg/deg.",
                 "v23 post, midpoint elevation 45-55 deg: 27,034 pairs on 61 nights. "
                 "Hexbin counts on a log scale; y range 1-99 percentile; the gap at "
                 "|ΔEl| < 2.5 deg is the pair cut. Slope errors are night-clustered. The "
                 "same fit is made in each of the five bins and for every DOF and "
                 "v-mode. Source: elevation_pairs run "
                 "20261209_bins5_d14s_22_12_dt5min_del2p5_noaz_v23post_proj; "
                 "make_figures.py fig13.")


def slide_14_rot_pairs(slide):
    figure_slide(slide, "fig14_rotator_pairs.png",
                 "Rotator pairs, Camera hexapod 5/5, rotator bin −5 to +20 deg: Cam dx "
                 "+30.2 ± 1.2 µm/deg, Cam dy +6.6 ± 1.2 µm/deg",
                 "v23 post: 9,070 pairs on 55 nights in the -5 to +20 deg bin. The fit "
                 "also has a ΔEl term (|ΔEl| < 5 deg); the line shown is the ΔRot slope "
                 "with the intercept. Source: rotator_pairs run "
                 "20261209_bins4_d14s_cam_5_5_dt5min_drot2to15_del5_v23post; "
                 "make_figures.py fig14.")


def slide_15_by_epoch(slide):
    figure_slide(slide, "fig15_pairs_by_epoch.png",
                 "Elevation curves agree across epochs except Cam dy below 45 deg "
                 "(v23 pre +370 µm at 25 deg, post +75 µm). Rotator curves differ "
                 "most beyond ±30 deg.",
                 "Chains of the per-bin slopes: 0 at 70 deg elevation (elevation pairs, "
                 "22/12) or 0 deg rotator (rotator pairs, Camera 5/5); band ±1 sigma from "
                 "the bin errors in quadrature. The v23 pre/post Cam dy split is "
                 "unexplained; 2026-04-19 changed the OFC normalization and so the Trim. "
                 "Source: make_figures.py fig15.", title="Science Visit Pairs: DOF by Epoch")


def slide_16_cross(slide):
    figure_slide(slide, "fig16_cross_term_maps.png",
                 "The elevation slope depends on rotator angle: one model in elevation "
                 "and rotator fits both pair sets. It is not perfect: chi2/dof over "
                 "106 cells is 459/106 for Cam dx and 1888/106 for Cam ry.",
                 "Model: need(e, t) = p1 sin e + p2 cos e + q1 cos t + q2 sin t + cos e "
                 "(r1 cos t + r2 sin t), e elevation, t rotator angle; Huber fit to the "
                 "exact basis differences of every pair, elevation and rotator pairs "
                 "together (a pair in both sets counted once), 22/12, night-clustered "
                 "errors (aos/rotator_pairs/cross_term.md). Shown relative to (70, 0). The "
                 "lines mark where the bounces sample it. Cell check: pairs binned in "
                 "rotator x elevation cells, each cell's slope against the model's, "
                 "pull = (slope - model)/error; median |pull| 1.36 (Cam dx) and 2.18 "
                 "(Cam ry). A second harmonic in rotator is significant (v23 post Cam dx "
                 "sin 2t +243 ± 35 µm). Source: run 20261213_cross_term_22_12; "
                 "make_figures.py fig16.", title="Science Visit Pairs: Elevation × Rotator Model")


def slide_17_elev_vs_bounce(slide):
    figure_slide(slide, "fig17_elevation_pairs_vs_bounce.png",
                 "Pairs and bounce agree for Cam dx, rx and ry. Cam dy: the FAM bounce "
                 "gives +250 to +420 µm at 40 deg, the pairs +60 µm; the in-focus CWFS "
                 "bounce lies between.",
                 "Pairs: v23 post elevation chain (solid, band ±1 sigma) and the joint "
                 "model at rotator 0 (dashed). Bounce: T720 per night and leg, FAM "
                 "(d14s-batoid-22_12) and in-focus CWFS (d14s-cwfs-22_12), all at rotator "
                 "0. The bounce nights are in v23 pre (April, May) and v23 post (July); "
                 "the pairs are v23 post. Cam dz is left out: in 22/12 it is not "
                 "separable from M2 dz. Source: make_figures.py fig17.",
                 title="Bounce vs. Science Pairs: Elevation", width_in=9.4, top_in=1.05)


def slide_18_rot_vs_bounce(slide):
    figure_slide(slide, "fig18_rotator_pairs_vs_bounce.png",
                 "The in-focus CWFS bounce matches the pairs; the FAM bounce is smaller "
                 "at large angles (Cam dx at −60 deg: pairs −1746 ± 90 µm, CWFS −1745, "
                 "FAM −1206 µm).",
                 "Pairs: v23 post rotator chain, Camera 5/5 (solid) and the 22/12 joint "
                 "model at elevation 70 deg (dashed). Bounce: T724 per night and leg, FAM "
                 "and in-focus CWFS, Camera 5/5; 2026-04-20 and 2026-05-13 at +60 deg, "
                 "2026-12-05/06 at -60, -30, +30, +60 deg. CWFS/FAM: Cam dx 1.24, Cam dy "
                 "1.54. The pairs use the corner sensors too, which supports a FAM versus "
                 "corner-sensor difference rather than a bounce versus pairs one. Source: "
                 "make_figures.py fig18.", title="Bounce vs. Science Pairs: Rotator",
                 width_in=9.4, top_in=1.05)


def slide_19_proposed(slide):
    figure_slide(slide, "fig19_proposed_lut.png",
                 "Draft: add the v23 post joint model to the v23 Camera hexapod LUT, "
                 "zero at 70 deg elevation and 0 deg rotator. Cam dx and Cam dy change "
                 "by up to ±2 mm at rotator ±90 deg.",
                 "Δ(e, t) = model(e, t) - model(70, 0) for Cam dx, dy, rx, ry, from the "
                 "joint fit of slide 16; new LUT = v23 LUT + Δ, since the pairs measure the "
                 "DOF needed beyond the LUT. Not included: Cam dz (degenerate with M2 dz in "
                 "22/12; focus is set by the thermal LUT and the M2 dz + Cam dz sum), the "
                 "M2 hexapod and the mirror modes. The pairs fix only changes, so the "
                 "constant is free; the closed loop absorbs it. Beyond ±70 deg rotator and "
                 "below 25 deg elevation the model is an extrapolation. Source: "
                 "make_figures.py fig19.", title="Proposed LUT: Camera Hexapod",
                 width_in=9.4, top_in=1.05)


def slide_20_coefficients(slide):
    set_title(slide, "Proposed LUT: Coefficients")
    set_body(slide, [
        (0, "Δ(e, t) = p1 sin e + p2 cos e + q1 cos t + q2 sin t + cos e (r1 cos t + r2 "
            "sin t), minus its value at (70, 0)"),
        (0, "e: elevation, t: camera rotator angle; fit to 137,643 v23 post pairs"),
    ], size_pt={0: 13, 1: 12})
    fit_body(slide, 0.28, 1.0, 9.4, 1.0)
    rows = [["DOF", "p1", "p2", "q1", "q2", "r1", "r2"],
            ["Cam dx (µm)", "+532 ± 128", "−666 ± 192", "+235 ± 139", "+1947 ± 56",
             "+143 ± 234", "−933 ± 69"],
            ["Cam dy (µm)", "−168 ± 128", "−629 ± 154", "−1559 ± 107", "+256 ± 48",
             "+792 ± 165", "−249 ± 57"],
            ["Cam rx (10⁻³ deg)", "+3.31 ± 0.88", "+4.12 ± 0.70", "+1.70 ± 0.39",
             "−2.61 ± 0.25", "−7.51 ± 0.79", "+2.47 ± 0.26"],
            ["Cam ry (10⁻³ deg)", "−5.91 ± 1.08", "−5.43 ± 0.76", "+0.18 ± 0.37",
             "−1.14 ± 0.22", "+3.45 ± 0.76", "−3.14 ± 0.27"]]
    remove_named(slide, "table")
    t = add_table(slide, rows, 0.45, 2.25, [1.55, 1.25, 1.25, 1.25, 1.25, 1.25, 1.25],
                  size_pt=11)
    add_caption(slide, "Errors are night-clustered and correlated between terms (full "
                "covariance in the cross_term run). Cam dz, the M2 hexapod and the "
                "mirror modes are not changed.", top_in=4.05, left_in=0.45, width_in=9.1,
                size_pt=12)
    add_notes(slide, (
        "Joint fit, v23 post, 22/12, from aos/rotator_pairs run 20261213_cross_term_22_12 "
        "coefficients.csv (fit = joint). Correlations between p1, p2 and r1 are large "
        "(the sin e, cos e and cos e cos t terms are close over 25-75 deg), so the "
        "individual coefficients are less meaningful than the curves. A second harmonic "
        "in rotator is significant (slide 16 notes); whether to add it is open. Check "
        "the MTHexapod compensation form: if it is a sum of separate elevation and "
        "rotation polynomials, the cos e x rotator cross term needs a new term or a "
        "per-elevation rotator table."))


def slide_21_installation(slide):
    set_body(slide, [
        (0, "Express Δ in the Camera hexapod LUT form; check that the elevation × "
            "rotator cross term can be represented"),
        (0, "Install as a new ts_config_mttcs LUT version; keep v23 for fallback"),
        (0, "Test on sky:"),
        (1, "BLOCK-T720 and T724 bounces, with in-focus CWFS and FAM"),
        (1, "Science pairs after install: the needed DOF should be flat within errors"),
        (1, "Closed-loop Trim at the start of each block should shrink"),
        (0, "Open: Cam dy pre/post 2026-04-19 split; FAM vs. CWFS on the rotator "
            "bounce; whether to add the second rotator harmonic"),
    ], size_pt={0: 14, 1: 12})
    add_notes(slide, (
        "Draft by Claude for Aaron to rewrite. The LUT form and the release steps are "
        "not checked: the MTHexapod compensation inputs (elevation, azimuth, rotation, "
        "temperature) and how they combine need to be read from ts_config_mttcs before "
        "this slide is final. Test metrics: post-install pairs with need slope "
        "consistent with zero per bin; bounce A-B-A ΔDOF consistent with zero; Trim "
        "Camera DOF at block start compared with the v23 epoch."))


def insert_slide_after(prs, number, brief):
    """New slide after slide ``number``, same layout, with ``brief`` in its notes."""
    layout = prs.slides[number - 1].slide_layout
    slide = prs.slides.add_slide(layout)
    ids = prs.slides._sldIdLst
    new_id = ids[-1]
    ids.remove(new_id)
    ids.insert(number, new_id)
    slide.notes_slide.notes_text_frame.text = "Brief: " + brief
    # add_slide does not copy the slide-number placeholder; take it from the slide before.
    for shape in prs.slides[number - 1].placeholders:
        if shape.placeholder_format.type == 13:  # SLIDE_NUMBER
            slide.shapes._spTree.append(copy.deepcopy(shape._element))
    body = body_placeholder(slide)
    if body is not None:
        body.text_frame.text = brief
    return slide


def slide_08_state_recovery(slide):
    set_title(slide, "Bounce Test Optical State and DOF")
    add_flow(slide, ["ΔDZ(k, j)\n90 terms, µm",
                     "Sensitivity matrix\nΔDZ per unit DOF",
                     "SVD\nkeep 12 modes",
                     "ΔDOF\n22 values"], top_in=1.08)
    set_body(slide, [
        (0, "22 DOF: M2 and Camera hexapods (5 each), 7 M1M3 and 5 M2 bending modes"),
        (0, "Sensitivity matrix: ray-traced donuts for each DOF, fit by Danish like the "
            "data"),
        (0, "Some DOF combinations give nearly the same wavefront, e.g. M2 dz and "
            "Camera dz"),
        (0, "SVD ranks the combinations (v-modes) by wavefront response; keep 12, set "
            "the weak 10 to zero"),
        (0, "Rotator bounce: Camera hexapod only, 5 DOF with all 5 modes kept"),
    ], size_pt={0: 14, 1: 12})
    body = body_placeholder(slide)
    body.left, body.top = Inches(0.28), Inches(1.9)
    body.width, body.height = Inches(5.15), Inches(3.1)
    add_figure(slide, "fig07_singular_values.png", left_in=5.55, top_in=1.88,
               width_in=4.1)
    add_notes(slide, (
        "Recovery used for the elevation bounce (bounce_aba d14s-batoid-22_12). The "
        "ΔDZ of one leg is 6 field terms k times 15 pupil terms j = 90 numbers. The "
        "sensitivity matrix gives the ΔDZ per unit change of each DOF; it comes from "
        "Danish fits, with the same sparse Zernike set, of batoid ray-traced donuts for "
        "each DOF (fitted_smatrix sparse_with22@20261114). Each DOF is first scaled by its normalization weight "
        "(range0.5_fwhm), so hexapod µm and deg and bending-mode µm are comparable. The "
        "SVD of the scaled 90 x 22 matrix gives 22 v-modes, DOF combinations ordered by "
        "how strongly they change the wavefront. Singular values (normalized, "
        "dimensionless): kept 17.4 down to 0.166; dropped 0.033 down to 0.002. A "
        "dropped mode would amplify ΔDZ noise by 1/singular value, up to 10^4 times "
        "mode 1. ΔDOF = sum over the 12 kept modes; the 10 others are set to zero, so "
        "near-degenerate pairs such as M2 dz and Camera dz (MC correlation about -0.99) "
        "are split by the minimum-norm rule, and only their sum is measured. The "
        "rotator bounce uses the 5 Camera hexapod DOF with all 5 modes (singular values "
        "13.5, 4.08, 4.08, 1.45, 1.45). Source: make_figures.py fig07."))


SUBTITLE = "Compare FAM and in-focus CWFS results"


def add_subtitle(slide, text, top_in=0.95, size_pt=16):
    remove_named(slide, "subtitle")
    box = slide.shapes.add_textbox(Inches(0.45), Inches(top_in), Inches(9.1), Inches(0.35))
    box.name = "subtitle"
    run = box.text_frame.paragraphs[0].add_run()
    run.text = text
    run.font.size = Pt(size_pt)
    run.font.name = FONT
    run.font.color.rgb = RUBIN_TEAL
    return box


def bounce_group_slide(slide, fig, title, caption, notes):
    """Figure as large as the slide allows; the caption goes to the notes."""
    set_title(slide, title)
    keep_brief_and_drop_body(slide)
    remove_named(slide, "subtitle")
    figure_slide(slide, fig, None, caption + "\n\n" + notes, top_in=0.98, width_in=9.6,
                 max_bottom_in=5.12)


BOUNCE_NOTES = ("Each point is one (night, B position): the A-B-A ΔDZ recovered into DOF, B "
                "against A, error from the Monte Carlo. Elevation: bounce_aba "
                "d14s-batoid-22_12 (FAM) and d14s-cwfs-22_12 (in-focus CWFS: the corner "
                "sensors of the same visits), 22 DOF / 12 modes. ")


def s_bounce_cam(slide):
    bounce_group_slide(
        slide, "fig09_bounce_dof.png", "Bounce Test Results: Camera Hexapod",
        "Top: elevation bounce (A = 70 deg). Bottom: rotator bounce (A = 0 deg). Elevation "
        "CWFS/FAM: Cam dx 0.94, Cam dy 0.62. Rotator: CWFS larger, Cam dx 1.24, Cam dy 1.54.",
        BOUNCE_NOTES + "Rotator: d14s-batoid-T724-cam_5_5 and d14sr-batoid-T724multi-cam_5_5 "
        "with their cwfs variants, Camera hexapod 5 DOF / 5 modes. CWFS/FAM is the median "
        "ratio over legs with both above 3 sigma (dimensionless; aos/bounce run "
        "20261213_bounce_report_fam_cwfs): elevation Cam dz 1.06, Cam dx 0.94, Cam dy 0.62, "
        "Cam rx 0.74, Cam ry 0.67; rotator Cam dz 0.69, Cam dx 1.24, Cam dy 1.54, Cam rx "
        "1.88 (2 legs), Cam ry 0.83. Source: make_figures.py fig09.")


def s_bounce_m2hex(slide):
    bounce_group_slide(
        slide, "fig_bounce_m2hex.png", "Bounce Test Results: M2 Hexapod",
        "Elevation bounce, A = 70 deg. CWFS/FAM: M2 dz 1.09, dx 0.90, dy 0.78, rx 1.20, "
        "ry 1.00.", BOUNCE_NOTES + "The rotator bounce moves only the Camera hexapod LUT, so "
        "M2 is shown against elevation only. Source: make_figures.py fig_bounce_m2hex.")


def s_bounce_dz(slide):
    bounce_group_slide(
        slide, "fig_bounce_dz.png", "Bounce Test Results: M2 dz and Camera dz",
        "M2 dz and Cam dz move in opposite directions with elevation; the 22/12 fit "
        "cannot separate them (correlation −0.99), only their sum. Cam dz changes by "
        "< 15 µm with rotator.",
        BOUNCE_NOTES + "Rotator Cam dz: Camera 5/5, where it is separable (no M2 DOF). The "
        "40 deg nights disagree beyond errors in both dz. Source: make_figures.py "
        "fig_bounce_dz.")


def s_bounce_m1m3(slide):
    bounce_group_slide(
        slide, "fig_bounce_m1m3.png", "Bounce Test Results: M1M3 Bending Modes",
        "Elevation bounce, A = 70 deg, the 7 M1M3 modes in the 22-DOF set; changes are "
        "below 0.07 µm.", BOUNCE_NOTES + "Mode amplitudes in µm. Source: make_figures.py "
        "fig_bounce_m1m3.")


def s_bounce_m2modes(slide):
    bounce_group_slide(
        slide, "fig_bounce_m2modes.png", "Bounce Test Results: M2 Bending Modes",
        "Elevation bounce, A = 70 deg, the 5 M2 modes in the 22-DOF set; changes are "
        "below 0.15 µm.", BOUNCE_NOTES + "Mode amplitudes in µm. Source: make_figures.py "
        "fig_bounce_m2modes.")


def s_pairs_method(slide):
    set_title(slide, "Science Visit Pairs: Method")
    set_body(slide, [
        (0, "Pair visits close in time where only elevation or camera rotator angle "
            "changes; bin the visit pairs by mean elevation or mean rotator angle"),
        (1, "Visits at most 5 min apart, in the same filter"),
        (1, "Elevation pairs: elevation changes by ≥ 2.5 deg, rotator by < 5 deg; 5 bins "
            "of mean elevation, 25 to 75 deg"),
        (1, "Rotator pairs: rotator changes by 2 to 15 deg, elevation by < 5 deg; 4 bins "
            "of mean rotator angle, edges −90, −30, −5, +20, +90 deg"),
        (0, "In each bin, fit the change in DOF vs. ΔEl or ΔRot"),
    ], size_pt={0: 16, 1: 14})
    fit_body(slide, 0.28, 1.0, 9.4, 2.35)
    remove_named(slide, "caption")
    rows = [["Epoch", "Conditions", "Dates", "Elevation pairs", "Rotator pairs"],
            ["old LUT", "LUT before the laser-tracker LUT", "Apr–Dec 2025",
             "63,019 on 102 nights", "39,597 on 114 nights"],
            ["v23 pre", "v23 LUT, before the S-matrix normalization change",
             "Dec 2025–Apr 2026", "69,006 on 59 nights", "38,846 on 71 nights"],
            ["v23 post", "v23 LUT, after the S-matrix normalization change",
             "Apr–Nov 2026", "106,907 on 61 nights", "49,947 on 60 nights"]]
    remove_named(slide, "table")
    add_table(slide, rows, 0.45, 3.55, [0.8, 3.15, 1.45, 1.85, 1.85], size_pt=10.5)
    add_notes(slide, (
        "Pairs from the cwfs_science d14-sparse_rso1224 corner visits, same band, "
        "Δt ≤ 5 min, no azimuth cut. Elevation pairs: runs "
        "20261209_bins5_d14s_22_12_dt5min_del2p5_noaz_<epoch>_proj, 22/12. Rotator "
        "pairs: runs 20261209_bins4_d14s_cam_5_5_dt5min_drot2to15_del5_<epoch>, Camera "
        "hexapod 5/5, the fit also has a ΔEl term. Rotator bins chosen for equal "
        "statistics with round edges. Epoch dates: old 2025-04-15 to 2025-12-08; v23 pre "
        "2025-12-09 to 2026-04-18 (less the LUT-offset nights); v23 post 2026-04-19 to "
        "2026-11-14. The S-matrix normalization change (2026-04-19 19:20 UTC) changed the "
        "OFC subspace the Trim lives in. Counts are pairs in the bins and the nights they "
        "come from."))


def s_pairs_state(slide):
    set_title(slide, "Science Visit Pairs: Optical State Determination")
    add_flow(slide, ["v23 LUT", "+ ΔLUT\nLUT used − v23 LUT", "+ Trim\nclosed-loop offset",
                     "+ SVD(Wavefront Deviation)\n4 corner sensors"], top_in=1.05,
             size_pt=11)
    set_body(slide, [
        (0, "The DOF for a visit is a combination of:"),
        (1, "the measured wavefront from the 4 corner wavefront sensors, converted to DOF: "
            "SVD(Wavefront Deviation)"),
        (1, "the DOF Trim (offset): the accumulated difference from the LUT, built up by "
            "the AOS closed loop"),
        (1, "the difference between the LUT used and the v23 LUT (ΔLUT)"),
        (0, "SVD(): the recovery of slide 8, 22 DOF with 12 v-modes kept, applied to the "
            "corner-sensor Zernikes of each visit"),
        (0, "Trim + ΔLUT are projected onto the same 12 modes, so all three terms are "
            "measured the same way"),
        (0, "The pair difference cancels anything constant over 5 min"),
    ], size_pt={0: 14, 1: 12.5})
    fit_body(slide, 0.28, 1.75, 9.4, 2.95)
    add_caption(slide, "For experts: the stored sensitivity matrix has the opposite sign "
                "to the true one, so the needed DOF is + SVD(Wavefront Deviation), not "
                "− SVD(Wavefront Deviation).", top_in=4.68, left_in=0.45, width_in=9.1,
                size_pt=9)
    for shape in slide.shapes:
        if shape.name == "caption":
            shape.top = Inches(4.8)
    add_notes(slide, (
        "need = R(Dev) + Π(Trim + ΔLUT), the 'proj' form (aos/elevation_pairs/"
        "elevation_pairs_equations.md section 2.3). Π = R S over the 22 Trim DOF. A Trim "
        "step d changes the wavefront by -S d with the stored S (all 84 S-matrix ladders "
        "give gain -1), so ideal DOF = LUT + Trim + R(Dev). ΔLUT is value_added "
        "dlut_dof0..9, hexapod only; zero from 2026-01; mm-size x, y terms on old-LUT "
        "nights. The mirror LUT has not changed."))


def footnote(slide, text, top_in=4.8, size_pt=9):
    add_caption(slide, text, top_in=top_in, left_in=0.45, width_in=9.1, size_pt=size_pt)


def s_pairs_schemes(slide):
    set_title(slide, "Science Visit Pairs: Which Recovery for Which Pairs")
    set_body(slide, [
        (0, "Both visits of a pair are recovered the same way, so the change in needed DOF "
            "between them is measured consistently"),
        (0, "The recovery follows what the pair changes:"),
        (1, "Elevation pairs: 22 DOF / 12 modes. Elevation moves both hexapods and the "
            "mirror figures"),
        (1, "Rotator pairs: Camera hexapod 5 DOF / 5 modes. Rotating the camera changes "
            "only the Camera hexapod's optical effect"),
    ], size_pt={0: 14, 1: 12.5})
    fit_body(slide, 0.28, 0.95, 9.4, 1.9)
    remove_named(slide, "table")
    rows = [["Pairs", "Elevation pairs", "Rotator pairs"],
            ["Cuts", "ΔEl ≥ 2.5 deg, ΔRot < 5 deg", "ΔRot 2–15 deg, ΔEl < 5 deg"],
            ["Recovery, DOF / modes", "22/12 (variants: 10/10, 10/8)", "Camera hexapod 5/5"],
            ["DOF measured", "M2 and Camera hexapods, mirror modes", "Camera hexapod only"],
            ["Per-bin and epoch slides", "106,907 pairs", "49,947 pairs"],
            ["ΔLUT fit", "102,311 pairs in 46 cells", "49,947 pairs in 74 cells"]]
    add_table(slide, rows, 0.45, 3.0, [2.1, 3.65, 3.35], size_pt=10.5)
    footnote(slide, "Pairs in both sets (ΔEl 2.5–5 deg and ΔRot 2–5 deg): on the per-bin "
             "and epoch slides and in the ΔLUT fit they are counted in both, each with its "
             "own recovery. "
             "v23 post counts; the ΔLUT fit starts 2026-04-20, the per-bin slides "
             "2026-04-19.")
    add_notes(slide, (
        "rubinwork.visit_pairs.need_pairs: per visit, need = SVD(Wavefront Deviation) in "
        "the scheme + the Trim (with ΔLUT used) projected into the scheme's kept modes; "
        "for Camera 5/5 the Trim on all 22 DOF is projected into the 5 Camera DOF. "
        "Δneed = need(visit 2) − need(visit 1). Per-bin and epoch slides: study runs "
        "20261209 (elevation_pairs 22/12, rotator_pairs cam_5_5), each finding its own "
        "pairs, so a pair passing both cuts is in both. ΔLUT fit: visit_pairs_lut "
        "v23post-cells-extrap140@20261217, which also uses such a pair in both sets (49,947 = 35,332 "
        "+ 14,615 rotator pairs)."))


DLUT_BUILD = ("v23post-cells-extrap140", "20261217")


def floors_note():
    """The fitted floors of the slide's DOF, from the build's fit summary [µm per deg]."""
    from rubinwork.products import visit_pairs_lut as vpl

    t = vpl.load_table("fit_summary", *DLUT_BUILD).set_index(["hexapod", "axis"])

    def fl(h, a, k):
        return f"{t.loc[(h, a), f'floor_{k}']:.1f}".replace("0.0", "0")
    cam = ", ".join(f"Cam d{a} {fl('camera', a, 'elevation')} / {fl('camera', a, 'rotator')}"
                    for a in ("x", "y", "z"))
    return (f"Floors (µm per deg, El / Rot): {cam}; M2 dx {fl('m2', 'x', 'elevation')}.")


def polynomial_terms_note():
    """The (m, n) of c_mn El^m RotAng^n each DOF's ΔLUT uses, from the build's coefficients."""
    from rubinwork.products import visit_pairs_lut as vpl

    co = vpl.load_table("delta_coeffs", *DLUT_BUILD)
    names = {"x": "dx", "y": "dy", "z": "dz", "u": "rx", "v": "ry"}
    groups = {}
    for (hexa, axis), g in co.groupby(["hexapod", "axis"], sort=False):
        t = set(zip(g.i, g.j))
        mi, nj = max(i for i, _ in t), max(j for _, j in t)
        full = t == {(i, j) for i in range(mi + 1) for j in range(nj + 1)}
        if full:
            desc = f"m ≤ {mi}, n = 0" if nj == 0 else f"m ≤ {mi}, n ≤ {nj}"
        else:
            el = {i for i, j in t if j == 0}
            extra = sorted(x for x in t if x[1] > 0)
            desc = (f"m ≤ {max(el)} with n = 0, plus " + ", ".join(
                f"m = {i}, n = {j}, linear in RotAng" if (i, j) == (0, 1)
                else f"({i}, {j})" for i, j in extra))
        who = ("Cam " if hexa == "camera" else "M2 ") + names[axis]
        groups.setdefault(desc, []).append(who)
    parts = []
    for desc, who in groups.items():
        if len(who) == 5 and who[0].startswith("M2"):
            who = ["M2 (all five)"]
        parts.append(f"{', '.join(who)}: {desc}")
    return "Terms (m, n) of Fᵢ: " + "; ".join(parts) + "."


def s_dlut_fit_method(slide):
    set_title(slide, "ΔLUT: Polynomial Fit to Binned Slopes")
    keep_brief_and_drop_body(slide)
    remove_named(slide, "table")
    remove_named(slide, "table_title")
    remove_named(slide, "caption")
    add_figure(slide, "fig_cell_method.gif", left_in=0.85, top_in=1.0, width_in=8.3)
    footnote(slide, "Camera hexapod: both kinds of slope. M2 hexapod: elevation slopes, El "
             "terms only. " + floors_note() + " For 5/5 the Trim on all 22 DOF is projected "
             "into the 5 Camera DOF.\n" + polynomial_terms_note(), top_in=4.5, size_pt=8.5)
    add_notes(slide, VPL_NOTE + (
        "Slopes: rubinwork.visit_pairs.cell_slopes, Huber RLM of DOF₂ − DOF₁ on [1, ΔEl, "
        "ΔRot] per cell (the offset and the other angle's change are nuisance terms), "
        "night-clustered sandwich covariance, at least 50 pairs. Fit: "
        "rubinwork.visit_pairs.fit_cell_slopes, weighted least squares of the derivatives "
        "of the scaled terms (El/90)^i (RotAng/90)^j at the cell's mean (El, RotAng), "
        "weights 1/(σ² + f²), f iterated per slope kind (elevation, rotator) to chi2/dof = 1 "
        "(0 where the errors alone give chi2/dof ≤ 1), then converted to the CSC's per-deg "
        "units. Elevation cells: 46, giving dDOF/dEl for all 10 hexapod DOF. Rotator cells: "
        "74, giving dDOF/dRotAng for the 5 Camera DOF. Camera axes: 120 cells for 4 to 27 "
        "terms; M2 axes: 46 cells for 4 terms. Builder: visit_pairs_lut fit_space cells. "
        "Method study: aos/dlut_fit_method (analysis 3)."))


def s_fits_compared(slide):
    set_title(slide, "ΔLUT Fit Methods Compared")
    keep_brief_and_drop_body(slide)
    remove_named(slide, "table")
    rows = [["Method", "Fit", "Elevation pairs (arcsec)", "Rotator pairs (arcsec)"],
            ["Binned slopes (proposed)", "Polynomial slopes to cell slopes", "0.044", "0.125"],
            ["Every pair, per axis", "One equation per pair, 137,643 pairs", "0.050",
             "0.134"],
            ["Every pair, wavefront", "Both hexapods at once, 10/8 wavefront", "0.046",
             "0.129"],
            ["Two steps", "Camera 5/5, then M2 to what is left", "0.049", "0.141"],
            ["No ΔLUT", "The change the pairs measure", "0.104", "0.214"]]
    add_table(slide, rows, 0.4, 1.05, [2.2, 3.4, 1.8, 1.8], size_pt=12)
    footnote(slide, "AOS FWHM left after each ΔLUT, median over the scored points: "
             "elevation pairs at 30, 40, 50, 60 deg from 70 deg, in four rotator bands and "
             "all together; rotator pairs at ±30, ±60 deg from 0, in four elevation bands. "
             "The methods differ by 0.01 arcsec or less, within the band-to-band scatter. "
             "Binned slopes is the simplest to follow and check, and is the proposal.",
             top_in=2.95)
    for shape in slide.shapes:
        if shape.name == "caption":
            for para in shape.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(12)
    add_notes(slide, (
        "aos/dlut_fit_method score.py, run 20261216_evaluation (score.csv). Measurement: the "
        "10/8 needed DOF of every pair (visit_pairs_lut v23post-wf10_8), binned and chained "
        "as the per-bin slides; prediction: each ΔLUT through the same binning; wavefront "
        "with the fitted sensitivity matrix (fitted_smatrix sparse_with22) on the bounce DZ "
        "grid, AOS FWHM median over the focal plane. Variants: v23post-cells, "
        "v23post-el22_12-rot5_5, v23post-wf10_8, v23post-2step. Median over all 36 scored "
        "points: 0.070, 0.064, 0.059, 0.069 arcsec; 0.141 needed. Binned slopes loses at "
        "50-60 deg over all rotator angles (0.042-0.044 against 0.004-0.010 arcsec), the "
        "kind of non-repeatability the bounce tests show too; at 30-40 deg it matches "
        "(0.016-0.021 arcsec)."))


def s_pairs_scheme_fwhm(slide):
    keep_brief_and_drop_body(slide)
    figure_slide(
        slide, "fig_pairs_scheme_fwhm.png",
        "Orange: the change with elevation the pairs measure in 22/12, as AOS FWHM. Other "
        "lines: what is left after each hexapod-only correction, the mirror-mode part. They "
        "agree within 0.001 arcsec: dropping the mirror modes from 22/12 costs nothing "
        "against 10/10 or 10/8.", (
            "v23 post elevation pairs, run "
            "20261209_bins5_d14s_22_12_dt5min_del2p5_noaz_v23post_proj: per-bin Huber slopes "
            "of all 22 DOF (night-clustered errors), chained from 0 at 70 deg. ΔDOF to ΔDZ "
            "with the fitted sensitivity matrix (fitted_smatrix sparse_with22) on the bounce "
            "DZ grid, AOS FWHM as on slide 15 (median over the focal plane). Residuals: the "
            "hexapod part of 22/12 leaves S_mirror ΔDOF_mirror; 10/10 and 10/8 leave the "
            "projection residual (I − U Uᵀ) S ΔDOF, the best hexapod-only fit. 22/12 leaves "
            "zero by construction. Bands: 16-84 percentile over 100 draws of the bin slopes. "
            "Values (arcsec) at 30, 40, 50, 60 deg: change 0.145, 0.114, 0.083, 0.042; left "
            "0.050, 0.037, 0.025, 0.015. The bounce 22-DOF change is about twice as large at "
            "30 and 50 deg (0.296, 0.175 arcsec; slide 15). Source: make_figures.py "
            "fig_pairs_scheme_fwhm."),
        title="Elevation Pairs: Hexapod-Only Schemes", width_in=7.6, max_bottom_in=4.3)


def s_pairs_grid(slide):
    keep_brief_and_drop_body(slide)
    figure_slide(
        slide, "fig_fit_cells.png",
        "Numbers: pairs per cell (at least 50). +: the cell's mean El and RotAng, where the "
        "polynomial's slope is taken. Hatched (◇): cells with ≤ 140 pairs, filled by linear "
        "extrapolation of the nearest full cells. Dotted (×): wide rotator cells below 35 "
        "deg copied into 20-deg cells.", (
            VPL_NOTE + "Cells: visit_pairs_lut v23post-cells-extrap140@20261217 table cells (Cam dx "
            "shown; other DOF the same cells). Elevation cells: 101,687 of the 102,311 "
            "elevation pairs; rotator cells: 49,454 of the 49,947 rotator pairs, the 14,615 "
            "passing both cuts in both (cells replaced by extrapolation not counted). "
            "Extrapolated slope: line through the two nearest cells with > 140 pairs at their "
            "mean angles, at the cell centre, error propagated from the two. Copied: the wide "
            "cell's slope, error × sqrt(number of copies), so the copies weigh as the one "
            "cell. rubinwork.visit_pairs.fill_cells, copy_wide_cells. Grey: |RotAng| > 79.5 deg, beyond every science "
            "visit. Source: make_figures.py fig_fit_cells."),
        title="ΔLUT Fit:  Elevation,Rotator Cells", width_in=9.4, top_in=1.0,
        max_bottom_in=4.3, caption_top=4.36, size_pt=11.5)


def s_lut_decisions(slide):
    """Content from Aaron, 2026-12-16."""
    set_title(slide, "ΔLUT Method")
    set_body(slide, [
        (0, "The bounce tests give interesting results, and their rough agreement with the "
            "science visit pairs tells us we are measuring real effects"),
        (0, "But the bounce tests are not repeatable enough, nor smooth enough in elevation "
            "(El) or camera rotator angle (RotAng), to use directly. Their limited "
            "repeatability suggests that the large sample of science visits will better "
            "integrate over that variability"),
        (0, "The three science-visit-pair epochs also roughly agree; the most recent, v23 "
            "post, appears most reliable"),
        (0, "Use the v23 post science visit pairs to measure the slope of the LUT with "
            "respect to El and RotAng, in bins of El and RotAng"),
        (0, "Fit these slopes to the functional form of the LUT, LUT(El, RotAng)"),
    ], size_pt={0: 15})
    fit_body(slide, 0.28, 0.95, 9.4, 3.9)
    add_notes(slide, "Bullets from Aaron, 2026-12-16. Method study: aos/dlut_fit_method; "
              "method write-up aos/dlut_fit_method/cell_fit_method.md.")


def s_m2_by_rot(slide):
    keep_brief_and_drop_body(slide)
    figure_slide(
        slide, "fig_m2_by_rot.png",
        "Binned fits. M2 hexapod vs. elevation from the elevation pairs, in bands of mean "
        "rotator angle. The M2 ΔLUT has elevation terms only (dashed), but the 22/12 M2 "
        "decenter and tilt depend on rotator angle: M2 dx at 30 deg runs from −150 to "
        "−30 µm across the bands.", (
            "visit_pairs_lut v23post-cells-extrap140@20261217 elevation pairs (22/12, "
            "102,311). Per band of mean rotator angle (deg: -90 to -30, -30 to -5, -5 to "
            "20, 20 to 90), Huber slopes of DOF₂ − DOF₁ on ΔEl (and ΔRot) in bins of mean "
            "elevation, formal errors, chained from 0 at 70 deg. Black: all rotator angles. "
            "Dashed: the M2 ΔLUT (elevation powers 1-4) at each pair's own "
            "elevations, binned the same way. A possible cause, not tested: the Camera's "
            "rotator-dependent decenter partly recovered as M2 decenter and tilt in 22/12. "
            "Source: make_figures.py fig_m2_by_rot."),
        title="Visit Pairs: M2 Hexapod by Rotator Band", width_in=9.4, max_bottom_in=4.45)


PAIR_FIT_CAPTION = ("Each visit pair is one entry. The data is fit to a robust linear fit "
                    "(Huber). These pairs have {what} midpoint in the {bin} bin.")


def s_pairs_elev_fit(slide):
    figure_slide(slide, "fig13_elevation_pairs.png",
                 PAIR_FIT_CAPTION.format(what="elevation", bin="45–55 deg"),
                 "v23 post: 27,034 pairs on 61 nights. Black dots: median Δ(DOF) in 2 deg "
                 "bins of ΔEl, error 1.25 nMAD/sqrt(n). Hexbin counts on a log scale, y "
                 "range 1-99 percentile; the gap at |ΔEl| < 2.5 deg is the pair cut. "
                 "Source: make_figures.py fig13.",
                 title="Science Visit Pairs: Elevation Results")


def s_pairs_rot_fit(slide):
    figure_slide(slide, "fig14_rotator_pairs.png",
                 PAIR_FIT_CAPTION.format(what="rotator angle", bin="−5 to +20 deg"),
                 "v23 post: 9,070 pairs on 55 nights, Camera 5/5. Dots: medians in 1.5 deg "
                 "bins of ΔRot. The fit also has a ΔEl term (|ΔEl| < 5 deg); the line is "
                 "the ΔRot slope with the intercept. Source: make_figures.py fig14.",
                 title="Science Visit Pairs: Camera Rotator Angle Results")


def s_pairs_chain(slide):
    figure_slide(slide, "fig_chain_demo.png",
                 "Each elevation bin gives a slope (left). Starting from 0 at 70 deg, the "
                 "slopes are joined head to tail to give the DOF needed vs. elevation "
                 "(right). Errors come from the night-to-night scatter of the pairs.",
                 "Cam dx, v23 post elevation pairs. Fit per bin: Huber robust linear fit of "
                 "Δ(need) on ΔEl. Errors: sandwich covariance clustered by night, so pairs "
                 "from one night count as one sample of the noise; a bootstrap over nights "
                 "gives 0.86 to 1.24 times these. Chain: the 65-75 deg slope runs from 70 "
                 "deg up to 75 and down to 65, each lower bin continues from the end of the "
                 "one above; the band adds the bin errors in quadrature. The rotator pairs "
                 "are chained the same way from 0 at rotator 0 deg. Source: make_figures.py "
                 "fig_chain_demo.", title="Science Visit Pairs: From Slopes to a Curve")


def epochs_slide(slide, fig, title, caption, notes):
    figure_slide(slide, fig, caption, notes, title=title)


def s_pairs_cam_epochs(slide):
    epochs_slide(slide, "fig15_pairs_by_epoch.png",
                 "Science Visit Pairs: Camera Hexapod DOF by Epoch",
                 "Top: elevation pairs. Bottom: rotator pairs. Epochs agree except Cam dy "
                 "below 45 deg (v23 pre +370 µm at 25 deg, post +75 µm) and the rotator "
                 "curves beyond ±30 deg.",
                 "Chained bin slopes, band ±1 sigma. Rotator Cam dz is Camera 5/5, so it is "
                 "separable there. Source: make_figures.py fig15.")


def s_pairs_m2hex_epochs(slide):
    epochs_slide(slide, "fig_epochs_m2hex.png", "Science Visit Pairs: M2 Hexapod DOF by Epoch",
                 "Elevation pairs (the rotator pairs use the Camera hexapod only). The "
                 "epochs differ most below 45 deg elevation.",
                 "22/12, chained from 0 at 70 deg. Source: make_figures.py fig_epochs_m2hex.")


def s_pairs_m1m3_epochs(slide):
    epochs_slide(slide, "fig_epochs_m1m3.png",
                 "Science Visit Pairs: M1M3 Modes by Epoch",
                 "Elevation pairs. Modes 4 and 6 agree across epochs; modes 1, 3, 5 and 7 "
                 "differ between v23 pre and post.",
                 "22/12, chained from 0 at 70 deg. Source: make_figures.py fig_epochs_m1m3.")


def s_pairs_m2modes_epochs(slide):
    epochs_slide(slide, "fig_epochs_m2modes.png",
                 "Science Visit Pairs: M2 Modes by Epoch",
                 "Elevation pairs. Mode 4 agrees across epochs; mode 2 and 3 differ "
                 "between v23 pre and post.",
                 "22/12, chained from 0 at 70 deg. Source: make_figures.py "
                 "fig_epochs_m2modes.")


CMP_NOTES = ("Line: v23 post visit pairs chained from 0 at 70 deg elevation (22/12) or 0 "
             "deg rotator (Camera 5/5), band ±1 sigma. Points: FAM bounce per night and "
             "leg, B against A. The bounce nights are in v23 pre (April, May) and v23 post "
             "(July, December). Source: make_figures.py {}.")


def s_cmp_cam(slide):
    figure_slide(slide, "fig_cmp_cam.png",
                 "Visit pairs (v23 post) and FAM bounce. Top: elevation. Bottom: rotator. "
                 "Agreement for Cam dx, rx, ry in elevation; Cam dy bounce is larger.",
                 CMP_NOTES.format("fig_cmp_cam"),
                 title="Visit Pairs vs. Bounce: Camera Hexapod")


def s_cmp_m2hex(slide):
    figure_slide(slide, "fig_cmp_m2hex.png",
                 "Visit pairs (v23 post) and FAM bounce against elevation. M2 dz and dx "
                 "agree; the bounce M2 dy is larger.",
                 CMP_NOTES.format("fig_cmp_m2hex"), title="Visit Pairs vs. Bounce: M2 Hexapod")


def s_cmp_m1m3(slide):
    figure_slide(slide, "fig_cmp_m1m3.png",
                 "Visit pairs (v23 post) and FAM bounce against elevation, M1M3 modes. "
                 "Modes 3, 4 and 6 agree.", CMP_NOTES.format("fig_cmp_m1m3"),
                 title="Visit Pairs vs. Bounce: M1M3 Bending Modes")


def s_cmp_m2modes(slide):
    figure_slide(slide, "fig_cmp_m2modes.png",
                 "Visit pairs (v23 post) and FAM bounce against elevation, M2 modes. "
                 "Modes 4 and 5 agree.", CMP_NOTES.format("fig_cmp_m2modes"),
                 title="Visit Pairs vs. Bounce: M2 Bending Modes")


ROT_BY_EL_NOTE = (
    "visit_pairs_lut v23post-cells-extrap140@20261217 rotator pairs (Camera 5/5): all 49,947 pairs "
    "passing the rotator cut, the 14,615 also passing the elevation cut included. Cells of "
    "these plots: 10 deg of mean rotator (20 deg below 45 deg elevation) x 10 deg of mean "
    "elevation, at least 50 pairs; per cell a Huber fit of DOF₂ − DOF₁ on ΔRot and ΔEl, "
    "formal (not night-clustered) errors; chained from 0 at rotator 0 deg within each band, "
    "over cells contiguous with 0 only. The ΔLUT fit uses its own cells (slide 'ΔLUT Fit: "
    "the Cells'). Mean rotator angles of the pairs reach ±78 deg. Grey: |rotator| > 79.5 "
    "deg, beyond every science visit. ")


def s_pairs_rot_by_el(slide):
    figure_slide(slide, "fig_rot_by_el.png",
                 "Binned fits. Cam dx and Cam ry vs. rotator angle in elevation bands, from "
                 "the Camera 5/5 rotator pairs; below 45 deg in 20 deg cells (fewer pairs). "
                 "Grey: beyond 79.5 deg, the largest rotator angle of "
                 "any science visit.",
                 ROT_BY_EL_NOTE + "Source: make_figures.py fig_rot_by_el.",
                 title="Visit Pairs: Rotator Curves by Elevation")


def s_pairs_rot_by_el2(slide):
    keep_brief_and_drop_body(slide)
    figure_slide(slide, "fig_rot_by_el_dy_rx.png",
                 "Binned fits. Cam dy and Cam rx, as on the previous slide. The 35–45 deg band departs "
                 "from the others at positive rotator angle (Cam dy −250 µm at +20 deg, "
                 "where the others are +100 to +200 µm).",
                 ROT_BY_EL_NOTE + "Source: make_figures.py fig_rot_by_el2.",
                 title="Visit Pairs: Rotator Curves by Elevation (2)")

VPL_NOTE = ("ΔLUT from the visit_pairs_lut product, variant v23post-cells-extrap140@20261217: v23 "
            "post elevation pairs in 22/12 and rotator pairs in Camera 5/5 (Trim on the 22 "
            "DOF projected), 60 nights. Per cell of mean elevation x mean rotator angle a "
            "Huber slope with night-clustered errors; per axis the slopes of the MTHexapod "
            "polynomial c_ij e^i t^j fit to the cell slopes, weights 1/(σ² + floor²), one "
            "floor per slope kind for chi2/dof = 1. Terms: those of each v23 axis (Cam x, y "
            "4x6; u 4x7; v 4x5); Cam z elevation terms and a linear rotator term; M2 "
            "elevation powers 1-4. Sparse cells filled before the fit: cells with 140 "
            "pairs or fewer, or none, replaced by a linear extrapolation of the two nearest "
            "full cells; the wide rotator cells at 25-35 deg copied into 20-deg cells. The "
            "constant makes Δ = 0 at 70 deg elevation, 0 deg rotator. Method study: "
            "aos/dlut_fit_method. ")


def s_model_2d(slide):
    set_title(slide, "Visit Pairs: Elevation × Rotator ΔLUT")
    remove_named(slide, "subtitle")
    keep_brief_and_drop_body(slide)
    remove_named(slide, "caption")
    add_figure(slide, "fig_poly_equation.gif", left_in=0.25, top_in=0.98, width_in=5.4)
    remove_named(slide, "flow_terms")
    box = slide.shapes.add_textbox(Inches(5.8), Inches(0.95), Inches(4.0), Inches(1.0))
    box.name = "flow_terms"
    tf = box.text_frame
    tf.word_wrap = True
    lines = [("Terms (i, j): those of each v23 axis", True),
             ("Cam dx, dy: i ≤ 3, j ≤ 5;  Cam rx: i ≤ 3, j ≤ 6", False),
             ("Cam ry: i ≤ 3, j ≤ 4;  Cam dz: i ≤ 3, j = 0, and (0, 1)", False),
             ("M2, all five: i ≤ 4, j = 0 (elevation pairs only)", False),
             ("c₀₀ is set by ΔLUT(70°, 0°) = 0;  + marks that point", False),
             ("Grey: |RotAng| > 79.5°, beyond every science visit", False)]
    for n, (text, bold) in enumerate(lines):
        para = tf.paragraphs[0] if n == 0 else tf.add_paragraph()
        run = para.add_run()
        run.text = text
        run.font.size = Pt(11)
        run.font.bold = bold
        run.font.name = FONT
    add_figure(slide, "fig_poly_maps.png", left_in=1.0, top_in=2.0, width_in=7.9,
               replace=False)
    add_notes(slide, VPL_NOTE + (
        "Equation typeset with matplotlib mathtext (Computer Modern), saved as GIF. El: "
        "elevation, RotAng: camera rotator angle, both in deg as the MTHexapod "
        "polyval2d takes them. Term counts, excluding (0, 0): Cam dx, dy 23; Cam rx 27; Cam "
        "ry 19; Cam dz 4; M2 4 each. Cam dx and Cam ry shown here; Cam dy and rx, and the "
        "M2 axes on the next slides. Source: make_figures.py fig_poly_equation, "
        "fig_poly_maps."))


def map_slide(fig, title, caption):
    def draft(slide):
        keep_brief_and_drop_body(slide)
        figure_slide(slide, fig, caption, VPL_NOTE + "+ marks the anchor (70 deg, 0 deg). "
                     "Source: make_figures.py fig_poly_maps.", title=title, width_in=9.4,
                     max_bottom_in=4.55)
    return draft


s_model_2d_cam2 = map_slide(
    "fig_poly_maps_cam_dy_rx.png", "ΔLUT Maps: Cam dy and Cam rx",
    "Camera hexapod ΔLUT over elevation and camera rotator angle, as on the previous slide.")
s_model_2d_m2a = map_slide(
    "fig_poly_maps_m2_dx_ry.png", "ΔLUT Maps: M2 dx and M2 ry",
    "M2 hexapod ΔLUT: elevation terms only (i ≤ 4), fit to the elevation pairs, so it does "
    "not change with rotator angle.")
s_model_2d_m2b = map_slide(
    "fig_poly_maps_m2_dy_rx.png", "ΔLUT Maps: M2 dy and M2 rx",
    "M2 hexapod ΔLUT: elevation terms only (i ≤ 4), fit to the elevation pairs.")


def s_model_2d_proj(slide):
    keep_brief_and_drop_body(slide)
    set_title(slide, "Binned Fits vs. the ΔLUT Fit: Camera")
    remove_named(slide, "caption")
    add_figure(slide, "fig_poly_proj.png", left_in=0.2, top_in=0.98, width_in=6.35)
    add_caption(slide, (
        "Points: binned fits, chained head to tail. Lines: the ΔLUT fit.\n\n"
        "Top: elevation pairs in bins of mean elevation, all rotator angles; the fit's "
        "predictions binned the same way.\nBottom: rotator pairs in cells of mean "
        "elevation × mean rotator angle; the fit at each band centre.\n\nAlong elevation "
        "at 30 deg: Cam dy 66 against 68 ± 5 µm; Cam dx −465 against −518 ± 6 µm and Cam dz "
        "−32 against −45 ± 1 µm. These points pool rotator angles by pairs, the fit weights "
        "cells by their errors. 0.003 arcsec AOS FWHM at 30 deg."),
        top_in=1.1, left_in=6.65, width_in=3.15, size_pt=11)
    add_notes(slide, (
        VPL_NOTE + ROT_BY_EL_NOTE + "Lines: ΔLUT(e_mid, t) - ΔLUT(e_mid, 0). The earlier per-pair fit (v23post-el22_12-rot5_5) "
                 "was 27 µm off along elevation for Cam dy, its rotator terms leaking into the "
                 "El shape; here Cam dy matches. In 22/12 the rotator pairs give "
                 "Cam dz up to +300 µm at ±70 deg, the M2 dz / Cam dz degeneracy; Camera 5/5 "
                 "removes it. Source: make_figures.py fig_poly_proj."))

def s_lut_v24(slide):
    keep_brief_and_drop_body(slide)
    figure_slide(slide, "fig_lut_v24.png",
                 "v23 Camera hexapod LUT (blue) and v23 + ΔLUT (orange), anchored at 70 deg "
                 "elevation, 0 deg rotator. Top: vs. elevation at rotator 0. Bottom: vs. "
                 "rotator at elevation 70 deg.",
                 VPL_NOTE + "v23: ts_config_mttcs v0.24.2 camera elevation_rotation_coeffs, "
                 "no filter offset. The build's lut_candidate.yaml holds v23 + Δ with this "
                 "anchor. M2 dz and Cam dz are split by the 22/12 recovery along the "
                 "direction the wavefront sees, so the pair is right together; only their "
                 "sum is well measured. Source: make_figures.py fig_lut_v24.", title="Proposed LUT: v23 and v23 + ΔLUT")


def s_bounce_modes_iq(slide):
    set_title(slide, "Bounce Test Results: Mirror-Mode FWHM")
    set_body(slide, [
        (0, "Largest change in each bending mode over the 7 elevation bounce legs, B "
            "against A = 70 deg, and the AOS FWHM of the wavefront it makes"),
        (0, "All bending modes together: 0.03 to 0.09 arcsec AOS FWHM per leg"),
        (1, "The hexapods cannot remove it, except the focus-like M1M3 B3 and M2 B5"),
        (1, "Left out of a hexapod LUT, it adds in quadrature: 0.70 arcsec becomes "
            "0.706 arcsec"),
    ], size_pt={0: 13, 1: 12})
    fit_body(slide, 0.28, 0.92, 9.4, 1.45)
    remove_named(slide, "caption")
    import re

    import pandas as pd
    t = pd.read_csv(study_file("mode_iq", "mode_iq_modes.csv"))
    rows = [["Mode", "Largest change (µm)", "B elevation (deg)", "Night",
             "Largest DZ terms, |DZ(k,j)| (µm)", "AOS FWHM (arcsec)"]]
    for _, r in t.iterrows():
        terms = [(k, abs(float(v))) for k, v in
                 re.findall(r"(DZ\(\d+,\d+\)) ([+-][\d.]+)", r.dz_top)]
        big = [x for x in terms if x[1] >= 0.005] or terms[:1]
        tiny = abs(r.delta_um) < 0.001  # M1M3 B6, B7
        fmt = ".4f" if tiny else ".3f"
        dz = ", ".join(f"{k} {v:{fmt}}" for k, v in big)
        rows.append([r["mode"], f"{r.delta_um:+{fmt}} ± {r.err_um:{fmt}}",
                     r.leg.split("=")[1], str(r.night), dz,
                     "< 0.001" if r.fwhm_arcsec < 0.001 else f"{r.fwhm_arcsec:.3f}"])
    remove_named(slide, "table")
    add_table(slide, rows, 0.45, 2.42, [0.95, 1.55, 1.05, 0.95, 3.7, 1.2], size_pt=8.5)
    add_notes(slide, (
        "bounce_aba d14s-batoid-22_12, aba_state: each mode's largest |change| over the "
        "(night, leg) values, with its Monte Carlo error. DZ terms: the fitted sensitivity "
        "matrix (fitted_smatrix sparse_with22) column times the change, the terms above "
        "0.005 µm; magnitudes, since the stored S carries the opposite sign. AOS FWHM: "
        "aos/code/aos_fwhm.py, median over the focal plane within 1.75 deg, ts_wep "
        "convertZernikesToPsfWidth. M2 B4 (0.067 µm, 20260418) is DZ(1,9), field-constant "
        "trefoil, 0.083 µm, 0.033 arcsec. M2 B2 is larger on one night (20260711). Per "
        "leg, all 12 bending modes: 0.030 to 0.086 arcsec; after the best 10-DOF hexapod "
        "correction the same to 0.001 arcsec. M1M3 B6 and B7 change by less than 0.001 "
        "µm. Source: aos/dlut_fit_method/code/mode_iq.py."))


def s_pairs_10_8(slide):
    set_title(slide, "Elevation Pairs: 10 Hexapod DOF, 8 Modes")
    set_body(slide, [
        (0, "Recover the elevation pairs with the hexapods only: 10 DOF, no mirror "
            "bending modes"),
        (0, "Keep 8 of the 10 v-modes"),
        (1, "Modes 9 and 10 move M2 and the Camera sideways together, with M2 tilt: "
            "almost no wavefront change, so noise drives them"),
        (1, "Mode 8, M2 dz against Cam dz, is kept, as in 22/12"),
        (0, "Same scatter as 22/12: M2 dx 40 µm nMAD of the pair fit (10/10: 860 µm)"),
        (0, "ΔLUT the same as 22/12 to 0.004 arcsec AOS FWHM (median)"),
    ], size_pt={0: 14, 1: 12})
    body = body_placeholder(slide)
    body.left, body.top = Inches(0.28), Inches(1.0)
    body.width, body.height = Inches(5.2), Inches(4.0)
    remove_named(slide, "caption")
    add_figure(slide, "fig_sv_hex10.png", left_in=5.55, top_in=1.15, width_in=4.2)
    add_notes(slide, (
        "visit_pairs_lut v23post-el10_8-rot5_5@20261216: elevation pairs recovered with "
        "dof_set hexapod_10 and 8 v-modes (the Trim on the 22 DOF projected into them); "
        "rotator pairs in Camera 5/5, as in the other variants. Singular values "
        "(normalized, dimensionless; fitted_smatrix sparse_with22@20261114, range0.5_fwhm "
        "normalization): 17.4, 6.17, 6.16, 3.50, 3.50, 1.54, 1.54, 0.160 kept; 0.050, "
        "0.050 dropped. Elevation-pair residual nMAD (µm): M2 dx 40 (10/8), 40 (22/12), "
        "860 (10/10); Cam dx 200, 200, 629. ΔLUT minus the 22/12 ΔLUT over elevation "
        "30-80 deg, |rotator| <= 60 deg: AOS FWHM median 0.004, max 0.012 arcsec; largest "
        "DOF differences Cam dy 5.9 µm, M2 dz 3.4 µm. Source: make_figures.py fig_sv_hex10, "
        "aos/dlut_fit_method/code/mode_iq.py."))


def s_pairs_10_vs_22(slide):
    set_title(slide, "Elevation Pairs: 10/10, 10/8 vs. 22/12")
    keep_brief_and_drop_body(slide)
    remove_named(slide, "caption")
    add_figure(slide, study_file("mode_iq", "fig_pairs_10_vs_22.png"), left_in=0.2,
               top_in=0.98, width_in=7.0)
    add_caption(slide, (
        "Top: AOS FWHM of the wavefront each ΔLUT corrects (zero at 70 deg, 0 deg), and "
        "of its statistical error. Bottom: AOS FWHM of the difference between two "
        "ΔLUTs, the cost of installing one if the other is right.\n\nElevation 30–80 deg, |rotator| ≤ 60 deg, medians:\n"
        "10/10 − 22/12: 0.058 arcsec, near the 10/10 error of 0.078 arcsec\n"
        "10/8 − 22/12: 0.004 arcsec\n"
        "Errors: 22/12 0.030, 10/8 0.036 arcsec\n\n"
        "Rotator pairs: Camera 5/5 in all three."), top_in=1.1, left_in=7.3, width_in=2.5,
        size_pt=11)
    add_notes(slide, VPL_NOTE + (
        "Compared with v23post-el10_10-rot5_5@20261216 and v23post-el10_8-rot5_5@20261216. "
        "AOS FWHM of the hexapod-DOF wavefront (fitted sensitivity matrix) of each ΔLUT, "
        "of the differences, and of each fit's statistical error (rms over 40 draws from "
        "the night-clustered covariance), zero at the anchor (70 deg, 0 deg). Maxima over "
        "that grid (arcsec): 10/10 − 22/12 0.23, 10/8 − 22/12 0.012; errors 22/12 0.084, "
        "10/8 0.089, 10/10 0.18. The 10/10 noise is in modes 9 and 10 (see the previous "
        "slide). Source: aos/dlut_fit_method/code/mode_iq.py."))


def fig_left_caption_right(slide, fig, title, caption, notes, width_in=7.0,
                           caption_height_in=0.35):
    """Figure on the left under the title, caption in a column on the right."""
    keep_brief_and_drop_body(slide)
    set_title(slide, title)
    remove_named(slide, "caption")
    add_figure(slide, fig, left_in=0.15, top_in=0.98, width_in=width_in)
    left = 0.15 + width_in + 0.1
    add_caption(slide, caption, top_in=1.15, left_in=left, width_in=9.85 - left, size_pt=11,
                height_in=caption_height_in)
    add_notes(slide, notes)


CELLS_NOTE = ("Cells: visit_pairs_lut v23post-cells-extrap140@20261217 table cells. Per cell a Huber "
              "fit of DOF₂ − DOF₁ on [1, ΔEl, ΔRot], night-clustered errors, at least 50 pairs. "
              "Chained: slopes integrated across the cells of a band from the anchor, errors "
              "in quadrature; a cell centre is shown only if every cell between it and the "
              "anchor exists. Fit lines: ΔLUT(x, band mean) − ΔLUT(anchor, band mean), the "
              "band mean the pair-weighted mean of its cells. Points are offset slightly "
              "within a band for legibility. Open points: cells filled by extrapolation or "
              "copying. Source: make_figures.py cells_figure. ")


def s_cells_cam_el(slide):
    fig_left_caption_right(
        slide, "fig_cells_cam_el.png", "ΔLUT Fit: Camera Hexapod DOF vs. Elevation",
        "Points: the El slopes of the elevation-pair cells (22/12), chained head to "
        "tail from 0 at 70 deg, one color per band of mean RotAng.\n\nLines: the "
        "ΔLUT fit at the band's mean RotAng, also 0 at 70 deg.",
        VPL_NOTE + CELLS_NOTE, caption_height_in=1.4)


def s_cells_cam_el_abs(slide):
    """Aaron, 2026-12-17: slide 34 with ΔLUT = 0 only at (70, 0) deg."""
    fig_left_caption_right(
        slide, "fig_cells_cam_el_abs.png",
        "ΔLUT Fit: Camera Hexapod DOF vs. Elevation, 0 at (70, 0)",
        "As the previous slide, but 0 only at El 70 deg, RotAng 0 deg.\n\nPoints: each "
        "band's El slopes chained from 70 deg, plus the band's value at 70 deg from the "
        "RotAng slopes of the 65-75 deg rotator-pair cells, chained from RotAng 0.\n\n"
        "Lines: the ΔLUT fit at the band's mean RotAng.",
        VPL_NOTE + CELLS_NOTE + "Offset per band: chain_curve of the rotator cells with "
        "El 65-75 deg (Camera 5/5) from RotAng 0 to the band's pair-weighted mean RotAng, "
        "error added in quadrature. Source: make_figures.py fig_cells_cam_el_abs.",
        caption_height_in=1.95)
    small_title(slide, 22)


def s_cells_m2_el(slide):
    fig_left_caption_right(
        slide, "fig_cells_m2_el.png", "ΔLUT Fit: M2 Hexapod DOF vs. Elevation",
        "The M2 ΔLUT only has elevation terms, so one line serves every range of Camera "
        "Rotator. \n\nThe remaining variation in Camera Rotator Angle is a feature of the "
        "22 DOF, 12 vmode SVD decomposition, and since the M2 Hexapod LUT does not depend "
        "on Rotator, this extra variation is ignored. ",
        VPL_NOTE + CELLS_NOTE + "Transfer test: aos/dlut_fit_method run "
        "20261216_m2_to_camera; median AOS FWHM left for the elevation pairs 0.044 arcsec "
        "without, 0.043-0.048 with.", caption_height_in=1.95)


def s_cells_cam_rot(slide):
    fig_left_caption_right(
        slide, "fig_cells_cam_rot.png", "ΔLUT Fit: Camera Hexapod DOF vs. Rotator Angle",
        "Points: the RotAng slopes of the rotator-pair cells (Camera 5/5), chained "
        "head to tail from 0 at RotAng 0, one color per band of mean El.\n\nLines: "
        "the ΔLUT fit at the band's mean El, also 0 at RotAng 0.\n\nGrey: no data beyond "
        "|RotAng| of 79.5 deg",
        VPL_NOTE + CELLS_NOTE, caption_height_in=1.95)


def s_dlut_cam_maps(slide):
    keep_brief_and_drop_body(slide)
    figure_slide(
        slide, "fig_dlut_cam_maps.png",
        "Camera hexapod ΔLUT over elevation and camera rotator angle, 0 at (70 deg, 0 deg).",
        VPL_NOTE + "Terms (i, j) of El^i RotAng^j, those of each v23 axis: Cam dx, dy i ≤ 3, "
        "j ≤ 5; Cam rx i ≤ 3, j ≤ 6; Cam ry i ≤ 3, j ≤ 4; Cam dz i ≤ 3, j = 0, and (0, 1). "
        "Colour scale from |rotator| ≤ 79.5 deg. Source: make_figures.py fig_dlut_cam_maps.",
        title="ΔLUT: Camera Hexapod", width_in=9.4, max_bottom_in=4.75)


def s_dlut_m2(slide):
    keep_brief_and_drop_body(slide)
    figure_slide(
        slide, "fig_dlut_m2.png",
        "M2 hexapod ΔLUT vs. elevation, El terms only, 0 at 70 deg; band ±1σ.",
        VPL_NOTE + "Source: make_figures.py fig_dlut_m2.",
        title="ΔLUT: M2 Hexapod", width_in=9.4, max_bottom_in=4.75)


def lut_map_slide(name, label, spell="color", cap_h=0.54):
    """Aaron's edit of 2026-12-16 respelled dz, dx, dy only; rx, ry keep his text."""
    def draft(slide):
        keep_brief_and_drop_body(slide)
        figure_slide(
            slide, f"fig_lut_map_cam_{name}.png",
            f"v23 LUT (left) and v23 + ΔLUT (right), on one {spell} scale. Grey: beyond "
            "79.5 deg, the largest rotator angle of any science visit.",
            VPL_NOTE + "v23: ts_config_mttcs v0.24.2 camera elevation_rotation_coeffs, no "
            "filter offset; v23 + ΔLUT is the build's lut_candidate.yaml (in ts_config_mttcs form: MTHexapod_v7_init_LUTv24.yaml). Colour scale from "
            "|rotator| ≤ 79.5 deg. Source: make_figures.py fig_lut_cam_maps.",
            title=f"Proposed LUT: {label}", width_in=9.4, max_bottom_in=4.6,
            caption_height_in=cap_h)
    return draft


s_lut_cam_dz = lut_map_slide("dz", "Cam dz")
s_lut_cam_dx = lut_map_slide("dx", "Cam dx")
s_lut_cam_dy = lut_map_slide("dy", "Cam dy")
s_lut_cam_rx = lut_map_slide("rx", "Cam rx", "colour", 0.35)
s_lut_cam_ry = lut_map_slide("ry", "Cam ry", "colour", 0.35)


def small_title(slide, size_pt):
    """A long title on one line."""
    for para in slide.shapes.title.text_frame.paragraphs:
        for run in para.runs:
            run.font.size = Pt(size_pt)


DIRECT_NOTE = ("aos/dlut_direct run 20261217_compare_cells_extrap140, dlut_direct.pdf (visit_dof d14s-22_12 and "
               "dlut_maps @20261217): per science visit need = R(Dev) + Π(Trim + ΔLUT), 22/12, "
               "median per 5 deg El x 10 deg RotAng bin (≥ 30 visits) less the bin centred on "
               "(70, 0) deg; M2 dz, Cam dz less the thermal-LUT prediction. Source: "
               "make_figures.py fig_dlut_direct_pages (the page with its own title and this footnote cropped). ")


def s_direct_cam_epochs(slide):
    """Content from Aaron, 2026-12-17: study PDF page 15, title only."""
    figure_slide(slide, "fig_direct_cam_epochs.png", None,
                 DIRECT_NOTE + "Page 15: one colour scale per DOF across the three epochs.",
                 title="Direct Measurement of ΔLUT for Camera Hexapod DOF", width_in=9.6,
                 top_in=1.02, max_bottom_in=5.05)
    small_title(slide, 24)


def s_direct_cam_vs_cells(slide):
    """Content from Aaron, 2026-12-17: study PDF page 3, title only."""
    figure_slide(slide, "fig_direct_cam_vs_cells.png", None,
                 DIRECT_NOTE + "Page 3: cell fit = visit_pairs_lut v23post-cells-extrap at each bin's "
                 "mean (El, RotAng) less at the anchor bin's mean; last column less one "
                 "constant per DOF, the error-weighted mean difference.",
                 title="ΔLUT Camera Hexapod DOF, Visits vs. Visit Pairs Cell Fit", width_in=9.6,
                 top_in=1.02, max_bottom_in=5.05)
    small_title(slide, 22)


def s_slew_iq(slide):
    """Content from Aaron, 2026-12-18: slew_iq study PDF page 2, title only."""
    figure_slide(slide, "fig_slew_iq_summary.png", None,
                 "aos/slew_iq run 20261218_slew_iq, slew_iq.pdf page 2 (its own title cropped). "
                 "Consecutive v23post science visits < 10 min apart; δDOF = ΔLUT(El2, Rot2) − "
                 "ΔLUT(El1, Rot1), 10 hexapod DOF, ΔLUT = visit_pairs_lut "
                 "v23post-cells-extrap140@20261217; ΔAOS FWHM = AOS FWHM of δDOF. Check panel: "
                 "visit_pairs_lut v23post-wf10_8 pairs. Source: make_figures.py "
                 "fig_slew_iq_summary.",
                 title="Image Quality Cost of the v23 LUT Error per Slew", width_in=9.6,
                 top_in=0.98, max_bottom_in=5.12)
    small_title(slide, 24)

def s_lut_m2(slide):
    keep_brief_and_drop_body(slide)
    figure_slide(
        slide, "fig_lut_m2.png",
        "v23 LUT (blue) and v23 + ΔLUT (orange, band ±1σ) vs. elevation; no rotator terms.",
        VPL_NOTE + "v23: ts_config_mttcs v0.24.2 m2 elevation_rotation_coeffs (x and v "
        "constant, y, z, u quartic in El). Source: make_figures.py fig_lut_m2.",
        title="Proposed LUT: M2 Hexapod", width_in=9.4, max_bottom_in=4.75)


ORDER = ["title", "intro", "bounce_samples", "bounce_z7", "bounce_dz_sequence",
         "bounce_aba", "bounce_dz17", "bounce_state", "bounce_cam", "bounce_m2hex",
         "bounce_dz", "bounce_m1m3", "bounce_m2modes", "bounce_modes_iq", "bounce_fwhm",
         "pairs_method", "pairs_state", "pairs_schemes",
         "pairs_elev_fit", "pairs_rot_fit", "pairs_chain",
         "pairs_cam_epochs", "pairs_m2hex_epochs", "pairs_m1m3_epochs",
         "pairs_m2modes_epochs", "cmp_cam", "cmp_m2hex", "cmp_m1m3", "cmp_m2modes",
         "pairs_scheme_fwhm", "lut_decisions", "dlut_fit_method", "pairs_grid",
         "cells_cam_el", "cells_cam_el_abs", "cells_m2_el", "cells_cam_rot", "dlut_cam_maps", "dlut_m2",
         "lut_cam_dz", "lut_cam_dx", "lut_cam_dy", "lut_cam_rx", "lut_cam_ry", "lut_m2",
         "direct_cam_epochs", "direct_cam_vs_cells", "slew_iq"]
# Aaron dropped the last twelve slides on 2026-12-16.
OBSOLETE = ["old_elev_vs_bounce", "old_rot_vs_bounce", "old_proposed", "old_coeffs",
            "fits_compared", "pairs_10_8", "pairs_10_vs_22", "installation",
            "pairs_rot_by_el", "pairs_rot_by_el2", "m2_by_rot", "model_2d_proj", "model_2d",
            "model_2d_cam2", "model_2d_m2a", "model_2d_m2b", "lut_v24"]
# Tags for the 21-slide deck of 2026-12-15, applied once to an untagged deck.
FIRST_TAGS = ["title", "intro", "bounce_samples", "bounce_z7", "bounce_dz_sequence",
              "bounce_aba", "bounce_dz17", "bounce_state", "bounce_cam", "bounce_fwhm",
              "pairs_method", "pairs_state", "pairs_schemes",
         "pairs_elev_fit", "pairs_rot_fit",
              "pairs_cam_epochs", "model_2d", "old_elev_vs_bounce", "old_rot_vs_bounce",
              "old_proposed", "old_coeffs", "installation"]

DRAFTED = {"intro": slide_02_introduction, "bounce_samples": slide_03_bounce_samples,
           "bounce_z7": slide_04_donuts_to_dz, "bounce_dz_sequence": slide_05_dz_sequence,
           "bounce_aba": slide_06_aba, "bounce_dz17": slide_07_aba_dz17,
           "bounce_state": slide_08_state_recovery, "bounce_cam": s_bounce_cam,
           "bounce_m2hex": s_bounce_m2hex, "bounce_dz": s_bounce_dz,
           "bounce_m1m3": s_bounce_m1m3, "bounce_m2modes": s_bounce_m2modes,
           "bounce_fwhm": slide_10_bounce_fwhm, "pairs_method": s_pairs_method,
           "pairs_state": s_pairs_state, "pairs_elev_fit": s_pairs_elev_fit,
           "pairs_rot_fit": s_pairs_rot_fit, "pairs_chain": s_pairs_chain,
           "pairs_cam_epochs": s_pairs_cam_epochs, "pairs_m2hex_epochs": s_pairs_m2hex_epochs,
           "pairs_m1m3_epochs": s_pairs_m1m3_epochs,
           "pairs_m2modes_epochs": s_pairs_m2modes_epochs, "cmp_cam": s_cmp_cam,
           "cmp_m2hex": s_cmp_m2hex, "cmp_m1m3": s_cmp_m1m3, "cmp_m2modes": s_cmp_m2modes,
           "pairs_rot_by_el": s_pairs_rot_by_el, "pairs_schemes": s_pairs_schemes,
           "dlut_fit_method": s_dlut_fit_method,
           "pairs_scheme_fwhm": s_pairs_scheme_fwhm, "lut_decisions": s_lut_decisions, "m2_by_rot": s_m2_by_rot, "pairs_grid": s_pairs_grid, "pairs_rot_by_el2": s_pairs_rot_by_el2, "model_2d": s_model_2d,
           "model_2d_proj": s_model_2d_proj, "model_2d_cam2": s_model_2d_cam2,
           "model_2d_m2a": s_model_2d_m2a, "model_2d_m2b": s_model_2d_m2b, "lut_v24": s_lut_v24,
           "bounce_modes_iq": s_bounce_modes_iq, "pairs_10_8": s_pairs_10_8, "pairs_10_vs_22": s_pairs_10_vs_22,
           "installation": slide_21_installation, "cells_cam_el": s_cells_cam_el,
           "cells_m2_el": s_cells_m2_el, "cells_cam_rot": s_cells_cam_rot,
           "dlut_cam_maps": s_dlut_cam_maps, "dlut_m2": s_dlut_m2, "lut_cam_dz": s_lut_cam_dz,
           "lut_cam_dx": s_lut_cam_dx, "lut_cam_dy": s_lut_cam_dy, "lut_cam_rx": s_lut_cam_rx,
           "lut_cam_ry": s_lut_cam_ry, "lut_m2": s_lut_m2,
           "cells_cam_el_abs": s_cells_cam_el_abs,
           "direct_cam_epochs": s_direct_cam_epochs,
           "direct_cam_vs_cells": s_direct_cam_vs_cells, "slew_iq": s_slew_iq}
DRAFTED = {k: v for k, v in DRAFTED.items() if k not in OBSOLETE}


def delete_slide(prs, slide):
    ids = prs.slides._sldIdLst
    for sld in list(ids):
        if prs.part.related_part(sld.rId) is slide.part:
            prs.part.drop_rel(sld.rId)
            ids.remove(sld)
            return


def sync_structure(prs):
    """Tag an untagged deck, add missing slides, drop obsolete ones, order by ORDER.

    Slides without a tag (added by hand) stay after the tagged slide they follow.
    """
    if not any(slide_tag(s) for s in prs.slides):
        assert len(prs.slides) == len(FIRST_TAGS), "untagged deck of unexpected length"
        for sl, tag in zip(prs.slides, FIRST_TAGS):
            set_tag(sl, tag)
    for sl in list(prs.slides):
        if slide_tag(sl) in OBSOLETE:
            delete_slide(prs, sl)
    present = {slide_tag(s) for s in prs.slides}
    layout = next(s for s in prs.slides if slide_tag(s) == "intro").slide_layout
    number_src = next(s for s in prs.slides if slide_tag(s) == "intro")
    for tag in ORDER:
        if tag not in present:
            sl = prs.slides.add_slide(layout)
            for shape in number_src.placeholders:
                if shape.placeholder_format.type == 13:  # SLIDE_NUMBER
                    sl.shapes._spTree.append(copy.deepcopy(shape._element))
            sl.notes_slide.notes_text_frame.text = "Brief: added in round 2 (2026-12-15)"
            set_tag(sl, tag)
    ids = prs.slides._sldIdLst
    entries = list(ids)
    groups, current = {}, None
    for sld, sl in zip(entries, prs.slides):
        tag = slide_tag(sl)
        if tag:
            current = tag
            groups[tag] = [sld]
        else:
            groups.setdefault(current, []).append(sld)
    for sld in entries:
        ids.remove(sld)
    for tag in ORDER:
        for sld in groups.get(tag, []):
            ids.append(sld)
    for tag, members in groups.items():
        if tag not in ORDER:
            for sld in members:
                ids.append(sld)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("slides", nargs="*", help="slide tags to draft, or 'all'")
    parser.add_argument("--deck", type=pathlib.Path, default=DECK)
    args = parser.parse_args()

    prs = Presentation(args.deck)
    sync_structure(prs)
    tags = list(DRAFTED) if args.slides == ["all"] else args.slides
    by_tag = {slide_tag(s): s for s in prs.slides}
    for tag in tags:
        DRAFTED[tag](by_tag[tag])
    for slide in prs.slides:
        prune_images(slide)
    # Added slides are named slide<N+1>.xml, which can collide with an existing part after
    # a deletion; renumber every slide part in deck order (temporary names first).
    for n, slide in enumerate(prs.slides, 1):
        slide.part.partname = PackURI(f"/ppt/slides/tmp_slide{n}.xml")
    for n, slide in enumerate(prs.slides, 1):
        slide.part.partname = PackURI(f"/ppt/slides/slide{n}.xml")
    prs.save(args.deck)
    print(f"Drafted {tags} in {args.deck}; {len(prs.slides)} slides")
    for n, sl in enumerate(prs.slides, 1):
        print(n, slide_tag(sl), sl.shapes.title.text if sl.shapes.title else "")


if __name__ == "__main__":
    main()
