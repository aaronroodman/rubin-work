"""Build the AOS LUT slide deck from Aaron's Rubin-template draft.

Reads ``AOS LUT.pptx`` (Aaron's slide briefs) from the deck folder under the data root
and writes ``aos_lut_deck_vNN.pptx`` beside it. Each drafted slide gets its body text
replaced; Aaron's brief for that slide moves to the speaker notes. Slides not yet
drafted are left as they are.

Run: ``python notes/20261213-aos-lut-deck/build_deck.py --version 1``
"""

import argparse
import pathlib

from pptx import Presentation
from pptx.oxml.ns import qn
from pptx.util import Pt

DECK_DIR = pathlib.Path(
    "/sdf/group/rubin/u/roodman/LSST/rubin-work/notes/20261213-aos-lut-deck")
TEMPLATE = DECK_DIR / "AOS LUT.pptx"

# Indents and spacing copied from Aaron's draft slides (EMU and 1/100 pt).
LEVEL_MARGIN = {0: 285750, 1: 742950, 2: 1200150}
LEVEL_INDENT = -285750
SPACE_AFTER = 400
LEVEL_SIZE_PT = {0: 18, 1: 14, 2: 12}


def body_placeholder(slide):
    return next(s for s in slide.placeholders if s.placeholder_format.idx == 1)


def set_body(slide, items, size_pt=None):
    """Replace the body text with ``items``, a list of ``(level, text)``.

    Keeps the brief that was there in the speaker notes.
    """
    shape = body_placeholder(slide)
    brief = "\n".join(("    " * p.level) + p.text for p in shape.text_frame.paragraphs
                      if p.text.strip())
    notes = slide.notes_slide.notes_text_frame
    if brief and "Brief:" not in notes.text:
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
        spc = ppr.makeelement(qn("a:spcAft"), {})
        spc.append(spc.makeelement(qn("a:spcPts"), {"val": str(SPACE_AFTER)}))
        ppr.insert(0, spc)
        run = para.add_run()
        run.text = text
        run.font.size = Pt(sizes[level])


def add_notes(slide, text):
    notes = slide.notes_slide.notes_text_frame
    notes.text = notes.text + "\n\n" + text if notes.text else text


def slide_02_introduction(slide):
    set_body(slide, [
        (0, "AOS Look-Up Tables (LUTs) set the optics open loop"),
        (1, "Hexapod LUT: M2 and Camera positions vs. elevation, rotator angle, temperature"),
        (1, "M1M3 and M2 force LUTs: mirror figure vs. elevation, unchanged since LSSTCam began"),
        (1, "Closed-loop AOS (Trim) corrects what the LUT misses"),
        (1, "Hexapod LUT history: 2025 from on-sky data; Dec 2025 (v23) from laser tracking"),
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


DRAFTED = {2: slide_02_introduction}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", type=int, required=True)
    parser.add_argument("--template", type=pathlib.Path, default=TEMPLATE)
    args = parser.parse_args()

    prs = Presentation(args.template)
    for number, draft in DRAFTED.items():
        draft(prs.slides[number - 1])
    out = DECK_DIR / f"aos_lut_deck_v{args.version:02d}.pptx"
    prs.save(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
