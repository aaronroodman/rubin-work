"""Render a deck to PNGs for a layout check (LibreOffice in apptainer, then PyMuPDF).

LibreOffice substitutes a wider font for Arial, so text that fits here fits in
PowerPoint. Writes slideNN.png into /tmp/claude_lo2.

Run: ``python notes/20261213-aos-lut-deck/render_deck.py DECK.pptx [SLIDE ...]``
"""

import pathlib
import shutil
import subprocess
import sys

import fitz

SIF = "/sdf/group/rubin/u/roodman/envs/libreoffice_sif/libreoffice.sif"
WORK = pathlib.Path("/tmp/claude_lo2")


def main():
    deck = pathlib.Path(sys.argv[1])
    slides = [int(s) for s in sys.argv[2:]]
    WORK.mkdir(exist_ok=True)
    shutil.copy(deck, WORK / "in.pptx")
    # LibreOffice cannot write to the /sdf/data file system from inside the container.
    subprocess.run(["apptainer", "exec", "--writable-tmpfs", "--bind", f"{WORK}:/work",
                    SIF, "sh", "-c",
                    "cd /work && HOME=/work soffice --headless --convert-to pdf in.pptx"],
                   check=True, capture_output=True)
    doc = fitz.open(WORK / "in.pdf")
    for n in slides or range(1, doc.page_count + 1):
        out = WORK / f"slide{n:02d}.png"
        doc[n - 1].get_pixmap(dpi=110).save(out)
        print(out)


if __name__ == "__main__":
    main()
