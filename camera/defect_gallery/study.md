---
study: defect_gallery
topic: camera
status: done
question: What do the main LSSTCam CCD defects look like in DRP-processed on-sky images?
answer: Image gallery of seven defect types in exposure 20250813 seq 333, reprocessed with the DRP w_2025_39 calibrations; see figures/.
uses: {}
started: 2026-12-22
---

# `defect_gallery`

## Question

What do the main LSSTCam CCD defects look like in DRP-processed on-sky images?

## Current answer

A gallery, not a measurement. `notebooks/defect_gallery.ipynb` runs ISR on exposure
2025-08-13 seq 333 with the calibrations of DRP collection
`LSSTCam/runs/DRP/20250604_20250921/w_2025_39/DM-52645` in `/repo/main`, and shows each
defect next to its DRP visit image:

| figure | CCD | defect |
|---|---|---|
| `R11_S01_e2v_edgebleed.png` | R11_S01 (e2v) | edge bleed from a saturated star |
| `R01_S12_ITL_edgebleed.png` | R01_S12 (ITL) | edge bleed |
| `R02_S00_ITL_dip.png`, `R02_S00_dmisr_ITL_dip.png` | R02_S00 (ITL) | ITL dip, own ISR and DM ISR |
| `R24_S22_e2v_thermometrum.png` | R24_S22 (e2v) | bright column ("thermometrum") |
| `R02_S11_vampirepixels.png` | R02_S11 (ITL) | vampire pixels |
| notebook only | R14_S11 (e2v) | "ardenti negans", Eli's name for it |

## Log

### 2026-12-22 — started

Study created from `~/notebooks/Commissioning/CameraImages/defect-gallery_part1.ipynb`
(last edited 2026-06-15) and its six PNGs, now in `figures/`. `from myutils import *`
replaced by the four names it used (`camera`, `det_names`, `det_nums`, `add_colorbar`), and
`savefig` writes to `../figures/`. The import cells run; the ISR and plotting cells were
not rerun.

Rerun check against today's Butler: todo item 16 in `notes/todos/todo-ideas.md`.
