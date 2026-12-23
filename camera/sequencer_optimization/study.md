---
study: sequencer_optimization
topic: camera
status: parked
question: How do read noise, PTC gain, divisadero tearing and CTI on LSSTCam change between the 2 s and 3 s readout sequencers and under EMI tests, against Run 7?
answer: "Notebooks and plots only, June-July 2025: read noise, PTC gain, a00, turnoff, divisadero tearing and serial/parallel CTI per amplifier for the 3 s sequencer variants (3sISO2, 3sParallel, 3sRT, 3sRTIC) against v33 and Run 7 (E1880, E2016), the 2 s against 3 s bias runs (E6522, E7285, E7372, E7535, E7662), and EMI on/off runs (RF1, RF2)."
uses: {}
started: 2026-12-22
---

# `sequencer_optimization`

## Question

How do read noise, PTC gain, divisadero tearing and CTI on LSSTCam change between the 2 s and 3 s readout sequencers and under EMI tests, against Run 7?

## Current answer

Notebooks and plots only, June-July 2025: read noise, PTC gain, a00, turnoff, divisadero tearing and serial/parallel CTI per amplifier for the 3 s sequencer variants (3sISO2, 3sParallel, 3sRT, 3sRTIC) against v33 and Run 7 (E1880, E2016), the 2 s against 3 s bias runs (E6522, E7285, E7372, E7535, E7662), and EMI on/off runs (RF1, RF2).

| notebook | content |
|---|---|
| `eopipe_sequencer_comparions-part1.ipynb` | 2 s against 3 s sequencer read noise from bias runs E6522–E7662, whole amplifier and 5×5 pixel |
| `eopipe-sequencer_comparisons-part2.ipynb` | 3 s sequencer variants against v33 and Run 7: read noise, PTC gain, a00, turnoff, divisadero, serial and parallel CTI |
| `eopipe-emi_comparisons-part1.ipynb` | read noise with EMI sources on and off (RF1, RF2) |

`figures/` holds six of the plots; all are in `output/notebook_files/`. The part-2 and EMI
notebooks both write `read_noise_comparisons.png` to the same place.

## Log

### 2026-12-22 — started

Moved from `~/notebooks/Commissioning/CameraOptimization/` on 2026-12-22. `from myutils import *` is replaced by imports from `rubinwork.camera_eo`; files the notebooks cache or write now sit under `output/notebook_files/` (an `OUT` prefix), laid out as in the old directory. The import cells run; the analysis cells were not rerun.

Butler check 2026-12-22: the `u/lsstccs/eo*` collections these notebooks read are now in `/repo/main` (none left in `/repo/embargo` or `/repo/embargo_new`). The E6522–E7714 bias runs, the clustering/BT546 3 s runs and the RF1/RF2 EMI runs exist there; the EMI runs carry only read-noise collections. Some `weekly` tags in part 2's run table (E1880 as w_2025_02, E2016 as w_2025_12) do not match the tags found (w_2024_35). The run `20250415_276..320` / w_2025_15 used by part 1 was not found in any of the three repos.

Rerun check against today's Butler: todo item 16 in `notes/todos/todo-ideas.md`.
`/repo/embargo_new` changed to `/repo/main` in the notebooks, where the eo_pipe collections now are.
