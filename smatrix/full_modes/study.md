---
study: full_modes
topic: smatrix
status: done
question: "How much wavefront leverage do the bending modes beyond the 20 per mirror that the AOS uses carry?"
answer: "M1M3 modes stay active well past 20: cumulative wavefront variance reaches 90% (dimensionless) only by mode about 99; M2 reaches it by about 36. B52 is 96% m=0 (dimensionless, power fraction) and drives Z4, Z11 and Z22, and is not in the AOS set."
uses:
  full_smatrix: bend_full@20261225, bend_zemax@20261225
started: 2026-07-31
---

# `full_modes`: the full M1M3 and M2 bending-mode sets

> **Code:** `code/` (analysis and plots; the mode sets and full sensitivity matrices are the `full_smatrix` product) · **Write-up:** [`../README.md`](../README.md), Full bending-mode set; [`../docs/plots.md`](../docs/plots.md) sections 3, 4, 6, 7 · **Output:** `smatrix/output/` (topic data)

## Question

How much wavefront leverage do the bending modes beyond the 20 per mirror that the AOS uses carry?

## Current answer

From the full FEA mode sets, 156 M1M3 and 72 M2 modes (`bend_full`, 238 DOF with the 10 rigid-body DOF):

- **M1M3 modes stay optically active well past the 20 the AOS uses:** cumulative wavefront variance reaches 90% (dimensionless) only by mode about 99. M2 falls off faster, 90% by about 36.
- Mode N drives progressively higher pupil Noll (the diagonal coupling in the pupil heatmap).
- **B52** (raw index 51) is 96% m=0 (dimensionless, power fraction), drives Z4, Z11 and Z22, and is not in the AOS-used 20.
- The M1M3 full modes equal the batoid/OFC modes (corr +1.000, dimensionless); M2 matches up to rotations within degenerate pairs.

## Log

### 2026-12-25 — the mode sets and full matrices are the `full_smatrix` product

The builders (`build_full_modes.py`, `zemax_build/`) became the `full_smatrix` product,
build `20261225` of both variants (`179bf9dd`; sensitivity stage in batch jobs 51039448 and
51039449, 11-12 min on 32 CPUs). All seven scripts now read the product and write into dated runs
(`20261225_full_mode_analysis`, `_plot_full_sensitivity`, `_plot_full_svd`, `_plot_full_rf`,
`_plot_b52`, `_mode_gallery`, `_mode_gallery_full`), not the old `smatrix/output`;
`plot_full_rf` and `plot_full_svd` compute the full weights with
`rubinwork.smatrix.normalization_weights` instead of reading `normalization_all.npz` from
`smatrix/normalization`. Rerun: B52 (raw 51) is 0.961 m=0 on M1 (surface Zernike power,
dimensionless), as recorded; the full ZEMAX SVD gives s1 17.4, s20 0.173, s50 0.0394
(dimensionless, singular values of the weighted matrix).

- `bend_full` (238 DOF) reproduces this study's answer: M1M3 leverage variance reaches 90%
  (dimensionless) by mode 99 and 99% by 137; M2 90% by mode 36.
- `bend_zemax` (232 DOF) was never on S3DF. The flags that rebuild it, so that its first 30
  modes per mirror equal the Zenodo `bend/` set to 4.3e-6 of the largest value, are
  `--M1ptt 0 --M3ptt 0`, `--M2ptt 6`, annular per-mirror Zernikes, no swap,
  `--nkeep 153`/`69`. The OFC's 20 modes are raw M1M3 [0-18, 26] and M2 [0-16, 25-27].
- Its 50 OFC columns match the shipped ts_ofc matrix with a median max-based relative
  difference of 1.4e-4 (dimensionless) but 1.8e-2 on M1M3 b15 and 5.2e-3 on b14; the
  Zenodo modes give the same, so this is the stack against the shipped matrix, not the
  rebuild (the `ofc_reproduction` study recorded < 0.2% for every DOF).
- The IM and ZEMAX M1M3 bases are not equal in the sensitivity: S-matrix columns of raw
  modes 0-13 agree to corr >= 0.994, but modes 14, 15 and 24-28 to 0.90-0.96, and raw 19
  and 26 trade places (corr 0.095 and 0.141; dimensionless, n = 899 DZ terms).

### 2026-09-07 — backfilled from docs and history

Backfilled 2026-10-18 from `smatrix/README.md` and `docs/plots.md`. Done in the phase 5 triage (no work since July to September). Seven analysis and plot scripts moved here from `smatrix/code/`; the dataset builder `build_full_modes.py`, `zemax_build/` (tooling, the only recovery path for `bend_zemax/`) and `compute_smatrix.py` stay in `smatrix/code/`. Outputs stay in `smatrix/output/`.
