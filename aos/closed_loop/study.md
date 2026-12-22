---
study: closed_loop
topic: aos
status: parked
question: "What delivered PSF does AOS closed-loop control give over a FAM visit sequence, given the corner-sensor recovery and a proportional controller?"
answer: ""
uses: {}  # old aos/output tree
started: 2026-09-07
---

# `closed_loop`

> **Code:** `code/run_closed_loop.py` (with `rubinwork/psf_maps_lib.py`) · **Write-up:** [`closed_loop.md`](closed_loop.md) · **Output:** `output/` (the study `output@`)

## Question

What delivered PSF does AOS closed-loop control give over a FAM visit sequence, given the corner-sensor recovery and a proportional controller?

## Current answer

None current: the eight PDFs in `output/` predate the split from `psf` and the single-`<mi>` change.

## Log

### 2026-09-07 — backfilled from docs and history

Moved from `aos/code/closed_loop/`. It imports the WFS-mimic defaults from `rubinwork.wfs_mimic`. Converted 2026-10-23 in phase 5.

### 2026-12-22 — PID-study inputs and the 20260311 run

`notebooks/aos_pid_study_i8.ipynb` (PID, Smith predictor, Kalman and minimum-variance
controllers on the Z4 / v-mode 5 focus loop) read its tables from the old
`~/notebooks/AOS_Table/temp/`. Those tables, and the ones for 20260311, now sit in
`output/pid_inputs/` (`filtered_table_<day_obs>.parquet`,
`raw_filtered_table_<day_obs>.parquet`, made by `nightly_report_ts_version.ipynb`
from the EFD and ConsDB). `notebooks/aos_pid_study_i8_20260311.ipynb` is the same
code run on 20260311, selecting BLOCK-T698 rather than BLOCK-421; it keeps those
outputs. Neither notebook was rerun.
