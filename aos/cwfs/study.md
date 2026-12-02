---
study: cwfs
topic: aos
status: active
question: "Does the optical state recovered from the corner wavefront sensors agree with the FAM full-focal-plane measurement, Zernike by Zernike?"
answer: "Danish 1.3 blitz unpaired agrees well (median Pearson r 0.69-0.86 per corner sensor, dimensionless), against 0.26-0.42 for Danish 1.2 refitWcs. Z11 and Z14 still carry equal and opposite intra/extra offsets (Z14 about +0.26 um SW0, -0.26 um SW1); that split belongs to aos/intra_extra."
uses:
  wfs_corner_compare: d12-refitWcs@20261024, d13-blitz_unpaired@20261024
  cwfs_science: d14-sparse_rso1224@20261202, d13-blitz_rso1071@20261026
  cwfs_tables: d12-refitWcs@20261013, d13-blitz_unpaired@20261024
  fam_tables: danish_1_2@20261013, danish_1_3@20261024
  miw: d12-A_50_34_i, d12-A_50_34_i_5rot  # wfs_dof_compare, through aos/Snakefile
started: 2026-09-06
---

# `cwfs`

> **Code:** `code/` (corner and DOF comparisons, the parked refit ensemble) · **Notebooks:** `notebooks/` · **Write-up:** [`cwfs.md`](cwfs.md) · **Output:** `output/` (the study `output@`: `wfs_dof_compare/`, dated `wfs_corner_compare` runs); tables in the `wfs_corner_compare` and `cwfs_tables` products

## Question

Does the optical state recovered from the corner wavefront sensors agree with the FAM full-focal-plane measurement, Zernike by Zernike?

## Current answer

- Danish 1.3 blitz unpaired (v3.14 pupil) tracks the FAM far better than Danish 1.2: median Pearson r 0.69-0.86 per corner sensor against 0.26-0.42 (dimensionless), at 50-63 nm of wavefront robust scatter.
- Z11 and Z14 carry equal and opposite offsets on the intra (SW1) and extra (SW0) halves, about ±0.13 µm and ±0.26 µm of wavefront; the side mean is near zero.
- Under Danish 1.2, per-Zernike CWFS–FAM offsets (Z11 spherical, Z14 tetrafoil, Z7 coma) persist under a radius-matched comparison.
- The Z11/Z14 intra- against extra-focal split is unexplained; it belongs to [`../intra_extra`](../intra_extra/study.md).
- The refit-ensemble pair is parked pending Danish 1.2 FAM reprocessing.

## Log

### 2026-12-02 — science CWFS: Danish 1.4 sparse against Danish 1.3 dense

`code/run_cwfs_science_compare.py` compares two `cwfs_science` variants on the science
visits they share. The compared value is the corner value: per visit and corner raft, the
mean over the intra (SW1) and extra (SW0) half-chips of the quality-selected per-CCD
median Zernike, µm of wavefront, OCS. `d14-sparse_rso1224` (Danish 1.4, sparse fit with
Z22, spider shadows modelled, v4_speed cadaper + pylon mask; 138,420 visits) against
`d13-blitz_rso1071` (Danish 1.3, dense, no spider, v3.14 mask; 92,388 visits): 90,239
common visits, 357,776 corner values (counts). Run in
`output/20261202_cwfs_science_compare/`.

| Noll | median new - old [µm] | nMAD new - old [µm] | median intra / extra, per CCD [µm] | Spearman rho |
|---|---|---|---|---|
| Z4 | -0.005 | 0.023 | -0.059 / +0.047 | 0.983 |
| Z5 | -0.116 | 0.361 | -0.078 / -0.153 | 0.701 |
| Z6 | -0.242 | 0.354 | -0.188 / -0.280 | 0.657 |
| Z7 | +0.302 | 0.268 | +0.288 / +0.305 | 0.624 |
| Z8 | -0.070 | 0.155 | -0.075 / -0.062 | 0.702 |
| Z11 | -0.002 | 0.019 | -0.045 / +0.042 | 0.950 |
| Z14 | +0.008 | 0.114 | +0.241 / -0.222 | 0.315 |
| Z22 | -0.002 | 0.008 | +0.003 / -0.006 | 0.964 |

Spearman rho is dimensionless; Pearson r is low on every term (0.11 on Z4) because a few
outlying corner values dominate it, so rho is the one to read.

- **Z4, Z11 and Z22 agree** in the corner value (median within 0.005 µm, rho 0.95-0.98).
  Their per-side shifts are equal and opposite: odd in defocus, as
  `../v4speed_spiderbias` found for the spider term.
- **Z14 flips sign by side** (+0.241 µm intra, -0.222 µm extra) and cancels in the corner
  value, the same odd-in-defocus pattern.
- **Astigmatism and Z7 shift**, and do not cancel. By raft, Z5 -0.33 to +0.08 µm, Z6
  -0.43 to -0.09 µm, Z7 +0.21 to +0.41 µm. The same Z7 shift is in the FAM: on visit
  2026031500122, d14 sparse minus `danish_1_3` dense is +0.573 µm, but d14 sparse minus
  `d13-sparse` is -0.070 µm (median over 3,333 matched donuts). So it is the sparse fit
  against the dense fit, not Danish 1.4.
- **The Z7 shift depends on the epoch**: monthly median +0.40 to +0.48 µm January-March
  2026, +0.14 to +0.16 µm May-July 2026. Not explained.

**Family fit** (Aaron, 2026-12-02): each sparse term on the dense terms of the same
signed azimuthal order m, e.g. Z6_sparse = c0 + c1 Z6 + c2 Z12 + c3 Z24 (dense). Huber RLM
with intercept on the deviation (zk - intrinsic) of the corner value, all rafts, OCS;
residual nMAD in µm of wavefront, own dense term only against the whole family.
`output/20261202_cwfs_science_compare/cwfs_science_family_fit_{OCS,CCS}.{pdf,csv}`.

| sparse | dense family | c per dense term (dimensionless) | c0 [µm] | nMAD own term -> family [µm] |
|---|---|---|---|---|
| Z4 | Z4 Z11 Z22 | +0.995 +0.085 +0.181 | +0.007 | 0.033 -> 0.033 |
| Z5 | Z5 Z13 Z23 | +0.878 +3.079 -0.257 | -0.051 | 0.446 -> 0.086 |
| Z6 | Z6 Z12 Z24 | +0.896 +3.150 +0.499 | -0.019 | 0.415 -> 0.091 |
| Z7 | Z7 Z17 | +0.727 +1.796 | +0.195 | 0.310 -> 0.289 |
| Z8 | Z8 Z16 | +0.225 -0.038 | +0.006 | 0.226 -> 0.226 |
| Z11 | Z4 Z11 Z22 | -0.001 +0.780 -0.125 | -0.001 | 0.026 -> 0.025 |
| Z14 | Z14 Z26 | +0.245 +0.565 | +0.033 | 0.067 -> 0.064 |
| Z22 | Z4 Z11 Z22 | -0.000 -0.037 +0.961 | +0.036 | 0.010 -> 0.009 |

- **Astigmatism is the dense Z12/Z13 leaking in**: about 3 times the dense secondary
  astigmatism enters sparse Z5/Z6, and the family cuts the residual by a factor of 5.
- **Z7 improves by raft, not pooled**: by raft 0.23-0.29 -> 0.12-0.15 µm, with c(Z17)
  2.4-3.8 and c0 -0.09 to +0.29 µm varying by raft. Fitting in CCS gives the same.
- **The dense values are the noisy side.** Spearman rho of intra against extra deviation
  for the same visit and raft (dimensionless, n = 367,032): Z7 0.937 sparse against
  0.334 dense, Z8 0.893 against 0.361, Z6 0.919 against 0.468. Noise in the dense
  regressor biases the c toward zero, which is why Z8, Z9 and Z10 come out at 0.2-0.35.

![scatter](figures/cwfs_science_compare_d14_vs_d13.png)

![Z7 nightly](figures/cwfs_science_compare_d14_vs_d13_z7_nightly.png)


### 2026-10-24 — wfs_corner_compare as a product; Danish 1.3 blitz unpaired

`wfs_corner_compare` is now a product (`rubinwork/products/wfs_corner_compare/`, the
computation in `rubinwork.corner_compare`); `code/run_wfs_corner_compare.py` plots a
build. GP interpolation, 10 seeded optimizer restarts (2 unseeded before, which moved
11 of 126 test fits, count, by up to 0.26 µm). Runs in
`output/20261024_wfs_corner_compare/`.

| variant (build 20261024) | triplets [count] | nights | median Pearson r | median nMAD [nm] |
|---|---|---|---|---|
| `d12-refitWcs` | 3290 | 20250415-20260513 | 0.26-0.42 | 48-57 |
| `d13-blitz_unpaired` (v3.14 pupil) | 1839 | 20250417-20260619 | 0.69-0.86 | 50-63 |

Ranges are over corner sensors (dimensionless r; nMAD in nm of wavefront, the robust
scatter of CWFS about the Huber line, median over Zj).

- **Danish 1.3 blitz agrees with FAM far better** than Danish 1.2 refitWcs: median r
  0.69-0.86 against 0.26-0.42, at similar scatter.
- **The intra/extra split is clear.** Huber offset, CWFS minus FAM, on all four corners
  (count): Z11 SW0 (extra) -0.126 to -0.133 µm, SW1 (intra) +0.122 to +0.126 µm; Z14 SW0
  +0.241 to +0.274 µm, SW1 -0.253 to -0.271 µm. Equal and opposite, so the side mean is
  near zero. Z4 and Z7 offsets differ by corner, not by side.
- `d12-refitWcs` 20261024 adds the 2025 nights to the July table (3290 against 1122
  triplets). On the shared rows `cwfs_median` is identical and `fam_interp` differs by
  more than 0.01 µm on 685 of 94,185 (count), max 0.19 µm (the GP restarts). The July
  table is kept as build `20260707`; optatmo's `extract_cwfs_sigma.py` stays pinned to it.

![summary](figures/wfs_corner_compare_summary_d13-blitz_unpaired.png)


### 2026-10-08 — backfilled from docs and history

Moved from `aos/code/cwfs/` (less `run_wfs_mimic.py`, now its own study, and the `run_wfs_mktable.py` shim, which stays) and `aos/notebooks/cwfs/`. `robust_fit` moved to `rubinwork.common.utils`. Parked in the triage. Converted 2026-10-23 in phase 5.
