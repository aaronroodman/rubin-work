---
study: cwfs
topic: aos
status: active
question: "Does the optical state recovered from the corner wavefront sensors agree with the FAM full-focal-plane measurement, Zernike by Zernike?"
answer: "Danish 1.3 blitz unpaired agrees well (median Pearson r 0.69-0.86 per corner sensor, dimensionless), against 0.26-0.42 for Danish 1.2 refitWcs. Z11 and Z14 still carry equal and opposite intra/extra offsets (Z14 about +0.26 um SW0, -0.26 um SW1); that split belongs to aos/intra_extra."
uses:
  wfs_corner_compare: d12-refitWcs@20261024, d13-blitz_unpaired@20261024, d14s-fam_infocus@20261202
  cwfs_science: d14-sparse_rso1224@20261202, d13-blitz_rso1071@20261026
  cwfs_tables: d12-refitWcs@20261013, d13-blitz_unpaired@20261024, d14s-fam_infocus@20261202
  fam_tables: danish_1_2@20261013, danish_1_3@20261024, d14-sparse@20261202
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

### 2026-12-02 — in-focus corners against FAM: Danish 1.4 sparse with spider

`wfs_corner_compare d14s-fam_infocus` @ 20261202: Danish 1.4 sparse (with Z22), spider
modelled, v4_speed cadaper + pylon mask, for both the in-focus CWFS and the FAM
(`fam_tables d14-sparse`). 3,491 triplets (count) over 149 nights 20250415-20260713,
against 1,835 for `d13-blitz_unpaired`. Plots in `output/20261202_wfs_corner_compare/`.

| Noll | Spearman rho d14 / d13 | robust scatter d14 / d13 [µm] |
|---|---|---|
| Z4 | 0.952 / 0.958 | 0.137 / 0.130 |
| Z5 | 0.881 / 0.824 | 0.180 / 0.225 |
| Z6 | 0.896 / 0.815 | 0.175 / 0.262 |
| Z7 | 0.952 / 0.870 | 0.074 / 0.119 |
| Z8 | 0.906 / 0.829 | 0.069 / 0.109 |
| Z9 | 0.750 / 0.766 | 0.086 / 0.112 |
| Z10 | 0.745 / 0.758 | 0.089 / 0.108 |
| Z11 | 0.973 / 0.976 | 0.021 / 0.021 |
| Z14 | 0.706 / 0.807 | 0.051 / 0.067 |
| Z15 | 0.640 / 0.693 | 0.050 / 0.064 |

Median over the eight corner half-chips of CWFS against FAM (rho dimensionless; scatter
of CWFS about the Huber line, µm of wavefront). Pearson r is low on d14 (median per
corner 0.02-0.50) because a few outlying triplets dominate it, so rho is the one to read.

- **Agreement improves for Z5-Z8**: rho up by 0.06-0.08 and the scatter down by a third.
- **The Z14 intra/extra split is nearly gone**: Huber offset CWFS minus FAM +0.007 to
  +0.026 µm extra (SW0) and -0.022 to -0.009 µm intra (SW1), against +0.241 to +0.274 and
  -0.271 to -0.253 µm for d13. Z11 shrinks from about +-0.13 to +-0.08 µm (-0.091 to
  -0.085 extra, +0.078 to +0.081 intra). Modelling the spider is the likely cause, as
  `../v4speed_spiderbias` predicts for Z14, but this run changes the Danish version, the
  mask and the Zernike set too.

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
signed azimuthal order m, with the own-term coefficient fixed at 1 and the others chosen
to minimise the nMAD about the slope-1 line directly (Nelder-Mead; c0 the median
residual), e.g. Z6_sparse = c0 + Z6 + c2 Z12 + c3 Z24 (dense). On the deviation
(zk - intrinsic) of the corner value, all rafts; nMAD in µm of wavefront, c
dimensionless. `output/20261202_cwfs_science_compare/cwfs_science_family_fit_{OCS,CCS}.{pdf,csv}`.

| sparse | c per other dense term (OCS) | nMAD sparse - dense -> family, OCS | c (CCS) | nMAD, CCS |
|---|---|---|---|---|
| Z5 | Z13 +3.45, Z23 +1.12 | 0.425 -> 0.074 | +3.58, +1.04 | 0.448 -> 0.067 |
| Z6 | Z12 +3.37, Z24 +1.15 | 0.411 -> 0.088 | +3.42, +1.97 | 0.427 -> 0.078 |
| Z7 | Z17 +1.61 | 0.318 -> 0.298 | +1.26 | 0.314 -> 0.299 |
| Z8 | Z16 -1.20 | 0.262 -> 0.255 | +0.13 | 0.312 -> 0.312 |
| Z9 | Z19 +2.10 | 0.102 -> 0.077 | +1.74 | 0.102 -> 0.084 |
| Z10 | Z18 +3.06 | 0.113 -> 0.070 | +3.08 | 0.114 -> 0.058 |
| Z14 | Z26 +1.58 | 0.116 -> 0.078 | +2.65 | 0.099 -> 0.044 |
| Z15 | Z25 +1.11 | 0.081 -> 0.069 | +2.41 | 0.102 -> 0.055 |

- **The unfitted secondary leaks in at 1-3.6 times its dense value.** Astigmatism takes
  Z12/Z13 at about 3.4 and cuts its scatter by a factor of 5-6; Z10 takes Z18 at 3.1.
- **Coma does not fit**: Z7 and Z8 barely improve, Z7 keeps c0 +0.15 µm (OCS), and the Z16
  coefficient flips sign between frames. Coma is where the other changes (Danish version,
  mask, spider) or the raft dependence matter.
- **CCS fits Z10-Z15 better than OCS**, as a camera-fixed (corner-position) effect would.
- The **dense values are the noisy side**: Spearman rho of intra against extra deviation
  for the same visit and raft (dimensionless, n = 367,032) is Z7 0.937 sparse against
  0.334 dense, Z8 0.893 against 0.361, Z6 0.919 against 0.468.
- **Methods dropped**: a free Huber fit shrinks the coefficients (regression dilution from
  the noisy dense terms; Z8 own slope 0.23), and Huber with slope 1 is steered by the
  engineering nights (Z8 nMAD 0.283, worse than no fit); a robust orthogonal fit diverges
  where a dense term has a small spread (Z8 on Z16, c = -489). Both are still in the PDF.
- **Nightly medians beyond ±1 µm are real**: engineering nights (T539 hexapod excursions,
  sensitivity blocks, early 2025), some of 1-7 visits; 119 of 1,268 (raft, night) for
  d14, 26 of 764 for d13. The plots clip at ±1 µm and mark them at the edge.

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

### 2026-12-06 — d14s offsets between CWFS and FAM

Run `20261206_wfs_corner_compare` (d14s-fam_infocus @ 20261202). New pages after the
summary: median(CWFS − FAM) per corner (mean of SW0 and SW1, per triplet) and per
sensor, all programs and T614; and the Z4 offset by night and against elevation. The
summary page's "offset" is the Huber intercept, which is not the mean offset when the
slope is not 1.

- Z4 has an offset in every corner. CWFS − FAM, OCS, T614 (1282 triplets): R00 −0.075,
  R04 −0.066, R40 −0.112, R44 −0.101 µm of wavefront (errors 0.004–0.005 µm); mean of
  the four −0.088 µm. All programs (3502 triplets): −0.048 to −0.087 µm, mean −0.071 µm.
- It moves from night to night. The median of the nightly medians is −0.072 µm, with
  nMAD 0.058 µm across 86 nights (at least 10 triplets each) and a range of −0.195 to
  +0.068 µm. Per-night errors are mostly 0.01–0.03 µm, so the spread is real. Against
  elevation: Pearson r −0.10, Spearman rho −0.15 (dimensionless, n 3502); against the
  rotator angle, Spearman rho −0.06. This is the slow term that makes the
  cwfs_covariance Z4 cf sigma 1.8 times the d2 estimate.
- No other corner-mean offset reaches Z4's size. Z5–Z10 corner means are within
  ±0.037 µm and change sign from corner to corner (field structure, not a common
  offset; mean of four corners within ±0.007 µm). Z11 and higher are within ±0.007 µm.
- Per sensor the offsets are larger and opposite between SW0 and SW1: Z11 −0.09 µm on
  SW0 and +0.085 µm on SW1 in every corner, and Z5–Z8 up to ±0.13 µm. They cancel in
  the corner mean; the intra/extra split is aos/intra_extra's question.
