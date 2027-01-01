---
study: science_fit
topic: optatmo
status: active
question: What wavefront does the optics plus atmosphere PSF-moment fit recover on science visits, and how does it compare with the science corner wavefront sensors?
answer: ''
uses:
  cwfs_science: d14-sparse_rso1224@20261202
started: 2026-12-02
---

# `science_fit`

## Question

What wavefront does the optics plus atmosphere PSF-moment fit recover on science visits, and how does it compare with the science corner wavefront sensors?

## Current answer

None yet.

## Log

### 2027-01-01 — adjacent pairs and the donut-blur split

`pairs_and_seeing.py`, run `output/20270101_pairs_seeing_d14s_22_12`, `d14s-se22_12-ftf`
science visits. 728 adjacent pairs (count) with both visits fitted. Per-visit scatter is
nmad(a - b) / sqrt(2); r_pair is Pearson r between the two visits of a pair; r_max =
sqrt(r_pair fit x r_pair CWFS) is the largest fit-CWFS r that noise allows if both
measure the same quantity. Corner deviations from the MIW (µm; n 2,912 corner pairs):

| term | fit scatter | CWFS scatter | fit r_pair | CWFS r_pair | r_max | fit-CWFS r |
|---|---|---|---|---|---|---|
| Z4 | 0.10 | 0.06 | 0.66 | 0.90 | 0.77 | 0.59 |
| Z5 | 0.20 | 0.08 | 0.59 | 0.96 | 0.75 | 0.36 |
| Z6 | 0.22 | 0.09 | 0.59 | 0.95 | 0.75 | 0.35 |
| Z7 | 0.08 | 0.04 | 0.82 | 0.97 | 0.89 | 0.25 |
| Z8 | 0.08 | 0.04 | 0.62 | 0.93 | 0.76 | 0.42 |
| Z11 | 0.04 | 0.02 | 0.51 | 0.71 | 0.60 | 0.22 |

- Both measurements repeat from visit to visit, yet the fit-CWFS r is well below r_max:
  noise does not explain the weak agreement. Z7 is the clearest case: the fit repeats
  (r_pair 0.82) and does not follow the CWFS (r 0.25).
- Fit r_pair is not independent of the CWFS: each fit starts from its visit's CWFS.
- Atmosphere (728 pairs): FWHM scatter 0.034 arcsec, r_pair 0.80; g1 r_pair 0.45, g2
  r_pair 0.56 (dimensionless).

Donut blur split (fit against CWFS; Pearson r; corner values per bin in brackets):

| term | < 0.65 (1,132) | 0.65-0.72 (2,188) | 0.72-0.80 (4,550) | 0.80-1.00 (244) | >= 1.00 (264) |
|---|---|---|---|---|---|
| Z4 | 0.50 | 0.64 | 0.68 | 0.78 | 0.56 |
| Z5 | 0.38 | 0.43 | 0.40 | 0.56 | 0.42 |
| Z7 | 0.39 | 0.30 | 0.16 | 0.16 | 0.03 |
| Z8 | 0.38 | 0.46 | 0.40 | 0.36 | 0.42 |

- Good seeing does not improve agreement in general; Z4 is worst in the best bin. Only Z7
  improves as blur falls (r 0.03 to 0.39).
- The two poor-seeing bins are small and come from the 200 random visits, whose nights
  differ from the good-seeing set; r also depends on each bin's CWFS spread.

### 2026-12-30 — good-seeing sample: 1,968 science visits fitted with 22/12

`select_good_seeing.py` (`b352db89`), run `output/20261229_good_seeing_sample`: i-band
science, 30 s, donut blur FWHM under 0.8 arcsec, `preliminary_visit_image` on at least
150 detectors (`count_visit_images.py`: 8.7 % of 32,276 i-band visits have fewer, though
ConsDB `n_inputs` says 180 or more), up to 28 visits per night as adjacent pairs. 1,985
visits on 98 nights, 1,478 in pairs.

Star moments: Slurm 51558833 (100 tasks; the array limit is 100). Fits
`d14s-se22_12-ftf`: Slurm 51567457, 51574917, 51575923, about 12 s per fit. 1,968 fitted;
17 skipped with stars on fewer than 150 detectors.

- The GPU job now runs the stack python with the CUDA plugin on `PYTHONPATH`
  (`15256946`): the venv interpreter is tied to `w_2026_47` and fails on `w_2026_51`.
- GPU index 1 on `sdfhopper002` and on `sdfhopper003` fails `cuCtxCreate` with CUDA
  error 999, without JAX. The job holds such a GPU 20 min and requeues (`9a30904c`).

`fit_vs_cwfs.py`, run `output/20261230_fit_vs_cwfs_d14s_22_12`; science is now 2,095
visits (the new sample pooled with the 200 earlier random-seeing visits). Corners, fit
against CWFS (Theil-Sen slope, dimensionless; Pearson r; Spearman rho; n 8,378 corner
values):

| term | science |
|---|---|
| Z4 | 0.78, 0.64, 0.56 |
| Z5 | 0.33, 0.41, 0.35 |
| Z6 | 0.34, 0.36, 0.30 |
| Z7 | 0.22, 0.22, 0.19 |
| Z8 | 0.55, 0.41, 0.43 |
| Z11 | 0.37, 0.32, 0.27 |

v-modes, science (slope, r, rho; n 2,095 visits): v1 0.59, 0.44, 0.40; v6 0.86, 0.63,
0.53; v7 1.15, 0.58, 0.52; the others have r under 0.30.

Not yet done: the adjacent-pair scatter, and the good-seeing visits separated from the
earlier 200.

### 2026-12-13 — 22/12 fits: d14s done, d13 science resubmitted

Variants `d14s-se22_12-ftf` and `d13-se22_12-ftf`: standard_22 DOF, 12 v-modes, else as
50/34 (same 50/34-built MIWs), fitted with the 150-detector cut. 22/12 produces Z4-Z10 at
the corners as 50/34 does (response ratio 0.98-1.00, dimensionless), Z11 0.92, Z12, Z13,
Z16-Z19 0.6-0.7, and almost none of Z14, Z15, Z20-Z22, Z25-Z28; the PDFs shade the terms
under 0.01 µm per unit amplitude (Z20-Z22, Z25-Z28). Dropping the unreachable terms from
the CWFS projection changes the start by at most 0.009 StateEstimator units.

- d14s (job 49383647): 1,079 fits, all converged, median 9 s per fit. Run
  `20261213_fit_vs_cwfs_d14s_22_12`. Full-stage cost over 50/34 (dimensionless): median
  2.28, 10th to 90th pct 1.66 to 3.82; atmosphere FWHM +0.07 arcsec median.
- FAM corners, Theil-Sen slope and Pearson r, 22/12 (50/34): Z4 0.93, 0.83 (0.79, 0.73);
  Z5 0.39, 0.49 (0.40, 0.39); Z6 0.34, 0.29 (0.35, 0.30); Z7 0.32, 0.21 (0.58, 0.37);
  Z8 0.52, 0.36 (0.61, 0.44). Scatter about the line drops on Z5 (0.36 against 0.54 µm).
- d13 (job 49383648): the 841 FAM fits finished; every task then crashed on science
  visits with no finite corner. cwfs_science d13-blitz_rso1071 raft MTAOS means are NaN
  for 49% of rafts (np.mean over donuts with NaN Zernikes; TO FIX note in its
  variants.yaml). d13 science now starts from the mean of the two half-sensor medians
  (`cwfs_science_estimator: median`; 4 finite corners on all 200 visits, 0.029 µm nmad
  from the MTAOS mean where both exist). Job 49753852 fitted the remaining 158; job
  49757275 refitted the 42 that had started from the MTAOS means (SKIP_EXISTING=0), so all
  200 use the median start. Run `20261213_fit_vs_cwfs_d13_22_12`.
- FAM corners, Theil-Sen slope and Pearson r, d13 22/12 (d13 50/34): Z4 0.94, 0.77 (0.62,
  0.57); Z5 0.48, 0.46 (0.61, 0.38); Z7 0.41, 0.33 (0.37, 0.28); Z8 0.10, 0.19 (0.31,
  0.32). Science: Z4 1.05, 0.59; Z8 0.18, 0.24.
- d13 against d14s with 22/12, same visits: full-stage cost ratio median 1.06 (FAM, 799
  visits) and 1.06 (science, 200), against 1.18 with 50/34; final v1 Pearson r 0.42 (FAM)
  and 0.56 (science), against 0.25 with 50/34. Fewer modes make the fit less dependent on
  the start and MIW, but d13 and d14s still disagree on v1.

### 2026-12-08 — Theil-Sen lines replace Huber in both fit_vs_cwfs PDFs

Huber protects only y, so the few corner values far out in x set much of the slope: d13
Z5 Huber 0.67, Huber on the 2.5th to 97.5th pct of x 0.55, Theil-Sen 0.61, MCD robust
covariance 0.51 (dimensionless, fit per CWFS). Aaron chose Theil-Sen. Both PDFs
(`20261208_fit_vs_cwfs_d14s`, `_d13`) were remade in place: Theil-Sen line, decile medians,
r, rho, nmad about the line, and for cwfs_tables corners the gain corrected for the CWFS
noise of the corner median (from the donut scatter). That correction is small: the
dilution factor is 0.84 to 1.00 (dimensionless) on Z4 to Z11.

FAM in-focus, Theil-Sen slope and Pearson r: d14s Z4 0.79, 0.73; Z5 0.40, 0.39; Z7 0.58,
0.37; Z8 0.61, 0.44; v1 0.80, 0.69. d13 Z4 0.62, 0.57; Z5 0.61, 0.38; Z7 0.37, 0.28; Z8
0.31, 0.32; v1 0.16, 0.20. For a y-on-x line, the low r reflects the fit's extra corner
scatter (Z5 nmad about the line 0.54 µm in both), not a small gain.

### 2026-12-08 — d13 dense fits of the FAM in-focus visits

Job 49299521: 845 fits, 99.6% converged, median 19 s per fit. `fit_vs_cwfs.py --variant
d13-se50_34-ftf`, run `20261208_fit_vs_cwfs_d13` (23 pages; same cut, 799 visits, and the
d14s FAM gallery visits).

- Dense does not agree better with the CWFS. Corner Z4 against Danish 1.3 minus MIW (3,196
  corner values): Huber slope 0.63, Pearson r 0.57 (d14s 0.81, 0.73). Z5 to Z11 r 0.20 to
  0.38 (d14s 0.22 to 0.44). v1: slope 0.21, r 0.20 (d14s 0.81, 0.69).
- Same 799 visits, d13 over d14s cost (dimensionless): focus stage median 0.54, full stage
  median 1.18 (10th to 90th pct 0.96 to 1.49); d13 is lower on 16% of visits. The final v1
  of the two runs agrees only to r 0.25, while their starts agree to r 0.95 and the focus
  stage v1 to r 0.70.
- So the full-stage v1 is not set by the PSF moments alone: it depends on the start and the
  MIW. Not yet separated: a cross run (d13 start with the d14s MIW, and the reverse) on a
  few dozen visits would tell local minima from the MIW.
- The d13 and d14s tables put the corner donuts at the same OCS positions and rotator angle;
  their zk_intrinsic_OCS columns differ by up to 0.2 µm (Z7, R40).

### 2026-12-08 — d14s v-modes, DOFs and data-model gallery; d13 dense run started

`code/fit_vs_cwfs.py --variant d14s-se50_34-ftf`, run `20261208_fit_vs_cwfs_d14s`
(`fit_vs_cwfs.pdf`, 47 pages, overwritten in place): corner Zernikes, v-mode heat maps
against the CWFS start (corners minus MIW projected on the 34 v-modes), and a 20 + 20 visit
gallery (FWHM, ellipticity, coma, trefoil; data, model, model minus data, model against
data). Coma and trefoil whiskers are arrows at atan2 / spin. DOF pages were dropped (Aaron:
not useful; v13 to v34 are unconstrained and dominate them).

Visit cut (Aaron, 2026-12-08): stars on at least 150 of the 189 detectors. It drops 47 FAM
in-focus visits (24 under 50 detectors, such as 2026031600741 with 7) and no science
visits; the rest have at least 4,569 stars and 451 bins (count).

- v1, FAM in-focus (879 visits, count): Huber slope 0.81, Pearson r 0.69, Spearman rho
  0.68; science (201 visits): 0.66, 0.51, 0.54. v2 to v8 r 0.28 to 0.47 (FAM).
- v13 to v34: r below 0.15 for most.
- Corner Z4, FAM (3,516 corner values): slope 0.81, r 0.73; the cut changes the Z4 to Z11
  numbers by at most 0.02.

d13 dense comparison: new variant `d13-se50_34-ftf` (MIW
d13-A_50_34_i_fsm_dense21@20261116b, start from cwfs_tables d13-blitz_unpaired, else as
d14s), 845 of the 926 FAM in-focus visits (the ones with d13 corner tables;
`20261208_d13_visit_lists`). GPU job 49299521, 4 tasks, kipac:kipac@hopper.

### 2026-12-06 — d14s fits of 926 FAM in-focus and 200 science visits; corners against the CWFS

`optatmo_fits` `d14s-se50_34-ftf` (`88a1acb`; Slurm 48990185, 4 H200 on
`kipac:kipac@hopper`, 7.6 GPU-hours): d14s MIW (`d14s-A_50_34_i_fsm_sparse_with22`) on
its 15 terms, batoid `official-20260528a` on the rest, pupil Z4 to Z28, start from the
Danish 1.4 sparse corners, ConsDB rotator angle, bins beyond the 1.75 deg MIW grid
dropped (median 52 FAM, 61 science, of about 760). Visit lists in
`output/20261206_d14s_visit_lists` (science: 200 at random, seed 0, from the 520 with
stars on 180 or more detectors). 1,127 fits, median 20 s each; 3 FAM fits hit the
5,000-iteration limit.

`compare_d14s_corners.py`, run `output/20261206_compare_d14s_corners`: fit at the corners
against Danish 1.4 sparse CWFS minus the d14s MIW (Huber slope, dimensionless, fit over
CWFS; intercept µm; Pearson r; Spearman rho; n corner values):

| term | FAM in-focus (n 3704) | science (n 804) |
|---|---|---|
| Z4 | 0.81, +0.24, 0.71, 0.70 | 0.76, +0.21, 0.58, 0.58 |
| Z5 | 0.44, +0.03, 0.39, 0.36 | 0.39, +0.00, 0.35, 0.33 |
| Z6 | 0.37, -0.19, 0.31, 0.31 | 0.38, -0.18, 0.35, 0.28 |
| Z7 | 0.53, -0.40, 0.36, 0.39 | 0.34, -0.23, 0.26, 0.31 |
| Z8 | 0.60, +0.09, 0.44, 0.44 | 0.52, +0.05, 0.38, 0.42 |
| Z11 | 0.54, +0.03, 0.31, 0.33 | 0.57, +0.04, 0.39, 0.37 |

- Z4 matches the old Danish 1.2 result (slope 0.81 over the same 926 visits).
- Offsets: Z4 +0.24 µm and Z7 -0.40 µm (intercepts); the CWFS Z7 deviation is about
  +0.5 µm on average, as noted for sparse against dense Danish.
- Z14, Z15, Z20, Z21, Z27, Z28: the CWFS deviation spreads about 0.05 µm, the fit about
  0.5 µm at the corners, r under 0.13: the PSF moments do not pin these terms at the
  corners. Z22: the fit barely moves (slope 0.04).

### 2026-12-02 — which visits have PSF star catalogs

`code/survey_star_catalogs.py`, run `output/20261202_survey/` (`visits.parquet`,
`survey.pdf`). `single_visit_star` exists for 88,564 visits (count) in
`LSSTCam/runs/nightlyValidation`, 187 nights, 20250506 to 20260713. DRP runs hold 3,350
visits (count), 20250415 to 20250521. Prompt processing in `/repo/main` keeps only the
per-detector `single_visit_star_footprints`, and only to 2026-04-08, so it is not used.

Of the nightlyValidation visits, 70,876 are science (count), over 168 nights; 70,827
of those also have `cwfs_science` `d14-sparse_rso1224` Zernikes. By band: i 26,386,
z 16,319, y 10,207, r 10,033, g 5,326, u 2,605 (count). All i-band visits are `i_39`,
the filter of the MIW calibration the fit reads and the 750 nm forward model.
ConsDB PSF FWHM (`psf_sigma_median` x 2.355 x 0.2 arcsec/pix) has quantiles
0.78 / 1.00 / 1.40 arcsec (10 / 50 / 90 %). 3,283 science visits (count) have no ConsDB
camera rotator angle.

i band, with CWFS and a rotator angle: 25,445 visits (count) on 132 nights. The
star catalog does not always cover the focal plane: on 17 sampled visits the detectors
with sources ranged 46 to 188 (count), most 184 to 188, while ConsDB `n_inputs` said
188 or 189 for all. A detector cut belongs after the star extraction, on
`psf_star_moments` `n_detectors`.

### 2026-12-02 — started

Study created.
