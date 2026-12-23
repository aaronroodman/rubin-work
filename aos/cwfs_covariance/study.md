---
study: cwfs_covariance
topic: aos
status: active
question: What is the per-triplet noise-plus-jitter covariance of the in-focus CWFS Zernikes over the four corners, and do CWFS-minus-FAM and second differences agree on it?
answer: 'Per-triplet CWFS noise-plus-jitter, d2, median over corners, CCS (d14s): Z5 0.114, Z6 0.107, Z4 0.051, Z7 0.040, Z11 0.010 µm of wavefront; dense d13 is 1.4-1.7 times that for Z5-Z10, Z14, Z15. CWFS-FAM and second differences agree (sigma_cf / sqrt(sigma_d2^2 + sigma_d2_fam^2) = 0.9-1.1) except Z4 (1.8). 0.4-0.7 of each Z_j's variance (power) is common to the four corners. AIDonut (paired, dense) has 0.75 times the Danish 1.3 d2 noise (√var, dimensionless) but recovers only 0.88 of the FAM-measured wavefront change (median over terms; Danish 1.3 1.01; trefoil Z9, Z10 and Z18 0.72-0.76), so its offset from the FAM tracks the wavefront.'
uses:
  cwfs_covariance: d12-T614@20261206, d13-T614@20261206, d14s-T614@20261206, d13ai-T614@20261215
  cwfs_tables: d13-ai_donut_t614@20261215
  ogk_covariance: d12-T614@20261215, d13-T614@20261209, d13ai-T614@20261215
  fam_covariance: d12-T614@20261204, d13-T614@20261204, d14s-T614@20261204
started: 2026-12-06
---

# `cwfs_covariance`

## Question

What is the per-triplet noise-plus-jitter covariance of the in-focus CWFS Zernikes over the four corners, and do CWFS-minus-FAM and second differences agree on it?

## Current answer

Per-triplet CWFS noise-plus-jitter, d2, median over corners, CCS (d14s): Z5 0.114,
Z6 0.107, Z4 0.051, Z7 0.040, Z11 0.010 µm of wavefront; dense d13 is 1.4-1.7 times that for Z5-Z10, Z14, Z15.
CWFS-FAM and second differences agree (sigma_cf / sqrt(sigma_d2^2 + sigma_d2_fam^2) = 0.9-1.1) except Z4 (1.8). 0.4-0.7 of each Z_j's variance (power) is common to the four corners. AIDonut (paired, dense) has 0.75 times the Danish 1.3 d2 noise (√var, median over terms) but recovers only 0.88 of the FAM-measured wavefront change (median over terms, corrected for FAM noise; Danish 1.3 1.01), least in trefoil Z9, Z10 and Z18 (0.72-0.76), and its noise correlation differs from Danish 1.3 (cross-whitened chi2/p 1.80, dimensionless).

## Log

### 2026-12-23 — old-simulation notebook added

`notebooks/covariance_matrix_simulation.ipynb` (2026-01-27, from `~/notebooks/AOS`) is the
first look at covM86, the per-corner CWFS wavefront covariance from the old LSST
simulations (Applied Optics 54, 9045). It now reads `rubinwork/common/covM86.mat`, the copy
`code/evaluate.py` uses. Not rerun; the load cell was checked.

### 2026-12-18 — AIDonut against Danish 1.3, recovery and covariance, all dense terms

Run `20261218_compare_ai_d13` (`code/compare_ai_d13.py`): AIDonut paired against Danish
1.3 unpaired, both against the danish_1_3 FAM at each corner, all 21 dense Noll terms × 4
corners. Recovery (OCS) on the 1016 triplets complete in both (917 BLOCK-T614, 17
nights); covariance (CCS) on 898 common T614 triplets and 762 trios.

- Recovery, Huber slope of CWFS on FAM, corrected for the FAM per-triplet noise
  (reliability 1 − σ²_d2_fam / var(FAM), median 0.92, min 0.69, dimensionless), median
  over corners, all triplets (dimensionless):

  | j | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 22 | 23 | 24 | 25 | 26 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Danish 1.3 | 0.96 | 1.01 | 1.00 | 1.00 | 1.05 | 1.05 | 1.00 | 1.01 | 1.07 | 1.02 | 0.98 | 1.00 | 1.02 | 1.02 | 0.92 | 0.99 | 1.00 | 1.02 | 1.11 | 1.04 | 1.00 |
  | AIDonut | 0.86 | 0.83 | 0.84 | 0.87 | 0.93 | 0.76 | 0.72 | 1.00 | 0.98 | 0.89 | 0.87 | 0.80 | 0.97 | 0.94 | 0.72 | 0.88 | 0.95 | 0.96 | 0.88 | 0.94 | 0.93 |

  Danish 1.3 recovers the FAM wavefront in full (median 1.01), which validates the
  correction; AIDonut recovers a median 0.88, least in trefoil Z9, Z10 (0.76, 0.72) and
  Z18 (0.72), fully in Z11, Z12, Z16. The slope ratio AIDonut / Danish 1.3, in which
  the FAM noise cancels, gives the same: median 0.89, 0.71-0.99. T614 alone and all
  triplets agree (median ratio 0.88 and 0.89).
- Ladders (CWFS slope on FAM-at-corner slope, terms with FAM slope > 3 errors): Danish
  1.3 0.90 ± 0.08 / AIDonut 0.64 ± 0.09 (20260319_293, M2 B18), 0.99 ± 0.11 / 0.81 ±
  0.09 (20260324_483, M1M3 B12), 0.83 ± 0.13 / 0.46 ± 0.12 (20260324_516, M1M3 B20),
  0.94 ± 0.10 / 0.86 ± 0.11 (20260324_549, M2 B18). AIDonut under-responds to the
  bending-mode steps too; 20260319_326 has 3 triplets and is skipped.
- Noise √var AIDonut / Danish 1.3, median over (corner, j): d2 0.72, cf 1.08; d2_fam
  1.00 (same FAM, same trios: the sample sets match). Part of AIDonut's lower d2 noise is
  the same shrinkage: a gain of 0.88 scales signal and atmospheric jitter alike.
- Direction by direction (generalized eigenvalues of the d2 OGK matrices, variance
  ratio): median 0.62, 55 of 84 directions below 1. The three largest, 16-24, are
  corner-to-corner differences of Z11, where Danish 1.3 is unusually quiet (√var
  0.012 µm). A two-halves Danish null spans about 0.2-10 at half the sample size.
- Cross-whitening, median chi2/p over the chi2 median (p = 84): d2, Danish samples
  under the AIDonut correlation 1.19 (own 1.02), AIDonut under Danish 1.80 (own 1.07);
  cf 1.55 and 1.39. Use each estimator's own covariance.

### 2026-12-15 — d14s against AIDonut on the common terms; Z6 and blur

Scratch analysis (not a study run), CCS, OGK (5 passes) on the 898 triplets (762 trios,
14 nights) that `d14s-T614` and `d13ai-T614` share, over the 11 common Noll terms (4-11,
14, 15, 22) × 4 corners = 44 terms.

- d2 √var AIDonut / d14s (dimensionless, median over corners): Z4 1.02, Z5 1.01, Z6
  1.20, Z7 1.31, Z8 1.29, Z9 1.07, Z10 1.06, Z11 2.47, Z14 1.29, Z15 1.24, Z22 0.92;
  median 1.19. cf: 1.72, of which the dense FAM accounts for part (d2_fam d13 / d14s
  1.37).
- Common-to-corners fraction of variance (power), d2: d14s 0.43-0.68, AIDonut
  0.12-0.54. Cross-whitening, d2, median chi2/p over the chi2 median (p = 44): d14s
  samples under the AIDonut correlation 1.01 (own 1.00); AIDonut samples under the d14s
  correlation 1.88 (own 1.06). The d14s correlation does not fit AIDonut data.
- Shared signal: the 4-corner-mean d2 of the two correlate with Spearman rho 0.44-0.66
  (Z4 0.90); the Huber slopes in the two directions bracket 1, so no gain loss in the
  triplet-to-triplet changes. 19 of 762 trios hold d14s fit outliers above 8 nMAD (worst
  R44 Z10 −43.8 µm, trio centred on 20260327 seq 370); Pearson r without that cut is
  meaningless, OGK is unaffected.
- Z6 offset and blur (Aaron suspected the nights): the 4-corner-mean AIDonut Z6 offset
  has a Huber slope on FAM median blur of −0.089 ± 0.036 µm/arcsec over all triplets but
  −0.043 ± 0.040 within nights (Danish 1.3 −0.037 ± 0.041). It tracks the FAM Z6
  instead: slope −0.42 ± 0.02 (dimensionless; Danish 1.3 −0.20 ± 0.02), night-median
  Spearman rho(offset, FAM Z6) −0.61. So the AIDonut 4-corner Z6 follows the FAM with a
  gain of about 0.6 (Danish 1.3 0.8), uncorrected for FAM noise; that, not blur, drives
  its night-to-night offset. (Superseded by the 2026-12-18 per-corner fits: Z6 gain 0.84
  for AIDonut, 1.00 for Danish 1.3, corrected for FAM noise.)

### 2026-12-15 — AIDonut added, compared with Danish

AIDonut (model `aidonut_binned_v2_20261007`, trained on Danish dense; Bryce Kalmbach's
`u/brycek/aos_ai_test_main/20261008`) in-focus CWFS, through new variants:
`cwfs_tables d13-ai_donut_t614` (new reader `aidonut_pairs`: 1019 in-focus visits, 17
nights, median 3 used pairs per corner), `wfs_corner_compare d13-ai_donut_t614`,
`cwfs_covariance d13ai-T614` (918 triplets with all 84 terms, 784 trios), and
`ogk_covariance d13ai-T614` and `d12-T614`; all builds 20261215. The chain's aggregates
are Danish, so the reader takes the RUN collection's per-detector `zernikes` only
(CCS; OCS with the in-focus visit's own rotator angle). Runs
`20261215_evaluate_d13ai`, `20261215_compare_variants` (all four variants) and
`20261215_compare_aidonut`, the last on the 783 triplets (12 nights, 636 trios) that
AIDonut, Danish 1.3 unpaired and Danish 1.2 paired share.

- Offsets (median CWFS − FAM, OCS): AIDonut − Danish 1.3 is a median 0.012 µm over
  (corner, j). The large ones are pairing, not the estimator: Z6 +0.10 to +0.14 µm on
  every corner, Z11 −0.05, Z14 +0.06 to +0.08 µm; Danish 1.2 paired − Danish 1.3 has
  the same signs (Z6 +0.09 to +0.19, Z11 −0.11, Z14 +0.15 to +0.17 µm).
- Offset stability, nMAD over nights of the night median offset, median over (corner,
  j): Danish 1.3 0.0053, AIDonut 0.0134, Danish 1.2 0.0109 µm. The binned AIDonut Z6
  offset falls with blur (about +0.17 µm below 0.85 arcsec, +0.06 µm above 0.95), but
  that is the nights, not the blur (see the d14s entry below). AIDonut
  Z7 also steps by about −0.1 µm between rotator angles < 0 and > +15 deg (the angles
  fall on different nights, so this may be time, not rotator).
- That slow term shows in the closure: sigma_cf / sqrt(sigma_d2^2 + sigma_d2_fam^2)
  (dimensionless, median over corners, CCS) is 1.05-1.64 for AIDonut (Z4 2.02), against
  0.9-1.1 for Danish 1.3.
- Noise, √var ratio AIDonut / Danish 1.3 (dimensionless, median over (corner, j), OGK on
  the common samples, CCS): 0.75 for d2, 1.10 for cf. AIDonut has the lowest
  triplet-to-triplet noise of the three for Z5-Z10 and Z16-Z26. Z11 is the exception:
  Danish 1.3 unpaired has √var 0.012 µm, both paired estimators about 0.04 µm.
- Shape: the four corners share less of the noise in the paired estimators. The
  common-to-corners fraction of variance (power), d2 CCS, is 0.35-0.70 for Danish 1.3,
  0.1-0.6 for AIDonut and Danish 1.2. Cross-whitening, d2: AIDonut samples under the
  Danish 1.3 correlation give median chi2/p 1.94 (over the chi2 median, p = 84), against
  1.12 under their own; Danish 1.3 samples under AIDonut's give 1.24. So the
  covariances are not interchangeable.
- Corner value: the ts_wep mean of the used pairs against their median, √var ratio cf
  OCS: median 0.991, 10-90% 0.962-1.028 (dimensionless). Keep the median.
- FAM DZ(1, j) against the CWFS per-corner noise, √(var ratio) median over j, product
  OGK d2 CCS: Danish 1.3 0.52, Danish 1.2 0.52, AIDonut 0.73 (dimensionless).

### 2026-12-06 — d13 added

`wfs_corner_compare d13-blitz_unpaired` rebuilt on the 20261028b `cwfs_tables` and
`fam_tables danish_1_3` builds (build 20261206, now current; job 48968626), then
`cwfs_covariance d13-T614` (939 triplets with all 84 terms, 792 trios). Runs
`20261206_evaluate_d13`; `20261206_compare_variants` remade with all three variants.

- d13 closure (dimensionless, as above): 0.90–1.03 for every Noll term but Z4 (1.80).
  The d12 excess in Z14, Z15, Z25 and Z26 is absent, so it is a Danish 1.2 paired
  effect, not CWFS noise.
- d13 / d14s d2 sigma (dimensionless, median over corners, CCS): Z5 1.38, Z6 1.51,
  Z7 1.72, Z8 1.51, Z9 1.41, Z10 1.37, Z14 1.45, Z15 1.58; Z4, Z11 and Z22 0.98–1.04.
- d12 / d13: 0.98–1.34 for most terms, but Z11 3.76 and Z14, Z26 1.59: Danish 1.2
  paired Z11 is much noisier.
- Z4 is the one term where cf exceeds d2 in all three variants (1.8 times): a slow
  CWFS−FAM Z4 difference that one median per (corner, j) does not remove.

### 2026-12-06 — d14s and d12, methods agree

Product `cwfs_covariance` built for `d14s-T614` (1243 T614 triplets with all 60
(corner, j) terms, 1025 d2 trios) and `d12-T614` (1051 triplets, 84 terms, 838 trios),
build 20261206. Runs `20261206_evaluate_d14s`, `20261206_evaluate_d12`,
`20261206_compare_variants` (d14s and d12 only; d13 waits on the corner-comparison
rebuild, `aos/run_d13_corner.sbatch`).

- Closure: sigma_cf / sqrt(sigma_d2^2 + sigma_d2_fam^2) (dimensionless, median over
  corners, CCS) is 0.92–1.09 for every d14s Noll term but Z4 (1.78). In d12 it is
  0.96–1.18 except Z4 (1.87), Z14 (2.00), Z15 (1.49), Z25 (1.50), Z26 (1.77). So both
  methods measure the same white noise, plus a slow CWFS−FAM term in those few Zernikes
  that the single (corner, j) median does not remove.
- d14s d2 sigma, median over corners, CCS: Z5 0.114, Z6 0.107, Z4 0.051, Z7 0.040,
  Z9 0.051, Z11 0.010, Z22 0.004 µm of wavefront. d2_fam / d2 is 0.6–0.75 (dimensionless):
  the interpolated FAM is less noisy than one CWFS corner.
- Most of it is common to the four corners: for d14s d2 the part common to all 4
  corners carries 0.40–0.70 of each Z_j's variance (power), 0.6–0.7 for Z4–Z6.
- d12 dense over d14s sparse sigma (dimensionless, d2, median over corners, CCS): Z4
  1.15, Z5 1.39, Z6 1.58, Z7 1.93, Z8 2.02, Z9 1.55, Z10 1.52, Z11 3.92, Z14 2.32,
  Z15 1.86, Z22 1.41.

### 2026-12-06 — started

Study created.
