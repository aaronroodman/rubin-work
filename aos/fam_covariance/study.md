---
study: fam_covariance
topic: aos
status: active
question: Is the per-FAM-triplet DZ noise-plus-jitter covariance from intra-minus-extra fits consistent with the one from second differences of consecutive triplets, for the d14s T614 sample?
answer: ''
uses:
  fam_covariance: d12-T614@20261204, d13-T614@20261204, d14s-T614@20261204
  fam_tables: d14-sparse@20261203, danish_1_2@20261025b, danish_1_3@20261028b
started: 2026-12-03
---

# `fam_covariance`

## Question

Is the per-FAM-triplet DZ noise-plus-jitter covariance from intra-minus-extra fits consistent with the one from second differences of consecutive triplets, for the d14s T614 sample?

## Current answer

None yet.

## Log

### 2026-12-03 — dense fits: Danish 1.2 and 1.3

New builds `d12-T614@20261204` (Danish 1.2 dense, paired, so second differences only;
1035 trios) and `d13-T614@20261204` (Danish 1.3 dense, blitz unpaired; 966 triplets, 827
trios), 21 Noll terms. Runs `20261203_evaluate_d12`, `20261203_evaluate_d13`; d14s remade
(`20261203_evaluate`). The sigma page now has a fixed y range, 1.9e-4 to 0.12 µm, and the
ratio panel 0 to 1.5, so the three compare directly.

- d2 sigma, CCS, median over the 11 Noll terms all three fit, µm, d14s / d13 / d12: k1
  0.0263 / 0.0327 / 0.0391, k2 0.0054 / 0.0068 / 0.0078, k4 0.0024 / 0.0038 / 0.0036; the
  dense fits are 1.25 to 1.45 times the sparse one (median ratio over j, every k).
- By term at k = 1: Z4, Z11 and Z22 agree (Z4 0.0307 / 0.0301 / 0.0319); Z5 to Z10, Z14,
  Z15 are 1.2 to 1.7 times larger dense (Z7 0.0240 / 0.0390 / 0.0411). These are the
  terms whose higher-order family members the sparse fit holds fixed.
- Danish 1.2 and 1.3 dense agree to about 10 %, so the change is sparse against dense, not
  the Danish version. d13's d2/ie sigma ratio (median 0.628) matches d14s's.

### 2026-12-03 — evaluation pages added; the k2/k3 Z4 offset changes night to night

`evaluate.py` remade (same run, 25 pages): second-difference histograms (CCS, OCS), the 24
most correlated pairs of each method, and on the diagonal page the k = 1 sigma of the
old LSST simulation, the part of `covM86.mat` (4 CWFS x Noll 4-22, nm^2) common to the
four corners. The trio selection moved into the product builder as `second_differences`
(reproduces the stored d2 covariance exactly).

- covM86 k = 1 against d2, µm: Z5 0.075 / 0.068, Z7 0.026 / 0.024, Z11 0.0054 / 0.0065,
  Z14 0.024 / 0.018. 62 to 86 % of each covM86 per-corner variance is common to the
  corners.
- Tails, fraction beyond 3 nMAD (Gaussian 0.0027): ie median 0.0125, d2 median 0.0242
  (max 0.067 and 0.047). Both are Gaussian in the core with tails of a few percent.
- ie k2 and k3 Z4 (focal-plane tilt of focus) are flat-topped (std/nMAD 0.91 to 1.03):
  their intra - extra offset moves between nights, per-night medians scattering by
  0.071 and 0.090 µm (nMAD over nights) against a within-night nMAD of 0.015 and 0.020
  µm, and 2025 and 2026 differ (k2 Z4 median +0.012 against -0.075 µm). It does not
  follow the rotator angle. A single median per term cannot remove it; a per-night or
  per-block median would.

### 2026-12-03 — first build and evaluation: intra minus extra overstates the noise

New product `fam_covariance/d14s-T614@20261204` (job 48557411, 12 min): DZ(k = 1-6, 15 Noll
j) fitted separately to the intra and extra donuts of 1278 T614 triplets, in OCS and CCS;
the `both` OCS fit reproduces fam_tables `fits.parquet` exactly. `code/evaluate.py`, run
`20261203_evaluate`.

- sigma per k, median over j, µm of wavefront (CCS), ie / d2: k1 0.0284 / 0.0184, k2
  0.0070 / 0.0043, k3 0.0055 / 0.0043, k4-6 0.0032-0.0034 / 0.0018-0.0020; d2/ie 0.53 to
  0.71 (dimensionless). 1073 trios for d2 (gap at most 6 min, unchanged Trim).
- The combined DZ is the mean of the two sides (both - (intra+extra)/2: nMAD 0.0001 to
  0.0012 µm). First and second differences of the combined DZ agree (e.g. k1 Z7 0.0238 /
  0.0240 µm) and the lag-1 correlation of first differences is -0.36 to -0.48 (white
  noise -0.5), so the noise at the 2.5 min spacing is close to white; k1 Z4 is the
  exception (-0.01), focus drift, which d2 removes.
- So ie is inflated, by 1.1 to 2.7 times in sigma: per-triplet intra/extra errors that
  are equal and opposite on the two sides enter the difference but cancel in the combined
  DZ. Part follows the seeing: k1 Z11 intra - extra against mean blur Spearman rho -0.41,
  against intra - extra blur +0.44, n = 1278.
- The robust correlations reach |rho| 1.037 (the sum/difference estimator is not bounded),
  so a matrix for use needs a positive-definite projection.

Reading: d2 is the estimate of the combined-DZ noise plus jitter; ie is an upper bound
and a probe of side-specific systematics.

### 2026-12-03 — started

Study created.
