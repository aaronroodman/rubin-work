---
study: cwfs_covariance
topic: aos
status: active
question: What is the per-triplet noise-plus-jitter covariance of the in-focus CWFS Zernikes over the four corners, and do CWFS-minus-FAM and second differences agree on it?
answer: ''
uses:
  cwfs_covariance: d12-T614@20261206, d14s-T614@20261206
started: 2026-12-06
---

# `cwfs_covariance`

## Question

What is the per-triplet noise-plus-jitter covariance of the in-focus CWFS Zernikes over the four corners, and do CWFS-minus-FAM and second differences agree on it?

## Current answer

None yet.

## Log

### 2026-12-06 — started

Study created.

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
