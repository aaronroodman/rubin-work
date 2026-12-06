---
study: ladder_slopes
topic: smatrix
status: active
question: Do the S-matrix test-block ladders, measured with d14s FAM double Zernikes and in-focus CWFS Zernikes, agree DOF by DOF with the fitted sparse_with22 sensitivity matrix?
answer: ''
uses:
  cwfs_covariance: d14s-T614@20261206
  cwfs_tables: d14s-fam_infocus@20261202
  fam_covariance: d14s-T614@20261204
  fam_tables: d14-sparse@20261203
  fitted_smatrix: sparse_with22@20261114
  value_added: v1@snapshots/20261204
started: 2026-12-06
---

# `ladder_slopes`

> **Method:** [`method.md`](method.md) (data, slope fit, drift, figures)

## Question

Do the S-matrix test-block ladders, measured with d14s FAM double Zernikes and in-focus CWFS Zernikes, agree DOF by DOF with the fitted sparse_with22 sensitivity matrix?

## Current answer

None yet.

## Log

### 2026-12-06 — started

Study created; the plan is in `method.md`. Ladder survey with the 2026 range added: 89
ladders, 484 triplets. The 2026 blocks are ladders (9 of 9 triplets), all in d14-sparse.
All 89 ladders step upward in time, so drift cannot be separated from the slope. Over a
ladder the hexapod LUT moves by a median of 10.5 µm (camera dx), 31 µm (camera dy) and
6.8 µm (camera dz). It is left in, since it compensates flexure. fam_tables `alt` is
radians.
