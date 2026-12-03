---
study: rbr_dof_bimodality
topic: aos
status: active
question: Why do the per-visit DoF recovered by 50/50 Range-Bounded Recovery (RBR) on the d14s MIW build split between two values for bending modes B1_3, B1_4-B1_20, B2_5 and above?
answer: ''
uses:
  fam_tables: d14-sparse@20261203
  fitted_smatrix: sparse_with22@20261114
  miw: d13s-A_50_50_i_rbr_fsm_sparse_no22@20261116, d14s-A_50_34_i_fsm_sparse_with22@20261203, d14s-A_50_50_i_rbr_fsm_with22@20261203
started: 2026-12-03
---

# `rbr_dof_bimodality`

## Question

Why do the per-visit DoF recovered by 50/50 Range-Bounded Recovery (RBR) on the d14s MIW build split between two values for bending modes B1_3, B1_4-B1_20, B2_5 and above?

## Current answer

None yet.

## Log

### 2026-12-03 — first pass: the split is per night and is in the data

`code/locate_split.py`, run `20261203_locate_split`, on d14s RBR, d14s 50/34 and d13s RBR.
The high bending DoF (B1_3–B1_20, B2_5–B2_20) are put in units of their range; their first
principal component (PC1) and a two-component Gaussian mixture split the visits.

- The groups follow the night: in d14s RBR, 20260315 is 71 of 74 visits in one group,
  20260316 and 20260317 are 35 of 35 and 72 of 72 in the other, and 20260409 is split
  28 / 68 in runs of consecutive visits.
- Per-night medians sit at about ±0.3 to ±0.9 of the range for most of these DoF, the
  sign flipping between groups. Most have zero Trim.
- The RBR objective (least squares plus Σ (|d|/(κ r))^6, κ = 4) is convex, so this is
  not two minima. At 0.5 of the range the barrier term is about 4e-6 (dimensionless),
  so the barrier does not set these values directly.
- The split is already in the unconstrained v-mode amplitudes (v38, v24, v19 separate the
  groups by 1.5 to 1.6 sd), and 50/34 shows it too: its PC1 carries 0.628 of the
  variance, and correlates with Trim B1_3 at Pearson r −0.84 (Spearman rho −0.74), with
  M2_dz at +0.82 (+0.70), n = 301. In d14s RBR the same correlations are −0.58 and +0.64.
- Within 20260409 PC1 does not follow Trim B1_3 (Spearman rho −0.09, n = 96).
- RBR shrinks the weak v-modes (31–50, singular values 0.02 to 0.0003) by 10 to 1000
  times against the unconstrained solve; their sign then no longer follows it
  (v45: bimodality coefficient 0.86, sign agreement 0.36).

Working reading, not settled: the nights differ in commanded state (Trim B1_3, B2_5,
M2_dz), part of which falls in poorly constrained v-modes. 50/34 drops those modes, so the
difference shows as out-of-range scatter; RBR keeps them bounded, so it shows as two
levels near ±0.5 of the range. Next: per-night means of the DZ residual against Trim; a
synthetic test (one visit, Trim pattern added, RBR solved); and whether the 20260409
runs follow time, rotator angle or the FAM set.


### 2026-12-03 — started

Study created.
