---
study: rbr_dof_bimodality
topic: aos
status: active
question: Why do the per-visit DoF recovered by 50/50 Range-Bounded Recovery (RBR) on the d14s MIW build split between two values for bending modes B1_3, B1_4-B1_20, B2_5 and above?
answer: 'The two values are made by the RBR barrier, not by two optical states: each weakly constrained bending DoF is pushed to about +-0.5 of its range, its sign set by the data; pure-noise input gives the same peaks (35 of 40 bending DoF), p = 1 removes them (4 of 40), and solving RBR exactly with the corrected IRLS weight keeps them (30 of 40).'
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

The two values are an artifact of the Range-Bounded Recovery barrier
(|d| / (κ r))^(2p), p = 3, acting on weakly constrained DoF, not two optical states.
Along a nearly flat direction of the fit the steep barrier stops each DoF at about the
same |d|, about ±0.5 of its range, whatever the size of the data's push; only the sign
comes from the data. Pure-noise DZ gives the same peaks in 35 of 40 bending DoF, and
p = 1 removes them (4 of 40). Solving RBR exactly, with the IRLS weight corrected, keeps
them: 30 of 40 bending DoF with a dip, against 33 in the stored states. The signs do carry a block-level signal: the population
from PC1 is constant over 19 of 25 FAM Trim blocks.

## Log

### 2026-12-19 — fixed IRLS weight: the bimodality stays

`code/fixed_irls.py`, run `20261219_fixed_irls`, on the d14s 50/50 RBR build (301 FAM
triplets, count; kappa 4, power 3, penalty weight 1, full-DoF solve).

The RBR IRLS weight lacked the factor p: the barrier's gradient is 2p (κ r)^(-2p) |d|^(2p-1)
and the quadratic weight used (κ r)^(-2p) |d|^(2p-2). That is why the stored states stop
short of the minimum (the 1.0497 of the previous entry). Fixed in ts_ofc `729da51`
(`tickets/RSO-1007`) and in `rubinwork.smatrix.regularized_inversion` (`9ff901e`); script
`a1fdd5b`, `db050f9`.

- With the corrected weight IRLS reaches the Newton minimum: objective ratio 1.000000
  (dimensionless), DoF within 1.3e-6 of the range; 301 of 301 converged, iterations median
  38, max 47 (old weight: 15, 36).
- Against the stored states the worst DoF per triplet moves a median 0.22 of its range
  (95th pct 0.57).
- The bimodality stays. Bimodal DoF 37 → 34 of 50; bending DoF with a dip 33 → 30 of 40;
  median |DoF|/range of the bending DoF 0.525 → 0.449; PC1 Ashman D 3.51 → 3.37, Pearson r
  with the stored PC1 0.999 (n = 301). Pure-noise DZ with the corrected weight: 35 of 40
  bending DoF with a dip. Out-of-range (triplet, DoF) fraction 0.012 → 0.002.

So the two levels come from the p = 3 barrier, not from IRLS stopping early, as the
Newton results of 2026-12-03 indicated. Existing RBR builds used the old weight; they are
rebuilt when next needed, not now (Aaron, 2026-12-19).

![Per-triplet DoF over range: stored, corrected IRLS, corrected IRLS on pure noise](figures/fixed_irls_histograms.png)

### 2026-12-03 — the bimodal modes carry field curvature of focus

Prompted by the Z4 OCS maps (`miw_smatrix_consistency`, `ocs_split_maps.pdf`): 50/34
sparse MIWs show up to 0.12 µm of Z4, RBR and v2.1 about 0.05 µm. As DZ(k, Z4), µm, fit
over field radius up to 1.6 deg, the difference is almost all field curvature, k = 4:
d13s 50/34 -0.055, d14s 50/34 -0.041, d14s RBR -0.013, v2.1 +0.004, Batoid -0.013; k = 1
to 3 agree (k = 1 +0.031 to +0.036, Batoid +0.020).

- Fraction of a unit DZ(4, Z4) inside the kept v-modes (dimensionless): stock S 50/34
  (v2.1 era) 0.26, fitted sparse_with22 50/34 0.11, fitted 50/50 0.96; k = 1 to 3 are
  1.00 in all three.
- In the fitted matrix DZ(4, Z4) lives in v45 (0.48 of its norm squared, singular value
  0.0016) and v38 (0.35, 0.0109), made mostly of B2_18, B1_20, B1_12 and B1_3: the same
  v-modes and DoF that carry the two populations.

Reading: the data hold a field curvature of focus that changes between nights. 50/34 on
the fitted matrix cannot remove it, so its mean goes into the MIW; RBR removes it per
triplet with high-order bending modes pushed to about ±0.5 of their range, which puts
the MIW's k = 4 at Batoid's value but makes those DoF artifacts.

### 2026-12-03 — fresh pass: populations, and the mechanism

`code/populations.py`, run `20261203_populations`, on the d14s 50/50 RBR stored states
only (301 FAM triplets).

- Bimodality per DoF from one- and two-component Gaussian mixtures (Ashman's D, dBIC,
  smaller weight) plus a kernel-density dip ratio. D and dBIC alone pass 48 of 50 DoF,
  because a flat top fits two Gaussians; with the dip cut (below 0.763, the 1st percentile
  of 2000 uniform samples of 301) 37 pass. Top: B2_19 D 9.07, dip 0.108; B1_3 D 8.68, dip
  0.118 (dimensionless).
- The two peaks of each bimodal bending DoF sit symmetrically at about ±0.5 of its range
  (median |peak| 0.518). Per triplet a median 0.46 of the 37 DoF are in their positive
  peak (5th to 95th pct 0.32 to 0.62), and each DoF's own label agrees with the PC1
  population on only 0.535 to 0.934 of triplets: not one common switch.
- PCA of the 37 (median/IQR standardized): PC1 0.299, PC2 0.107 of the variance. The PC1
  populations (170 / 131 triplets, Ashman D 3.51) are constant over 19 of 25 Trim blocks;
  20260315 is all B, 20260316 all A.
- Mechanism (RBR solved to its minimum): bending DoF with a dip, of 40: real DZ p = 3 30,
  pure-noise DZ p = 3 35, real DZ p = 2 33, real DZ p = 1 4. Median |DoF|/range 0.449,
  0.470, 0.172, 0.003.

Next: correlations of the block-level sign pattern (field coverage of the donuts, M1M3
and M2 force state, thermal); and whether RBR with p = 3 should be used for DoF values at
all, as the ts_ofc docstring already warns.

### 2026-12-03 — not a fitting artifact; the group is a property of the FAM block

`locate_split.py` remade (same run): the loader is now `rubinwork.products.miw.visit_state`;
new pages for the group of each FAM triplet against ordinal triplet number with the
rotator angle and the Trim blocks, and Trim histograms of the 22-DoF set by group. Each
row is one FAM triplet.

- One minimum. The RBR objective solved by damped Newton from the stored state, from zero
  and from 4 random starts reaches the same DoF (0.0 of the range apart, 21 triplets).
  The stored IRLS state stops short: objective 1.0497 times the minimum (median, max
  1.1569, dimensionless), high bending DoF a median 0.086 of the range off (95th pct
  0.183). At the minimum the two levels remain: bimodality coefficient of PC1 0.63 (0.634
  stored), Pearson r with the stored PC1 0.999. So it is not two local minima; IRLS
  convergence is a separate, smaller issue.
- The group follows the Trim block (runs of triplets with unchanged Trim, median 12
  triplets): 21 of 25 blocks are all one group in d14s RBR, 24 of 25 in d14s 50/34. The
  20260409 flicker in rotator-bin order was blocks interleaving: there, blocks 433–466 and
  479–512 are group 0 (0 and 1 of 12) and the other six group 1 (9 to 12 of 12).
- On 20260409 the group-0 blocks have Trim B1_3 5.14 and 4.00 and B2_5 3.90 and 3.30
  times their range, against 2.07 to 3.81 and 1.73 to 2.89 for five of the six group-1
  blocks; the sixth (295–328, B1_3 5.18) breaks the pattern. Across nights, 20260315
  (group 0) has positive B1_3 and B2_5 Trim, 20260316–0324 (group 1) negative.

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
