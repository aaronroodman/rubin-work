---
study: m1m3_forces
topic: aos
status: active
question: Do the per-visit M1M3 support states (balance forces and moments, hardpoint forces, IMS position) change the wavefront, as seen in the coadd-minus-MIW residual and the open-loop DOF?
answer: 'No robust effect found. With per-visit balance moments, high sessions differ from gradient-matched normal neighbours in 0 of 52 open-loop quantities at p < 0.01 (16 pairs) and are not worse in coadd-minus-MIW residual (4 of 5 lower). Only M1M3 B1 shows a consistent hint, about +0.1 um of bending-mode amplitude per 1000 N m of balance mx.'
uses:
  coadds: d14s-A_50_34_i_fsm_with22_5rot@20261203
  fam_tables: d14-sparse@20261203
  miw: d14s-A_50_34_i_fsm_with22_5rot@20261203
  value_added: v1@snapshots/20261204
started: 2026-12-06
---

# `m1m3_forces`

## Question

Do the per-visit M1M3 support states (balance forces and moments, hardpoint forces, IMS position) change the wavefront, as seen in the coadd-minus-MIW residual and the open-loop DOF?

## Current answer

No robust effect found. With per-visit balance moments, high sessions differ from gradient-matched normal neighbours in 0 of 52 open-loop quantities at p < 0.01 (16 pairs) and are not worse in coadd-minus-MIW residual (4 of 5 lower). Only M1M3 B1 shows a consistent hint, about +0.1 um of bending-mode amplitude per 1000 N m of balance mx.

## Log

### 2026-12-06 — open-loop DOF test

`code/olr_test.py` (run `20261206_olr_test_v50_34`, `optical_state`
`v50_34__batoid__consdb_v1`): 103,836 on-sky visits in 159 sessions with >= 20 visits, 21
high. Two tests.

- Paired sessions (high against normal sessions within 10 d and 0.1 C/m of vertical
  gradient; 16 of 21 high sessions pair): 0 of 52 quantities at Wilcoxon p < 0.01 (0.5
  expected by chance). The scratch result of 7 of 52 came from session medians and does
  not survive. CWFS FWHM is 0.033 arcsec lower in high sessions, p = 0.044, not
  significant.
- Within session (per visit, demeaned per session; Huber on balance mx, my, mz with
  elevation, elevation^2, sin and cos rotator and gradient; 10-group jackknife over
  sessions): 10 of 52 quantities have a slope with |slope / SE| > 3, against about 2.3
  by chance (t with 9 dof). But the within-session spread is small (median std 64, 17,
  26 N m in mx, my, mz) against the high offset (+1229, +127, -183 N m), and scaling the
  slopes to that offset mostly misses the paired difference: M1M3 B3 (dof12)
  predicts +0.204 um, paired -0.029 um; M2 B5 (dof34) +0.134 against -0.014 um. Only
  M1M3 B1 (dof10) agrees: +0.145 um predicted, +0.111 um paired (per 1000 N m of mx,
  +0.094 +- 0.017 um).

So per-visit open-loop DOF show no robust high-state shift. The within-session slopes
are real but small, and except for M1M3 B1 they do not extrapolate to the high state, so
they more likely track something that moves with the balance inside a session
(time since raise, thermal state) than the moment itself.

### 2026-12-06 — sessions and coadd test

`code/sessions.py` (run `20261206_sessions`): 203,490 on-sky visits (altitude >= 20 deg,
raised); 17,774 high (|(bal_mx, bal_my)| > 700 N m, 8.7 % of on-sky) on 48 nights; 47 of 319
raise sessions high, 15 mixed (10-90 % of visits high). Within-session nMAD of bal_mx,
median over sessions: 105 N m high, 50 N m normal.

`code/coadd_test.py` (run `20261206_coadd_test`, coadds d14s 5rot): 133 blocks, but only 6
high sessions (16 blocks) carry coadds. In-sample `resid_rms_combined` against block
|(mx, my)|: Pearson r = +0.367, Spearman rho = -0.046 (dimensionless, n = 133 blocks).
Paired within 10 d: 4 of 5 high sessions are lower than their normal neighbours
(median high - normal -0.0144 um of wavefront, Wilcoxon p = 0.625); only 20250912 is
higher (+0.0270 um), and it is 0.11 C/m from its pair 20250907. No pair is
gradient-matched within 0.1 C/m: April 2025 has no gradient. Leave-night-out CV over 116
blocks: held-out nMAD 0.0073 um gradient-only, 0.0078 um with the high flag. The coadds
give no evidence that the state changes the residual; they are too few to rule it out.

### 2026-12-06 — started

Study created.
