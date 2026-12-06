---
study: m1m3_forces
topic: aos
status: active
question: Do the per-visit M1M3 support states (balance forces and moments, hardpoint forces, IMS position) change the wavefront, as seen in the coadd-minus-MIW residual and the open-loop DOF?
answer: ''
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

None yet.

## Log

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
