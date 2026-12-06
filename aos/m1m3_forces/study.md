---
study: m1m3_forces
topic: aos
status: active
question: Do the per-visit M1M3 support states (balance forces and moments, hardpoint forces, IMS position) change the wavefront, as seen in the coadd-minus-MIW residual and the open-loop DOF?
answer: 'No robust effect of the high-moment state: high sessions differ from gradient-matched normal neighbours in 0 of 52 open-loop quantities at p < 0.01 (16 pairs), and are not worse in coadd-minus-MIW residual (4 of 5 lower). A scan of all support telemetry finds nothing in FAM DZ; in closed-loop CWFS, balance fx and IMS rz carry a field-constant Z7 of about 0.02 um per typical in-session swing.'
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

No robust effect of the high-moment state: high sessions differ from gradient-matched normal neighbours in 0 of 52 open-loop quantities at p < 0.01 (16 pairs), and are not worse in coadd-minus-MIW residual (4 of 5 lower). A scan of all support telemetry finds nothing in FAM DZ; in closed-loop CWFS, balance fx and IMS rz carry a field-constant Z7 of about 0.02 um per typical in-session swing.

## Log

### 2026-12-06 — telemetry scan against FAM and CWFS wavefront

`code/scan.py` (runs `20261206_scan_{fam,cwfs}_{base,ctrl,diff}`): 38 `m1m3_support`
quantities (IMS position, balance and hardpoint net force and moment, each mean and
in-exposure RMS; largest hardpoint force; minutes since raise) against every wavefront
quantity, as the within-session partial rank correlation (elevation, elevation^2,
rotator sin and cos, vertical gradient partialled out). t over session groups. The null
rotates each session's telemetry in time, which keeps autocorrelation. `ctrl` adds
minutes since raise, M1M3, camera and outside air temperature and inside and outside
wind; `diff` uses consecutive-visit differences under 10 min apart.

| source | mode | visits | pairs | pairs with \|t\| > 3 | null median (range) | past Bonferroni |
|---|---|---|---|---|---|---|
| FAM DZ (Danish 1.3 batoid) | base | 1,034 | 4,788 | 54 | 38 (26-63) | 0 |
| FAM DZ | ctrl | 1,034 | 4,662 | 61 | 33 (21-47) | 0 |
| FAM DZ | diff | 963 | 4,788 | 41 | 35 (18-54) | 0 |
| CWFS science (d14-sparse_rso1224, 4 corners x 15 Zernikes + blur) | base | 123,999 | 2,432 | 368 | 74 (39-98) | 10 |
| CWFS science | ctrl | 114,458 | 2,368 | 390 | 50 (31-75) | 3 |
| CWFS science | diff | 122,803 | 2,432 | 249 | 30 (23-42) | 16 |

- FAM: nothing beyond chance; ctrl is a marginal excess with no strong pair.
- CWFS base: led by IMS x and y against donut blur on all four corners (rho +0.22 to
  +0.25, dimensionless). This goes with the controls: a shared thermal, wind or seeing
  drift, not a support effect.
- CWFS ctrl, surviving and field-constant (3 or 4 corners alike): IMS z against Z22
  (rho -0.27 to -0.31), IMS rz against Z7 (+0.13 to +0.21), balance fx against Z7
  (-0.10 to -0.11).
- CWFS diff: visit-to-visit changes in IMS position follow changes in Z4, Z7, Z8 and Z10,
  but every |rho| <= 0.06.

`code/key_pairs.py` (run `20261206_key_pairs`): sizes on the corner-mean deviation,
Huber with the ctrl terms, jackknife errors, times the within-session spread of the
telemetry left after the controls:

| pair | slope | in-session spread | implied change [um] |
|---|---|---|---|
| Z7 on balance fx | -3.97e-3 +- 0.60e-3 um per N | 5.0 N | -0.0198 |
| Z7 on IMS rz | +0.865 +- 0.22 um per arcsec | 0.0206 arcsec | +0.0178 |
| Z20 on IMS x | +2.40e-3 +- 0.73e-3 um per um | 1.16 um | +0.0028 |
| Z22 on IMS z | -3.75e-4 +- 0.73e-4 um per um | 4.53 um | -0.0017 |

Z7's within-session std is 0.183 um, Z22's 0.026 um. So the support telemetry carries a
real but small field-constant coma signal in the closed-loop CWFS, about 0.02 um per
typical swing. The Z22 rank correlation (rho about -0.3) is much stronger than its
linear slope implies (0.0017 um), so that relation is nonlinear or set by the tails;
not followed up.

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
