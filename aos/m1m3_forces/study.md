---
study: m1m3_forces
topic: aos
status: active
question: Do the per-visit M1M3 support states (balance forces and moments, hardpoint forces, IMS position) change the wavefront, as seen in the coadd-minus-MIW residual and the open-loop DOF?
answer: 'No robust effect of the high-moment state: high sessions differ from gradient-matched normal neighbours in 0 of 52 open-loop quantities at p < 0.01 (16 pairs), and are not worse in coadd-minus-MIW residual (4 of 5 lower). Within a session, lateral balance force fx and IMS rz move field-constant coma: open loop (deviation - Trim) Z7 changes 0.024-0.037 um per typical swing, about 15 % of its in-session spread, through M2 rx, camera ry and v5. FAM DZ shows nothing; a balance fz focus term does not survive the truss-temperature control. Between raise sessions, IMS x, y, z track temperature (per-visit Spearman rho -0.82 to -0.94 with truss and M1M3 air) and so follow open-loop focus (session rho +0.85 to +0.93); temperatures predict that focus better (held-out session nMAD 0.67 against 1.52 um of Z4) and IMS adds nothing to them.'
uses:
  coadds: d14s-A_50_34_i_fsm_with22_5rot@20261203
  fam_tables: d14-sparse@20261203
  miw: d14s-A_50_34_i_fsm_with22_5rot@20261203
  value_added:
  - v1@snapshots/20261204
  - v1@snapshots/20261214
started: 2026-12-06
---

# `m1m3_forces`

## Question

Do the per-visit M1M3 support states (balance forces and moments, hardpoint forces, IMS position) change the wavefront, as seen in the coadd-minus-MIW residual and the open-loop DOF?

## Current answer

No robust effect of the high-moment state: high sessions differ from gradient-matched normal neighbours in 0 of 52 open-loop quantities at p < 0.01 (16 pairs), and are not worse in coadd-minus-MIW residual (4 of 5 lower). Within a session, lateral balance force fx and IMS rz move field-constant coma: open loop (deviation - Trim) Z7 changes 0.024-0.037 um per typical swing, about 15 % of its in-session spread, through M2 rx, camera ry and v5. FAM DZ shows nothing; a balance fz focus term does not survive the truss-temperature control. Between raise sessions, IMS x, y, z track temperature (per-visit Spearman rho -0.82 to -0.94 with truss and M1M3 air) and so follow open-loop focus (session rho +0.85 to +0.93); temperatures predict that focus better (held-out session nMAD 0.67 against 1.52 um of Z4) and IMS adds nothing to them.

## Log

### 2026-12-15 — between raise sessions, and IMS as a thermometer

The earlier tests here are all within a session. Each raise sets the mirror in its cell
anew, and with only geometry removed the IMS position varies between sessions 3.5, 2.9
and 3.1 times more than within one, in x, y and z (nMAD 8.8, 10.4, 27.2 um against 2.5,
3.6, 8.7 um). `code/between_raise.py` (runs `20261215_between_raise_{geom,ctrl}`)
takes, per session with >= 20 visits, the median of per-visit Huber residuals of the
IMS axes, the open-loop quantities of `20261206_open_loop` and the 22 Trim DOF;
`nbr` also subtracts the median of the sessions within 10 d. The null permutes the six
IMS session vectors together over sessions; the threshold is the 99th percentile of the
maximum |rho| over the 696 pairs (6 IMS axes x 116 quantities). 20251220-20261113.
ConsDB inside wind ends on 20260713, so it is not a control.

| controls | sessions | 99 % null max \|rho\| (raw, nbr) | pairs past it (raw, nbr) | leading pair |
|---|---|---|---|---|
| geom: el, el^2, rotator, vertical gradient | 95 | 0.420, 0.426 | 37, 23 | IMS x and open-loop corner Z4, rho +0.93 |
| ctrl: geom + minutes since raise, temperatures, outside wind, truss | 91 | 0.437, 0.439 | 3, 2 | IMS z and R00 Z22, rho -0.51 |

With geometry only, open-loop focus (corner Z4 and v1) follows IMS x, y and z, Spearman
rho +0.85 to +0.93 (dimensionless, n = 95 sessions), 0.42 um of Z4 per um of IMS x. The
temperature controls remove it: IMS x, y, z are a thermometer. Per visit they go with
truss temperature at Spearman rho -0.94, -0.84, -0.82 (Pearson -0.84, -0.29, -0.71) and
the same with M1M3 and outside air; the controls cut their between-session nMAD to 2.2,
2.5, 5.4 um. What passes the null after the controls is tiny: R00 Z22 -0.0046 um and R04
Z21 +0.0058 um per between-session nMAD of IMS z (5.1 um). Trim camera dz on IMS z is
+7.2 +- 1.4 um per um (rho +0.41, below the null threshold). IMS rx and rz go with the
elevation at raise (session rho +0.44 and -0.41, n = 93), x, y, z do not.

`code/focus_ims_vs_temp.py` (run `20261215_focus_ims_vs_temp`): Huber fit of
open-loop focus per visit, leave-night-out over 10 groups of 129 nights, 68,565 visits.

| predictors | corner-mean Z4, visit / session nMAD [um] | v1, visit / session nMAD [dimensionless] |
|---|---|---|
| geom | 5.10 / 3.59 | 0.292 / 0.206 |
| geom + temperatures | 0.98 / 0.67 | 0.056 / 0.039 |
| geom + IMS x, y, z | 1.54 / 1.52 | 0.088 / 0.086 |
| geom + temperatures + IMS x, y, z | 0.97 / 0.69 | 0.056 / 0.040 |

So the raise-to-raise IMS offsets are thermal, and the focus they seem to carry is the
thermal focus. IMS is a worse focus predictor than the temperatures and adds nothing to
them. No independent between-session IMS effect on the DOF is larger than 0.006 um of
corner Zernike. Trim and ConsDB were read at `value_added` `snapshots/20261214`; the
session and open-loop inputs are the 2026-12-06 runs (`snapshots/20261204`). Run
`20261215_between_raise` used inside wind and lost 17 sessions after 20260713;
superseded by the `ctrl` run.

### 2026-12-06 — open loop (deviation - Trim) against support telemetry

`code/build_open_loop.py` (run `20261206_open_loop`): science visits 20251209-20261114.
Nights dropped for the hexapod LUT: the `thermal_focus` offset nights, 20251214, 20251216,
and 20251209. The night-median check (LUT minus a reference model fit on 20251209-20260713)
flags all the offset nights in the sample by itself, and 20251209, where camera dx and dy
sit +702 and -1192 um off. No LUT change after July: the 14 nights to 20261114 sit
within the reference scatter. 71,280 visits on 136 nights. Deviation from
`cwfs_science d14-sparse_rso1224` corners, 22/12 recovery on fitted `sparse_with22@20261114`,
Trim from `value_added`, as in `aos/elevation_pairs`. Open-loop corner Zernikes are
deviation - S x Trim, with S the corner matrix the recovery inverts; DOF and v-modes are
deviation - Trim. Median |S x Trim| 0.024 um against median |deviation| 0.063 um.

`scan.py ol` (60 corner Zernikes, 22 DOF, 12 v-modes against 38 telemetry quantities):

| mode | visits | pairs with \|t\| > 3 | null median (range) | past Bonferroni |
|---|---|---|---|---|
| base | 71,134 | 366 | 96 | 3 |
| ctrl, with truss temperature | 61,756 | 256 | 48 (15-71) | 1 |
| diff | 70,758 | 474 | 54 | 27 |

`code/robustness.py` (run `20261206_robustness`) tests the leading pairs, corner-mean
Zernikes, against the control set and five session groupings:

| pair | partial rho, ctrl + truss | t over 5 groupings |
|---|---|---|
| balance fx, M2 rx (dof3) | +0.182 | +6.9 to +9.4 |
| balance fx, v5 | +0.195 | +4.4 to +10.2 |
| balance fx, camera ry (dof9) | -0.102 | -5.5 to -3.9 |
| balance fx, Z7 | -0.115 | -5.1 to -4.5 |
| IMS rz, Z7 | +0.284 | +3.7 to +7.4 |
| IMS rx, v5 | +0.157 | +3.5 to +6.8 |
| IMS z, Z22 | -0.159 | -3.5 to -2.0 |
| balance fz, Z4 | -0.105 | -3.3 to -1.5 |

Coma holds up: balance fx and IMS rz move Z7 and the coma-making tilts (M2 rx, camera ry,
v5) with every control set and grouping. The focus pair does not. Balance fz against v1 is
t = -0.6 in the scan base and only grows with the air-temperature controls. The truss
temperature (partial rho -0.57 with v1) halves it, and its t spans -3.3 to -1.5 over
groupings.

Sizes (`key_pairs.py` open loop, run `20261206_key_pairs_open_loop`, Huber with ctrl +
truss), times the in-session spread of the telemetry after the controls:

| pair | slope | spread | implied change |
|---|---|---|---|
| Z7 on IMS rz | +2.18 +- 0.61 um per arcsec | 0.0172 arcsec | +0.037 um |
| Z7 on balance fx | -5.0e-3 +- 2.1e-3 um per N | 4.85 N | -0.024 um |
| v5 on balance fx | +1.08e-3 +- 0.30e-3 per N | 4.85 N | +0.0052 (v5 in-session std 0.031) |
| M2 rx on balance fx | +5.9e-5 +- 1.7e-5 deg per N | 4.85 N | +0.0003 deg (std 0.0012 deg) |
| Z4 on balance fz | -3.2e-3 +- 0.7e-3 um per N | 22.2 N | -0.071 um (Z4 std 1.07 um) |

Open-loop Z7 per typical swing is 0.024-0.037 um, against 0.018-0.020 um closed loop, and
13-20 % of Z7's in-session spread of 0.18 um.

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
