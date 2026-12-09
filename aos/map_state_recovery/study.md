---
study: map_state_recovery
topic: aos
status: active
question: Does a maximum a posteriori (MAP) state recovery, with the measured DZ noise covariance and a Gaussian prior on the DoFs, give optical states inside the DoF ranges, without the RBR bimodality and with a good MIW?
answer: ''
uses:
  fam_covariance: d14s-T614@20261204
  ogk_covariance: d14s-T614@20261209
  fitted_smatrix: sparse_with22@20261114
  miw: d14s-A_50_34_i_fsm_sparse_with22@20261203, d14s-A_50_50_i_rbr_fsm_with22@20261203
started: 2026-12-09
---

# `map_state_recovery`

## Question

Does a maximum a posteriori (MAP) state recovery, with the measured DZ noise covariance and a Gaussian prior on the DoFs, give optical states inside the DoF ranges, without the RBR bimodality and with a good MIW?

## Current answer

The method, at a basic level: `method.md`.

Not yet answered. On the d14s MIW triplets MAP removes the RBR bimodality (pure noise:
0 of 40 bending DoF bimodal, RBR 35) and returns DoF errors, but no prior width brings
most DoFs inside their ranges. The cause is a slow, night-level signal in the weak
directions, 1.2-8 times the noise, that would need DoFs of up to 49 times their ranges.
How to treat that signal comes before choosing c.

## Log

### 2026-12-09 — offline comparison: the out-of-range DoFs are slow signal, not noise

`code/offline_compare.py`, run `20261209_offline_compare`: MAP (`dof_map`, ts_ofc
`tickets/RSO-1007` 9f44aed) on the 301 triplets of
`d14s-A_50_34_i_fsm_sparse_with22@20261203`, w = DZ fit minus the bin's MIW, N =
`ogk_covariance` d14s-T614@20261209 d2 OCS, per-night s^2 from consecutive-triplet
differences (0.58-2.37, dimensionless). Library code: `rubinwork.map_state`.

- **N is calibrated for triplet-to-triplet noise.** Consecutive-triplet differences,
  whitened by N, have amplitude nMAD 0.8-1.4 in every whitened mode (dimensionless).
- **The weak modes hold a slow signal.** In whitened modes 16-50 the data amplitude is
  1.2-8 times the noise (nMAD) and steady within a night. As a state it needs DoFs of
  1.4-49 times their ranges. Directions no DoF can make carry 3.0 times N per term (2.2
  after per-night medians).
- **Results**, fraction of (triplet, DoF) out of range / bimodal bending DoF of 40 (Sarle
  coefficient above 5/9) / median residual chi2 over expected:
  50/34 0.486 / 3 / 4.7; RBR 0.012 / 35 / 6.6; MAP c = 1 0.359 / 7 / 15.9; c = 0.5
  0.161 / 10 / 30.5; c = 0.25 0.051 / 14 / 48.3; GLS (no prior) 0.648 / 2 / 2.5.
- **Pure noise** (w ~ N(0, s^2 N)): bimodal bending DoF RBR 35, MAP c = 0.5 0 of 40.
  The MAP bimodality on real data (7-14) is in the data: night-level states.
- **Empirical Bayes fails here.** The marginal-likelihood fit of c drives B1_8-20 to its
  bound of 10 times the range and B2_1-5 to 1e-4, with free or fixed s^2: the slow
  signal, not the prior, sets it. c has to be chosen.
- **What MAP leaves in the MIW:** mean residual DZ(4, Z4) +0.010 (c = 1) to +0.024 µm
  (c = 0.25), against -0.0004 µm for 50/34 and RBR.

Reading: no prior fixes this, because the problem is not noise. w holds night-level
structure along the weak directions, too large to be an in-range state. It is either
model error (S-matrix, MIW per bin) or an optical change the 50 DoFs don't describe.
MAP keeps it in the residual instead of turning it into out-of-range or barrier-piled
DoFs.

### 2026-12-09 — started

Study created. Decisions:

- Objective per FAM triplet: (w − S d)ᵀ N⁻¹ (w − S d) + dᵀ P⁻¹ d, with N the DZ
  noise-plus-jitter covariance and P = diag(c r_j)², r_j the DoF range.
- Prior mean zero for every DoF: w is measured from the current state (LUT and Trim
  applied), so d is a change from that state.
- Bounds are soft: a well-measured DoF just outside its range is acceptable.
- N: the positive-definite `ogk_covariance` d14s-T614 once it is built; develop on
  `fam_covariance` d2 until then.
- Estimator code goes in ts_ofc on `tickets/RSO-1007`.
