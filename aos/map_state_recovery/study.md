---
study: map_state_recovery
topic: aos
status: active
question: Does a maximum a posteriori (MAP) state recovery, with the measured DZ noise covariance and a Gaussian prior on the DoFs, give optical states inside the DoF ranges, without the RBR bimodality and with a good MIW?
answer: ''
uses:
  fam_covariance: d14s-T614@20261204
  fitted_smatrix: sparse_with22@20261114
  miw: d14s-A_50_34_i_fsm_sparse_with22@20261203, d14s-A_50_50_i_rbr_fsm_with22@20261203
started: 2026-12-09
---

# `map_state_recovery`

## Question

Does a maximum a posteriori (MAP) state recovery, with the measured DZ noise covariance and a Gaussian prior on the DoFs, give optical states inside the DoF ranges, without the RBR bimodality and with a good MIW?

## Current answer

None yet.

## Log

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
