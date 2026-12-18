---
study: map_state_recovery
topic: aos
status: parked
question: Does a maximum a posteriori (MAP) state recovery, with the measured DZ noise covariance and a Gaussian prior on the DoFs, give optical states inside the DoF ranges, without the RBR bimodality and with a good MIW?
answer: 'Partly: MAP at c = 0.5 gives good states (0.051 of DoF values out of range, 4 of 40 bending DoF bimodal against RBR''s 35) but a worse MIW (9-bin Z4 scatter 0.153 against RBR''s 0.056 um), because a slow night-level signal lands in the bins. Parked while Aaron weighs the options.'
uses:
  fam_covariance: d14s-T614@20261204
  ogk_covariance: d14s-T614@20261209
  fitted_smatrix: sparse_with22@20261114
  fam_state: d14s-map_c05@20261209
  miw: d14s-A_50_34_i_fsm_sparse_with22@20261203, d14s-A_50_50_i_rbr_fsm_with22@20261203, d14s-A_50_50_i_map_c05_fsm_with22@20261209
started: 2026-12-09
---

# `map_state_recovery`

## Question

Does a maximum a posteriori (MAP) state recovery, with the measured DZ noise covariance and a Gaussian prior on the DoFs, give optical states inside the DoF ranges, without the RBR bimodality and with a good MIW?

## Current answer

The method, at a basic level: `method.md`.

Partly. MAP with a prior of half each range (c = 0.5) gives good per-triplet states but
not a good MIW.

- States, on the d14s MIW triplets with w from the RBR MIW: predictive AOS FWHM 0.124
  arcsec against RBR's 0.119; fraction of DoF values out of range 0.051 against 0.012;
  4 of 40 bending DoF bimodal against 35. MAP also returns DoF errors and a resolution
  matrix.
- MIW built with MAP (`miw/d14s-A_50_50_i_map_c05_fsm_with22@20261209`): 9-bin scatter
  1.5-4 times RBR's (Z4 0.153 against 0.056 µm), farther from Batoid, and 7 of 9 bins
  above 5e-3 µm at iteration 3. A slow, night-level signal in the weak whitened modes,
  which the prior refuses as state, lands in each bin's MIW.
- A flat-bottom range penalty brings back the pile-up, at the range edge.

Parked: Aaron is weighing RBR MIW with MAP states, a separate term for the slow signal,
or a wider prior.

## Log

### 2026-12-18 — paused; MAP not settled

- Aaron is not convinced MAP is the right answer. The ts_ofc `tickets/RSO-1007` (9f44aed,
  0de15e8) and ts_intrinsic_wavefront `tickets/RSO-809` (82fffc4) commits stay local, not
  pushed to lsst-ts.
- The MAP MIW and `fam_state/d14s-map_c05@20261209` are not set current.
- Open choice, Aaron deciding: RBR MIW with MAP states (a `fam_state` variant on the RBR
  MIW); a separate model term for the slow night-level signal; or a wider prior (c = 1).
- Rejected so far: the flat-bottom range penalty (piles values at |d| = r); empirical-Bayes
  fits of c (driven by the slow signal, run to the fit bounds); MAP c = 0.5 for building the
  MIW (9-bin scatter 1.5-4 times RBR's, dimensionless).

### 2026-12-09 — MAP c = 0.5 MIW on the 9 bins, and the first fam_state build

New `miw/d14s-A_50_50_i_map_c05_fsm_with22@20261209` (job 49389834, 37 min; ts_ofc
`tickets/RSO-1007` 0de15e8, ts_intrinsic_wavefront `tickets/RSO-809` 82fffc4), against
d14s 50/34 and RBR. Pages in `miw_smatrix_consistency`: runs `20261209_d14s_map`,
`20261209_mean_miw_maps_d14s_map`, `20261209_state_vs_visit_d14s_map`,
`20261209_d14s_9bin_5rot_vs_batoid`.

- **States:** out of range 0.051 of (triplet, DoF) (RBR 0.012, 50/34 0.486), median 1.48
  ranges when out (90th percentile 4.4); bimodal bending DoF 3 of 40 (RBR 35); residual
  chi2 over expected 2.82 (median).
- **The MIW is worse.** 9-bin scatter, µm, 50/34 / RBR / MAP: Z4 0.056 / 0.056 / 0.153,
  Z5 0.044 / 0.065 / 0.095, Z6 0.040 / 0.067 / 0.099, Z9 0.024 / 0.029 / 0.109, Z11
  0.006 / 0.018 / 0.040. OCS term minus Batoid RMS, µm: Z4 0.056 / 0.032 / 0.156, Z5
  0.056 / 0.126 / 0.141, Z6 0.054 / 0.088 / 0.176.
- **Convergence:** last change between iterations 4.1e-3 to 1.16e-2 µm RMS over the
  bins (RBR about 5e-4); 7 of 9 above 5e-3.

Reading: what the prior will not take as state goes into each bin's MIW. It changes by
night, and each bin holds different nights, so the bins disagree. The slow signal has
to be modeled as its own term, neither state nor MIW, before MAP can give a good MIW.

`fam_state/d14s-map_c05@20261209` (local, 37 s): 3537 FAM triplets of every program
against this MIW, 35 distinct posteriors. s^2 from consecutive pairs with the same Trim
and pointing (elevation, azimuth, rotator within 0.2 deg): 34 of 149 nights have their own
(median 1.22, dimensionless); 115 take the median. Same-Trim pairs at different pointings
had given s^2 up to 36. Residual chi2 over expected, median: T614 9.37, other programs
17.6.

### 2026-12-09 — FWHM, 22 DoF, a flat-bottom range penalty, and the MIW dependence

`code/offline_compare.py` extended (same run, 12 pages; `rubinwork.map_state.map_hinge`).
Every method is now solved on the same w, twice: w from the 50/34 MIW and w from the RBR
MIW (each `@20261203`). Added: 22/12 truncation, RBR, MAP and GLS on the 22-DoF set; MAP
plus a flat-bottom penalty 1000 x max(0, |d|/r - 1)^2 ("+ edge"); the AOS full width at
half maximum (FWHM) of the residual DZ (`aos/code/aos_fwhm.py`, median over the field);
and a predictive FWHM, the next triplet in the night corrected with this triplet's state.

Predictive FWHM (arcsec, median over triplets) / fraction of (triplet, DoF) out of range,
w from the RBR MIW: 50/34 0.118 / 0.379; RBR 0.119 / 0.012; MAP c = 1 0.117 / 0.166;
c = 0.5 0.124 / 0.051; c = 0.25 0.132 / 0.010; GLS 0.102 / 0.566; 22/12 0.128 / 0.009;
22 RBR 0.123 / 0.003; MAP22 c = 1 0.123 / 0.116; GLS 22 0.109 / 0.365. References: no
correction 0.682, next minus this triplet's w 0.090, pure noise 0.064.

- **The MIW matters more than the method.** On the 50/34 MIW's w, RBR's residual chi2
  over expected is 118.9 (6.6 on its own MIW) and MAP c = 0.5 is 30.5 (3.1 on the RBR
  MIW). Each MIW has absorbed what its own scheme leaves; a final comparison needs each
  scheme on its own MIW.
- **On the RBR MIW, MAP c = 0.5** matches RBR's predictive FWHM within 0.005 arcsec, has
  0.051 out of range (median 1.44 ranges when out, 90th percentile 3.9) and 4 of 40
  bending DoF bimodal, against RBR's 35.
- **22 DoF:** 22/12 is 0.010 arcsec worse than 50/34 (predictive, RBR MIW) and 0.041
  worse on the 50/34 MIW. The noise weighting helps it: GLS 22 0.109 against 22/12 0.128.
- **The flat-bottom penalty brings back the pile-up, at the range edge.** With it, 0.057
  (MAP c = 0.5) to 0.485 (GLS) of all DoF values sit within 3 % of |d| = r, and pure-noise
  input gives 25 of 40 bending DoF bimodal (GLS + edge). It also costs FWHM: MAP c = 0.5 +
  edge 0.128 against 0.124.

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
