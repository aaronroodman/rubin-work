---
study: joint_recovery_sim
topic: aos
status: answered
question: When a single DOF moves (for example camera dx by 1 mm), which recovery scheme (22/12 without pointing, 22/12 with pointing, 22/14 with pointing, and others) recovers that DOF, how much of its wavefront does it correct, and how noisy is the answer?
answer: 22/12 does not identify single hexapod decenter or tilt steps (500 µm M2 dx recovered as 0.43 of itself, 5.9 of 11.3 arcsec pointing left); 22/14 with pointing recovers every hexapod step exactly (wavefront left at most 0.3 percent), at 1-sigma noise of about 118 µm in M2 dx, dy and 37 µm in camera dx, dy (OGK covariance, sigma_B 0.1 arcsec).
uses:
  fitted_smatrix: sparse_with22@20261114, sparse_with22_astro@20261222b
  ogk_covariance: d14s-T614@20261209
started: 2026-12-24
---

# `joint_recovery_sim`

## Question

When a single DOF moves (for example camera dx by 1 mm), which recovery scheme (22/12 without pointing, 22/12 with pointing, 22/14 with pointing, and others) recovers that DOF, how much of its wavefront does it correct, and how noisy is the answer?

## Current answer

- 22/12, today's recovery, does not identify single hexapod decenter or tilt steps: a
  500 µm M2 dx comes back as 0.43 of itself plus camera dx and M2 ry, correcting the
  wavefront but leaving 5.9 of its 11.3 arcsec of pointing. Pointing rows in 22/12 fix the
  pointing only by giving up the wavefront.
- 22/14 with pointing recovers every hexapod step exactly (1.000, wavefront left ≤ 0.3 %,
  no pointing left), at a noise of about 118 µm in M2 dx, dy and 37 µm in camera dx, dy
  (1σ, OGK covariance, σ_B = 0.1 arcsec).

## Log

### 2026-12-24 — analysis 1: single-DOF steps by scheme

Run `20261224_step_recovery` (`step_recovery.py`, `433b5df`). Each of the 22 DOF steps
alone (M2 dz, camera dz 50 µm; M2 dx, dy 500 µm; camera dx, dy 1000 µm; M2 rx, ry 0.005 deg;
camera rx, ry 0.01 deg; bending 0.1 µm). Its corner wavefront (4 corners × 15 Noll 4+, OCS)
and boresight pointing come from `fitted_smatrix sparse_with22_astro` alone. Six schemes
recover it: 22/12 unweighted (today's `visit_dof`), 22/12, 22/12 + pointing, 22/14,
22/14 + pointing, 22/22 + pointing. All but the first weight the corners by
`ogk_covariance d14s-T614` cwfs d2 OCS; pointing at σ_B = 0.1 arcsec. Each scheme is linear,
so the recovery and its noise are exact, with no random draws.

| stepped DOF | 22/12 unweighted: recovered fraction, pointing left [arcsec] | 22/12 + pointing: fraction, wavefront left | 22/14 + pointing: fraction, wavefront left |
|---|---|---|---|
| M2 dx 500 µm | 0.43, 5.9 of 11.3 | 0.33, 0.13 | 1.00, 0.002 |
| M2 rx 0.005 deg | 0.71, 3.4 of 13.5 | 0.67, 0.06 | 1.00, 0.001 |
| camera dx 1000 µm | 0.87, 2.8 of 20.0 | 1.01, 0.16 | 1.00, 0.003 |
| camera rx 0.01 deg | 1.00, 0.4 of 3.5 | 1.00, 0.008 | 1.00, 0.000 |
| M2 dz, camera dz 50 µm | 0.95, 0.98 | 0.95, 0.98 | 0.95, 0.98 |

(fractions dimensionless; wavefront left as a fraction of the step's corner rms, amplitude.)

- **22/12 does not identify the hexapod decenters and tilts.** A 500 µm M2 dx comes back as
  216 µm of M2 dx, 0.0026 deg of M2 ry and 282 µm of camera dx; it corrects the wavefront
  (left 0.9 %) but leaves 5.9 of the 11.3 arcsec of pointing. Adding pointing to 22/12 fixes
  the pointing only by giving up the wavefront (13 % left) and identifies the DOF no better.
- **22/14 + pointing recovers every hexapod step exactly** (fraction 1.000, wavefront left
  ≤ 0.3 %, pointing 0). The remaining leakage is into bending modes at 0.001-0.003 µm.
  22/14 without pointing does almost as well noiselessly (0.98-1.00) but is noisy.
  ([figure](figures/recovered_fraction.png), [figure](figures/recovered_states.png))
- M2 dz and camera dz come back at 0.95 and 0.98 in every scheme short of 22/22, with leakage
  into M1M3 B3 and M2 B5; that is the 22/12 truncation in the bending modes, which pointing
  does not touch.
- **Noise, 1σ** (true noise the OGK covariance for every scheme), M2 dx / camera dx:
  22/12 unweighted 23 / 138 µm; 22/12 + pointing 3.7 / 37 µm; 22/14 wavefront only
  217 / 253 µm; 22/14 + pointing 118 / 37 µm at σ_B = 0.1 arcsec, 119 / 44 at 0.5,
  135 / 98 at 2. The M2 decenter noise of 22/14 + pointing barely depends on σ_B, so it comes
  from the corner wavefront noise, which the pointing constraint passes into the decenter pair.
  For a 500 µm M2 step that is a signal-to-noise of 4.2 (dimensionless).
- So 22/14 + pointing trades the 22/12 bias for noise in M2 dx, dy (about 118 µm) and rx, ry
  (about 0.001 deg); camera decenters improve in both.

Next: the same with the measured covariance on real visits (step 3c in `aos/astro_state`),
22/14 + pointing at σ_B = 0.1 arcsec.

### 2026-12-24 — started

Study created.
