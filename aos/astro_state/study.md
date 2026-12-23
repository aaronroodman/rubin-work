---
study: astro_state
topic: aos
status: active
question: Do measured image-position terms (ΔZ2, ΔZ3) added to the Zernike deviations constrain the physical hexapod and mirror DOF better than the wavefront alone, so that the optical state and the astrometric pointing can be corrected together?
answer: ''
uses:
  cwfs_covariance: d14s-T614@20261206
  fitted_smatrix: sparse_with22_astro@20261222b
  rubintv_metadata: lsstcam@live
  value_added: v1@snapshots/20261223
  visit_dof: d14s-22_12@20261217
started: 2026-12-22
---

# `astro_state`

## Question

Do measured image-position terms (ΔZ2, ΔZ3) added to the Zernike deviations constrain the physical hexapod and mirror DOF better than the wavefront alone, so that the optical state and the astrometric pointing can be corrected together?

## Current answer

None yet.

## Log

### 2026-12-23 — step 3b: pointing follows the Trim, not the recovered state

Step 3b (plan `plan_3b.md`, approved 2026-12-23). Runs `20261223_pointing_table`
(`pointing_table.py`), `20261223_pointing_vs_state` (`pointing_vs_state.py`; `bd38bf6`,
`14682d6`, `d7d7898`). Inputs:
- `value_added` snapshot 20261223: pointing residual, raw Trim, applied LUT, and the new
  `colloffset` group (`7babcdc`).
- `visit_dof d14s-22_12`: dev = R(Dev), hexapod part.
- Pointing per DOF from the `*_astro` rows at the field centre, which equal the deployed
  MTAOS matrix to 0.3-0.7 %.

TPOINT terms from `rubinwork.tpoint`, moved from `astrometry/pointing_residuals`
(`0426a2e`; fits unchanged).

Model: r' = r + Q(collOffset) = TP + α Q(Trim) + β Q(LUT) + γ Q(dev), with Q the
uncorrected pointing [arcsec]. H1, dev is physical: α = β = 0, γ = −1. H2, dev is not:
α = β = 1, γ = 0. Huber; night-block bootstrap errors (100 resamples). Epochs A2
(14 nights), B (23), C (13, to 20261114 where visit_dof ends).

| fit (dimensionless) | B | C |
|---|---|---|
| per visit, rotator terms: α (Trim) xel, el | 0.96 ± 0.02, 0.97 ± 0.01 | 0.98 ± 0.02, 0.96 ± 0.02 |
| per visit, rotator terms: γ (dev) xel, el | +0.01 ± 0.03, +0.00 ± 0.02 | +0.01 ± 0.02, −0.01 ± 0.02 |
| per visit, IV for the noise in dev: γ | +0.02 ± 0.03, +0.01 ± 0.02 | +0.02 ± 0.03, −0.00 ± 0.03 |
| rotator pairs (n 2758, 1475): α | 1.01 ± 0.01, 1.02 ± 0.01 | 1.04 ± 0.01, 1.02 ± 0.02 |
| rotator pairs: γ | +0.04 ± 0.004, +0.04 ± 0.004 | +0.03 ± 0.006, −0.00 ± 0.007 |
| rotator pairs: β (LUT) | 0.31 ± 0.01, 0.59 ± 0.02 | 0.34 ± 0.02, 0.31 ± 0.04 |

- **H2 holds: the pointing follows the commanded Trim fully and the recovered dev not at
  all.** Physical fraction f = −γ ≤ 0.04.
- Split by hexapod, per visit:
  - Camera: α 0.96-1.00, γ −0.01 to +0.02, so camera f ≈ 0.
  - M2: α 0.32-0.76, γ −0.24 to −0.33 ± 0.05-0.09. In pairs, M2 α is 1.00-1.10 and
    γ −0.12 to +0.10.
  - So slow M2 dev is partly physical (sag that the M2 Trim tracks); over minutes it is
    not.
- A2 (no collOffset) agrees in pairs: α 0.88-0.91, γ −0.02 to +0.02. Its per-visit fits
  carry ±0.3 errors (r' after TPOINT 20-23 arcsec nMAD).
- β (LUT) is 0.26-0.59 in pairs, so a LUT move is only partly net optical motion: the
  LUT cancels part of the real sag. A ΔLUT at fixed (El, Rot), as v24 makes, should still
  move the pointing fully, as a Trim move does.
- Noise:
  - Quiet pairs (no Trim change, |ΔRot| < 1 deg, ≤ 5 min): σ_pair 0.74-0.95 arcsec
    (cross-el) and 0.51-0.71 arcsec (el) nMAD.
  - Per visit, after TPOINT + rotator terms + model: 1.8-2.1 arcsec.
- The MTAOS DOF event comes about 20 s before the hexapod move and the collOffset
  (20261110, 213 changes). So the as-of-start Trim is the one in force; 16 of 36,266
  exposures had a move during the exposure and were cut.
- Single-prediction (El, Rot) maps mix Trim and dev, which the closed loop anti-correlates,
  so they do not separate H1 from H2.

Next:
- Extend epoch C to 20261217 once visit_dof can be. No Danish 1.4 sparse processing exists
  after 20261114.
- 3c: the joint fit, with σ_pair ≈ 0.7 arcsec for visit pairs.

### 2026-12-22 — step 3a: Fisher observability

Step 3a, Fisher observability (`observability.py`; runs `20261222_observability_full`,
`20261222_observability_diag`). Wavefront: the 4 CWFS corners of `fitted_smatrix`
`sparse_with22_astro`@20261222b at rotator 0 (OCS), weighted by `cwfs_covariance`
d14s-T614 d2 OCS. The robust covariance is not positive definite (9 of 60 eigenvalues
negative); "full" raises eigenvalues to the smallest diagonal variance (11 raised),
"diag" keeps the diagonal. 11.88 µm of Noll 2 wavefront per arcsec of image position.

- **Boresight (B, field-constant Noll 2, 3)** at the per-visit mount error σ_B = 2.5 arcsec
  per axis: σ(DOF) with / σ(DOF) wavefront only (dimensionless, full / diag) for the 22
  DOF: M2 dx, dy, rx, ry 0.20-0.24 / 0.19-0.23; Cam dx, dy 0.14-0.15 / 0.11; Cam rx, ry
  0.18 / 0.23; M1M3 B6, B7 0.30 / 0.37; others 0.89-1.00. Cam dx goes from 887 µm to
  127 µm (full). For the 10 hexapod DOF: 0.52-0.67 on decenter and tilt.
- The gain barely grows from 2.5 to 0.3 arcsec for 22 DOF (B adds 2 constraints).
  v-modes: v20, v21 0.27-0.37 of their wavefront-only σ; v13, v15 0.73-0.97; the rest
  0.94-1.00.
- The two constrained combinations are the M2 against camera decenter (+ tilt)
  degeneracy: λ = 329, 246 (image-position χ² over wavefront χ², σ_B = 1 arcsec), i.e.
  a 1σ change in the corner wavefront moves the boresight about 16-18 arcsec. Mostly M2
  dx −612 µm against Cam dx +807 µm (and the y pair).
- **Corner donut positions (C)** with the affine term (mount shift, rotator, refraction
  scale and shear) free add nothing: σ ratio ≥ 0.93 even at σ_C = 0.03 arcsec. The
  hexapod image shifts are nearly affine over the field.

So the usable astrometric signal is the boresight pointing, and it constrains exactly
the decenter/tilt degeneracy. Next: 3b, the per-visit and visit-pair pointing residual
against the pointing predicted from the recovered state.

### 2026-12-22 — started

Study created.
