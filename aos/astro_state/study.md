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
  visit_dof: d14s-22_12@20261217
started: 2026-12-22
---

# `astro_state`

## Question

Do measured image-position terms (ΔZ2, ΔZ3) added to the Zernike deviations constrain the physical hexapod and mirror DOF better than the wavefront alone, so that the optical state and the astrometric pointing can be corrected together?

## Current answer

None yet.

## Log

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
