# Step 3c plan: the optical state from the wavefront and the pointing together

> **Status:** draft for Aaron's review · **Last updated:** 2026-12-23 · **Kind:** plan

Steps 3a and 3b are in the study Log. This plan is the joint fit: each visit's optical
state recovered from the corner wavefront sensors (CWFS) and the telescope pointing
together. The pointing comes from RubinTV's plate solve of the central CCD; the CWFS
offsets can replace it later.

## The idea

The corner wavefront sees the camera and M2 hexapods poorly in two combinations: M2
decentered one way and the camera the other (with matching tilts) leave the corner
Zernikes almost unchanged. Those same two combinations move the image on the sky. A
1σ change in the corner wavefront along them moves the boresight by 16-18 arcsec
(step 3a). The pointing is measured to about 2 arcsec per visit, so it pins down
exactly what the wavefront cannot.

Step 3b found that the measured pointing follows the commanded Trim and not the state
recovered from the wavefront (dev). The part of dev that would move the pointing is not
real hexapod motion. It is wavefront error from elsewhere (mirror figure, CWFS bias,
intrinsic error) that the wavefront-only fit puts into the hexapods. The joint fit
stops that: a hexapod move it reports must also show in the pointing.

## Measurements per visit

1. **Wavefront:** the 4 corner Zernike deviations, rotated to OCS (the optical
   coordinate system), as the current `visit_dof` recovery uses. Weights from
   `cwfs_covariance` d14s-T614 (d2, OCS), its negative eigenvalues raised as in step 3a.
2. **Pointing:** the RubinTV central-CCD offset r (raw minus plate-solved, cross-elevation
   and elevation, arcsec), from `value_added` `pointing`. Corrected to a hexapod-only
   residual in three steps:
   - add back the applied collimation offset (`colloffset` group), which MTPtg added to
     the pointing;
   - subtract the TPOINT model, refit per epoch on the corrected r (`rubinwork.tpoint`,
     with the rotator terms). TPOINT absorbs the smooth (elevation, rotator) part of the
     gravity sag, so what is left is the visit-to-visit part;
   - subtract the boresight shift of the commanded Trim, P(Trim). Step 3b found the
     pointing follows it with coefficient 0.96-1.04, dimensionless.

   What is left, d, is the boresight shift of the hexapod state relative to the commanded
   one, plus mount noise. If the recovered dev were physical, d = −P(dev).
3. **Noise:** σ_B = 2 arcsec per axis per visit, the per-visit scatter after TPOINT and
   the model in step 3b (1.8-2.1 arcsec). Visit pairs reach 0.5-0.95 arcsec but need
   the pair formulation (decision 3).

P is the pointing response of each degree of freedom (DOF), from the `*_astro` Noll 2
and 3 rows of `fitted_smatrix sparse_with22_astro` at the field centre; it matches the
deployed MTAOS matrix to 0.3-0.7 %.

## The fit

The current recovery solves, per visit, a weighted least-squares fit of the corner
Zernikes to the sensitivity matrix in a truncated mode basis (22 DOF, 12 v-modes, via
`StateEstimator`). The joint fit adds two rows to that system:

- rows: the corner Zernikes (weights from the covariance) and d (weight 1/σ_B);
- columns: the same DOF basis;
- solved with the same `StateEstimator` machinery (an extra block in its matrices, not
  a separate solver).

Outputs per visit: the joint state, its covariance, the wavefront χ²/dof and the
pointing residual. A first version is a study script in `aos/astro_state`. If it works,
it becomes a `visit_dof` variant (for example `d14sx-22_12_astro`).

## Data

- Epochs B (20260601-20260714) and C (20261026-20261219; `visit_dof d14sx-22_12` now
  reaches 20261219), one TPOINT model in force (2026-02-17).
- Visits with both a corner wavefront fit and a RubinTV plate solve; the new nights have
  both for 97 % of visits (6,302 of 6,490).
- Cuts as in step 3b: no collOffset or Trim change during the exposure; recovery residual
  below the current cut.

## Tests

1. **Simulation.** Inject known states through the sensitivity matrix with the measured
   noise (covariance, σ_B). The recovered errors should match the step 3a Fisher
   numbers: M2 and camera decenter and tilt errors 0.14-0.24 of the wavefront-only ones.
2. **Real data, joint against wavefront-only.** How much the M2 and camera decenter and
   tilt change, and how much the wavefront χ²/dof grows (the price of the constraint).
   If it grows a lot, the forbidden signal is real wavefront error with nowhere to go
   (decision 4).
3. **Trim steps as truth.** On Trim ladders and the giant-donut Trim steps the commanded
   move is known; the joint state should follow it on both hexapods.
4. **Stability.** Over visits less than 5 min apart the joint state should scatter less
   than the wavefront-only one in the two combinations.
5. **Consistency with the CWFS offsets.** On 20261110 and 20261126-20261219 the CWFS
   sensor-mean offset, less a fixed 0.71 arcsec camera-frame offset, equals RubinTV to
   0.11-0.12 arcsec nMAD with slope 1.000-1.001 (study `wfs/cwfs_wcs_offsets`). It can
   stand in for RubinTV later, and the joint fit can be rerun with it as a check.

## What it feeds

- The LUT rebuild (step 4): the gravity and thermal hexapod LUT from the joint state, not
  the wavefront-only state, so the M2-camera degeneracy no longer leaks into it.
- The pointing model (step 5): with the joint state, P(state) can go into the pointing
  model as an explicit term instead of being absorbed by TPOINT.

## Decisions for Aaron

1. **Mode basis.** Keep 22 DOF / 12 modes and let the pointing rows constrain those, or
   add the two v-modes the pointing sees best (v20, v21; step 3a) to make 14. The second
   recovers more but changes the basis the closed loop uses.
2. **TPOINT handling.** Refit TPOINT once per epoch before the per-visit fit (simple,
   proposed), or fit the TPOINT terms and the states together (exact but much bigger).
3. **Per visit or pairs.** Per visit with σ_B = 2 arcsec (proposed first), or visit
   pairs, which cancel the slow mount and TPOINT error and reach 0.5-0.95 arcsec but
   only constrain changes of state.
4. **Where the forbidden signal goes.** Leave it as wavefront residual (proposed first),
   or give it somewhere to go (more bending modes, or a static per-corner bias fitted
   over many visits).
5. **Robustness.** The pointing rows enter as plain weighted least squares inside
   `StateEstimator`; outliers (bad plate solves) cut beforehand at 5σ_B, or a Huber
   reweighting of the two rows. Which robust method?
