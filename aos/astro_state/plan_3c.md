# Step 3c plan: the optical state from the wavefront and the pointing together

> **Status:** decisions made 2026-12-24; datum corrected, 22/14 proposed; equations in plan_3c_equations.md · **Last updated:** 2026-12-24 · **Kind:** plan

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
   and elevation, arcsec), from `value_added` `pointing`, taken against the TPOINT model in
   force (the 2026-02-17 fit), **not refit** (decision 2). Corrected to a hexapod-only
   residual:
   - add back the applied collimation offset (`colloffset` group), which MTPtg added to
     the pointing;
   - subtract one zero point per epoch.

   What is left, d, is the pointing of the total hexapod state x = LUT + Trim + u, the same
   state the wavefront measures, plus mount noise and the smooth TPOINT error. The first
   pass also subtracted the Trim's pointing, which was wrong; see
   [plan_3c_equations.md](plan_3c_equations.md).
3. **Noise:** σ_B per axis per visit. Against the model in force the residual is 5.4
   (cross-elevation) and 7.0 (elevation) arcsec nMAD (step 3b), against 1.8-2.1 arcsec
   after a refit; the difference is smooth TPOINT error that the states will absorb (see
   "The pointing model" below). Start with σ_B = 2 arcsec and compare with 5 arcsec.

## The pointing model

The two DOF combinations the pointing constrains are the ones that move the boresight. A
smooth (elevation, rotator) function of them is indistinguishable from TPOINT terms such
as tube flexure (TF) or the rotator terms. So the states and the pointing model are not
separable: any TPOINT refit before the state fit makes the states matched to that model.

The order is therefore:

1. **Per-visit states against the model in force** (this step). They carry the smooth
   TPOINT error as a smooth error in the two combinations.
2. **Revised LUT from visit pairs** (next step). A pair's difference cancels anything
   constant over minutes: the mount zero point and slow drifts. What is left of the TPOINT
   error is its change between the pair's two elevations and rotator angles.
3. **LUT and pointing model adjusted together, once, at the end.** The free parameters are
   the TPOINT terms and the LUT's dependence on (elevation, rotator) in the two
   combinations, fitted to the pointing and the corner wavefront together. The split
   between them is set by the wavefront, which sees the LUT but not the mount, plus any
   prior we choose (for example that tube flexure stays near its 2026-02-17 value, or the
   hexapod sag from the laser tracker).

"Jointly with the states", the option I had listed, meant one global fit with each visit's
DOF and one epoch's TPOINT coefficients as unknowns together. It is step 3 done per
visit, which is bigger and adds nothing to step 3 done on the LUT, so it is dropped.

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

- The LUT rebuild (step 4): from visit pairs of the joint states, not the wavefront-only
  states, so the M2-camera degeneracy no longer leaks into it.
- The final step (5): the LUT and the TPOINT model adjusted together, as in "The pointing
  model".

## Decisions (Aaron, 2026-12-24)

1. **Mode basis:** both 22 DOF / 12 modes and 22 DOF / 12 modes plus v20 and v21. The
   analysis in `plan_3c_equations.md` shows the pointing-without-wavefront pair is v13, v14,
   not v20, v21; proposed: replace "+2" by 22/14.
2. **TPOINT:** not refit before the state fit; LUT and pointing model are adjusted
   together at the end (see "The pointing model"). Pending Aaron's confirmation.
3. **Per visit first:** the per-visit DOF here; visit pairs in the next step, for the
   revised LUT.
4. **The wavefront signal the hexapods may no longer take:** see "What the pointing takes
   away" below; open.
5. **Outliers:** pointing rows more than 5σ_B from the joint prediction are cut, then the
   visit is refit.

## What the pointing takes away

With the pointing rows in, the fit can no longer explain part of the corner wavefront with
M2-against-camera decenter and tilt. That part is a corner Zernike pattern with a definite
shape (the response of the two combinations). It can be one of:

- **a static error in the reference wavefront** the corner Zernikes are measured against.
  The corner recovery subtracts the DM-55048 Batoid intrinsic (v1.0), not the measured
  intrinsic (MIW), so a static mismatch of the real intrinsic at the corners lands here.
  The MIW, built from FAM with wavefront-only states, may itself hold part of this
  pattern;
- **a real optical change outside the DOF set**, which varies with elevation, rotator or
  temperature;
- **a CWFS measurement bias**, such as the unexplained intra/extra Z11 split.

The test is the wavefront residual along that pattern, visit by visit, from the joint fit:

- constant over visits: a static reference error. The fix is a measured corner intrinsic,
  and the MIW rebuilt with the astrometry in, using the in-focus leg of each FAM triplet,
  which has a RubinTV plate solve;
- varying with (elevation, rotator): real optics outside the DOF set;
- varying with band or sensor side: a CWFS bias.
