# Step 3b plan: the recovered optical state against measured pointing

> **Status:** approved 2026-12-23; tests 1-3 run (study Log 2026-12-23) · **Last updated:** 2026-12-23 · **Kind:** plan

Step 3a (study Log) showed the boresight pointing constrains the two M2-against-camera
decenter/tilt combinations the CWFS wavefront hardly sees. Step 3b asks whether the
measured pointing agrees with the hexapod state recovered from the wavefront, and how
much of that state is physical motion.

## What the pointing residual contains

`value_added` `pointing` (from RubinTV): r = encoder-derived − plate-solved, at the raw
WCS reference pixel of R22_S11 (the field centre), in cross-elevation and elevation,
arcsec. "Encoder-derived" is the TPOINT model in force (the 2026-02-17 fit) plus the
MTAOS collOffset, which is P(Trim): the deployed `pointing_correction_matrix` applied to
the Trim only, not the LUT and not the recovered state.

Write P(x) for the boresight shift of a hexapod DOF vector x (10 DOF; bending modes move
the pointing by under 0.05 arcsec). The image moves with the physical hexapod position
relative to the design, x_phys = LUT + Trim + u, where u is gravity and thermal sag. The
wavefront sees x_phys plus x_other, any non-hexapod wavefront error (mirror figure, CWFS
bias, intrinsic) that projects onto the hexapod DOF. With ideal DOF = LUT + Trim + R(Dev)
(`smatrix/docs/smatrix_ofc_sign.md`), dev = R(Dev) = −(x_phys + x_other). So:

    r = TP(az, el) + collOffset(Trim) − s·P(LUT + Trim + u) + mount noise

and in terms of what we measure, with free coefficients:

    r = TP(az, el) [+ R(rot)] + a·P(Trim) + c·P(dev) + ε

| hypothesis | meaning | a (collOffset on: B, C) | a (no collOffset: A2) | c |
|---|---|---|---|---|
| H1 | dev is physical (x_other = 0) | 1 | 0 | s |
| H2 | dev is not physical (u smooth, absorbed by TP) | 1 − s | −s | 0 |
| mixed | physical fraction f | 1 − (1 − f)·s | −(1 − f)·s | f·s |

s is the sign and scale of P on the sky. It is fixed by the deployed matrix, which
`lut_astrometry` and the `*_astro` rows reproduce to 0.1%. The A2 sign test in
`astrometry/pointing_residuals` regressed r on P(Trim) alone and got slopes 0.79
(cross-elevation) and 0.92 (elevation), dimensionless. If s = 1, that already points to
f ≈ 0.2 and 0.1, mostly not physical. The joint fit tests this.

## Evidence before any fit

Over epochs B and C (visit_dof d14s-22_12, deployed matrix):

- P(dev) scatters by 14.2 arcsec nMAD (cross-elevation) and 10.0 (elevation), 80% of it
  from the camera hexapod.
- Over consecutive visits less than 5 min apart, ΔP(dev) is 4.1 and 3.7 arcsec nMAD
  (n = 22,012). Per visit, the noise in P(dev) is about 2.8 arcsec.
- The measured residual is 5.4 and 7.0 arcsec nMAD before any refit, and 2.3-3.3 after a
  TPOINT refit.

Under H1 the residual would carry the 10-14 arcsec of P(dev) not absorbed by TPOINT. It
does not look like it does, so I expect mostly H2. This matters downstream:

- Under H2, v24 adds a 20-50 arcsec rotator-dependent pointing change, which the TPOINT
  rotator terms of `lut_v24_pointing` must absorb.
- Under H1, v24 removes an existing pointing error, and adding those terms would
  double-correct.

## Data

- **Epochs** (one TPOINT model in force, 2026-02-17; LUT v23 throughout, to verify):
  - A2, 20260420-20260520: no collOffset, large Trim excursions; best lever arm for a.
  - B, 20260601-20260714: collOffset on.
  - C, 20261026-20261114: collOffset on; visit_dof ends at 20261114.
  - Excluded: the 2026-06-11 IA/IE window; nights with no RubinTV offsets.
- **Per visit**, joined on `visit_id`:
  - r from `value_added` (latest snapshot): `pointing_dxel_arcsec`, `pointing_del_arcsec`.
  - dev and Trim (10 hexapod DOF) from `visit_dof d14s-22_12@20261217`.
  - Az, El, Rot (ConsDB).
  - The applied LUT from EFD `MTHexapod.logevent_compensationOffset`, as of exposure start.
  - The applied collOffset from EFD `MTPtg.command_collOffset`, as of exposure start.
  - Every EFD time converted TAI → UTC before the as-of join.
- **Cuts:** plate solve present; recovery residual (`resid_rms_um`) below a cut; drop
  exposures where collOffset or Trim changed during the exposure.
- **P:** the `*_astro` Noll 2, 3 rows of `sparse_with22_astro@20261222b`, evaluated at the
  field centre (not the k = 1 field mean), in (cross-el, el) arcsec. Check these against
  the deployed matrix on all 10 hexapod columns before use.

## Tests

1. **Maps (A).** Per epoch, refit TPOINT (az, el terms only; no rotator terms) and bin
   the residual in (El, Rot). Compare it with two predicted maps:
   - H1: s·P(median dev in the bin);
   - H2: the rotator-dependent part of −s·P(LUT v23).

   Binned medians beat down the per-visit noise. This gives the first answer.
2. **Per visit (B).** Joint Huber fit per axis and per epoch: TP(az, el) + a·P(Trim) +
   c·P(dev), with and without rotator terms R(rot). Rotator terms can absorb the
   rotator-dependent part of the H1/H2 difference, so report both versions.
   - Split P(dev) into its M2 and camera parts, since that split is what the wavefront
     confuses.
   - dev is noisy (about 2.8 arcsec per visit in pointing), which pulls c toward 0.
     Correct for this with an instrumental-variable fit: the neighbouring visit's dev is
     the instrument. Report the attenuation it removes.
   - Report a, c and f with errors, and Pearson r and Spearman rho of r against the
     prediction, with n.
3. **Visit pairs (C).** Consecutive visits on one night: Δr against a·ΔP(Trim) + c·ΔP(dev)
   (+ ΔLUT term). Mount terms mostly cancel.
   - **Rotator pairs** (ΔRot 2-15 deg, ΔEl < 5 deg, ≤ 5 min, the `aos/rotator_pairs`
     selection): the cleanest H1/H2 test. TPOINT predicts no change; H2 predicts
     −s·ΔP(LUT); H1 predicts s·ΔP(dev). Add a 2-parameter nuisance for a rotation centre
     offset from the reference pixel.
   - **Trim-change pairs** (a closed-loop Tweak between the visits, small slew): give a.
   - **Quiet pairs** (no Trim change, small slew): σ_pair, the pair noise used in 3a and
     3c.
4. **Decision.** Get f per hexapod and axis.
   - f near 1: dev is physical, and the pointing confirms the state.
   - f near 0: the hexapod part of dev is mostly x_other. That is the case for 3c: the
     joint state + pointing fit separates physical motion from the wavefront-equivalent
     part.
   - Either way, the result decides how v24 and the TPOINT update in `lut_v24_pointing`
     must be combined.

## Decisions for Aaron

1. Epochs A2, B, C as above, with C ending 20261114 where visit_dof ends. Or extend
   visit_dof to 20261217 first, which needs `cwfs_science` to cover those nights.
2. The TPOINT term functions live in `astrometry/pointing_residuals/code/tpoint_fit.py`.
   A study may not import another's code, so either move them into a `rubinwork` library
   (a small change in the astrometry topic) or reimplement them here.
3. The robust method: Huber per axis, plus the instrumental-variable fit for the
   attenuation from noise in dev.
4. The per-visit LUT from EFD `compensationOffset`, not from evaluating the v23 yaml.
