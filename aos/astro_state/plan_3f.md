# Plan 3f: pointing in the MIW state fit

> Status: approved 2026-12-31. Stage A done 2026-12-31 and failed its pass test (see the study Log); Stage B not started.

## Why

The full-field FAM test (`fam_frame.py`, run `20261231_fam_frame`) finds a camera-fixed,
field-constant coma C = (0.24, 0.04) ± 0.03 µm (Z7, Z8 CCS) over the 25 FAM rotator blocks.
The MIW cannot keep it: each visit's fitted state turns constant coma into M2 or camera
decenters. A decenter also moves the image; a camera-fixed coma does not. Pointing in the
per-visit state fit should pin the decenters and leave the coma for the CCS term.

## Data

- **Pointing:** the in-focus member of each FAM triplet (the extra-focal FAM visit's
  seq_num + 1, an `acq` image) has a RubinTV pointing offset in value_added for 298 of the
  301 d14s FAM visits; block 17 (3 visits, 20260324) has none. Block medians span −12.5 to
  +3.3 arcsec in elevation and −13.9 to +4.5 arcsec in cross-elevation; within-block
  scatter is 0.1–0.4 arcsec. No collimation offset: these nights precede the MTAOS Trim
  pointing correction (2026-05-21), so Δp^coll = 0.
- **Trim:** take it from the in-focus member. The extra-focal exposure's value_added Trim
  carries the +1500 µm Cam dz defocus offset (`fam_frame.py` fixed in `20d7cb02`; the
  result did not change).
- **Pointing sensitivity:** Q from the Noll 2, 3 rows of `fitted_smatrix sparse_with22_astro`
  (`rubinwork.joint_state.pointing_matrix`), the same as the 10/10 + pointing LUT.

## Two things the model must carry

1. **A pointing datum.** The pointing offset is absolute and includes the pointing-model
   residual, which depends on azimuth and elevation and so differs between blocks. Proposed:
   a free offset per night (5 nights, 10 parameters), or per block with the state's pointing
   then entering only within a night. Elevation is 69.7–70.3 deg throughout, so the
   elevation part of the residual is common.
2. **A camera-fixed pointing term.** An optic decentered from the rotator axis gives both
   the constant coma and an image shift that turns with the rotator. Without a rotating
   pointing term (2 parameters, the pointing analogue of C), the fit would push that shift
   into telescope decenters and bring the coma back into the state. This is the same term
   as M2-split option (a), the rotator-dependent pointing term.

## Stage A: prototype in this study (no package change, under an hour)

`aos/astro_state/code/fam_pointing.py`:

1. Per visit, the full-field DZ (from the d14s build's `dz_fits.parquet`) and the in-focus
   pointing.
2. Joint fit over all visits: per-visit state (50/34 and 22/12, with and without pointing)
   + telescope-fixed O + camera-fixed C + per-night pointing datum + camera-fixed pointing
   term.
3. Report C(k1, Z7/Z8) and C(k2,k3, Z5/Z6) with errors in each configuration, against the
   no-state value C = (0.24, 0.04) µm, and the recovered camera-fixed pointing term
   [arcsec].
4. Simulation check: plant C and a camera-fixed pointing shift into synthetic visits built
   from the fitted states, and confirm both are recovered with and without pointing.

**Pass:** with pointing, C(k1, Z7/Z8) recovers the no-state value within its error; without
pointing it collapses toward zero.

## Stage B: only if A passes

1. `ts_intrinsic_wavefront` state recovery: optional pointing rows (−Q B / σ_b, as in
   `rubinwork.joint_state`), a per-night datum and the camera-fixed pointing term; the split
   allows a CCS term in every Zernike.
2. The FAM visits table needs the in-focus pointing: add it as a sidecar the build reads, so
   the 13 GB `fam_tables` donut tables are not rebuilt.
3. New `miw` variants: d14s 50/34 + pointing and 22/12 + pointing, both with the 5-bin and
   9-bin splits and `split_js` over all Zernikes. Batch builds, each submission shown to
   Aaron first.

## Not doing

- One state shared across rotator angles: each angle is a separate block at a separate time
  (Aaron, 2026-12-31).
- Tying the bending modes to the Trim: the full-field camera-fixed astigmatism is
  (−0.011, −0.034) ± 0.034 µm, so there is nothing for it to protect.
