# Plan 3e: the rotator-dependent corner pattern in the 10/10 + pointing LUT

> **Status:** draft for Aaron's approval · **Last updated:** 2026-12-27 · **Kind:** plan

The corner wavefront sensors (CWFS) see a corner pattern that changes with camera rotator
angle: 0.138 µm rms over 60 corner terms, up to ±1 µm in Z5. It biases the 10/10 + pointing
LUT (`visit_pairs_lut v23post-cells-10_10pt-az`):
- an M2 dz / Cam dz trade of −194 / +185 µm from RotAng 0 to ±70 deg;
- an M2 rotator split on deck slide 36, M2 dx at El 40 deg about +320 vs −600 µm across
  rotator bands (v24: +15 vs −150).

From the study Log (2026-12-26):
- a hexapod state explains 0.35 of the pattern's chi2;
- a constant per corner in the Camera Coordinate System (CCS) explains 0.76, and that
  constant matches the corners' steady 0.2–0.4 µm astigmatism and coma;
- the Measured Intrinsic Wavefront (MIW) explains at most 0.19;
- the pattern is stable in time except May 2026.

Plan 1 adds the camera-fixed term to the fit. Plan 2 tests whether camera gravity is its
physical cause. OCS is the Observatory (telescope-fixed) Coordinate System.

## Plan 1: a camera-fixed corner term in the joint fit

### Model

Per visit, with θ the camera rotator angle (rotTelPos):

    z_OCS = −A x' + R(θ) c + noise,   pointing rows unchanged

- c is one CCS Zernike vector per corner, fitted once for the whole sample.
- R(θ) rotates CCS to OCS: `rubinwork.common.frames.ccs_to_ocs_zk`, which uses galsim's
  `zernikeRotMatrix`. A test checks it against the signs `pattern_frame.py` measured.
- c covers the spin pairs in the fit basis: (Z5, Z6), (Z7, Z8), (Z9, Z10), (Z14, Z15),
  (Z20, Z21), (Z27, Z28). That is 48 parameters (4 corners × 6 pairs × 2).
- Z4, Z11 and Z22 do not rotate. Their camera-fixed part cancels in every pair and cannot
  be told apart from a constant state, so it is not fitted.

### Estimating c

1. Eliminate each pair's state change with the joint estimator's residual operator
   I − H M. Here M is `JointRecovery.M` (wavefront and pointing rows, OGK weights) and
   H = [A; −Q]. What remains is the part of the pair difference no state change can make.
2. Fit c to that remainder by weighted least squares over all rotator and elevation pairs,
   with Huber weights per pair (IRLS).
3. The pointing rows are what separate c from a camera decenter that turns with the
   rotator. A turning camera-fixed coma moves no pointing; a rigid camera move does.

Then subtract R(θ)c from each visit's corner deviation and build the pairs as now.

### Variants

New entries in `visit_pairs_lut/variants.yaml`, all on 10/10 + pointing with the azimuth
terms removed:

| variant | c |
|---|---|
| `v23post-cells-10_10pt-az-ccs` | fitted as above, with pointing |
| `v23post-cells-10_10pt-az-ccs-nopt` | fitted without the pointing rows; a check on the degeneracy |
| `v23post-cells-10_10pt-az-ccs-med` | the per-corner median CCS deviation over the sample visits; the "steady offset is camera-fixed" hypothesis, with no fit |

### Code

- `rubinwork/joint_state.py`: `corner_ccs_basis(theta_deg)`, which returns the
  R(θ) block, and `fit_corner_ccs(pairs, ...)`, which returns c, its covariance and
  diagnostics. Tests in `rubinwork/tests/test_joint_state.py`: recover a planted c, and
  check the rotation signs.
- `rubinwork/products/visit_pairs_lut/builders/build.py`: a `corner_ccs:` block
  (`mode: fit | median`, `pointing: true | false`). The fitted c and its diagnostics go
  into the build config, as the azimuth coefficients do now.
- Study script `aos/astro_state/code/lut_ccs.py`. It runs `lut_22_14.py`'s deck figures for
  each new variant beside `10_10pt-az` and v24, and writes one PDF.

### Diagnostics and pass criteria

Report per variant:
1. c per corner, as amplitude per Zernike pair, against the steady CCS offsets
   (0.1–0.4 µm);
2. the condition number of the c normal matrix after state elimination, and c's
   correlation with the state;
3. the chi2 of `pattern_frame`'s rotator curves after subtracting R(θ)c;
4. the dz-trade even term, as in `dz_trade.py`;
5. the slide-36 M2 band split at El 40 deg;
6. the Cam dx/dy elevation-versus-rotator cell mismatch at El 70 deg;
7. the chi2/dof per cell kind.

Pass:
- |M2 dz| of the dz trade below 50 µm at ±70 deg (now 194 µm);
- M2 dx band split at El 40 deg within twice v24's (about 330 µm, against about 920 µm now);
- the Cam dx mismatch kept at or below 50 µm;
- c amplitudes of at most about 0.5 µm, the size of the steady offsets.

### Risk

In the curve fits the camera-fixed and state blocks traded against each other: amplitudes
reached 0.7–1.0 µm, larger than the steady offsets. If the fitted c does that again,
`-nopt` against `-ccs` shows whether pointing breaks the degeneracy, and `-ccs-med` is the
fallback.

Cost: each variant builds in about 1 min and the figures take a few minutes. No batch job.

## Plan 2: camera gravity against the corner pattern

The earlier `aos/miw_origin` work (`camera_gravity.md`) found that camera-lens gravity
flexure gives, across the field:
- astigmatism up to 0.09 µm at El 30 deg;
- coma of only 0.02–0.03 µm;
- mostly Z4 change from the rigid-body lens motions.

That is well below the 0.3–1 µm rotator curves here. So I expect it to fall short, but at
the corner radius (1.67 deg) and as a function of rotator angle it has not been tested.

### 2a. Elevation dependence (existing data, no model)

Refit `pattern_frame.py`'s rotator curves in elevation bins: 20–45, 45–60, 60–70 and
70–85 deg.
- A camera-fixed constant gives the same curves in every bin.
- The lateral gravity term scales as sin z (z the zenith angle), which falls by about a
  factor 2.7 from El 25 to El 75 deg.

Report the curve amplitude against sin z (Huber fit, Pearson r and Spearman rho), and the
fraction of the curves' chi2 each hypothesis leaves. This takes minutes and decides between
the two hypotheses on its own.

### 2b. The batoid camera-gravity model at the corners

- For band i, trace the four corner points (both half-chips, at their true OCS positions):
  - camera rotator angle −80 to +80 deg in 10 deg steps;
  - elevation 30, 45, 60 and 75 deg;
  - lens surface figure alone (`with_camera_gravity`), and with the rigid-body FEA lens
    and focal-plane motions (`{L1,L2,L3,F,FP}RB.fits.gz` in
    `/sdf/group/rubin/u/roodman/LSST/packages/batoid_rubin_data/fea_legacy`).
- Subtract the no-gravity design.
- Express the result as OCS corner Zernikes and form rotator curves, zero at 0 deg.
- Compare with the measured curves, and fit scale factors for the axial and lateral terms.
  Report the chi2 left and the cosine (dimensionless), alone and together with the 10-DOF
  state.
- Output: run `camera_gravity_corners`, one PDF: a description page, model against
  measured curves per corner for Z5–Z8, the elevation-scaling page from 2a, and a summary
  table.
- The rigid-body file sign and unit conventions are assumed, as `camera_gravity.md` notes.
  Both signs are run.

### Code location (needs Aaron's OK)

The model functions (`base_builder`, `rb_gravity_displacements`, `apply_rb_gravity`,
`gravity_telescope`) are in `aos/miw_origin/code/camera_gravity.py`, a different study's
code. A study may not import another study's code. Proposal:
- move them into a library, `rubinwork/camera_gravity.py`;
- change the three `miw_origin` scripts to import it, with no change in what they compute.

The 2b script is then `aos/astro_state/code/camera_gravity_corners.py`.

### Decision rule

- **2a flat in elevation:** the term is camera-fixed, likely a corner-sensor intrinsic
  that the FAM cannot see. Plan 1's c is the right model, and it is a candidate for a
  corner camera-fixed intrinsic.
- **2a scales with sin z, and 2b matches the shape within about a factor 2:** the gravity
  model replaces the empirical c. It enters the LUT fit as a model term with an
  elevation and rotator dependence.
- **Mixed:** fit both, and report how the curves' chi2 splits between them.

## Order

2a first, since it takes minutes and may settle the question. Then Plan 1's three
variants. 2b runs after the library move is approved; it can overlap with Plan 1.
