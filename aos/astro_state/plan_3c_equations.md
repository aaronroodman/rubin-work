# Step 3c equations: the optical state from the corner wavefront and the pointing

> **Status:** draft for Aaron's review · **Last updated:** 2026-12-24 · **Kind:** derivation

The equations behind [plan_3c.md](plan_3c.md), with one name per input. The numbers in
"Pointing without wavefront" are from `code/pointing_modes.py`, run
`20261224_pointing_modes`.

## Inputs

| symbol | quantity | source | units |
|---|---|---|---|
| **t** | Trim, the 22 DOF (MTAOS `aggregatedDoF`, as of exposure start) | `value_added` `dof0..49` | µm, deg |
| **ℓ** | applied LUT, the 10 hexapod DOF | `value_added` `lut_dof0..9` (EFD) | µm, deg |
| **z** | CWFS corner deviation: measured minus intrinsic (DM-55048 v1.0), OCS, 4 corners × 15 Noll terms (4-11, 14, 15, 20-22, 27, 28) = 60 values | `cwfs_science d14-sparse_ext20261219` (raft mean of the two half-chip medians) | µm of wavefront |
| **p** = (p_x, p_e) | pointing offset, encoder-derived minus plate-solved, RubinTV central CCD; cross-elevation, elevation | `value_added` `pointing_dxel_arcsec`, `pointing_del_arcsec` | arcsec |
| **c** = (c_a, c_e) | MTAOS collimation offset in force at exposure start (CA, CE); 0 before 2026-05-21 | `value_added` `colloff_ca_arcsec`, `colloff_ce_arcsec` | arcsec |
| **p0_e** | pointing-model (TPOINT) zero point of epoch e | fitted: median of d over the epoch | arcsec |

Epochs: B 20260601-20260714 and C 20261026-20261219, one TPOINT model in force
(2026-02-17), collimation offset on.

## Conversions

- **Noll 2, 3 and image position.** A Noll 2 (3) wavefront of 1 µm moves the image by
  γ = −4.2076 µm (batoid sign), and 50 µm of image is 1 arcsec, so 1 arcsec is 11.88 µm of
  Noll 2 (3).
- **Pointing of a state.** P x = K Z₂₃(0) x, where Z₂₃(0) is the Noll 2, 3 wavefront of the
  DOF at the field centre (the RubinTV reference pixel) and K = diag(−γ, +γ)/50 =
  diag(+0.0842, −0.0842) arcsec per µm. P is 2 × 22; bending modes contribute under
  0.05 arcsec. It equals the step 3b matrix (the deployed MTAOS matrix to 0.3-0.7 %) to
  1.7e-16.
- **Collimation offset.** MTPtg applies c as +CA and +IE, which adds −Q_c c to p, with
  Q_c c = (c_a, −c_e). So p + Q_c c is the pointing without it.

## State and model

x ∈ ℝ²² is the physical state of the 22 DOF relative to the zero-wavefront state, the one
whose corner wavefront equals the intrinsic:

    x = ℓ + t + u        (u: gravity, thermal and any other departure)

The two measurements:

    z = S x + z_o + n_z                          (1)
    p + Q_c c = T(az, el, rot) + P x + n_p       (2)

- S (60 × 22) is the corner sensitivity, true sign (the stored matrix is −S).
- z_o is corner wavefront the 22 DOF do not make: intrinsic error, CWFS bias, other optics.
- T is the error of the TPOINT model in force; per epoch it is taken as the constant p0_e,
  not refit (decision 2).
- n_z, n_p are measurement noise: σ_z = 0.050 µm per corner row (rms of the `cwfs_covariance`
  d14s-T614 d2 OCS diagonal), σ_B = 2 or 5 arcsec per axis.

The pointing datum is

    d = p + Q_c c − p0_e = P x + n_p (+ the smooth part of T)        (3)

The `visit_dof` recovery returns dev = R(Dev) = −x̂ from (1) alone.

**Correction to the first pass.** The runs of 2026-12-24 used d − P t, subtracting the
Trim's pointing. That treats x as the departure from the commanded state, but (1) measures
the total state x, Trim included. With (3), a Trim step δ gives Δz = S δ, Δd = P δ and
Δx̂ = δ.

## Basis and estimator

Normalized DOF x = W x_n, with W = diag(w), the estimator's normalization weights. The
estimator's v-modes are x = W Vhᵀ v. A scheme keeps n modes: x = W B a, with B (22 × n) the
first n columns of the corner recovery basis (`aos_state.corner_recovery_basis`, the SVD of
S W), or for "+2" those 12 plus two columns of Vhᵀ.

Per visit, minimize

    χ²(a) = |z − G a|² / σ_z² + |d − H a|² / σ_B²,    G = S W B,  H = P W B        (4)

    â = (GᵀG/σ_z² + HᵀH/σ_B²)⁻¹ (Gᵀz/σ_z² + Hᵀd/σ_B²),    x̂ = W B â

Outputs: x̂; the wavefront residual r_z = z − S x̂ (rms over the 60 rows); the pointing
residual r_p = d − P x̂. With σ_B → ∞, (4) is the wavefront-only recovery
(`aos_state.recover_optical_state`); the code reproduces `visit_dof d14sx-22_12` to
7e-12 (µm, deg). Visits with |d − median_e(d)| > 5 nMAD on either axis (25 arcsec) keep the
wavefront rows only.

## Pointing without wavefront

Your expectation: the 8 hexapod decenters and tilts (M2 dx, dy, rx, ry; camera dx, dy, rx,
ry) can make any pointing offset while leaving the wavefront nearly unchanged. Test: the
smallest corner wavefront change that moves the pointing by 1 arcsec, in each subspace.

| subspace | wavefront rms per arcsec [µm] | χ² per arcsec², σ_z = 0.05 µm | DOF that do it, per arcsec (cross-el) |
|---|---|---|---|
| 8 decenters and tilts | 2.6e-4 | 0.0017 | M2 dx +47.6 µm, Cam dx −47.7 µm, M2 ry −4.3e-4 deg, Cam ry +1.0e-4 deg |
| all 22 DOF | 7.7e-5 | 0.00014 | M2 dx +38.6 µm and bending |
| 22/12, kept modes | 3.4e-3 | 0.27 | Cam dx −47.4 µm, M2 dx −8.6 µm |
| 22/12 + v20, v21 | 1.5e-4 | 0.0005 | M2 dx +35.1 µm, Cam dx −50.3 µm, M2 ry −3.1e-4 deg, M1M3 B6 |

Elevation is the same with dy and rx.

- **The expectation is right for the 8 DOF.** The corner wavefront over the 8 DOF has
  singular values 15.8, 15.8, 9.4, 9.4, 3.3, 3.3, 0.108, 0.108 µm per normalized DOF unit.
  The last pair (M2 dx −0.75, M2 ry +0.54, Cam dx +0.37 in normalized units) moves the
  pointing 52.6 arcsec per unit: 487 arcsec per µm of wavefront, against 6-36 for the
  others. One arcsec costs 48 µm of equal and opposite M2 and camera decenter and
  2.6e-4 µm of wavefront.
- **That pair is v13, v14.** v13 and v14 are 96-97 % in the 8 DOF, move the corner wavefront
  0.019 µm rms and the pointing 54 arcsec per unit v. 22/12 drops them. Within the 12 kept
  modes the cheapest arcsec costs 13 times more wavefront rms (160 times the χ²).
- **The 8 DOF are spread over v2-v5, v8, v9 and v13, v14**, not only v2-v5. M2 dx and dy have
  56 % of their squared norm in v13-v22, mostly v13 and v14; camera dx and dy 14 %; the four
  tilts 0.4-30 %.
- **What 22/12 gets wrong.** v2-v5, v8 and v9 move the pointing 94-129 arcsec per unit v and
  are well measured (0.44-2.0 µm rms per unit v). The wavefront-only 22/12 state puts
  13.9, 10.3 arcsec nMAD of pointing through them, which the pointing does not show. Removing
  it inside the 12 modes changes the wavefront; the free direction, v13 and v14, is outside.
- **v20 and v21 are the wrong pair.** Only 3 % of their squared norm is in the 8 DOF; they
  move the pointing 11-12 arcsec per unit v at 0.002 µm. They fit the pointing (via M1M3 B6, B7 and the hexapods) but are not the
  combination your expectation names. That is 22/14, keeping v1-v14.

## Tests

- **Trim ladders** (in-focus FAM legs, `d14s-fam_infocus` corners and their RubinTV plate
  solves): between steps, Δx̂ should equal the commanded δ on the stepped DOF and 0 on the
  others. S and P were fitted from the same ladders, so this tests the joint fit's
  separation of the DOF, not the matrices.
- **Pairs** (next step, the revised LUT): Δd and Δz between visits minutes apart cancel p0_e
  and the slow part of T.

## Figures

`20261224_pointing_modes/pointing_modes.pdf`, Noll 2 and 3 included: (a) DOF vs v-modes;
(b) double Zernike (field k = 1-6, pupil j ≥ 2) vs v-modes; (c) double Zernike vs DOF;
(b′), (c′) the corner Zernikes in place of the double Zernikes. Noll 2, 3 rows have their
own panel and scale.
