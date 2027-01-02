---
study: astro_state
topic: aos
status: active
question: Do measured image-position terms (ΔZ2, ΔZ3) added to the Zernike deviations constrain the physical hexapod and mirror DOF better than the wavefront alone, so that the optical state and the astrometric pointing can be corrected together?
answer: ''
uses:
  cwfs_covariance: d14s-T614@20261206
  cwfs_science: d14-sparse_ext20261219@20261223
  fitted_smatrix: sparse_with22@20261114, sparse_with22_astro@20261222b
  ogk_covariance: d14s-T614@20261209
  rubintv_metadata: lsstcam@live
  smatrix_ladders: d14s@20261206
  value_added: v1@snapshots/20261223
  visit_dof: d14s-22_12@20261217, d14sx-22_12@20261223
  visit_pairs_lut: v23post-cells-10_10pt-az@20261225, v23post-cells-22_14pt-az@20261225, v23post-cells-22_14pt@20261225, v23post-cells-extrap140@20261217
started: 2026-12-22
---

# `astro_state`

## Question

Do measured image-position terms (ΔZ2, ΔZ3) added to the Zernike deviations constrain the physical hexapod and mirror DOF better than the wavefront alone, so that the optical state and the astrometric pointing can be corrected together?

## Current answer

None yet.

## Log

### 2027-01-02 — plan 3h: extra-focal Z11 throughout; drop mode 8

Plan 3h (approved 2027-01-01, with batch pre-approval): Z11 from the extra-focal donut in the FAM tables, the MIW and the corners, then the mode-8 decision. Code: `refit_build --extra-only-noll` (`b28e9c7f`; the d14-sparse donut table already carries the per-side Zernikes, so no Butler read), `visit_pairs_lut` `corner_z11` (`2251eca4`), `z11x_check.py` (`a5fe21e1`), `lut_no8.py` (`a66a61ba`). Batch chain `aos/run_z11x_miw.sbatch`, jobs 51921373–75, all completed (40, 42, 33 min). New builds, current @20270102: `fam_tables d14-sparse-z11x`, `miw d14sx-A_50_34_i_fsm_sparse_with22` and `_5rot`, `visit_pairs_lut v23post-cells-10_10pt-az-z11x` and `-z11x-no8`. Runs `20270102_z11x_check`, `20270102_lut_no8`.

- **FAM per side** (3,537 visits, before the rebuild): Z11 intra +0.122, extra −0.050, split +0.169 µm (nMAD 0.035); within night the intra side falls 0.044 and the extra 0.012 µm per arcsec of mean blur, as at the corners.
- **FAM tables:** DZ(k1, Z11) moves from +0.039 to −0.050 µm (3,457 visits). Within night it depends little on common blur (−0.013 µm per arcsec) and more on the intra − extra blur difference (−0.081 µm per arcsec).
- **MIW:** the Z11 map barely changes (new − old median −0.0027 µm, nMAD 0.0018). The per-visit 50/34 FAM states lose mode 8: median +465 → +185 µm of M2 dz (nMAD 206 → 185). The paired intra-side Z11 had been absorbed as mode 8 in the state, not in the MIW.
- **Corners, science visits (46,056):** the corner-mean Z11 deviation goes from +0.070 µm (side mean − Batoid) to +0.005 µm (SW0 − Batoid − m; m = d14sx MIW − i-band Batoid, −0.020 to +0.001 µm); per corner −0.014 to +0.025 µm. Its blur slope falls from −0.0331 to −0.0065 µm per arcsec; elevation (+0.0017 per 10 deg) and rotator (+0.0013 per 10 deg) stay negligible.
- **LUT:** with extra-focal Z11 and all 10 modes the dz fight stays (rotator pairs −201/+192, elevation pairs −228/+208 µm; mode-8 pair nMAD 51 µm). In the same pairs the corner Z11 itself hardly changes: even rotator term +0.0023 ± 0.0012 µm (about 10 µm of mode 8), elevation −0.0028 ± 0.0001 µm per 10 deg. With mode 8 dropped the extra-Z11 LUT equals the no-8 one (fight +1/+1 and −3/−3 µm; dz scatter 3.3/4.8 µm).

Decision (plan 3h rule): mode 8 in the pairs does not follow any Z11 change, so drop it. Extra-focal Z11 fixes the Z11 level and its seeing dependence in the state and the MIW, and the LUT without mode 8 is unchanged by it.

### 2027-01-01 — Z11 against elevation: corners flat, FAM falls

Does the spherical (Z11) deviation vary with elevation, and is any left after the MIW (Aaron)? `z11_elevation.py`, commit `f2967d96`, run `20270101_z11_elevation`. Science visits 20260420–20261219 (cwfs_science `d14-sparse_ext20261219`, 46,579 visits), Z11 relative to Batoid, OCS, µm.

- **Corners: flat with elevation.** 4-corner mean of SW0 and SW1: median +0.068, nMAD 0.063; binned medians +0.059 to +0.073 from El 28 to 82 deg; Huber slope +0.0024 ± 0.0003 per 10 deg (Pearson r +0.029), within night +0.0001 ± 0.0002; elevation pairs (94,330, median |Δel| 4.8 deg) −0.0019 ± 0.0001 per 10 deg.
- **The corner Z11 is the intra/extra split.** SW0 (extra) median −0.005, SW1 (intra) +0.143. Per band (corner mean): g +0.052, r +0.083, i +0.090, z +0.068, y −0.023, u +0.071.
- **After the MIW** (i band; m = MIW − Batoid, 9-bin d14s split, at the true OCS position): m is −0.002 to +0.012 per half-chip, so dev − m stays SW0 −0.001 to +0.025 and SW1 +0.147 to +0.175; per-visit mean +0.085 (nMAD 0.046). The MIW holds almost no Z11 at the corners, and what is left is the unexplained SW1 offset.
- **FAM full field does vary.** `fam_tables d14-sparse` DZ(k1, Z11) relative to Batoid, 3,457 visits, El 23–81 deg: median +0.039, nMAD 0.120; slope −0.0193 ± 0.0016 per 10 deg (Pearson r −0.186), within night −0.0085 ± 0.0007. Not from blur: with median blur as a control the slope is −0.0261 ± 0.0015 per 10 deg; Z11 itself falls −0.184 ± 0.008 µm per arcsec of blur, almost all from the intra-focal blur (−0.206 ± 0.008).

Reading: the corners see no spherical change with elevation (≤ 0.003 µm per 10 deg), and their Z11 level is the intra-focal offset, which the corner mode 8 reads as about +280 µm of M2 dz (another reason to drop the mode). The FAM field-constant Z11 falls about 0.06–0.08 µm from El 70 to 40 deg; the corners should see a field-constant change too, so either it is a field pattern that cancels at the corner radius, or a FAM fitting effect. Open.

### 2027-01-01 — plan 3g Q3: dropping the dz-pair mode removes the fight

Plan 3g Q3: the LUT without the dz-pair mode. Library: `rubinwork.joint_state` takes an explicit list of kept modes (`mode_columns`, `modes=`; tests in `rubinwork/tests/test_joint_state.py`, 9 pass), commit `c6396c74`. New `visit_pairs_lut` variants, built and current @20270101: `v23post-cells-10_10pt-az-no8` (modes 1–7, 9–10) and `v23post-cells-22_14pt-az-no12` (`7b992d51`; in the 22-DOF corner basis the same pair is mode 12, M2 dz −1.00 / Cam dz +0.98, singular value 0.378). Comparison `lut_no8.py`, commit `6da84cab`, run `20270101_lut_no8`.

| variant | dz trade, rotator pairs M2 dz / Cam dz [µm] | elevation pairs [µm] | elevation-pair scatter M2 dz / Cam dz (nMAD) [µm] | Cam dz floor elevation / rotator [µm per deg] |
|---|---|---|---|---|
| 10/10+pt | −194 ± 3 / +185 ± 3 | −227 ± 6 / +206 ± 5 | 48.2 / 44.6 | 0.624 / 3.15 |
| 10/10+pt, no mode 8 | +1 ± 0 / +1 ± 0 | −3 ± 0 / −3 ± 1 | 3.3 / 4.9 | 0.100 / 0.221 |
| 10/10+pt, median c | −8 ± 3 / +9 ± 3 | −43 ± 6 / +32 ± 5 | 47.4 / 44.0 | 0.634 / 1.02 |
| 22/14+pt | −179 ± 3 / +173 ± 2 | −213 ± 5 / +197 ± 5 | 44.4 / 41.7 | 0.580 / 2.93 |
| 22/14+pt, no mode 12 | +0 ± 0 / +2 ± 0 | −3 ± 0 / −3 ± 1 | 3.3 / 4.9 | 0.099 / 0.217 |

- The fight is gone in both, and the dz scatter falls about tenfold; the M2 dz floor goes from 0.672 to 0.044 µm per deg. The decenter and tilt scatter, floors and the El 70 → 40 changes are unchanged to 1–2 % (M2 dx 235.6 against 235.9 µm nMAD; Cam dx change −220 against −214 µm).
- El 70 → 40 dz change beyond the current LUT, median over rotator bands: M2 dz +0 (spread 4), Cam dz −0 (spread 7) µm without the mode, against +11 (43) and −13 (32) µm with it: what the LUT was being asked to add in dz was mode 8. (The printed Cam dz / M2 dz ratio of +1.83 is a ratio of near-zero numbers.)
- The M2 dx elevation split across rotator bands is untouched (906 µm spread against 917): that is a decenter question, not mode 8.
- Not done: pointing residuals per variant (not stored in the product tables).

With Q1–Q2 (dropping the mode costs at most a few thousandths of an arcsec of expected FWHM), dropping the dz-pair mode is the sensible default for the revised LUT, in 10/10 or 22/14 + pointing alike.

### 2027-01-01 — plan 3g Q1-Q2: mode 8 carries little image quality

Plan 3g Q1–Q2 (`plan_3g.md`, approved 2027-01-01 with Aaron's note: with mode 8 zeroed the LUT just carries the dz split the kept modes give). `mode8_iq.py`, commit `6b45997a`, run `20270101_mode8_iq`.

- **Mode 8** per 1 µm of M2 dz: Cam dz −0.964 µm, M2 dx +0.019, Cam dx −0.029 µm. Full-field wavefront per 100 µm: field-constant Z11 +0.0241 µm, field-linear coma (k2, Z8) +0.0111, (k3, Z7) +0.0110 µm. PSF FWHM contribution 0.0423 arcsec per 100 µm (focal-plane median; 95th pct 0.0442; corners 0.0445), nearly uniform over the field; mode 1 (focus) at the same dz norm gives 2.28 arcsec.
- **As it occurs** (A8 as M2 dz, µm): FAM 50/34 state median +465, nMAD 206; 10/10 + pointing need +550, nMAD 257; science corner deviation +528, nMAD 228, within-night nMAD 143; Trim nMAD 328, within night 134; LUT nMAD 354, within night 186 (Trim and LUT have an arbitrary zero). At 1 nMAD the FWHM contribution is 0.087–0.150 arcsec, adding 0.004–0.011 arcsec in quadrature to the 0.98 arcsec median delivered FWHM. The LUT dz trade (about 200 µm) is 0.085 arcsec, adding 0.0036 arcsec.
- **Is it real?** The in-focus corners and the full-field FAM state agree on A8 (Huber slope +0.63 ± 0.03, intercept +373 ± 12 µm, Pearson r +0.83, Spearman rho +0.75, n 301), and the corner A8 follows the corner Z11 deviation (Pearson r +0.59, n 48,382): A8 is largely a field-constant Z11 readout. In science visits the delivered FWHM does not pay for it: within night, the median FWHM falls by 0.0101 ± 0.0005 arcsec per 100 µm (Pearson r −0.089), where a real wavefront of this size would raise it by about 0.009 arcsec per 100 µm near A8 = 500 µm. The radial FWHM change (centre to 300 mm) falls by 0.0039 ± 0.0001 arcsec per 100 µm within night (Pearson r −0.148), though mode 8's own FWHM is field-uniform; A8 tracks something else that moves the radial term.

Reading: dropping mode 8 costs at most a few thousandths of an arcsec of expected image quality, and the data give no sign that mode 8 at these amplitudes is a real optical error. Q3 (the LUT without mode 8) next.

### 2026-12-31 — the dz fight is a weak mode; 22/14 does not remove it

Would 22/14 + pointing stop the M2 dz / Cam dz fight? No. The built LUT `v23post-cells-22_14pt-az@20261225` has an even rotator term of −179 / +173 µm (M2 dz / Cam dz, rotator pairs) and −213 / +197 µm (elevation pairs), against −194 / +185 and −227 / +206 µm for 10/10 + pointing; M2 dx El 70 → 40 spread 926 against 917 µm. Known-answer test on the 301 FAM triplets (in-focus corner deviation recovered from the corners alone, against the full-field 50/34 FAM state): M2 dz gain 0.63 (10/10), 0.59 (22/12), 0.59 (22/14), 0.80 (50/34), Pearson r 0.83, 0.84, 0.84, 0.73 (dimensionless); adding bending changes nothing in dz.

Why: in the hexapod corner recovery, mode 8 is M2 dz −1.00 with Cam dz +0.96, singular value 0.365 µm per normalized unit against 34.9 for mode 1 (focus) (modes 9, 10: M2 and Cam lateral counter-decenters, 0.108, which pointing constrains). Mode 8 barely changes the corner wavefront, has no image shift and no bending counterpart, so any small corner signal the hexapods cannot otherwise fit is amplified along it into hundreds of µm. The full-field 50/34 FAM state shows the same pair: M2 dz median +474, Cam dz −431 µm, nMAD 201, 204 µm, Pearson r −1.00 (n 301). The fix is to remove or constrain that mode, not to add DOF.

### 2026-12-31 — corner astigmatism offset is the bending state

Does the FAM 50/34 state explain the corner offset relative to Batoid? `fam_corner_astig.py`, commit `e2fa32d1`, run `20261231_fam_corner_astig`. For the 301 FAM visits of the d14s build (25 rotator blocks) the build's per-visit 50-DOF state is evaluated at the four corner points (rotated to OCS by each visit's rotator angle) through `fitted_smatrix sparse_with22`, and set against the in-focus triplet member's corner deviation (`cwfs_tables d14s-fam_infocus`, median per half-chip of zk_OCS − Batoid intrinsic, mean of SW0 and SW1). OCS, µm of wavefront.

- **The full state explains the corners.** Huber gain of deviation on the state wavefront 0.90–1.01 in Z5/Z6 on all four corners (dimensionless), 0.60–1.12 in Z7/Z8. After subtracting the state, the median residual in Z5–Z8 is −0.066 to +0.048 µm, against median deviations up to −0.920 µm (R44 Z6); residual nMAD 0.13–0.21 µm in astigmatism against 0.30–0.72 µm before.
- **The hexapod DOF alone do not.** With only the 10 hexapod DOF of the same states, the median astigmatism residual is −0.724 (R00 Z6), −0.448 (R04 Z6), −0.555 (R40 Z6), −0.428 (R44 Z6), −0.243 µm (R44 Z5); coma −0.21 (R00 Z7), −0.26 µm (R40 Z7). The bending part of the state carries the corner astigmatism offset.
- Z4 is the exception: the full state leaves −0.13 to −0.25 µm, the hexapod part alone +0.01 to +0.12 µm (open).

So, as Aaron argued: the corner astigmatism offset relative to Batoid is the real (telescope-frame) bending state, which a hexapod-only recovery cannot represent; it is not a camera term. In the 10/10 LUT the median-c correction was standing in for that bending. Next: a 10/10 variant that subtracts the commanded bending Trim's corner wavefront before the hexapod recovery, in place of c, and compare the M2 dz / Cam dz trade.

### 2026-12-31 — correction: the rotating coma is in the FAM state, not missing from the MIW

Correction to the two entries below (raised by Aaron). The in-focus corners agree with the FAM prediction (CWFS − FAM corner means within ±0.037 µm in Z5–Z10, `aos/cwfs` 2026-12-06) and the 50/34 MIW is close to the Batoid design (m = MIW − Batoid ≤ 0.14 µm at the corners). So there is **no missing camera-fixed intrinsic term**; "a camera-fixed coma the MIW cannot keep" was the wrong reading.

What the FAM 50/34 per-visit states do carry: decenters that turn with the rotator. A fit of the block-median state (24 blocks) as a + b cos θ + c sin θ gives sin terms Cam dx +693 ± 270 µm, Cam dy −691 ± 311 µm, M2 dy +823 ± 266 µm, Cam rx −0.0023 ± 0.0008 deg (block scatter about the fit 400–820 µm in the decenters). The field-constant coma of that rotating state is DZ(k1, Z8) ≈ 0.17 µm per unit sin θ, the size of the C = (0.24, 0.04) µm found with no state fitted. A camera-fixed coma and a decenter that turns with the rotator are the same wavefront; the state carries it as a decenter, the MIW is right without it, and FAM and corners agree because both see the same total wavefront. Physically it is a rotator-dependent rigid-body state (for example the camera's optical axis off the rotator axis). The corner pattern's elevation independence (plan 2a) favors a fixed geometric offset over gravity flexure.

Withdrawn: option (a), a fixed CCS coma term in the MIW. The rotating decenter belongs in the LUT as rotator terms. Open: whether the corner astigmatism offset (0.24 µm field-constant part, vs Batoid) is the bending state the 50/34 FAM state carries and the 10/10 hexapod-only recovery cannot represent; if so, the 10/10 median-c correction stands in for bending, not for a camera term.

### 2026-12-31 — plan 3f stage A: pointing does not pin the coma

Plan 3f Stage A: pointing in the per-visit state fit of the FAM visits. `fam_pointing.py`, commits `20d7cb02` (the FAM Trim now comes from the in-focus triplet member; the extra-focal one carries the +1500 µm Cam dz defocus offset; `fam_frame` results unchanged) and `2fc97d2c`, run `20261231_fam_pointing`. 298 FAM visits with a RubinTV pointing offset on the in-focus member (seq_num + 1; block 17 has none), 24 blocks, 5 nights. Model: D + S Trim = O + R(θ)C − S B a_v and p − Q Trim = d_night [+ P(θ)] + Q B a_v, with a_v eliminated per visit, Q from `fitted_smatrix sparse_with22_astro`. Pointing noise 0.16, 0.25 arcsec (cross-el, el; within-block nMAD). Q sign check: block pointing against Q·Trim gives slopes +1.18 (cross-el), +0.57 (el) (dimensionless; +1 expected).

Camera-fixed field-constant coma C(k1, Z7/Z8) [µm, CCS]:

| configuration | C(k1, Z7/Z8) | error |
|---|---|---|
| no state | (+0.236, +0.035) | 0.006 (per-visit fit; block-level 0.03) |
| 50/34 | (+0.134, −0.665) | 0.685 |
| 50/34 + pointing, with camera-fixed pointing term | (+0.029, −1.360) | 0.683 |
| 50/34 + pointing, no camera-fixed pointing term | (−0.290, +0.034) | 0.509 |
| 22/12 (chi2/dof 2.51) | (−0.954, +1.837) | 0.543 |
| 22/12 + pointing, no camera-fixed pointing term | (−0.947, +1.807) | 0.543 |

The errors do not change with the pointing weight (σ_p × 1, 3, 10). **Stage A fails its pass test**: pointing does not pin the coma. Two reasons. (1) A camera-fixed coma with a camera-fixed image shift is exactly a decenter that turns with the rotator, which the per-visit state makes. (2) Without that term, the hexapods still make field-constant coma with no image shift (decenter plus tilt); the state fits the pointing to 0.01–0.02 arcsec nMAD at no cost to the coma. A free per-visit state, with or without pointing, cannot separate a field-constant camera-fixed coma. The same holds for the AOS loop: it nulls the coma with a rotator-dependent decenter, which is the decenters following the rotator in the 10/10 pairs. 22/12 does not fit the FAM DZ (chi2/dof 2.51 against 1.16 for 50/34) and its C absorbs the misfit. The simulation (planted C = (0.24, 0.04) µm) recovers within the same 0.55–0.59 µm errors.

Stage B not started. Options for Aaron: use the no-state block estimate of C as a fixed CCS term in the MIW; or constrain the state to drift smoothly in time within a night (the rotator angles alternate block to block); and put the coma part of c into the LUT as a rotator-dependent decenter.

### 2026-12-31 — full-field FAM frame test: coma camera-fixed, astigmatism not

Is the corner offset c a camera-fixed aberration over the whole field? `fam_frame.py`, commit `95919eff`, run `20261231_fam_frame`. The 301 FAM visits of `miw d14s-A_50_34_i_fsm_sparse_with22@20261203` fall in 25 blocks at elevation 69.7–70.3 deg, one rotator angle (−60 to +60 deg) and one fixed Trim per block. Per visit the build's full-focal-plane DZ fit (field k1–k6, OCS, µm) is taken before any state is removed, the commanded Trim's wavefront is subtracted (fitted_smatrix `sparse_with22@20261114`), and the block medians are fitted as telescope-fixed O, camera-fixed C (rotated by Mf(θ), Mp(θ) = galsim `zernikeRotMatrix(·, −θ)`), or both. Noise per component = scatter of blocks repeated at one angle (state drift).

- **Field-constant astigmatism is telescope-fixed.** DZ(k1, Z5/Z6): chi2/dof 1.83 (dof 48) for O alone, 176 (dof 48) for C alone; the camera-fixed part of the O+C fit is C = (−0.011, −0.034) ± 0.034 µm. Without the Trim removal (−0.069, −0.095) ± 0.049 µm. The corners' field-constant part of c is (−0.093, −0.217) µm, amplitude 0.236 µm. So the corner astigmatism offset is not a full-field camera-fixed term.
- **Field-constant coma is partly camera-fixed.** DZ(k1, Z7/Z8): chi2/dof 3.89 (dof 48) for O alone, 1.12 (dof 46) for O+C; C = (0.24, 0.04) ± 0.03 µm (raw: (0.18, 0.07) ± 0.03 µm), O amplitude 0.59 µm. The corners' field-constant coma is (0.156, −0.025) µm: same sign and size. The coma part of c is a real camera-fixed wavefront.
- **Linear-in-field astigmatism** DZ(k2,k3, Z5/Z6) has a small camera-fixed part, components 0.04–0.07 ± 0.009 µm (chi2/dof 2.67 → 1.38, dof 96 → 92). A camera optic decentered from the rotator axis gives constant coma and linear astigmatism together.
- Higher Zernikes (Z9/Z10, Z14/Z15) are telescope-fixed within noise.

Reading: coma — camera-fixed over the full field, about 0.2 µm, which the MIW cannot keep because each visit's state absorbs constant coma into decenters; pointing in the MIW state fit would pin the decenters. Astigmatism — the 0.24 µm corner offset has no full-field counterpart, so it is local to the corners (a sensor or edge effect, or field structure beyond k6 and the science-CCD radius); with the chip maps (constant per half-chip, equal intra and extra), it behaves as a per-corner offset.

### 2026-12-31 — corner offset inside the wavefront CCDs

Is the corner offset c a per-corner offset that varies inside the wavefront CCDs? `chip_donuts.py` and `chip_maps.py`, commit `f16e8780`, runs `20261231_chip_donuts` (439,651 donuts from 8,149 visits, one in six of 20260420-20261219, cwfs_science `d14-sparse_ext20261219` collections and quality mask) and `20261231_chip_maps`. Deviations are measured minus the Batoid design intrinsic, in CCS.

- **Offset per half-chip** (median, µm of wavefront) matches c: R00 Z5 −0.38 (SW0) / −0.37 (SW1), R04 Z7 +0.26 / +0.42, R40 Z5 +0.26 / +0.24, R44 Z6 −0.31 / −0.33. Astigmatism agrees between extra-focal SW0 and intra-focal SW1 to ≤ 0.16 µm (mostly ≤ 0.06 µm); Z7 is 0.11–0.17 µm larger on SW1 at R04 and R44.
- **Within-chip structure is small.** The donut minus its visit's half-chip median (state and offset cancel) has a Huber plane change across the half-chip of 0.005–0.15 µm (mostly 0.03–0.08 µm), gradient ≤ 0.005 µm/mm; per-donut scatter (nMAD) 0.02–0.06 µm. So the offset is a constant over each half-chip to ≤ 0.15 µm.
- **Coma varies faster than the design.** The Huber slope of the coma residual on the design intrinsic's own within-visit change is +1.4 to +2.5 (dimensionless) for Z7/Z8 on 7 of 8 half-chips (R44 SW1: +0.9, +0.3); the design coma change across a chip is only about 0.04 µm, so this is a ≤ 0.1 µm effect.
- **Z11:** SW1 − SW0 ≈ +0.15 µm at every corner, the known unexplained intra/extra split; it does not rotate and is not part of c.

Reading: no chip-scale artifact (tilt or height structure inside a chip) explains c. The astigmatism offset is common to the intra and extra halves, as a real wavefront would be. A smooth camera-fixed field pattern would change only about 0.03 µm across a 0.2 deg chip too, so these maps cannot separate a per-corner offset from a camera-fixed field term; the full-field FAM DZ test across the 9 rotator blocks is next for that.

The Butler `donutBlitzCornerResults` positions `thx_ccs`, `thy_ccs` are radians; the scripts convert to degrees.

### 2026-12-28 — plan 3e: explainer of the median CCS corner term

Explainer of the `-ccs-med` correction, written for Aaron: `aos/astro_state/code/ccs_explainer.py`, run `20261228_ccs_explainer/ccs_explainer.pdf`, 15 pages, a text page before each plot. On the 35,865 sample visits it:
- rebuilds c and checks it against the build (difference 0.0 µm);
- shows the corner (Z5, Z6) and (Z7, Z8) clouds in OCS and CCS;
- compares the median OCS deviation per 10 deg rotator bin with R(θ)c + d;
- lists c;
- overlays R(θ)c − R(0)c on the rotator-pair curves (0.36 of their chi2 left, dimensionless);
- plots the need change with rotator angle before and after;
- shows the deck camera page before and after.

Corrections to earlier statements, from these plots:
- The per-visit clouds are about equally wide in both frames. Astigmatism nMAD is 0.205–0.220 µm in OCS and 0.210–0.286 µm in CCS; coma 0.111–0.147 and 0.107–0.125 µm. The visit-to-visit scatter is as large as the offsets, so the clouds are no frame test.
- R(θ)c + d follows the per-bin medians closely for R00 Z6, R40 Z6 and R04 Z7, Z8, and poorly for R04 Z5, Z6 and R00 Z8.
- In rotator pairs the decenters keep most of their rotator dependence. Change at rotator −80 / +80 deg, before → after: M2 dx −1264 / +1428 → −864 / +1069 µm; M2 dy +1973 / +963 → +380 / +340 µm; Cam dx +552 / −909 → +699 / −996 µm. M2 dz and Cam dz drop to within about ±60 µm.

### 2026-12-28 — plan 3e plan 1: the camera-fixed corner term removes the dz trade

Plan 3e, Plan 1 (`plan_3e.md`): a camera-fixed corner term in the 10/10 + pointing LUT. Code `b8f845b5`:
- `rubinwork.joint_state`: `fit_corner_ccs` and `corner_ccs_median`. The rotation matches `frames.ccs_to_ocs_zk` exactly, and the `cwfs_science` OCS/CCS columns to 0.001–0.003 µm.
- `visit_pairs`: an optional `z_correction`.
- `visit_pairs_lut`: a `corner_ccs` block and builds @20261228 of `v23post-cells-10_10pt-az-ccs`, `-ccs-nopt` and `-ccs-med`, plus the diagnostic `v23post-cells-10_10-wfonly` (same visits, wavefront only).

Comparison `20261228_lut_ccs/lut_ccs.pdf`; deck figures `20261228_lut_10_10_az_ccs{,_med,_no}`.

**dz trade**, even rotator term RotAng 0 → ±70 deg of the pair change (M2 dz / Cam dz, µm):

| variant | rotator pairs | elevation pairs |
|---|---|---|
| 10/10pt-az | −194 / +185 | −227 / +206 |
| ccs fit | −24 / +24 | −58 / +46 |
| ccs fit, no pointing | −16 / +14 | −50 / +35 |
| ccs median | −8 / +9 | −43 / +32 |
| 10/10 wavefront only | −255 / +245 | −266 / +247 |

**Cam dz rotator cell floor**: 3.15 µm/deg (10/10pt-az) → 1.02–1.20 µm/deg; Cam dx 2.83 → 1.96–2.44 µm/deg.

**c**:
- *Median:* the steady offsets, with Z5/Z6 amplitude 0.29–0.39 µm and Z7/Z8 0.12–0.38 µm. The `pattern_frame` curves keep 0.36 of their chi2 (dimensionless).
- *Fitted:* degenerate. Coma reaches 1.0–1.3 µm with pointing, astigmatism 0.84–1.01 µm without. The cosine (dimensionless) between the with- and without-pointing c is +0.12, and between the fit and the median +0.41. The normal-matrix condition number is 9.0e4 with pointing and 1.1e6 without. The fitted c leaves 3.4–4.0 of the curves' chi2: its rotation is mostly taken back by the state.
- Use the median c.

**M2 split** (deck slide 36, M2 dx change El 70 → 40 deg across rotator bands): unchanged, a spread of 889–919 µm against v24's 167 µm. That is expected, since R(θ)c cancels in elevation pairs. The wavefront-only 10/10 has a spread of 717 µm, so the pointing is not the only driver. In elevation pairs the pointing's elevation slope depends on rotator band: el +0.09 to +0.33 arcsec/deg, xel +0.01 to +0.17 arcsec/deg.

![cam](figures/lut_ccs_med_cam_el_abs.png)

Next: the M2 split. Candidates are a rotator-dependent pointing elevation term (like the azimuth terms), and the loss of the bending modes (v24, 22/12, has a small split).

### 2026-12-27 — plan 3e 2a: the corner pattern does not scale with elevation

Plan 3e, 2a (`plan_3e.md`): does the rotator-dependent corner pattern scale with elevation? `aos/astro_state/code/pattern_elevation.py`, run `20261227_pattern_elevation`. The `pattern_frame` rotator curves were fitted in six elevation bins of 8,073–8,074 rotator pairs each. Each bin's curves were then fitted as s × (all-pairs curves).

- s ranges from 0.969 to 1.023 (errors 0.008–0.012, dimensionless) while sin z (z the zenith angle) runs from 0.268 to 0.701. The curves' shape agrees with the all-pairs curves in every bin (cosine 0.915–0.967).
- Huber fit s = a + b sin z: a = +0.998 ± 0.020, b = −0.008 ± 0.043. Pearson r −0.22, Spearman rho −0.26 (n 6 bins).
- s = 1, a camera-fixed term: chi2/dof 3.9 (dof 6). s ∝ sin z, lateral camera gravity alone: chi2/dof 1169 (dof 5).

The pattern does not depend on elevation, so it is camera-fixed. A lateral-gravity part is at most about 6% of it at 2σ. By the plan's decision rule, Plan 1's camera-fixed corner term c is the right model. 2b (the batoid camera-gravity model at the corners) and its library move were skipped: 2a removes their premise.

### 2026-12-26 — step 3d: miw_corner fixed; corner pattern by epoch

Two follow-ups to the MIW-at-the-corners check.

**`miw_corner` fixed** (`a7afc504`). `MiwCornerLookup` read the reconstructed OCS field at the rotator-zero corner points for every angle. It now rotates the points by rotTelPos first. On the d14s 5-bin and 9-bin builds it matches the true-position evaluator of `miw_corner_rot.py` to ≤ 0.007 µm over five angles; test `rubinwork/tests/test_miw_corner.py`. Through the 22/12 `sparse_with22` recovery, the old readout's intrinsic error (0.08–0.11 µm rms at ±30–60 deg) put an anticorrelated M2 dz / Cam dz of −31 to −104 / +29 to +99 µm, and Cam dx/dy up to 119 µm, into the MIW-route states. The visit pairs never used it.

**Is the corner pattern stable in time?** (`aos/astro_state/code/pattern_epochs.py`, run `20261226_pattern_epochs`.) The rotator curves fitted per epoch:

| epoch | pairs | curve rms (µm) |
|---|---|---|
| A2 | 11,486 | 0.171 |
| B | 19,400 | 0.149 |
| C | 17,554 | 0.134 |

- B vs C: rms difference 0.061 µm, cosine +0.91 (dimensionless).
- Month to month, outside May 2026: differences 0.04–0.15 µm, cosines +0.59 to +0.96.
- May 2026 stands apart: curve rms 0.335 µm, cosine with other months +0.33 to +0.57.

Pairs are at most 5 min apart, so a drift cancels inside a pair. The pattern is mostly a persistent rotator dependence, not a temporal instability. May 2026 needs a look.

### 2026-12-26 — step 3d: the MIW does not explain the rotator corner pattern

The MIW at the corner sensors against camera rotator angle. `aos/astro_state/code/miw_corner_rot.py`, commit `d5600d53`, run `20261226_miw_corner_rot`. For every visit of the 10/10 + pointing pairs, m = MIW − Batoid was evaluated at each half-chip and averaged per corner, three ways:
- `true9`: the free 9-bin split, with O read at the corner's true OCS position;
- `true5`: the Z4-only 5-bin split, read the same way;
- `fixed5`: `rubinwork.miw_corner`, which reads the reconstructed OCS field at the rotator-zero corner points for every angle.

The true-position evaluator matches the package's CWFS sidecar to ≤ 0.001 µm in Z5–Z28 (Z4 differs by 0.038 µm, from the sidecar's sensor-height Z4). The fixed-point readout reproduces `miw_corner` to 0.0003 µm.

- **Persistent corner offset.** The median corner deviation over these visits reaches 0.36 µm in Z5 and 0.33 µm in Z7 (CCS). m is at most 0.14 µm per term in any evaluation, so the MIW does not hold the offset.
- **Rotator curves.** Measured curve rms 0.138 µm; m rms 0.060 µm (`true9`), 0.054 µm (`true5`), 0.064 µm (`fixed5`). Subtracting m leaves chi2 fractions (dimensionless, of the measured curves' chi2) of 0.81, 0.96 and 1.41. The fixed-point readout adds a spurious curve of 0.088 µm rms. Curves reach ±1 µm in the data and at most about ±0.3 µm in m.
- **Z4.** The camera-fixed Z4 part is constant at a camera-fixed sensor when read correctly: rotator curve 0.000 µm. The fixed-point readout gives −0.025 to −0.037 µm at ±40–60 deg. The measured corner-mean Z4 curve is +0.10 to +0.14 µm at ±40–60 deg.
- **After subtracting `true9`,** a 10-DOF state leaves 0.41 of the chi2 (0.65 before), and camera-fixed + state leaves 0.13 (0.16 before).
- **Elevation pairs.** Median rotator change 1.14 deg; m changes by 0.004–0.008 µm rms per pair, against 0.122 µm rms for the measured deviation. Leaving the MIW out of these pairs costs nothing.

The `rubinwork.miw_corner` readout is a bug for any rotated visit. It feeds the `value_added` `--intrinsic miw` optical-state variants, such as `v22_12__miw__d14s_rso1224`, which is another topic's code. It does not touch the visit pairs, which never used the MIW.

Next: the rotator-dependent corner pattern is not static intrinsic. Candidate: camera-internal gravity flexure, with lens decenters and figure turning with the rotator (`aos/miw_origin/camera_gravity.md`, batoid_rubin `with_camera_gravity` plus the rigid-body FEA files). The FAM per-visit DZ fit absorbs most of that as state, so the MIW could not show it.

![curves](figures/miw_corner_rot_curves.png)

### 2026-12-26 — step 3d: the rotator corner pattern is camera-fixed

Step 1 of the MIW question: which frame does the rotator-dependent corner wavefront live in. `aos/astro_state/code/pattern_frame.py`, run `20261226_pattern_frame`. For the 48,440 rotator pairs of `visit_pairs_lut v23post-cells-10_10pt-az`, each corner Zernike's change with camera rotator angle (knots every 10 deg, zero at 0 deg) was fitted from the pair differences, in OCS and CCS. Then the OCS curves were fitted with three models:
- (a) a constant per corner in CCS;
- (b) a telescope-fixed OCS field pattern, sampled where the corners actually sit;
- (c) a hexapod or 22-DOF state free at each knot.

The pairs subtract only the Batoid design intrinsic, not the MIW. The design intrinsic itself is flat in CCS (curve rms 0.0009 µm).

- rotator curve rms over 60 corner terms and 16 knots: 0.138 µm in OCS, 0.142 µm in CCS;
- fraction of the curves' chi2 left (dimensionless): state 10 DOF 0.65, state 22 DOF 0.54, camera-fixed 0.24, telescope field 0.33, camera-fixed + state 10 DOF 0.16, all three 0.02;
- the a-only camera-fixed vector matches the median CCS corner deviation over the same visits: Z5 within 0.01–0.03 µm, Z7/Z8 within 0.01–0.11 µm. Z6 is offset by 0.10–0.25 µm, the fit less negative at every corner;
- the a/b split is not unique: with all three blocks, the camera-fixed amplitudes run to 0.7–1.2 µm, larger than the corners' mean deviation of 0.1–0.4 µm.

So the corners carry a persistent astigmatism and coma of 0.2–0.4 µm that is fixed in the camera frame. The OCS recovery reads its rotation as a rotator-dependent hexapod state, which is the dz trade's source. Separating camera-fixed from telescope-fixed needs the full field: step 2, the 9 rotator-angle FAM blocks.

![OCS curves](figures/pattern_frame_ocs_curves.png)

### 2026-12-25 — step 3d: the dz trade is not spherical

Aaron asked whether the anticorrelated M2 dz / Cam dz, the even rotator term of about ±180 µm, is the state fixing real spherical, DZ(1, 11). Script `dz_trade.py` (commit above), on the `v23post-cells-10_10pt-az` pairs.

- **Despace signature** (fitted_smatrix, true sign, per µm of M2 dz −1 and Cam dz +1): DZ(1, 4) +0.0006 µm (the focus-free ratio is Cam dz/M2 dz = −0.964), DZ(1, 11) +0.0002 µm, everything else ≤ 0.0001. At the trade's size this predicts Z11 changing by about 0.045 µm at every corner from RotAng 0 to ±70 deg.
- **Measured even rotator term, 0 to ±70 deg:**
  - corner-mean Z11 +0.0015 ± 0.0012 µm in rotator pairs (n = 48,440) and −0.008 ± 0.002 µm in elevation pairs;
  - corner-mean Z4 −0.024 ± 0.007 and +0.056 ± 0.016 µm;
  - Trim dz: M2 −7 ± 3, Cam +7 ± 3 µm (rotator pairs). The trade comes from the measured wavefront, not the commanded state.
- **What drives the trade.** Passing the 60 corner inputs' even terms through the 10/10 + pointing recovery map, (M2 dz − Cam dz)/2 = −182 µm comes from Z8 −103, Z7 −45, Z5 −36, Z11 +17 µm (rotator pairs). Elevation pairs: −208 µm from Z8 −100, Z5 −44, Z7 −41, Z11 −12 µm.
- **Measured pattern against the despace signature.** The measured even corner pattern is large astigmatism and coma: Z5 at R00/R04/R40/R44 +0.60/+0.13/−0.50/+0.25 µm; Z7 −0.02/−0.18/−0.03/−0.21 µm. It has no Z11 (≤ 0.015 µm per corner) and little Z4. Its rms is 0.127 µm over the 60 inputs, against 0.031 µm for the despace signature; cosine between them +0.12.
- **Conclusion.** Not spherical. The dz trade is most likely a bias: the hexapod DOF cannot make the rotator-dependent astigmatism and coma pattern, and the dz pair takes up the small part that overlaps.

Next: identify the rotator-dependent astigmatism and coma pattern. Is it a camera-fixed pattern missing from the MIW? Or a telescope-fixed field pattern sampled at corners that turn with the rotator, while the S-matrix is evaluated at rotator 0?

### 2026-12-25 — step 3d: 10/10 + pointing and the M2 dz / Cam dz trade

Aaron: the anticorrelated M2 dz and Cam dz is probably the state trying to fix spherical, likely a bias; would 10/10 + pointing lessen it? New variant `visit_pairs_lut v23post-cells-10_10pt-az@20261225` (current): as `v23post-cells-22_14pt-az`, but every pair recovered in the 10 hexapod DOF / 10 modes with pointing. The 22-DOF Trim is projected through that recovery: `JointRecovery` takes `A_src`, `Q_src`. Checks: a 500 µm Cam dx Trim comes back as 500 µm; 0.1 µm of M1M3 bending mode 1 leaks 23 µm into M2 dx. Commit `365204c6`; run `20261225_lut_10_10_az` (`lut_10_10_az.pdf`).

- **No, it does not lessen.** Even rotator term from RotAng 0 to ±70 deg, Huber fits of the pair changes:

  | variant | pairs | M2 dz [µm] | Cam dz [µm] | sum [µm] |
  |---|---|---|---|---|
  | v24 | rotator (Camera 5/5) | 0 | −0.4 ± 0.4 | −0.4 ± 0.4 |
  | v24 | elevation (22/12) | −223 ± 5 | +211 ± 5 | −11.9 ± 1.0 |
  | 22/14 + pointing, azimuth removed | rotator | −179 ± 3 | +173 ± 2 | −5.6 ± 0.5 |
  | 22/14 + pointing, azimuth removed | elevation | −213 ± 5 | +197 ± 5 | −14.7 ± 1.0 |
  | 10/10 + pointing, azimuth removed | rotator | −194 ± 3 | +185 ± 3 | −9.4 ± 0.5 |
  | 10/10 + pointing, azimuth removed | elevation | −227 ± 6 | +206 ± 5 | −19.4 ± 1.1 |

  The trade is already in v24's 22/12 elevation pairs at the same size. v24 kept it out of the rotator pairs only by holding M2 fixed there. It does not need the mirror modes.
- **The camera fix carries over.** Cam dx mismatch at El 70 deg 31 µm, Cam dy 20 µm.
- **M2 on deck slide 36:** the same rotator split as 22/14 with azimuth removed.
- `rubinwork.common.utils.repo_root()` fails since `07b97592` (another session moved `common/` into `rubinwork/common`; `repo_root` still looks for `common/`). `lut_22_14.py` now finds the deck from `__file__`.

### 2026-12-25 — step 3d: azimuth pointing terms and the camera ΔLUT fit

Aaron flagged that on the page "ΔLUT Fit: Camera Hexapod DOF vs. Elevation, 0 at (70, 0)" of `lut_22_14.pdf`, the 22/14 + pointing fits for Cam dz and Cam dx miss the points. Diagnosis, then a fix for Cam dx; commit `58ce9245`, run `20261225_lut_22_14_az` (`lut_22_14_az.pdf`).

- **How the page works.** Each band's points are its elevation-pair cells chained from 70 deg, plus an offset at 70 deg from the El 65–75 deg rotator-pair cells chained from RotAng 0. The lines are the ΔLUT fit. The page tests whether the fit agrees with the rotator cells at El 70.
- **Cam dz.** The 22/14 rotator pairs, now recovered on all 22 DOF, trade focus between the hexapods with an even rotator dependence. From RotAng 0 to ±70 deg: M2 dz −179 ± 3 µm, Cam dz +174 ± 2 µm, sum −5.6 ± 0.5 µm (Huber, 48,440 rotator pairs). v24's Camera 5/5 rotator pairs hold M2 fixed: 0, −0.4 µm. The Cam dz model (elevation terms plus a linear rotator term) cannot follow it. Not fixed here.
- **Cam dx: an elevation-rotator inconsistency.** Fitted to the rotator cells alone, the polynomial matches them at El 70 deg (−514 against −542 µm at RotAng −66.6 deg). With the elevation cells included it does not (stored −228, no floors −46). More terms do not help: with 23 to 62 terms (i ≤ 6, j ≤ 8) the mismatch stays at 250–269 µm. v24 gives 33–50 µm with any term set.
- **Cause: the cross-elevation pointing.** In-memory rebuilds give the rms mismatch at El 70 for Cam dx (Cam dy):
  - 22/12 wavefront only 87 (63) µm; 22/14 wavefront only 117 (135); 10/10 wavefront only 140 (143);
  - 22/12 + pointing 325 (35); 22/14 + pointing 319 (38); 10/10 + pointing 314 (35).

  ΔXEl in the pairs depends on Δ of the azimuth harmonics, e.g. cos A −4.9 ± 0.1 arcsec in elevation pairs and −6.5 ± 0.1 arcsec in rotator pairs. The LUT cannot make an azimuth dependence, so this is a pointing-model error, which the joint fit turns into the decenter pair at about 48 µm per arcsec.
- **Fix.** `rubinwork.joint_state.azimuth_terms`: per visit and axis, a Huber fit of Δp on sin A, cos A, sin 2A, cos 2A, alone and times sin E. Nuisance terms, kept: nightly constants and the LUT's El^i RotAng^j polynomial (i ≤ 3, j ≤ 5). The azimuth part is subtracted. New variant `visit_pairs_lut v23post-cells-22_14pt-az@20261225` (current).
- **Result.**
  - The Cam dx mismatch at El 70 falls from 269 to 33 µm, as in v24. Rotator chi2 per cell falls from 5.55 to 3.62, and the rotator floor from 4.15 to 2.81 µm/deg.
  - The camera fits on the abs page follow the points for dx, dy, rx and ry ([figure](figures/lut_22_14_az_cells_cam_el_abs.png)). Cam dz is still off (the focus split above).
  - The M2 rotator split on deck slide 36 is unchanged (M2 dx at El 40 deg about +320 and −600 µm across bands), so it does not come from azimuth pointing.

Next:
- Cam dz: tie M2 dz and Cam dz in the rotator pairs, or recover them in Camera 5/5 + pointing;
- M2: variant B with rotator terms;
- the M2 rotator split itself.

### 2026-12-25 — step 3d: 22/14 + pointing ΔLUT against v24

Hexapod ΔLUT rebuilt from visit pairs recovered in 22/14 with pointing, and the LUT deck's ΔLUT/LUT figures redrawn for it beside LUT v24 (Aaron: the physical test belongs on the revised LUT, not on the per-visit state beyond the LUT). Commit `2d23ee21`; run `20261225_lut_22_14` (`lut_22_14.pdf`).

- **Code.** The joint estimator is now the library `rubinwork.joint_state`: estimator, pointing datum, epoch cut, and `JointRecovery` with its projection Π of the Trim. `joint_state.py` uses it, giving the same matrices to 0.0. `visit_pairs.need_visits` takes `joint=`, and the `visit_pairs_lut` builder takes a `pointing:` block. The deck's `make_figures.py` reads `LUT_DECK_VPL_VARIANT` and `LUT_DECK_OUT`; its defaults are unchanged.
- **Product.** `visit_pairs_lut v23post-cells-22_14pt@20261225` (current). Built from v24's cells, fill, terms and v23 base, with M2 in elevation terms only. Elevation and rotator pairs are both recovered in 22/14 + pointing (σ_B = 0.1 arcsec, OGK d14s-T614 covariance). The range is 20260420–20261219, in pointing epochs A2, B and C; 20260521–31, when the collimation offset had the wrong sign, falls outside them. Inputs: 36,863 visits with a usable pointing datum, 94,330 elevation pairs and 48,440 rotator pairs. Build wall clock 38 s.
- **M2 (deck slide 36, `fig_cells_m2_el`).** The rotator bands split by rotator sign, more than in v24. Read from the figures: the M2 dx cell chain at El 40 deg is +260 µm for RotAng −80 to −60 deg and −585 µm for 40 to 60 deg, against about +15 and −150 µm in v24. M2 ry splits the same way (+4.5e-3 vs −0.6e-3 deg). M2 dy and rx split too, where v24 had little. The elevation-only M2 LUT moves the cross-plane DOF more than v24 does. From El 70 to 30 deg: M2 dx −180 µm vs −80 µm, and M2 ry +2.1e-3 deg vs +0.9e-3 deg. M2 dy and rx stay within about 100 µm and 1.5e-3 deg of v23 in both. So 22/14 + pointing does not make the M2 correction more physical: the rotator dependence that slide 36 attributes to 22/12 grows.
- **Camera (`fig_lut_v24`, rotator cut at El 70 deg).** v24 reverses v23's Cam dx rotator term. 22/14 + pointing keeps v23's shape (Cam dx about −1150 µm at RotAng −90 deg, −3400 µm at +90). This is the same wavefront-versus-pointing disagreement as the frozen-Trim pairs (entry "step 3c: sag check finds a camera-fixed rotator term").
- **Caveat.** In elevation pairs the error of the TPOINT model in force changes between the two visits. So the El dependence of the M2-against-camera decenter pair partly carries TPOINT terms.

Next:
- variant B: M2 with rotator terms (Aaron's option B);
- decide between the wavefront and the pointing reading of the camera rotator term before using either LUT.

### 2026-12-25 — step 3c: sag check finds a camera-fixed rotator term

Gravity-sag check of the joint states (`sag_check.py`, run `20261225_sag_check`) and a follow-up on what it found (`rotator_term.py`, run `20261225_rotator_term`); commit `0214a24b`. Science visits of B and C, n = 27,404; Huber fits of x' = −dev on cos El, the rotator harmonics and one constant per epoch. (The previous entry's run is `20261225_joint_state`; the name is corrected there.)

**The 22/14 + pointing state does not look like physical sag.** M2 follows the rotator: the 1st rotator harmonic holds 0.70–0.80 of the power (variance) of M2 dx, dy and ry. The El trend lands in the cross-elevation plane: M2 dx +407 ± 11 µm and M2 ry −0.0039 deg from El 80 to 30 deg, against M2 dy +90 µm. M2 against camera is anti-correlated (dx Pearson r −0.79, Spearman rho −0.80, n = 27,404), which is the decenter pair v13/v14 at work, not a shared sag.

**Cause: a camera-fixed term that turns with the rotator, on which wavefront and pointing disagree.**
- It depends on the rotator, not on sky position. In each of 8 azimuth octants the Δp XEl slope is −0.26 to −0.35 arcsec per deg of rotator, and the wavefront-only camera dx slope is −11 to −13 µm per deg.
- The rotating part of Δp is the collimation offset. Δp^coll XEl = −19.1 sin r arcsec, against +1.5 sin r for RubinTV. Δp^coll equals Q·Trim: Huber slope 1.002 (XEl) and 1.003 (El), dimensionless, Pearson r = 1.000. So the summit Trim turns with the rotator, camera dx +1016 sin r µm. The loop is chasing a camera-fixed wavefront pattern with the camera hexapod.
- The wavefront-only x' (22/12 unweighted) turns the opposite way: camera dx −765 sin r µm. Its predicted pointing Q·x' is XEl +19.3 sin r arcsec, against the datum's −17.5.
- Frozen-Trim pairs settle which side is physical: 402 consecutive pairs, < 5 min apart, |ΔEl| < 5 deg, median |Δr| 20.4 deg, every Trim DOF unchanged within 1 µm or 1e-3 deg. The wavefront sees a turning camera decenter of about 1.3 mm: Δx' camera dx −1439 ± 20 sin r µm, dy +1131 ± 33 cos r µm. As a rigid camera move this would turn the pointing by XEl +31.4 sin r and El +26.9 cos r arcsec. RubinTV turns by −4.7 ± 0.3 sin r and −12.5 ± 0.5 cos r arcsec. So the pointing rules out a rigid camera decenter. The wavefront sees a camera-fixed pattern, missing from the MIW, that the model reads as camera hexapod motion.
- Likely origin: a camera-internal (CCS-fixed) misalignment inside the controllable subspace, for example L1-L2 on their mount. The MIW build projects out the kept v-modes, so such a pattern cannot live in the MIW. It then appears in OCS as a hexapod state turning with the rotator, with a pointing signature different from Q.

**Elevation terms, 22/12 unweighted** (relative to the LUT, El 80 → 30 deg): M2 dy −66 ± 2 µm, M2 dx +42 ± 2 µm; camera dy −494 ± 13 µm, camera dx +228 ± 10 µm; M2 rx −0.0009 deg, camera rx −0.0010 deg. Both are larger in the gravity plane (dy, rx), as expected. Their M2-camera correlation (dy r +0.93) is built into the 22/12 v-modes and is no evidence of shared sag.

Next:
- add a camera-fixed term to the joint fit: a per-epoch CCS-fixed wavefront constant, plus a CCS-fixed pointing offset rotated by r. Then redo the sag check.
- identify the pattern: the CCS-fixed double-Zernike content of the frozen-pair Δx', against Batoid L1/L2/L3 and detector perturbations.

### 2026-12-25 — step 3c test 3: S-matrix test blocks

Test 3 of the step 3c plan (`test_blocks.py`, run `20261225_test_blocks`): the joint fit on
the hexapod S-matrix test blocks of `smatrix_ladders d14s`. 19 blocks, 97 FAM triplets with
an in-focus corner wavefront (`cwfs_z`, OCS) and a RubinTV plate solve of the in-focus leg;
BLOCK-T378 20250513 seq 539-553 (`z11_sensitivity`, M2 dz and camera dz stepped together)
left out. Everything centred on its block mean, so the intrinsic and the pointing zero point
drop out. Schemes and weights as `joint_state.py` (OGK d2, σ_B = 0.1 arcsec).

- **The pointing matrix holds on commanded steps.** Centred Δp on P·Trim: slope 1.002 ±
  0.003 (cross-el), 1.010 ± 0.005 (el), residual 0.49, 0.56 arcsec nMAD; per stepped DOF
  0.94-1.05 (camera rx lowest). RubinTV is independent of the Danish image shifts P came
  from.
- **A commanded camera move does not make the joint fit move M2.** Camera dx blocks:
  22/14 wf+pt recovers camera dx 0.988 ± 0.011 µm/µm and M2 dx −0.03 ± 0.03 µm/µm; camera dy
  1.006 ± 0.009 and M2 dy −0.002 ± 0.06. Today's 22/12 gives camera dx 0.84 and M2 dx
  +0.13.
- M2 tilts: 22/14 wf+pt 0.999 (rx), 1.004 (ry); 22/12 0.73, 0.70. Camera tilts 0.98-0.99 in
  all schemes.
- **M2 decenters come back short:** 22/14 wf+pt M2 dx 0.71 ± 0.06, M2 dy 0.83 ± 0.06, with
  M2 ry +2.5e-6 deg/µm taking the rest of the dx step's pointing (both are in the decenter
  pair); 22/14 without pointing 0.90, 0.89; 22/12 0.38, 0.40. The simulation recovers them
  exactly, so the shortfall is in the data: the M2 dx blocks span 4 mm, and the corners'
  M2 decenter response may differ from `sparse_with22` there.
- M2 dz and camera dz: slopes 0.7-1.4 ± 0.5-1.0 in every scheme; the 37.5 µm steps are near
  the noise.

So the −0.54 µm/µm M2 dx against the camera dx Trim on science visits is not the model
inventing an M2 move for a camera move: on a commanded camera step it does not. On science
visits the camera Trim moves without the wavefront showing it (the loop is cancelling
something). Two readings: a real M2 decenter (sag) that 22/12 corrects partly with the camera,
which 22/14 now reports; or corner wavefront that is not hexapod motion (Z^other).

Next: tell the two apart on science visits: does the joint M2 decenter follow elevation and
rotator as a gravity sag would, and does it match the M2 LUT residual?

### 2026-12-25 — step 3c: corrected datum, 22/14 follows the Trim

Rerun of `joint_state.py` (run `20261225_joint_state`; `plan_3c_equations.md`
eqn 6): corrected datum Δp = Δp^RTV + Δp^coll − Δp^epoch (no Trim term), corner rows
weighted by `ogk_covariance d14s-T614` cwfs d2 OCS, σ_B = 0.1 arcsec, schemes 22/12 and
22/14 (`aos/joint_recovery_sim`). 28,068 visits, 27,404 with a plate solve (74 cut at
5 nMAD). Unweighted 22/12 reproduces `visit_dof d14sx-22_12` to 4.7e-11 (µm, deg).

- Δp now carries the Trim's pointing: epoch zero points B −18.6, −71.1 arcsec, C −3.0,
  −79.5 arcsec (cross-el, el); scatter 16.5, 14.8 arcsec nMAD.

| scheme | pointing residual nMAD [arcsec] | corner wavefront rms, median [µm] | χ²/(60 − n), OGK, median | pairs < 5 min: M2 dx, Cam dx change nMAD [µm] |
|---|---|---|---|---|
| 22/12 wf, unweighted | 25.0, 13.7 | 0.078 | 15.9 | 36, 192 |
| 22/12 wf | 25.9, 13.5 | 0.100 | 14.9 | 37, 203 |
| 22/12 wf+pt | 0.05, 0.03 | 0.146 | 18.9 | 13, 98 |
| 22/14 wf+pt | 0.02, 0.01 | 0.106 | 16.1 | 207, 97 |

- **22/14 wf+pt follows the Trim.** Its camera decenter tracks the camera Trim (dx: Pearson
  r +0.86, Spearman rho +0.86; dy: +0.91, +0.89; n = 27,404), where the wavefront-only state
  does not (dx r −0.09). The pointing says the camera moved as commanded.
- **To keep the wavefront, it moves M2 the other way.** Its M2 dx falls with the camera dx
  Trim: Huber slope −0.539 ± 0.004 µm/µm, r −0.62, rho −0.64; M2 dy −0.253, r −0.36. M2's own
  Trim scatters only 103 µm (dx) nMAD, but the joint M2 dx scatters 844 µm.
- So the fit explains a camera move the wavefront does not see by an uncommanded, opposite
  M2 decenter. That is the only way the model can, because it has no Z^other: the camera
  Trim chases corner wavefront that is not a camera decenter (step 3b, H2), and with
  Z^other = 0 the camera's real move must be cancelled in the wavefront by the pair.
- The wavefront cost is small (0.100 → 0.106 µm rms against weighted 22/12; χ²/dof 14.9 →
  16.1), and χ²/dof ≈ 15-16 in every scheme. The visit-to-visit noise is near the
  simulation (M2 dx pairs 207 µm against 167 predicted), so the χ² excess is a static or
  slow wavefront residual, not noise.

Next: the Trim ladders. A commanded camera dx step tells whether the joint fit's M2 moves
too (model wrong) or not. Then decide how Z^other enters the fit.

### 2026-12-24 — step 3c: cut on d

Rerun of `joint_state.py` (run `20261224_joint_state`, replaced): the outlier cut is now on
d itself, |d − epoch median| > 5 nMAD per axis (25.2, 25.0 arcsec; 87 visits cut), and
the cut on the joint residual is gone (Aaron). Pointing rows on 27,391 visits in every
scheme. d is 5.02, 4.98 arcsec nMAD (cross-el, el).

| scheme, σ_B [arcsec] | pointing residual d + Q(dev), nMAD [arcsec] | wavefront rms, median [µm] | joint − wf-only, nMAD: M2 dx, Cam dx [µm] | pairs < 5 min, nMAD of change: M2 dx, Cam dx [µm] |
|---|---|---|---|---|
| wavefront only | 12.91, 11.52 | 0.0777 | — | 36, 192 |
| 22/12, 2 | 6.73, 6.00 | 0.0878 | 53, 293 | 21, 112 |
| 22/12, 5 | 11.26, 10.04 | 0.0784 | 14, 79 | 32, 170 |
| 22/12 + 2, 2 | 0.18, 0.25 | 0.0778 | 457, 650 | 180, 73 |
| 22/12 + 2, 5 | 1.12, 1.53 | 0.0777 | 470, 668 | 181, 85 |

- **22/12, σ_B = 2:** the pointing moves mostly the camera decenter (dx 293 µm, dy 262 µm
  nMAD), at a wavefront cost: rms 0.0777 → 0.0878 µm, χ² per row (σ_z = 0.050 µm) 2.4 →
  3.1. Visit-to-visit scatter drops in both hexapods (Cam dx 192 → 112 µm, M2 dx 36 → 21
  µm), so the pointing removes noise from the state rather than adding it. The corner
  wavefront it gives up is 0.030 µm rms static (median over visits) and 0.027 µm rms
  varying (nMAD over visits).
- **22/12 + v20, v21:** as before. The two modes take the pointing at no wavefront cost,
  and the states move by 400-670 µm in the four decenters; M2 dx pair scatter rises to
  180 µm.
- The two schemes disagree on how big the hexapod correction is. The Trim steps (test 3)
  give a commanded truth to decide.

Next: test 3 (Trim ladders and the giant-donut steps), then visit pairs for the LUT.

### 2026-12-24 — step 3c: epoch zero point removed

Rerun of `joint_state.py` (run `20261224_joint_state`, replaced) with one constant per
axis per epoch subtracted from d (Aaron): B −9.26, −7.54 arcsec, C −14.66, −15.41 arcsec
(cross-el, el). d is then 5.0, 5.0 arcsec nMAD.

- The wavefront-only state predicts pointing Q(dev) of 13.9, 10.3 arcsec nMAD that d does
  not show (H1 residual d + Q(dev) 13.0, 11.6 arcsec), as in step 3b.
- **22/12:** within the 12 modes the pointing-sensitive directions are also seen by the
  wavefront, so pointing and wavefront disagree by about that 14 arcsec. The joint fit
  can only partly reconcile them (wavefront rms 0.0730 → 0.0772 µm on the kept visits,
  σ_B = 2), and the 5σ_B cut then drops the pointing rows on 15,530 of 27,478 visits
  (σ_B = 2) or 5,995 (σ_B = 5). The cut removes disagreement, not bad plate solves.
  Joint − wavefront-only: Cam dx 231 µm, Cam dy 153 µm, M2 dx 42 µm nMAD (σ_B = 2).
- **22/12 + v20, v21:** the zero point made little difference. The two added modes cancel
  the 12-mode state's pointing and fit d at a wavefront cost of 0.0001 µm rms: joint −
  wavefront-only 458 µm (M2 dx), 397 (M2 dy), 652 (Cam dx), 575 (Cam dy) nMAD; pointing
  residual 0.18, 0.25 arcsec (σ_B = 2), 1.12, 1.53 (σ_B = 5). Pairs under 5 min: M2 dx
  180 µm against 36 wavefront-only, Cam dx 73 against 192.
- So with the two modes the joint state is the 12-mode state with its pointing removed,
  plus d mapped into the M2-camera decenter-tilt combination. This is what step 3b's
  "dev is not physical" implies, now per visit.

Next:
- For 22/12, cut on d itself (bad plate solves) rather than on the joint residual.
- Visit pairs of the joint states for the revised LUT.

### 2026-12-24 — step 3c first pass: joint fit takes the pointing zero point

Step 3c, first pass (`plan_3c.md`; `joint_state.py`, run `20261224_joint_state`).
28,068 science visits in B (20260601-20260714) and C (20261026-20261219) with a corner
wavefront, 27,478 with a usable RubinTV plate solve. Wavefront rows weighted 1/σ_z,
σ_z = 0.050 µm (rms of the d14s-T614 d2 OCS diagonal); pointing datum
d = r + Q(collOffset) − Q(Trim) against the TPOINT model in force, σ_B = 2 and 5 arcsec.
The wavefront-only limit reproduces `visit_dof d14sx-22_12` to 7e-12 (µm, deg).

- **d carries the pointing model's zero point.** Median −9.3, −7.5 arcsec (cross-el, el)
  in B and −14.7, −15.4 arcsec in C; night medians scatter 3.8, 5.1 arcsec nMAD; within a
  night 4.1, 4.0 arcsec nMAD.
- **22/12:** the 12 modes cannot follow a −12 arcsec offset at a small wavefront cost, so
  the 5σ_B cut drops the pointing rows on 24,085 of 27,478 visits (σ_B = 2) and 16,304
  (σ_B = 5). Not usable as is.
- **22/12 + v20, v21:** the two added modes move the corner wavefront by only 0.005 µm rms
  while fitting the pointing to 0.18, 0.25 arcsec nMAD (σ_B = 2); no visit is cut. They
  take all of d, zero point included: joint − wavefront-only is 490-500 µm nMAD in M2 dx,
  360 in M2 dy, 700 in Cam dx and 530 in Cam dy. Visit to visit (pairs under 5 min) M2 dx
  scatters 180 µm against 36 µm wavefront-only; Cam dx 73 µm against 192.
- So in the +2 basis the per-visit state in those two modes is the pointing datum mapped
  into DOF, at about 40-60 µm of decenter per arcsec; it carries every TPOINT and mount
  error.

Next: decide how the datum's zero point is handled (per-epoch constant, per night, or
none) before the pair-based LUT step.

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
