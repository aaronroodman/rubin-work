---
study: sparse_fit
topic: smatrix
status: answered
question: "If the donut fit fits only the primary aberrations and fixes secondary and tertiary at the design intrinsic, is the optical state still constrained, and how does the fixed content leak into the primaries?"
answer: 'Piece 1: primary-only observability loses nothing for 22 DOF / 12 v-modes (min 0.99, dimensionless). Piece 2: the sparse Smatrix must come from Danish-fitted ray-traced responses (in-focus rows miss by 0.07 rigid body to 1.0-1.8 for B11-B20, relative); a side-averaged field model at kmax 30 predicts held-out FAM and CWFS responses to 0.016-0.035 relative (prod), and matches v13 rigid-body columns to cosine 0.971-1.000 after the dy/Ry sign fix. The matrices are the fitted_smatrix product; piece 3 continues in aos/miw_smatrix_consistency. Piece 4: Noll 2, 3 rows from the Danish fitted shift fill fitted_smatrix *_astro@20261222b; at ± the allowed range they differ from G-tilt by under 1% of the shift (hexapods) and 0.7 µm of image (bending).'
uses: {}  # reads no products; it is the source of fitted_smatrix
started: 2026-09-01
---

# `sparse_fit`: fitting only the primary aberrations

> **Code:** `code/analyze_sparse_fit.py` (piece 1); `code/donut_leakage.py`, `code/refit_images.py`, `code/merge_refit.py` (brute-force responses); `code/kmax_test.py`, `code/cwfs_compare.py`, `code/linearity_range.py`, `code/summary_pdf.py`, `code/dz_scan.py`, `code/validation_pdf.py` (analysis) · **Output:** `output/20261111_responses_ofcsign/responses.npz`, `output/20261111_summary/sparse_fit_summary.pdf`, `output/20261111_validation_ofcsign/sparse_fit_validation.pdf` · **Product:** `fitted_smatrix` (dense21, sparse_no22, sparse_with22)

## Question

If the donut fit fits only the primary aberrations and fixes secondary and tertiary at the design intrinsic, is the optical state still constrained, and how does the fixed content leak into the primaries?

## Current answer

Piece 1 (2026-09-01):

- **Primary and secondary are near-degenerate per DOF.** Nearly every DOF, bending modes and hexapod tilts especially, drives the primary and secondary of a family with field correlation about ±1 (Pearson r, dimensionless). Astigmatism first-to-second order from the tilts is −0.44 to −0.95 (cos) and −0.40 to −0.87 (sin), bracketing the MIW's −0.28 and −0.62. A small fit bias can then move power between orders, one route to the MIW radial-order correlations (`optatmo/miw_radial_correlations`).
- **Primary-only observability** (primary-only over full matrix, dimensionless): 22 DOF / 12 v-modes, median 1.00 and min 0.99 at both corner sensors and field-complete sampling. 50 DOF / 34 v-modes, median 0.97 and min 0.36 field-complete, median 0.96 and min 0.44 at the corners; the degraded DOF are M2 bending b10, b11, b14, b15, b19, b20. This is the no-leakage upper bound.

Piece 2, the sparse sensitivity (2026-11-11). Built by brute force, not from a leakage matrix: the L route left a 2–5% closure floor and needed Noll 153 (Log 2026-11-10). Ray-traced batoid donuts fit with Danish at 940 configurations × 50 DOF × 5 amplitudes, for fit sets prod, prod_z22 and dense21 (`output/20261111_responses_ofcsign`, DOF amplitudes in the ts_ofc sign convention). Relative errors are |difference| / RMS over FAM of |response| (dimensionless, median), prod:

- **The sparse Smatrix must come from the fitted responses.** The in-focus Smatrix rows miss them by 0.07 (rigid body), 0.5–0.6 (B1–B10) and 1.0–1.8 (B11–B20).
- **Field model:** field Zernikes to kmax 30 over the FAM grid predict held-out points to 0.016–0.023; kmax 91 gives 0.011–0.017. The floor is slope noise.
- **CWFS:** inside the ts_wep 1.725 deg cut, a single side-averaged Smatrix predicts the CWFS responses to 0.021–0.035, as well as one per side; per-corner averages 0.015–0.032. The CWFS detector shift against the FAM camera shift has no visible effect.
- **Linearity at the DOF range** (quadratic / linear change): bending B3 and up ≤ 0.005; M1M3 and M2 B1–B2 median 0.023–0.044, max 0.18. Rigid body is not measurable from these steps.
- dense21 is noisier: B11–B20 field-model errors 0.04–0.07, and M1M3 B13/B14/B19 and M2 B12/B13/B16/B17 0.2–0.5.
- **Sign and units against v13:** after the M2/Cam dy and Ry sign fix (Log 2026-11-11), rigid-body columns have cosine 0.9998-0.9999 (dense21) and 0.971-1.000 (prod) against v13, dimensionless. Singular value 1 is 17.40 against 17.43 for v13, µm per unit normalized DOF.
- **Non-linear terms:** the largest quadratic / linear change at +2 steps is in small DZ that respond mostly quadratically (2.7-5.0, dimensionless; 0.002-0.004 µm). Extrapolated to the v13 range, M2 dz and Cam dz DZ(12, Z6), DZ(6, Z6) and DZ(27, Z5) reach 1-4.5, but that is 260-400x past the measured step.

The three matrices are the `fitted_smatrix` product (`dense21`, `sparse_no22`, `sparse_with22`, build 20261114). Piece 3, the MIW on these matrices, continues in [`aos/miw_smatrix_consistency`](../../aos/miw_smatrix_consistency/study.md).

Piece 4, Noll 2, 3 rows from the Danish fitted shift (2026-12-22). The saved scan donuts refit at k = −2..2 at every FAM point, keeping Danish's fitted image shift (`refit_shift.py`, `merge_shift.py`, `output/20261222_shift_responses`); Danish position = chief ray + 50 µm per arcsec × shift. They fill pupil rows j = 2, 3 of `fitted_smatrix` `*_astro`@20261222. Per scan step, dense21 follows Z-tilt to 0.07-0.09 µm of image for hexapods, prod to 0.05-0.95 µm; bending modes carrying coma or high order differ by 2-17 µm per step, but at ± the allowed range by at most 0.7 µm (0.014 arcsec). The comparison with G-tilt is in [`smatrix/tilt_rows`](../tilt_rows/study.md).

Open here: when the donuts are regenerated (new batoid model, Danish obscuration), shrink the steps for M1M3 B15/B16 and M2 B19, and scan rigid-body DOFs over operating offsets.

## Log

### 2026-12-22 — piece 4: Danish-shift Noll 2, 3 rows

Danish fitted image shift of the saved scan donuts, for Noll 2, 3 rows (plan of
2026-12-22, with `smatrix/tilt_rows`).

- Subset test (Slurm 50585683, 228 configurations, k = ±1; runs `20261222_refit_shift`,
  `20261222_shift_analysis`; `5dd9953`, `62fab5a`): Danish position = chief + 50 µm per
  arcsec × fitted shift. Rolling a stamp +1 binned pixel gives +0.400 arcsec in dx (column)
  and dy (row). Hexapods: dense21 follows Z-tilt to 0.07-0.09 µm of image per step, prod to
  0.05-0.95 µm. Bending modes with coma or high-order terms: 2-4 µm per step (M1M3
  B6/B7/B15/B16/B20, M2 B6/B7), 11-17 µm (M2 B19/B20).
- At ± the ts_ofc allowed range the bending-mode Danish-shift − G-tilt difference is at most
  0.7 µm of image (0.014 arcsec), median over FAM points; Aaron chose the Danish-shift rows.
- Full FAM (Slurm 50598472, 100 tasks, 42-53 min each; `f350ab7`, `1f98578`): every FAM
  point, k = −2..2, run `20261222_refit_shift_fam`. Merged by `merge_shift.py` (`04321bf`)
  into `20261222_shift_responses`: nothing missing; lost points in at most 8 of 38500
  scans per fit set, all on ring r05 for M1M3 B15, B16.
- `fitted_smatrix` builder takes `shift_responses` for rows j = 2, 3 (`65020d9`); variants
  `dense21_astro`, `sparse_no22_astro`, `sparse_with22_astro` @20261222 (`1609c6e`).
- Fixed: `refit_shift.py` took k = −1 as nominal for the lost check and warm start before
  `f350ab7`. Slurm MaxArraySize is 100.
- The scan's 152 corner points are in DVCS (x, y swapped); `scan_points` reproduces them
  (`0ffecdc`).

### 2026-11-20 — CWFS points moved to CCS; leakage-route scripts removed

`code/donut_leakage.py` now gives batoid CCS field angles for the CWFS points
(`CORNERS` and `_cwfs_grid()`), by swapping cameraGeom DVCS x and y with
`rubinwork.common.frames.dvcs_to_ccs_field`. The 8 corner centres match the means of
the 6 x 3 CWFS grids to 0.0001 deg (field angle). The FITS header `THX_DEG`/`THY_DEG`
comments now say CCS. FAM and science points were already in CCS and are unchanged.

No rerun. Existing CWFS runs (the `bf_*` CWFS images, `cwfs_compare`) keep the
mirrored points: right radius and defocus side, but per-corner labels swapped across
field x = y. `fitted_smatrix` is unaffected.

Also removed the rejected leakage-route scripts `analyze_rt_l.py`, `diag_floor.py` and
`donut_leakage.sbatch` (`b4f37b6`); `analyze_bruteforce.py` now carries their `GROUPS`
and `NA` constants. Older Log entries name them as history.

### 2026-11-20 — CWFS points are in DVCS, not CCS: fix before a rerun

`code/donut_leakage.py` passes cameraGeom `FIELD_ANGLE` (DVCS) as batoid field angles,
in `CORNERS` and in `_cwfs_grid()`. batoid's frame is CCS, which is DVCS with x and y
swapped (`aos/docs/frame_conventions.md`). The CWFS points therefore sit at the right
radius and defocus side but mirrored across field x = y, off their half-chips. The FAM
grid, and so `fitted_smatrix`, is defined in batoid's frame and is unaffected. The CWFS
check compares the field model with responses at the same points, so its conclusion
likely stands; its per-corner labels do not. Before the next rerun, swap with
`rubinwork.common.frames.dvcs_to_ccs_field`, as `rubinwork.donut_sim.optics.corner_grid`
does. Not changed yet.

### 2026-11-17 — study closed: sign-fixed runs, piece 3 moved to miw_smatrix_consistency

Study closed at a concluding point. Status set to `answered`.

- The superseded pre-sign-fix runs (`20261111_responses`, `20261111_dz_scan`, `20261111_validation`) and `20261111_validation_test` are deleted. The live runs are `20261111_responses_ofcsign`, `20261111_dz_scan_ofcsign` and `20261111_validation_ofcsign`.
- `kmax_test.py`, `cwfs_compare.py` and `linearity_range.py` now default to `20261111_responses_ofcsign` (`ff8a0c1`). Their results use norms only, so the existing runs stand.
- Current answer now includes the sign fix, the v13 comparison, the non-linear terms and the `fitted_smatrix` product.
- Piece 3, the MIW on the fitted matrices, continues in `aos/miw_smatrix_consistency`.

Open, for a donut regeneration (new batoid model, Danish obscuration):
- smaller steps for M1M3 B15/B16 and M2 B19;
- rigid-body scans over operating offsets, to measure the hexapod dz non-linearity now only extrapolated.

### 2026-11-17 — closing pass: stale runs removed, answer updated

Closing pass. The superseded runs (`20261111_responses`, `20261111_dz_scan`, `20261111_validation`, `20261111_validation_test`) are deleted. `kmax_test.py`, `cwfs_compare.py` and `linearity_range.py` now default to `20261111_responses_ofcsign` (`ff8a0c1`). Their results use response norms only, so the existing runs stand.

Current answer updated with the sign fix, the v13 comparison and the non-linear terms. The matrices are the `fitted_smatrix` product (build 20261114); piece 3, the MIW on them, continues in `aos/miw_smatrix_consistency`.

Next, only if the donuts are regenerated (new batoid model, Danish obscuration):
- smaller steps for M1M3 B15/B16 and M2 B19;
- rigid-body scans over operating offsets, to measure hexapod dz linearity at range.

### 2026-11-14 — the Smatrix files are now the fitted_smatrix product

The three matrices are now the `fitted_smatrix` product, variants `dense21`, `sparse_no22` and `sparse_with22`, build `20261114` (current). Read with `fitted_smatrix.load(variant)`, or `fitted_smatrix.state_estimator(variant)`, which sets `zn_selected` to the fitted Noll indices. The builds match `20261114_smatrix_files` to 0 µm per DOF unit, so that run directory and `code/write_smatrix.py` are superseded. The field fit moved to `rubinwork.smatrix.field_fit`; `validation_pdf.smatrix` and `kmax_test.basis` call it, with unchanged output (0 µm per DOF unit).

### 2026-11-14 — Smatrix files for dense21, sparse_no22 and sparse_with22

`code/write_smatrix.py` writes the Danish-fit Smatrix of each fit set (side-averaged FAM field fit, kmax 30) to `20261114_smatrix_files/<name>/`. prod is renamed `sparse_no22`, prod_z22 `sparse_with22`. Each has:
- `ofc/`: the v13 OFC config directory with `lsst_sensitivity_dz_31_29_50.yaml` replaced, for `aos_state.make_state_estimator(config_dir=...)`;
- `smatrix_dz_31_29_50_r_<name>.npy` and `.fits`, the `compute_smatrix` format;
- `noll.txt`, the fitted pupil Noll indices (dense21 21, sparse_no22 14, sparse_with22 15). Other pupil rows are zero, so a solve must set `zn_selected` to these. dense21 equals the default `ZK_NOLL`.

Reloaded through `StateEstimator`, the matrices match to 0 µm per DOF unit. Singular value 1 is 17.38-17.40 against 17.43 for v13 on the same Zernikes (µm per unit normalized DOF).

### 2026-11-11 — DOF sign fix (M2/Cam dy, Ry) and validation PDF, 50-DOF gallery

**DOF sign error found and fixed.** Against the ts_ofc v13 Smatrix, M2 dy, M2 Ry, Cam dy and Cam Ry had Smatrix columns of the opposite sign and equal magnitude: cosine -1.000, magnitude ratio 0.99-1.00 (dimensionless). All other DOF had positive cosines.

The cause is documented in `smatrix/docs/conventions.md`: batoid_rubin ZCS and the v13 matrix differ by a sign on those four DOF. `rubinwork.smatrix.compute_smatrix` negates them (`OFC_Y_SIGN_FLIP`). This study built its optics with the same ZCS builder in `donut_leakage._optic` but did not apply the flip.

The fix (`9fcced4`) needs no regeneration, because the scans are symmetric (k = -2, -1, +1, +2):
- `_optic` now takes amplitudes in the ts_ofc convention, and new donut files carry `DOFSIGN = 'OFC'`.
- Readers negate the amplitudes of files without that key (`refit_images`, `merge_refit`, `dz_scan`).

Rerun as `20261111_responses_ofcsign` and `20261111_dz_scan_ofcsign`. Rigid-body columns against v13 now have cosine 0.9998-0.9999 for dense21 and 0.971-1.000 for prod (dimensionless). The kmax, CWFS and linearity results use norms only and are unchanged. `20261111_responses`, `20261111_dz_scan` and `20261111_validation` are superseded.

Validation PDF `20261111_validation_ofcsign/sparse_fit_validation.pdf`, 100 pages:
- Gallery: 50 pages, one per DOF. Each shows the donut at +2 and -2 steps and their difference, and per fit set the model and data - model at both signs. The field point is the FAM ring-4 point (field radius 1.058 deg) with the largest sum of squares of image(+2) - image(-2).
- Non-linear terms, now ranked two ways, each with the quadratic at 5 sigma:
  - The term's own quadratic / linear change at +2 steps, with no slope cut. The earlier 0.1-of-largest slope cut is why M2 dz and Cam dz DZ(6, Z6) (slope 0.006 of the DOF's largest, quad / lin 0.48) were missed. Without it, the top terms are small DZ that respond mostly quadratically: quad / lin 2.7-5.0 (dimensionless), quadratic change 0.002-0.004 µm at +2 steps. Examples: M2 B5 and M1M3 B3 DZ(27, Z5), M2 dz and Cam dz DZ(27, Z5) and DZ(12, Z6). Their v13 slopes are near zero.
  - Impact: the quadratic change over the DOF's total linear DZ change at the v13 range. Led by Cam dz and M2 dz DZ(12, Z6), DZ(6, Z6) and DZ(27, Z5) at 1-4.5 (dimensionless). This is extrapolated by the quadratic over 260-400x the +2 step, so it is not a measurement. Rigid-body scans at operating offsets are needed.
- SVD: v-modes numbered from 1, with guide lines every 10 modes.

### 2026-11-11 — validation PDF revised: v13 slopes, non-linear terms, k 1-6 maps

Validation PDF revised (`20261111_validation`, now 56 pages):

- dense21 DZ pages: added the ts_ofc v13 in-focus slope (green dotted), with the ratio Danish / v13 in each title.
- Per fit set, two pages of the 10 most non-linear DZ terms. Each term has a quadratic significant at 5 sigma and a slope at least 0.1 of its DOF's largest. One page ranks them by quadratic / linear change at +2 steps (measured), the other at the v13 DOF range (extrapolated by the quadratic).
  - At +2 steps the top terms are high bending modes, at 0.03-0.10 (dimensionless; prod: M1M3 B12, M2 B18; dense21: M2 B16, M1M3 B20).
  - Their range is about 27x below the +2 step (M1M3 B12), so at range they fall to 0.001-0.003.
  - At range only M2 dz and Cam dz DZ(1, Z4) matter: 0.12-0.19 for prod_z22 and dense21. For prod they are 0.08-0.13 at 4.2-4.4 sigma, below the cut.
  - B1-B2 quadratics in DZ are not significant (-0.6 to 0.2 sigma; at range below 0.001). The per-point 0.02-0.04 for B1-B2 in the range-scaled linearity entry is probably noise inflating a vector norm.
- SVD: Vh, U, S N and the v13 overlap each on their own page. U and S N show field k 1-6 only, with one row per DZ(j, k).

### 2026-11-11 — validation PDF: donut gallery, DZ vs DOF, v-mode SVD

Validation PDF `20261111_validation/sparse_fit_validation.pdf`, 41 pages: process summary; six-donut gallery; DZ against DOF amplitude; v-mode SVD. Scripts `dz_scan.py` (run `20261111_dz_scan`, per-point FAM scan Zernikes, lost fits NaN) and `validation_pdf.py`.

- Gallery: six donuts at +2 steps, each refit with prod, prod_z22 and dense21 (FAM centre M2 dz; FAM ring 5 M1M3 B15; R04_SW0 Cam dx; R40_SW1 M1M3 B3; FAM edge M2 B4; science point M2 B16). On fam_r05_a14_extra B15, residual RMS / peak data pixel is 0.013 (prod) and 0.009 (dense21), dimensionless. The DOF signal (perturbed minus nominal) is reproduced to a few % of its peak.
- DZ against DOF: the four largest DZ per DOF. Points are the side-averaged FAM field fit (kmax 30) at k = -2..+2 steps, rescaled to the FAM-mean step. Quadratic / linear change at +2 steps over the 200 plotted DZ: median 0.0003 (prod, prod_z22) and 0.0009 (dense21), max 0.47 (dimensionless). The max is the small third DZ of M2 dz (slope 9e-5 µm/µm against 0.015 for the largest), so it is noise.
- SVD: our Smatrix (31 field x 29 pupil x 50 DOF, µm per DOF unit) set as `ofc_data.sensitivity_matrix` in the v13 `StateEstimator` (all 50 DOF, range0.5_fwhm-0.15). Singular value 1 is 17.40 (prod) against 17.43 for v13 with the same pupil terms, in µm per unit normalized DOF, which confirms units. Smallest over largest singular value: 6.4e-5 (prod), 8.2e-5 (prod_z22), 1.8e-4 (dense21), dimensionless. V-mode overlap with v13 modes i-1..i+1 (dimensionless): mode 1 1.00, modes 2-3 0.42, modes 4-12 0.87-1.00. Modes 2-3 differ from v13.

### 2026-11-11 — write-up of piece 2: brute-force sparse responses

Write-up of piece 2. Current answer rewritten from the Log entries below. Summary PDF
`output/20261111_summary/sparse_fit_summary.pdf` (`code/summary_pdf.py`, `541f985`):
a text page, the field-model and CWFS errors per DOF, and nonlinearity at the range per DOF.

![field-model error per DOF](figures/field_model_error.png)

Commits this session: `60c6694` (fwhm guard, refit), `3fc8f9b` (merge), `dba0fcb`
(kmax test), `64f1af0` (CWFS), `5297ff7` (linearity), `541f985` (summary).

Decided and dropped:

- Paired intra/extra Danish fits of the CWFS images: dropped (Aaron). Single-side fits
  averaged per corner already match a single Smatrix to 0.015-0.032 (prod).
- Extending the FAM grid past 1.75 deg: not needed, since ts_wep cuts CWFS donuts at 1.725 deg.
- Steps tied to the DOF range: rejected 2026-11-10 (B12 and up would sit under the fit noise).
- Leakage-matrix route (A_sparse = G @ dTA): rejected 2026-11-10 for brute force.

Next:

- Piece 3: build the sparse Smatrix (field Zernikes, kmax 30, side-averaged) from
  `responses.npz` and rebuild the sparse MIW.
- On regeneration (new batoid model, Danish obscuration): smaller steps for M1M3 B15/B16
  and M2 B19; rigid-body scans over operating offsets.
- Possibly raise the inexact Danish analytic Jacobian and the false minima with Josh Meyers.

### 2026-09-01 — backfilled from docs and history

Backfilled 2026-10-18 from [`../vmode/vmode.md`](../vmode/vmode.md), "Sparse-fit findings", and commit history; split out of the old `vmode` study in the phase 5 triage and converted as active. `analyze_sparse_fit.py` moved here from `smatrix/code/vmode/`; run it from `smatrix/` (`python sparse_fit/code/analyze_sparse_fit.py`), output to `smatrix/output/vmode/`.

Retracted on the way: "production zeroes coma2/tref2/astig3/tet2" (that was the non-loaded `new_measured` file), and an early observability run that used the default `zn_idx`.

Next: piece 2, then piece 3.

### 2026-11-06 — plan for pieces 2 and 3

The fit set is Noll 4 to 11, 14, 15, 20, 21, 22 and 27, 28, the `fam_tables` `d13-sparse` set plus Z22, which has a particular M1M3 thermal-gradient sensitivity; `d13-sparse` itself is run alongside for comparison. An orthogonal fit of the optical path difference (OPD) gives no leakage: on the annulus the annular Zernikes are orthogonal, so the sparse rows equal the dense rows. The leakage comes from fitting donut images.

`code/donut_leakage.py` follows ts_wep's Danish setup: noise-free model donuts from the defocused Batoid `zernikeTA` to Noll 78, binned ×2, fit with the sparse set free and every other term at the nominal Batoid model. Per point it gives the dense in-focus rows, the direct sparse sensitivity of all 50 DOF, and `L[j_fit, j_other]` for the unfitted terms Noll 4 to 28. The check is `A_direct = A_dense[fit] + L @ A_dense[other]`, at the 8 corner half-chips and at 9 science points (thx, thy each -0.75, 0, +0.75 deg; intra and extra).

Smoke test at (0.75, 0) deg extra-focal: the leakage pairs each secondary term with the primary term of the same symmetry, Z12/13 to Z6/5 and Z16/17 to Z8/7 at about 4.8 (dimensionless, µm fitted per µm injected), Z23/24 to Z5/6 at about 8. For M2 Rx the dense rows miss the direct result by 7.3% (relative norm); adding `L` brings that to 2.0%.


### 2026-11-09 — first full leakage run (job 44033445, run `20261109_donut_leakage`)

All 26 configurations and 50 DOF finished in 3 min. The nominal fit returns the intrinsic to < 4e-8 µm. Residual |A_direct − model| / |A_direct| (dimensionless, per DOF), median over configurations, fit set `prod_z22`:

| DOF group | model A_dense[fit] | model A_dense[fit] + L @ A_dense[other] |
|---|---|---|
| M2 hexapod | 0.072 | 0.020 |
| camera hexapod | 0.042 | 0.006 |
| M1M3 B1–B10 | 0.49 | 0.12 |
| M1M3 B11–B20 | 1.51 | 0.67 |
| M2 B1–B10 | 0.57 | 0.16 |
| M2 B11–B20 | 0.95 | 0.57 |

`prod` gives nearly the same numbers. The rigid-body DOF close with L; the bending modes do not. The likely cause is that the bending modes change Noll terms above 28, which leak into the fit and which L (injections in Noll 4–28 only) does not cover. Next: extend A_dense and L to Noll 78, the reference model's jmax.

### 2026-11-09 — leakage with dense rows and L to Noll 78 (job 44041372, run `20261109_donut_leakage_j78`)

Same residual as above, median over the 26 configurations, fit set `prod_z22` (`prod` within 0.01):

| DOF group | A_dense[fit] alone | with L, Noll 4–28 | with L, Noll 4–78 | with L, Noll 4–78, 90th percentile |
|---|---|---|---|---|
| M2 hexapod | 0.066 | 0.020 | 0.015 | 0.025 |
| camera hexapod | 0.042 | 0.006 | 0.006 | 0.023 |
| M1M3 B1–B10 | 0.49 | 0.12 | 0.030 | 0.31 |
| M1M3 B11–B20 | 1.51 | 0.67 | 0.18 | 0.44 |
| M2 B1–B10 | 0.56 | 0.16 | 0.054 | 0.64 |
| M2 B11–B20 | 0.95 | 0.57 | 0.19 | 0.58 |

Leakage from Noll 29–78 explains most of the bending-mode mismatch. The tails are not small-denominator cases: the worst are corner half-chips (R40_SW1 M1M3 B15, residual 5.0 against |A_direct| 2.9, µm per µm). Intra-focal configurations are worse than extra-focal (median per configuration 0.07–0.15 against 0.05–0.08). A likely cause is that the model uses in-focus Zernike changes while the donut sees the defocused (TA) wavefront; not yet tested. A_direct itself is the sparse sensitivity at these points and does not depend on the model.

### 2026-11-09 — step size, central differences, defocused model input

At the worst corner (R40_SW1) the 0.05 µm step is already nonlinear: the fit gives the same answer from different starting points, but |Δz|/step for M1M3 B15 is 1.79–1.83 µm per µm for steps up to 0.1 µm and jumps above that. `DZ_TARGET_UM` is now 0.01, and A_direct, L and the model inputs use central differences. `donut_leakage.py` also records the defocused changes per DOF: `dTA` (the `zernikeTA` fit, as the ts_wep reference) and `dOPD` (the defocused wavefront, `zernikeGQ`).

Residual / |A_direct| (dimensionless) at R40_SW1, fit set `prod_z22`:

| model input | M2 Rx | M1M3 B15 | M2 B7 |
|---|---|---|---|
| in-focus A_dense | 0.013 | 0.22 | 0.68 |
| defocused dOPD | 0.014 | 0.21 | 0.68 |
| defocused dTA | 0.015 | 0.053 | 0.18 |

Caveat: the test donuts are drawn by Danish from TA coefficients, so closure with dTA is partly by construction. The real test is a donut ray-traced by batoid, or drawn from the defocused OPD.

### 2026-11-09 — ray-traced and OPD-drawn test donuts

`donut_leakage.py` now fits three kinds of test donut: Danish drawn from the defocused TA fit (`A_direct`), Danish drawn from the defocused OPD (`A_direct_opd`), and batoid ray-traced (`A_direct_rt`). The ray-traced donut uses a fixed 1024² pupil grid (0.47M unvignetted rays, no photon noise), cloud-in-cell deposit on a 5× oversampled grid, a Kolmogorov 1.0 arcsec blur and 2× binning, centred on its own chief ray. Batoid focal-plane x, y map to Danish columns, rows with no flip: on difference images for M2 dx, dy and Rx at (0.9, 0.35) deg and R40_SW1, identity gives |ΔR − ΔD| / |ΔD| = 0.22–0.31 against ≥ 0.35 for any other orientation.

Smoke test (R40_SW1 and sci_p0_extra, M2 Rx, M1M3 B15, M2 B7), residual / |A_direct_rt| with L:

| model input | R40_SW1 | sci_p0_extra |
|---|---|---|
| in-focus A_dense | 0.033, 0.26, 0.85 | 0.053, 0.11, 0.42 |
| defocused dOPD | 0.034, 0.25, 0.85 | 0.053, 0.11, 0.42 |
| defocused dTA | 0.036, 0.040, 0.21 | 0.053, 0.10, 0.40 |

dTA is the right input for the ray-traced truth too, as ts_wep's choice of a TA reference implies. The ray-traced and TA-drawn A_direct differ by 3.9–7% for M2 Rx and B15 and by 29–37% for M2 B7 (|A| 0.2–0.4 µm per µm). For M2 Rx the ray-traced response is 2.3% (R40_SW1) and 3.7% (sci_p0_extra) smaller in norm.

### 2026-11-09 — full run with ray-traced truth (job 44049602, run `20261109_donut_leakage_rt`)

All 26 configurations, 50 DOF, 21 min. Residual / |A_direct_rt| (dimensionless), median over corners | science points, fit set `prod_z22`:

| DOF group | dTA[fit] alone | A_dense + L | dTA + L | TA-drawn vs ray-traced |
|---|---|---|---|---|
| M2 hexapod | 0.098, 0.093 | 0.049, 0.044 | 0.048, 0.044 | 0.059, 0.052 |
| camera hexapod | 0.066, 0.104 | 0.059, 0.045 | 0.059, 0.045 | 0.062, 0.046 |
| M1M3 B1–B10 | 0.48, 0.55 | 0.035, 0.039 | 0.033, 0.041 | 0.033, 0.038 |
| M1M3 B11–B20 | 1.59, 1.49 | 0.115, 0.085 | 0.065, 0.082 | 0.053, 0.062 |
| M2 B1–B10 | 0.57, 0.59 | 0.061, 0.039 | 0.033, 0.040 | 0.032, 0.039 |
| M2 B11–B20 | 0.94, 0.96 | 0.210, 0.075 | 0.071, 0.076 | 0.048, 0.048 |

With dTA + L the decomposition closes to 3–8% everywhere. That floor is the Danish-drawn against ray-traced difference, because L is measured with Danish-drawn injections. The worst single DOF are B6 and B7 of both mirrors (median 0.23–0.30), whose sparse response is small (|A_direct_rt| about 0.3 µm per µm).

**L depends only on field radius and defocus side.** Raw L differs by 35–85% (Frobenius, relative to the group mean) between points at the same radius. Rotated into a frame with the field point on +x, it agrees to 0.2–1.2%. The radial dependence is strong: 54% from 0 to 0.75 deg, 73% from 0.75 to 1.06 deg, 80% from 1.06 to 1.64 deg (extra-focal). So a full-field sparse matrix needs L on a radial grid per defocus side (L costs an estimated 2–4 min of one CPU per point, not yet timed) and dTA at every field point, which batoid gives quickly.

### 2026-11-10 — spiders, mask consistency, ray-traced L (smoke run `20261110_smoke_rt_l`)

- Danish fits already had spiders on (`spider_angle=0.0`; Danish skips them only for `None`).
  Batoid's design `LSST_r.yaml` has no spider, so the ray-traced donuts had none. The ray
  trace now masks the ts_wep `Spider_3D` vanes on the stop plane (z = 0.439 m) with Danish's
  own vane projection (`code/pupil_masks.py`), at the same `SPIDER_ANGLE` = 0 deg.
- Mask consistency: Danish's circular masks (ts_wep mask file) against batoid design
  vignetting, at all 26 configurations: rays clear in one and blocked in the other are
  ≤ 2e-4 of the rays inside the M1 edge (dimensionless). Both are the design, consistently.
- Spider shadow image (spider on minus off), Danish vs ray trace, 6 configurations:
  Pearson r = 0.93–0.96 (n = 6561 pixels); ray-traced shadow total |flux| 9–22% larger.
- Ray-traced L: a stop-plane `batoid.OPDScreen` with one annular Noll j (4..78), ±0.01 µm.
  It moves the defocused TA term j by −0.01 µm and every other term by < 1e-5 µm.
  `G_rt = F M^-1` (F: fit change per injection, M: ΔTA per injection) is the fit response
  per TA term; prediction `A_sparse = G_rt @ dTA`.
- Smoke, R44_SW0, residual / |A_direct_rt| (dimensionless), fit set prod:
  M2 dz 0.022, M2 Rx 0.017, M1M3 B6 0.061; with Danish-drawn L 0.040, 0.042, 0.211.
  max |G_rt[:, fit] − I| = 0.046 (prod), 0.20 (prod_z22). 794 s on 1 CPU for 3 DOF.

### 2026-11-10 — full run with ray-traced L (job 44167231, run `20261110_donut_leakage_rt_l`)

26 configurations, 31 min on 26 CPUs. Truth is the spider-masked ray-traced fit. Median
residual / |A_direct_rt| (dimensionless), corners (n=8) | science (n=18), fit set prod
(`code/analyze_rt_l.py`):

| DOF group | G_rt @ dTA | dTA + Danish-drawn L | dense rows only |
|---|---|---|---|
| M2 hexapod | 0.027 \| 0.051 | 0.037 \| 0.034 | 0.082 \| 0.080 |
| camera hexapod | 0.021 \| 0.030 | 0.041 \| 0.036 | 0.060 \| 0.121 |
| M1M3 B1–B10 | 0.027 \| 0.026 | 0.029 \| 0.030 | 0.48 \| 0.54 |
| M1M3 B11–B20 | 0.036 \| 0.049 | 0.052 \| 0.071 | 1.51 \| 1.52 |
| M2 B1–B10 | 0.033 \| 0.034 | 0.027 \| 0.031 | 0.56 \| 0.57 |
| M2 B11–B20 | 0.043 \| 0.054 | 0.056 \| 0.057 | 0.95 \| 0.98 |

- Worst DOF with G_rt (median over 26): M2 B7 0.215, M2 B6 0.198, M1M3 B6 0.154, M1M3 B7 0.141.
- Ray-traced L helps by about 1 point on most groups, not more. A 2–5% floor remains that a
  linear response to TA Noll 4..78 does not capture; not yet identified.
- G_rt on the fitted terms: diagonal 0.98–1.00 median (range 0.97–1.09 over 26); largest
  off-diagonal 0.08 (Z5 row, prod), 0.14 (Z4 row, prod_z22: Z4–Z22 mixing).
- G_rt field symmetry: rotated into the field-on-+x frame, equal-radius points agree to
  0.2–1.1% (RMS deviation over RMS mean, n = 4 per group); raw spread 6–76%.

### 2026-11-10 — the closure floor and B6/B7 (`code/diag_floor.py`, run `20261110_diag_floor_smoke`)

R44_SW0, residual / |A_rt| (dimensionless). "Screen to J" is a stop-plane OPD screen tuned
to reproduce the DOF's change in defocused TA, Noll 4..J.

| | M2 Rx | M2 B7 |
|---|---|---|
| real DOF vs screen to 78 | 0.013 | 0.052 |
| real DOF vs screen to 153 | 0.012 | 0.0014 |
| screen vs G_rt @ dTA | 0.010 | 0.074–0.108 |

- B7: TA above Noll 78 is 0.12% RMS of Noll 4..78 but moves the fit by 5%; to Noll 153 the
  screen reproduces the DOF to 0.14%.
- G_rt columns are noisy, not nonlinear: at injection amplitudes 0.0025, 0.01, 0.04 µm the
  column changes by 1.5–7% for strong columns and 23–37% for weak ones (Noll 66, 78),
  without growing with amplitude. Implied fit noise about 1e-4 µm per ray-traced fit.
  Summing 75 noisy columns gives the B7 miss.
- M2 Rx keeps 1.2% at any order: a vignetting change, which no screen represents.
- Conclusion: the L route would need Noll 153 (150 injections), much quieter G columns,
  and still leaves about 1% on rigid DOFs at corners. Switch to brute force.

### 2026-11-10 — dense 21-term fit against the dense Smatrix rows (job 44171999, run `20261110_bruteforce_check`)

Ray-traced donuts, no L; fit sets prod, prod_z22 and dense21 (Noll 4–19, 22–26); 25 min.
Median |A_rt − A_dense[fit]| / |A_rt| (dimensionless), corners (n=8) | science (n=18);
`A_dense` is the in-focus change the dense Smatrix holds (`code/analyze_bruteforce.py`):

| DOF group | dense21 | prod |
|---|---|---|
| M2 hexapod | 0.075 \| 0.050 | 0.082 \| 0.080 |
| camera hexapod | 0.069 \| 0.051 | 0.060 \| 0.121 |
| M1M3 B1–B10 | 0.126 \| 0.090 | 0.48 \| 0.54 |
| M1M3 B11–B20 | 0.96 \| 1.19 | 1.51 \| 1.52 |
| M2 B1–B10 | 0.136 \| 0.115 | 0.56 \| 0.57 |
| M2 B11–B20 | 0.94 \| 0.98 | 0.95 \| 0.98 |

- For B11–B20 the dense fit response points elsewhere: cosine(A_rt, A_dense[fit]) median
  0.42 (M1M3), 0.30 (M2), with |A_rt| / |A_dense[fit]| 0.92 and 1.56 (dimensionless).
- Mechanism, M1M3 B11 on axis: wavefront change per µm Z6 +2.55, Z12 −1.81, Z24 +0.45,
  Z38 −0.091 µm. The dense21 fit returns Z6 −0.20 µm (ray-traced; −0.02 Danish-drawn).
  A Danish-drawn Z38 injection moves the dense21 Z6 by 26 µm per µm (Z12 −5.4, Z24 +2.1).
  Danish fits ray slopes; slopes of Zernikes with the same m and different n are not
  orthogonal, so an unfitted high-n term leaks into fitted lower-n terms, with a
  coefficient that grows with n. In prod, Z12, Z24, Z38 → Z6: 5.0, 8.7, 17.6 per µm.
- Danish-drawn and ray-traced agree on this (B11 dense21 Z12 −1.29 vs −1.26 µm per µm),
  so it is the estimator, not the image model.
- Step check, |A(step) − A(2 step)| / |A| median: 1–2% for prod and prod_z22, 3–8% for
  dense21 (worst M2 B16 0.19).

### 2026-11-10 — fit convergence, linearity and step size (R44_SW0, `code/scan_test.py`)

- **Danish fit stopping.** `least_squares` stops on `xtol` (status 3) after ~17 evaluations;
  restarts land 1e-4–1e-3 µm apart at equal cost. Danish's analytic Jacobian differs from
  finite differences of its own model by 0.1–4.7% per parameter (high-order Zernikes worst).
  A second `least_squares` pass with a `3-point` Jacobian and explicit scaling is now in
  `fit()`; Gauss-Newton polishing with the analytic or a numerical Jacobian did not help.
- **Model image** is smooth in the Zernikes (second differences scale as h² down to 1e-6 µm,
  with a small kink near 1e-3 µm). Danish 1.4.0 gives identical images; draw 5 vs 6 ms,
  Jacobian 12 vs 13 ms (1.4 vs 1.3) for the 21-term model.
- **Linearity**, 5 amplitudes k = −2..2 × step, quadratic fit; quadratic term and RMS scatter
  about the quadratic, each over the linear change at the largest amplitude (dimensionless,
  vector norms over fitted terms), ray-traced:

| DOF, fit set | step ×1: quad, scatter | step ×4: quad, scatter | slope change ×1 → ×4 |
|---|---|---|---|
| M2 Rx, dense21 | 0.027, 0.021 | 0.026, 0.008 | 0.2% |
| M1M3 B14, prod | 0.032, 0.004 | 0.032, 0.015 | 1% |
| M1M3 B14, dense21 | 0.121, 0.100 | 0.276, 0.053 | 13% |

- B14 with the dense fit is nonlinear and noisy at any step: most of its wavefront is above
  Noll 26 and reaches the fitted terms through leak coefficients of 10–26. A linear Smatrix
  column describes it poorly. Earlier per-term deviation numbers (17-point scans) were
  normalized per term and overstated the problem; ignore them.

### 2026-11-10 — brute-force design and smoke runs

- Five-point mode: ray-traced fits at k = −2..2 × step (step ×2, 0.02 µm RMS in-focus Noll
  4..78 change per step); slope, quadratic term, curvature and scatter saved per DOF,
  configuration and fit set. Donuts saved as `donuts_<config>.fits` (NOMINAL; STEPS
  (ndof, 4, 81, 81) at k in header STEPS_K; DOFS table).
- The second fit pass (numerical Jacobian) changed no slope, curvature or scatter at the
  1e-3 level on R44_SW0 (M2 Rx, M1M3 B14, M2 B17) and costs 46% more; off by default.
- R44_SW0, step ×2, ray-traced, curvature | scatter (dimensionless, as above): prod M2 Rx
  0.013 | 0.010, B14 0.036 | 0.003, M2 B17 0.035 | 0.010; dense21 M2 Rx 0.033 | 0.009,
  B14 0.26 | 0.064, M2 B17 0.47 | 0.041.
- Field sets: `check` 26, `fam` 770 (385 Gauss-Legendre points × 2 sides, camera shift),
  `cwfs` 144 (6 × 3 per half-chip from cameraGeom, Detector shift); `all` 940.
- Cost about 28 s per DOF per configuration on one CPU: about 370 CPU-hours for 50 DOF.
  `bruteforce.sbatch`: one job per 5-DOF block, 48 CPUs, Danish 1.4.0 from
  `/sdf/group/rubin/u/roodman/LSST/packages/danish_1.4.0`.

### 2026-11-10 — scan amplitude against DOF range

- \|+2 step / range\| (dimensionless; batch-run +2 step over the ts_ofc v13 range: hexapod
  stroke for rigid body, (force range / 20) / peak force per µm for bending, IM basis):
  rigid body 0.0025–0.20 (Cam dx/dy the largest); M1M3 B1–B2 0.28, B3–B11 1.9–10.8,
  B12–B20 16–77; M2 B1–B2 0.19, B3–B13 1.3–12.5, B14–B20 23–111.
- The dense21 nonlinearity is at unreachable amplitudes. Curvature scales with amplitude;
  at the range B14 is 0.016 and M2 B17 0.018 (quadratic over linear, dimensionless).
- Steps tied to the range would leave B12+ under the 1e-3 µm fit noise. Decision: keep
  the wavefront-based steps; report linearity scaled to the range,
  curvature × range / (+2 step).

### 2026-11-11 — brute-force run (jobs 44234915-44234924), false minima, refit

- 8 of 10 jobs completed in 51-93 min. DOF 20-24 and 25-29 hit the 4 h limit at 129 GB
  and 97 GB: one worker each hung on FAM ring 5 extra-focal (2 and 1 configurations).
- Cause: Danish false minima. Some cold-start fits end at fwhm 2.5-3.5 arcsec with cost
  ~1000x the nominal fit's (good fits: fwhm 0.96 arcsec, truth 1.0). On the way, trial
  steps toward fwhm -> 0 make galsim allocate tens of GB for the atmosphere kernel.
  `fit()` now rejects steps with fwhm < 0.2 arcsec; unaffected fits are bit-identical.
- The 3 missing configurations were rerun locally with the guard
  (`20261111_bf_fill_dof20_24`, `20261111_bf_fill_dof25_29`).
- Scatter > 0.2 (RMS about the quadratic / linear change, dimensionless): prod 3,
  prod_z22 5, dense21 586 of 46985 scans. The worst dense21 case (M1M3 B13 at
  fam_r00_a08_intra) is not a false minimum: the dense21 linear change is 10.7 nm at
  +2 steps (prod 186 nm) and the response is mostly quadratic.
- `code/refit_images.py` refits the saved donuts, logging cost and fwhm per image. A lost
  fit (fwhm off by > 0.2 arcsec or cost > 200x nominal) is retried warm-started from the
  nominal fit; the lower cost wins. Warm alone also falls into false minima (dense21 at
  -2 steps: fwhm 2.46 arcsec), so both are needed. Batch: `refit.sbatch`.

### 2026-11-11 — refit (jobs 44309417-44309429), merged responses

- 10 refit jobs, 18-22 min each, 940 configurations per block. Warm retries per fit set
  (of 188000 images): prod 12, prod_z22 17, dense21 73.
- 46 fits stay lost after cold and warm starts (fwhm 1.2-6.5 arcsec, nominal 0.96). Not
  false minima: the wavefront is beyond the fitted terms. Mostly M1M3 B15 (DOF 24) on FAM
  ring 5, azimuths a14-a21, at ±2 steps (step amplitude about 20-70x the DOF range); a
  few M1M3 B16 (DOF 25) at ring 5 and M2 B19 (DOF 48) at ring 1.
- `code/merge_refit.py` drops lost points (fwhm off nominal by > 0.2 arcsec) and fits the
  rest; `ndrop` records how many. The cost > 200x rule is not used here: the sci_00 B15
  fits at ±2 steps reach 210-265x with good fwhm.
- **If the donuts are regenerated** (new batoid model, Danish obscuration): reduce the
  step for M1M3 B15 and B16 and M2 B19, and check the other high bending modes at FAM
  ring 5, so the ±2-step fits stay found.
- Merged run `20261111_responses` (`responses.npz`, all 940 x 50 scans): scans with
  dropped points prod 4, prod_z22 6, dense21 9 of 47000; 2+ dropped prod 4, prod_z22 3,
  dense21 4.

### 2026-11-11 — field model kmax test (`code/kmax_test.py`, run `20261111_kmax_test`)

- Per fit set and side, the responses are fit over the FAM points with field Zernikes
  1..kmax (R_outer 1.75 deg) and predicted at held-out points. Relative error =
  |pred - true| / RMS over FAM of |true| (dimensionless, norm over fitted terms).
- prod, median over DOF groups: FAM 5-fold by spoke 0.016-0.023 at kmax 30 and
  0.011-0.017 at kmax 91; science points 0.006-0.016. The in-sample residual, scaled by
  sqrt(n / (n - kmax)), is about the same (0.009-0.021), so the floor is white slope
  noise, not missing field terms. kmax above 30 gains little except for camera dx/dy
  and M1M3 B15/B16/B20.
- CWFS points against FAM cross-validation at the same radius (prod, kmax 91, rigid
  body | bending): r 1.5-1.65 deg 0.030 | 0.029, r 1.65-1.75 deg 0.031 | 0.032, FAM
  1.6-1.75 deg 0.034 | 0.028. Detector shift against camera shift adds nothing visible.
  Beyond the outermost FAM ring (r 1.75-1.83 deg, 24 points) the error is 0.11 | 0.13 at
  kmax 91 and 0.19 | 0.14 at kmax 30: extrapolation.
- dense21 M1M3 and M2 B11-B20 have 0.04-0.07 errors (FAM) and 0.11-0.15 (CWFS): weak
  responses, noise dominated.
- ts_wep uses CWFS donuts only to field radius 1.725 deg, inside the outermost FAM ring
  (1.74 deg), so the grid does not need extending.

### 2026-11-11 — CWFS against a single Smatrix (`code/cwfs_compare.py`, run `20261111_cwfs_compare`)

- CWFS points with r <= 1.725 deg (104 of 144). References: the same-side FAM field model
  (`own`), the side-averaged FAM model (`single`, one Smatrix), and the in-focus rows
  `A_dense`. Relative error as in the kmax test; FAM model kmax 30.
- prod, median by DOF group: `single` 0.021-0.035, `own` 0.021-0.037, per-corner
  average of the SW0 and SW1 half-chips against `single` 0.015-0.032. The side-dependent
  part at FAM points, |intra - extra| / 2, is 0.008-0.013.
- A single side-averaged Smatrix does as well as one per side, or better. Camera dx/dy
  are the exception that shows it: `own` 0.22, `single` 0.044 (prod). The intra and
  extra FAM responses have field structure near the edge that kmax 30 does not hold,
  and it cancels in the average.
- Per-corner averages exceed white noise over about 13 points per half-chip: about
  0.01-0.05 of the response is systematic at the corners (camera dx/dy 0.049, the rest
  0.011-0.032 for prod).
- In-focus rows against the fitted responses (prod): rigid body 0.068, M1M3 B1-B10 0.50,
  B11-B20 1.8, M2 B1-B10 0.58, B11-B20 0.98. This is the sparse-fit leakage; an Smatrix
  for sparse fits has to come from the fitted responses, not from the in-focus rows.

### 2026-11-11 — nonlinearity at the DOF range (`code/linearity_range.py`, run `20261111_linearity_range`)

- Quadratic / linear change at the full ts_ofc range = curv x range / (2 step)
  (dimensionless); scans with dropped points excluded.
- Bending, prod, median | p99 | max: M1M3 B1-B10 0.007 | 0.053 | 0.12, B11-B20
  0.001 | 0.003 | 0.004; M2 B1-B10 0.009 | 0.079 | 0.18, B11-B20 0.001 | 0.003 | 0.005.
  The nonlinear ones are M1M3 B1-B2 (median 0.023, 0.030) and M2 B1-B2 (0.044, 0.035):
  their range is 3.6-5.3x the +2 step. B3 and up are linear over their range.
- dense21 bending is about 3x worse (p99 0.04-0.23).
- Rigid body cannot be judged from these scans. The range is 4.5-400x the +2 step
  (hexapod stroke, e.g. Cam dz 8700 µm), and the extrapolated fit noise, scatter x
  range / (2 step), is as large as the extrapolated curvature (M2 dz 2.0 against 5.0,
  Cam dz 3.2 against 7.7). Judging rigid-body linearity needs scans over the operating
  offsets (hundreds of µm), not the full stroke.
