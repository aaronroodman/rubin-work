---
study: bounce
topic: aos
status: answered
question: "Do the elevation and rotator bounce tests show repeatable, gravity-driven changes in the optical state, for the look-up table?"
answer: 'Yes in trend for camera dx, rx, ry and M2 dz + camera dz; camera dy not yet measured. Elevation bounce 30 against 70 deg (d14s, 22/12): Cam_dx −379 ± 42 µm. Rotator bounce (T724, cam_5_5): Cam_dx −1,206 ± 58 to +1,054 ± 20 µm from −60 to +60 deg; from the corner sensors 1.24–1.31 times larger, matching the rotator pairs.'
uses:
  bounce_aba: d13-A_50_50_i_rbr_5rot-rbr_50_50@20261121, d13-batoid-22_12@20261121, d14s-A_50_50_i_rbr_fsm_with22-rbr_50_50@20261206, d14s-batoid-22_12@20261206, d14s-batoid-T724-22_12@20261209, d14s-batoid-T724-cam_5_5@20261206, d14s-cwfs-22_12@20261213, d14s-cwfs-T724-22_12@20261213, d14s-cwfs-T724-cam_5_5@20261213, d14sr-batoid-T724multi-22_12@20261209, d14sr-batoid-T724multi-cam_5_5@20261209, d14sr-cwfs-T724multi-22_12@20261213, d14sr-cwfs-T724multi-cam_5_5@20261213
  fam_tables: d14-sparse@20261203, danish_1_3@20261028b
  fitted_smatrix: sparse_with22@20261114
  miw: d13-A_50_50_i_rbr_5rot@20261028b, d14s-A_50_50_i_rbr_fsm_with22@20261203
started: 2026-09-06
---

# `bounce`

> **Code:** `code/` (`run_bounce.py`, `bounce_lib.py`; the `bounce` rule); the reduction is `rubinwork.bounce`, the tables the `bounce_tables` and `bounce_aba` products · **Write-up:** [`bounce.md`](bounce.md) · **Output:** `output/<P>_<M>/` (the study `output@`) · **Notes:** [`notes/20261206-aos-bounce-aba-d14s/`](../../notes/20261206-aos-bounce-aba-d14s/note.md) (Danish 1.4 sparse, BLOCK-T720 and BLOCK-T724), [`notes/20261122-aos-bounce-aba/`](../../notes/20261122-aos-bounce-aba/note.md) (A–B–A, 22/12), `notes/aos-bounce-test-summary/` (Danish 1.2, 50/34)

## Question

Do the elevation and rotator bounce tests show repeatable, gravity-driven changes in the optical state, for the look-up table?

## Current answer

Yes in trend for camera dx, rx and ry and for the M2 dz + camera dz sum. Camera dy is not yet measured. The LUT itself now comes from science-visit pairs (`visit_pairs_lut v23post-cells-extrap140`, LUT v24); the bounces are its check. Summaries: [`notes/20261206-aos-bounce-aba-d14s/`](../../notes/20261206-aos-bounce-aba-d14s/note.md) (Danish 1.4 sparse, both bounces) and [`notes/20261122-aos-bounce-aba/`](../../notes/20261122-aos-bounce-aba/note.md) (Danish 1.3, method).

- A–B–A differencing (each B visit minus the neighbouring A visits interpolated in time) removes the drift within a night.
- Under 22/12 on the Danish 1.4 sparse fit (d14s) and the fitted `sparse_with22` matrix, at 30 deg against 70 deg:
  - Cam_dx −379 ± 42 µm, Cam_rx −0.0020 ± 0.0001 deg and Cam_ry +0.0019 ± 0.0001 deg;
  - these keep their Danish 1.3 (d13) sign at 50–100% of the d13 size.
- Camera dy changes sign with the fit: +268 ± 46 µm on d14s against −900 ± 99 µm on d13.
  - The cause is uniform coma: ΔDZ(1,7) is −0.006 ± 0.014 µm against +0.258 ± 0.020 µm.
  - The Danish 1.3 sparse fit agrees with d14s, so the sparse Zernike set is the cause, not Danish 1.4.
  - Science-visit elevation pairs on the d14s corner sensors give +239 ± 37 µm from 70 to 30 deg, agreeing with the d14s bounce; on d13 they disagreed (−194 ± 64 against −900 ± 99 µm). That favours the sparse fit; a simulation is still needed.
- The fitted matrix moves M2 dx, dy and ry by up to 67 µm and 0.0006 deg.
- M2 dz against camera dz is not measured in any scheme (MC r ≈ −0.99). A focus LUT must use their sum.
- Out of range: 50/34 puts 126 of 350 (leg, DOF) values beyond range on d14s, against 1 under RBR 50/50 and 0 of 154 under 22/12.
- The three 40 deg nights disagree beyond their errors: median chi2/dof = 4.5/2 over the 22 DOF.
- BLOCK-T724 rotator bounce, 60 deg against 0 deg, camera hexapod 5/5, two nights pooled:
  - Cam_dx +1050 ± 22 µm, Cam_dy +541 ± 24 µm and Cam_ry −0.00345 ± 0.00007 deg, each with chi2/dof ≤ 2.0/1 between nights;
  - Cam_dz −10.1 ± 1.0 µm (chi2/dof 7.2/1).
- BLOCK-T724 at four angles (d14sr, cam_5_5, B − A against 0 deg at 70 deg elevation): Cam_dx −1,206 ± 58, −871 ± 49, +691 ± 51 and +1,054 ± 20 µm at −60, −30, +30 and +60 deg; Cam_dy +95 to +547 µm (even in angle); Cam_ry +0.00127 to −0.00329 deg. At +60 deg over three nights Cam_dx and dy repeat (chi2/dof 1.4/2, 2.3/2), Cam_ry does not (38/2).
- Recovered from the in-focus corner sensors instead of FAM (`bounce_aba d14s-cwfs-*`, `d14sr-cwfs-*`), the rotator bounce is larger: CWFS/FAM weighted slope 1.24–1.31 for Cam_dx and 1.53 for Cam_dy (dimensionless). It then lands on the rotator pairs (Cam_dx about −1,750 µm at −60 deg in both). The elevation bounce gives 0.9–1.1 for most hexapod DOF.

## Log

### 2026-12-19 — phase 8 review of `rubinwork.bounce`

Unused `visit_list_str`, `diff_stats` and `diff_of_deltas` dropped from `code/bounce_lib.py`'s re-exports. The library now stops on a failed SVD build and reports failed solves. Two `bounce_tables` variants rebuilt before and after match at zero tolerance; no result here changes.

### 2026-12-18 — four-angle rotator bounce and the corner-sensor source

`5fd796a`, `3790fb9`; runs `20261209_rotator_aba_multi`, `20261213_bounce_report_fam_cwfs`.
State in `aos/docs/status/lut_bounce_pairs_handoff.md`.

- **BLOCK-T724 at four angles** (`fam_tables d14-sparse_rotstab`, `bounce_aba
  d14sr-batoid-T724multi-{cam_5_5,22_12}`), B − A against 0 deg, 70 deg elevation, cam_5_5:
  Cam_dx −1,206 ± 58, −871 ± 49, +691 ± 51, +1,054 ± 20 µm at −60, −30, +30, +60 deg;
  Cam_dy +95, +194, +103, +547 µm (about ±40 µm); Cam_ry +0.00127, +0.00174, −0.00137,
  −0.00329 deg (about ±0.00016 deg). The 20261205 +60 deg leg is lost to the 1.2 arcsec blur
  cut. At +60 deg over three nights Cam_dx and dy repeat (chi2/dof 1.4/2 and 2.3/2), Cam_ry does
  not (38/2).
- **Corner-sensor source** (`aba.CornerRecovery`; variants `d14s-cwfs-*`, `d14sr-cwfs-*`,
  built 20261213). CWFS/FAM weighted slopes (dimensionless): elevation bounce 0.9–1.1 for most
  hexapod DOF, Cam_dy 0.62, Cam_ry 0.67; rotator bounce Cam_dx 1.24–1.31, Cam_dy 1.53, M2 dx
  and dy 1.5–1.7. FAM and CWFS split dz between M2 and the camera differently; their sum
  agrees (rotator bounce −14.6 against −14.0 µm).
- The LUT is now built from science-visit pairs (`visit_pairs_lut`, LUT v24); the bounces
  check it in the AOS LUT deck (`notes/20261213-aos-lut-deck/`).

### 2026-12-06 — Danish 1.4 sparse rerun and the BLOCK-T724 rotator bounce

Reran the A–B–A analysis on the Danish 1.4 sparse FAM fit (`fam_tables d14-sparse@20261203`, 15 pupil j), with the fitted `sparse_with22@20261114` sensitivity matrix in every recovery. Added the BLOCK-T724 rotator bounce, recovered with the 5 camera hexapod DOF and 5 modes. Write-up: `notes/20261206-aos-bounce-aba-d14s/` (`b491dbd`).

- Code `62fb590`:
  - `rubinwork.bounce.aba.make_recovery` takes an OFC config dir, used for both the SVD and the StateEstimator v-modes, and has a new `cam_5_5` scheme;
  - `bounce_aba` variants can name a `fitted_smatrix` (an MIW variant takes its MIW's) and their own `bounce` and `day_obs`;
  - `aos/analysis_config.yaml` has a `danish_1_4_sparse` bounce entry: the d12 sweep on the d14s pupil j.
  - The d13 variants rebuild bit for bit against 20261121 (largest relative difference 0.0, dimensionless).
- New builds, all 20261206 and current: `bounce_aba d14s-batoid-22_12`, `d14s-A_50_50_i_rbr_fsm_with22-rbr_50_50` (reads `miw d14s-A_50_50_i_rbr_fsm_with22@20261203`) and `d14s-batoid-T724-cam_5_5`. `fam_tables d14-sparse` current moved to 20261203, the build the d14s MIW read; the same bounce visits pass the cut in both builds.
- BLOCK-T720 inputs are unchanged: 95 of 104 visits pass the cut, with the same 7 legs and the same A–B–A counts.
- White σ per DZ term, d14s/d13 over 66 common terms (dimensionless): median 0.69. DZ(1,4) red noise is unchanged: σ_R = 0.088 ± 0.007 µm, α = 1.94 ± 0.15, chi2/dof = 0.59/3.
- Camera dy at 30 deg changes sign: +268 ± 46 µm against −900 ± 99 µm on d13.
  - The cause is ΔDZ(1,7): −0.006 ± 0.014 µm against +0.258 ± 0.020 µm. The d13 value comes with ΔDZ(1,17) = −0.051 ± 0.004 µm, a sign of Z7–Z17 crosstalk.
  - On the 40 deg legs of 20260418 and 20260419, the Danish 1.3 sparse fit gives ΔCam_dy +574 ± 73 and +691 ± 59 µm, against d14s +455 ± 71 and +651 ± 58 µm and Danish 1.3 dense −340 ± 104 and −236 ± 84 µm. All three are on the 10 common pupil j, with the batoid matrix. So the sparse Zernike set is the cause, not Danish 1.4.
- The fitted matrix, not the fit, moves M2 dx: on d14s data, −47 ± 8 µm with `sparse_with22` against +20 ± 3 µm with the batoid matrix, and +24 ± 5 µm on d13.
- Cam_dx, Cam_rx and Cam_ry keep their d13 sign. Huber slopes of d14s on d13 over 7 legs (dimensionless): 0.68, 0.51 and 0.84, with Pearson r 0.94, 0.97 and 0.99.
- Out of range: 50/34 has 126 of 350, largest 29.5 times (B1_16); RBR 50/50 has 1 of 350 (1.03 times, B1_4); 22/12 has 0 of 154 (0.58 times).
- ΔDZ power left over all legs (dimensionless): 0.009 for 50/34, 0.031 for RBR 50/50, 0.047 for 22/12.
- 40 deg nights, chi2/dof about their weighted mean (dof 2): median 4.5/2 over the 22 DOF and 3.4/2 over the 90 DZ terms; DZ(1,4) 12.5/2.
- BLOCK-T724, 60 deg against 0 deg (camera rotator), nights 20260420 and 20260513:
  - Cam_dx +1018 ± 37 and +1068 ± 27 µm; Cam_dy +497 ± 40 and +568 ± 31 µm; Cam_ry −0.00347 ± 0.00011 and −0.00344 ± 0.00009 deg; Cam_dz −13.7 ± 1.7 and −8.0 ± 1.3 µm.
  - These agree with Danish 1.2 to within 2.6σ.
  - The DZ(1,4) red-noise fit is poor on these nights: chi2/dof = 32.5/3.

Next:
- dense against sparse coma: fit simulated donuts with a known ΔZ7 (`sim_donut_fits` v4_speed sparse);
- the 40 deg disagreement between nights;
- BLOCK-T724 with a rotator-binned MIW;
- the LUT in v-mode or wavefront space.

![d14s and d13 22/12 hexapod ΔDOF](figures/fig06_dof22_hexapods.png)
![BLOCK-T724 camera hexapod ΔDOF](figures/fig10_rotator.png)

### 2026-11-22 — summary note and wrap

Summary note `notes/20261122-aos-bounce-aba/` (`note.md`, figures from `make_figures.py`). It covers the inputs, processing, the A–B–A method and noise model, the three schemes and the 22/12 results. It reads `bounce_aba d13-batoid-22_12@20261121` and reruns `rubinwork.bounce.aba` for the 50/34 recovery and the MC draws; the script asserts its 22/12 ΔDOF match the product.

- Inputs: 6 nights and 7 (night, leg) points. 95 of 104 BLOCK-T720 visits pass the cut (at least 500 donuts, at least 160 detectors with donuts, median blur ≤ 1.2 arcsec). The B − A lag is 2.6–3.1 min.
- Out of range (|ΔDOF| > allowed range), counted over 7 legs: 86 of 350 values under 50/34 (largest B1_20 at 13.4 times its range), 6 of 350 under RBR 50/50 (largest 1.12 times) and 0 of 154 under 22/12 (largest 0.51 times; dimensionless).
- ΔDZ power left over all legs (dimensionless, residual² over ΔDZ²): 0.015 for 50/34, 0.022 for RBR 50/50 and 0.056 for 22/12.
- M2_dz against Cam_dz: MC r = −0.99 to −1.00 on every leg in every scheme. The sum is fixed to 1.5–5.7 µm; the split, up to 141 µm each, flips sign between 22/12 and the 50-DOF schemes at 30, 40 and 60 deg.
- 22/12 trends at 30 deg:
  - Cam_dy −900 ± 99 µm, Cam_dx −525 ± 107 µm and Cam_rx −0.0044 ± 0.0002 deg;
  - most terms have the opposite sign, or are about zero, at 75 deg.
- 40 deg nights, chi2/dof about their weighted mean (dof = 2): median 5.1/2 over the 22 DOF (32% above 9.21/2), 5.0/2 over the 12 v-modes and 3.9/2 over the 126 DZ terms. DZ(1,4) needs an extra 0.060 µm per night.
- Within a night, DZ(1,4) A–B–A chi2/dof under the current noise model: 0.12/2 to 5.74/6 per leg.

Parked until the bounce runs are reprocessed. Open:
- the cause of the 40 deg disagreement between nights;
- an LUT in v-mode or wavefront space;
- `elevation_pairs` now reads `bounce_aba` (`4ccce0a`).

![22/12 hexapod ΔDOF](figures/fig08_dof22_hexapods.png)
![M2 dz against camera dz](figures/fig06_hexapod_dz.png)

### 2026-10-12 — backfilled from docs and history

Moved from `aos/code/bounce/` and the study doc. `rule bounce` runs `bounce/code/run_bounce.py`. The bending-mode notebook is its own study, `bending_mode_test`. Converted 2026-10-23 in phase 5.

### 2026-10-28 — Danish 1.3, RBR 50/50 schemes and a first LUT fit

The input is the `miw` build `d13-A_50_50_i_rbr_5rot@20261028b`. Its `fits.parquet` already subtracts the 50/50 RBR MIW from each donut, so the bounce needed no new product. The output is in run `20261028_d13_miw_rbr5050_schemes_rbr5050_lut`. The earlier run, using the RBR 50/34 scheme, is kept in `output/danish_1_3_A_50_50_i_rbr_5rot/`.

- The RBR scheme is now 50/50 with full DOF. It uses the ts_ofc `dof_range_bounded` solve with kappa 4, power 3 and barrier weight 1.0 µm² of wavefront, the settings the MIW build uses.
- Default scheme per bounce: RBR 50/50 for elevation and 5/5 camera hexapod for the rotator. The scheme is listed on page 1 of each DOF PDF.
- The `bounce_fwhm_metric.pdf` bar chart is now page 1 of `bounce_fwhm_vs_bvalue.pdf`.
- Added `bounce_lut.pdf`. Each DOF is fitted with a Huber-weighted polynomial with no constant term in (x − ref). A DOF is kept at ≥ 3 sigma.
  - Elevation: 39 of 50 DOF kept.
  - Rotator: 4 of 5 DOF kept.
- **The per-DOF LUT does not correct the elevation sweep.**
  - Per-point FWHM after correction: 0.013–0.066 arcsec.
  - LUT FWHM after correction: 0.091–0.562 arcsec, which is worse than no correction (0.081–0.367 arcsec) at 5 of 7 points.
  - Cause: the per-DOF medians are not a consistent state, because the RBR DOF are strongly correlated. The per-DOF median DOF alone leaves 0.041–0.103 arcsec. Fitting each DOF with its own weights, then cutting DOF one at a time, breaks the cancellations further.
  - Rotator LUT: 0.054 and 0.036 arcsec, against 0.045 and 0.033 arcsec per point.
  - Open: fit the LUT in a space where the errors are independent (v-modes, or the wavefront, then solve).

### 2026-10-28 — Δ DZ, Δ v-mode and Δ DOF vs elevation

- New `bounce_trends.pdf`: paired Δ vs B-set position in three views, nights colored, with the LUT-form fit and the chi2/dof of the nights sharing a B position. Run `20261028_d13_miw_rbr5050_trends`.
- T720 elevation, median over quantities of chi2/dof (dimensionless), nights at one position about their weighted mean, then the LUT-form fit:
  - Δ DZ_kj (126): 3.96, 3.86.
  - Δ v-mode, RBR 50/50 decomposition (50): 4.98, 4.35.
  - Δ DOF, RBR 50/50 (50): 7.23, 10.07.
- T724 rotator, the same: DZ 0.59, 0.59; v-mode 2.20, 2.20; DOF 2.09, 2.09.
- The three 40 deg nights disagree beyond their errors in every view. DOF are the worst view; DZ and v-modes are comparable.
- Worst repeated-position spread: DZ(1,4) 131, DZ(2,5) 64; v4 299, v1 128; DOF 28 (B1_19) 830 (chi2/dof, dimensionless, 2 dof).

### 2026-10-28 — how the paired Δ is derived, DZ(1,4) test case

- New notebook `notebooks/bounce_delta_derivation_v1.ipynb`, parameters K, J and DAY_OBS. It rebuilds the per-night pairs with the library calls and checks that it reproduces the pipeline Δ and error. Run `20261028_delta_derivation_dz1_4`.
- Pairs: each B is paired with the A just before it. Mean B − A lag = 2.6–2.9 min (all 7 samples), always positive. So a drift biases Δ by drift × lag, with a sign that changes from night to night.
- DZ(1,4) drift, Huber fit of A and B visits, um of wavefront per hr: 0418 −0.83 ± 0.14, 0419 −0.51 ± 0.03, 0513 +0.48 ± 0.05. Lag bias: −0.039, −0.024, +0.023 um. The 0418 − 0513 Δ difference is 0.14 um; drift explains about 0.06 um of it.
- 40 deg nights, chi2/dof about their weighted mean (dimensionless, 2 dof): paired median 262; A–B–A interpolation 28; Huber step + linear drift 6.4. The Huber step with no drift term gives 2.3, but only because its errors (0.09–0.11 um) absorb the drift.
- 0419 also has a jump of about −0.4 um at 30–50 min, with residual structure of about 0.2 um before it, so a linear drift does not describe it.

### 2026-10-29 — DZ(1,4) error model: fit error plus coherent turbulence

New notebook `notebooks/bounce_delta_derivation_v2.ipynb`, run `20261029_delta_derivation_v2_dz1_4`. The per-visit error is the DZ fit error plus SIGMA_TURB_UM = 0.04 µm of wavefront in quadrature. The notebook propagates it through the four estimators by Monte Carlo (1000 realisations, white noise only).

- DZ(1,4) fit error: median 0.00044 µm (Huber RLM, 3300 donuts per visit), so 0.011 of SIGMA_TURB_UM (dimensionless). Turbulence sets the error.
- CWFS minus FAM Z4 at the corners (`d13-blitz_unpaired`): median robust covariance between sensors 0.0106 µm², which gives 0.073 µm per exposure if the CWFS and FAM terms are independent.
- Per-visit scatter from same-setting differences grows with time lag: 0.048 µm at 6 min, 0.17 µm at 22 min and 0.33 µm at 45 min of lag. This is red noise, not white. The B−A pairs (2.8 min lag) scatter by 0.022 µm per visit.
- Model errors on the paired median are 0.021–0.030 µm, against the data errors of 0.007–0.025 µm.
- With model errors, chi2/dof of the three 40 deg nights (2 dof) is 33 for the paired median, 60 for the step fit, 13 for step + drift and 16 for A–B–A.
- The extra error per night that brings chi2/dof to 1 is 0.090 µm for the paired median, 0.047 µm for step + drift and 0.061 µm for A–B–A.

### 2026-10-29 — DZ(1,4) red-noise error model; 40 deg significance

New notebook `notebooks/bounce_delta_derivation_v3.ipynb`, run `20261029_delta_derivation_v3_dz1_4`. A variogram fit to same-setting differences and the B−A pairs gives D(tau) = 2 SIGMA_W² + SIGMA_R² (tau / 10 min)^ALPHA. The four estimators are propagated through that covariance by Monte Carlo.

- The v2 floor of 0.022 µm was low. It was the nmad of the pooled B−A pairs, which is biased low at 4–10 pairs per sample and drops the tails. The dof-corrected rms gives 0.044 µm per visit.
- The fit (mean square per lag bin) gives SIGMA_W = 0.036 ± 0.008 µm, SIGMA_R = 0.104 ± 0.011 µm over 10 min and ALPHA = 1.62 ± 0.18 (dimensionless); chi2/dof = 0.1/3. Leaving out one night moves SIGMA_W between 0.010 and 0.042 µm.
- A–B–A errors under the red-noise model are 0.021–0.032 µm. Within each night the A–B–A differences have chi2/dof 0.08–1.29 (dof 2–8), so the model describes the scatter within a night.
- The 40 deg nights still disagree: A–B–A chi2/dof = 16.5/2. That needs 0.061 µm of extra error per night, a night-to-night term the within-night model does not contain.
- The A–B–A 40 deg mean is −0.066 ± 0.039 µm, with the error scaled by sqrt(chi2/dof). A quadratic in (elev − 70 deg) through the 30, 50, 60 and 75 deg points gives +0.251 ± 0.019 µm at 40 deg, a gap of 7.3 sigma. The other estimators give 3.8–9.1 sigma.

### 2026-10-29 — v-mode v1 beside DZ(1,4)

New notebook `notebooks/bounce_delta_derivation_v4.ipynb`, run `20261029_delta_derivation_v4_dz1_4`. Per visit, RBR 50/50 recovers the 50 DOF, and `aos_state.make_state_estimator` (50 DOF, 50 modes) casts them into v-modes. v1 then goes through the same four estimators, variogram fit and significance test as DZ(1,4).

- v1 against DZ(1,4) per visit: Pearson r = 0.955, Spearman rho = 0.933, n = 95 visits. Huber slope 0.065 per µm of DZ(1,4). The part of v1 that DZ(1,4) does not explain has nmad 0.0062 (dimensionless), 0.094 µm of DZ(1,4) equivalent. RBR splits focus between the two hexapods (camera dz against M2 dz: r = −0.992), and the other DZ terms feed v1 too.
- v1 variogram: SIGMA_W = 0.0019 ± 0.0007, SIGMA_R = 0.0064 ± 0.0007 over 10 min, ALPHA = 1.33 ± 0.18 (all dimensionless); chi2/dof = 0.4/3.
- v1 shows the same 40 deg reversal. A–B–A: the 40 deg mean is −0.0072 ± 0.0021 (error scaled by sqrt(chi2/dof), 40 deg chi2/dof = 13.9/2), against +0.0160 ± 0.0011 from the quadratic through the other points, a gap of 9.8 sigma. The other estimators give 4.9–11.4 sigma. The quadratic fits the other v1 points less well than it fits DZ(1,4) (chi2/dof = 10.5/2 against 3.9/2).
- 20260513 differs between the two: A–B–A Δ DZ(1,4) = +0.009 ± 0.024 µm, but Δ v1 = −0.0030 ± 0.0014. So at 40 deg v1 is negative on all three nights.

### 2026-10-29 — A–B–A optical state: all DZ, v-modes and DOF

New notebook `notebooks/bounce_aba_optical_state_v1.ipynb`, run `20261029_aba_optical_state`. One PDF, `bounce_aba_optical_state.pdf`, holds the A–B–A Δ of all 126 DZ_kj (6 pages), v1–v34 (3 pages) and the 50 DOF (5 pages). Each (night, leg) gives one point.

- The DOF come from RBR 50/50 of the A–B–A ΔDZ vector, and the v-modes are those DOF in `aos_state` v-modes.
- Errors come from a 126-term red-noise model: D(tau) = 2 Σ_W + Σ_R (tau / 10 min)^ALPHA, with one ALPHA = 1.1 (dimensionless) fit to the multivariate variogram; summed diagonal chi2/dof = 1469/503.
- Each of 1000 draws per leg goes through A–B–A, then RBR at the measured ΔDZ, then the v-mode map. The errors therefore carry the DZ covariance and the RBR nonlinearity.
- DZ(1,4) values match v4 exactly, and the errors agree to within 2%.
- The 40 deg DOF do not follow v1 because v1 = 1 is M2_dz = −464 µm with Cam_dz = −646 µm. The RBR Δ of the two hexapod dz are anticorrelated (MC r = −0.99 per leg), with errors of 17–36 µm each.
  - Their opposed parts of Δ v1 are ±0.03–0.08 (dimensionless), and they cancel to a Δ v1 measured to ±0.0014–0.0022.
  - The points scatter along the line of constant v1. So a single hexapod DOF cannot show the v1 pattern.
- The three 40 deg nights disagree beyond their errors in many quantities. Over the 3 nights (dof = 2), median chi2/dof is 3.1/2 for DZ, 5.3/2 for v1–v34 and 4.8/2 for the DOF. chi2/dof > 9.2/2 (p < 0.01) holds for 10% of the DZ terms, 18% of the v-modes and 14% of the DOF.

### 2026-11-02 — White noise per DZ term from B−A pairs

`bounce_white_noise_pairs_v1`: histograms of the 45 B−A pair differences (lag 2.6–3.1 min), (night, leg) median subtracted, for all 126 DZ_kj; run `20261102_white_noise_pairs`.
- DZ(1,4) per visit: sigma_rms = 0.044 ± 0.005 µm, sigma_nmad = 0.022 µm. The expected atmospheric Z4 floor is 0.040 µm.
- The largest are DZ(1,5) at 0.129 µm and DZ(1,6) at 0.077 µm (sigma_rms per visit). Every k ≥ 2 term is below 0.025 µm.
- The shared-ALPHA red-noise model of `bounce_aba_optical_state_v1` puts the Z4 floor near zero (0.019 µm after PSD clipping), so that model needs a per-term white floor.

### 2026-11-02 — A–B–A optical state v2: pair-RMS white noise, Z4-only red noise

`bounce_aba_optical_state_v2`, run `20261102_aba_optical_state`. Noise model:
- White noise for all 126 terms, at the per-visit RMS of the B−A pairs. The correlations come from the same pairs (Ledoit–Wolf shrinkage = 0.66, dimensionless).
- Red noise for DZ(1,4) only, with the floor fixed at 0.044 µm per visit. The fit is sigma_R = 0.088 ± 0.007 µm over 10 min and ALPHA = 1.93 ± 0.14 (dimensionless), with chi2/dof = 0.6/3.
- Same-setting B visits are now grouped per leg. v1 mixed the 30 and 75 deg legs of 20260713.

The first PDF page motivates the model. At 30–60 min lag, D / (2 sigma_W²) is 39 (dimensionless) for DZ(1,4) and 15 for DZ(1,7). The median over the 126 terms is 1.3, so most terms are close to white.

Errors against v1 (median err_v2 / err_v1, dimensionless): 0.89 for DZ, 0.91 for the v-modes, 0.94 for the DOF. The DZ(1,4) error rises by 10–20% (0.023–0.040 µm per leg).

40 deg, chi2/dof over the 3 nights (dof = 2):
- DZ(1,4): 13.3/2.
- v1: 12.4/2.
- Fraction above 9.2/2: 15% of the DZ terms, 29% of v1–v34 and 18% of the DOF.

### 2026-11-04 — DZ after the RBR correction; DZ(1,4) split by DOF

`bounce_aba_optical_state_v3`, run `20261104_aba_dz_residual`. The residual is ΔDZ − S·ΔDOF, with S from `estimator.forward_operator()` and the same MC draws as v2.
- DZ(1,4) is fit almost exactly. The residual is below 0.0003 µm on every leg, and the residual power fraction is 0.000 (dimensionless; residual² over ΔDZ², summed over legs).
- The fitted ΔDZ(1,4) is a small difference of large parts. M2_dz gives +0.47 to +1.30 µm (and −0.93 µm at 60 deg); Cam_dz gives about the opposite, −0.01 to −1.15 µm. B1_3 and B2_5 add −0.15 to +0.10 µm each. The other 46 DOF add less than 0.007 µm.
- So no single DOF follows the DZ(1,4) pattern. The M2_dz/Cam_dz split is the poorly constrained direction (MC r = −0.99), and the B1_3 and B2_5 terms shift to absorb it.
- By v-mode: at 40 deg the v1 part of DZ(1,4) is −0.130, −0.197 and −0.052 µm (20260418, 20260419, 20260513). v2–v50 add a near-constant +0.061 to +0.075 µm. The 40 deg spread is in v1.
- Other terms: 91 of 126 keep more than half their ΔDZ power after the fit. The largest are DZ(5,5) at 0.034 µm RMS over legs, DZ(3,14) at 0.021 µm and DZ(6,6) at 0.015 µm. These are k ≥ 3 terms that the 50 DOF do not reach, or that the RBR barrier holds back.

### 2026-11-21 — A–B–A optical state with the 22/12 recovery

`bounce_aba_optical_state_v4`, run `20261121_aba_optical_state_22_12`. Same legs, ΔDZ and MC draws as v2/v3; ΔDOF from the 22-DOF, 12-mode truncated SVD (`invert_truncated`), v-modes from the `aos_state` 22-DOF StateEstimator. The PDF opens with a description page.
- Fraction of ΔDZ power left over all terms and legs: 0.056 for 22/12 and 0.022 for RBR 50/50 (dimensionless; residual² over ΔDZ²). Per leg, 0.030–0.108 for 22/12 and 0.011–0.050 for RBR 50/50; 20260418 at 40 deg is worst in both.
- DZ(1,4) is fit exactly by 22/12 too: residual below 0.0003 µm on every leg (u1 is pure DZ(1,4)).
- The opposite-sign M2_dz/Cam_dz motion flips sign against RBR 50/50 at 30, 40 and 60 deg. 40 deg M2_dz: +67, +77, +57 µm (22/12) against −70, −39, −41 µm (RBR). At 50 deg the two agree (−73 and −85 µm). B1_3 and B2_5 are 10× smaller under 22/12. This is the weak hexapod-difference direction: it cancels the DZ(1,11) and field coma (DZ(2,8), DZ(3,7)) of B1_3 and B2_5, so it follows them. Only at 50 deg, where ΔDZ(1,11) = −0.024 ± 0.004 µm, does the data fix it.
- The `aos_state` 12-mode subspace differs slightly from the DZ SVD's: ΔDOF → v → ΔDOF loses 0.013–0.028 of the normalized-DOF power (dimensionless, per leg).

### 2026-11-21 — Per-visit and B − A pair pages for the 22/12 DZ terms

`bounce_dz_pairs_summary_v1`, run `20261121_dz_pairs_summary`. These are the left two panels of `bounce_delta_derivation` (per-visit DZ vs time; B − A vs pair index), one page per term with a row per (night, leg).
- Terms: all 21 k = 1 terms, plus each k > 1 term holding at least 0.01 of the power of any 22/12 u-mode. That adds DZ(2,4), DZ(2,5), DZ(2,6), DZ(2,8), DZ(3,4), DZ(3,5), DZ(3,6) and DZ(3,7), for 29 terms. The same 8 pass at 0.02 and 0.05. The selection keeps at least 0.998 of each u-mode's power (dimensionless).
- The paired Δ and error reproduce `run_bounce` for every term and leg.

### 2026-11-21 — 22/12-only PDF, and the `bounce_aba` product

`bounce_aba_optical_state_v5`, run `20261121_aba_optical_state_22_12_only`: v4 with the RBR 50/50 overlay removed. The y-ranges now follow the 22/12 points, so their MC error bars show. In v4 they were hidden under the markers, because the RBR values set the scale (for example M2_dy: 22/12 error 5 µm, RBR up to 872 µm). v4 stays as the comparison.

The A–B–A reduction moved from the notebook cells into `rubinwork.bounce.aba`, and a new product `bounce_aba` now holds it. Each variant is one (scheme, intrinsic) pair. The tables are `aba_legs`, `aba_dz`, `aba_state` (DOF and v-modes) and `aba_noise`.
- The library reproduces v4 (22/12) and v3 (RBR 50/50) on the MIW `d13-A_50_50_i_rbr_5rot@20261028b`: Δ to 1e-12 and MC errors to 5e-9 (dimensionless; relative difference).
- Built `d13-batoid-22_12@20261121`, which reads `fam_tables danish_1_3@20261028b` (batoid intrinsic subtracted). Against the v4 MIW numbers, |batoid − MIW| / MC error is at most 0.18 for DOF, 0.13 for v-modes and 1.6 for DZ terms (median 0.07). That is expected: a static intrinsic cancels in A–B–A at a fixed rotator.
- Built `d13-A_50_50_i_rbr_5rot-rbr_50_50@20261121` from `miw d13-A_50_50_i_rbr_5rot@20261028b`. It reproduces v3: Δ within 1e-12 of the MC error, and errors to 5e-9 (dimensionless; relative). The fraction of ΔDZ power left per leg is 0.011–0.050, against 0.029–0.106 for 22/12 batoid.
