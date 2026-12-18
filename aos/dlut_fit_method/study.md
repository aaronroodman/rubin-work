---
study: dlut_fit_method
topic: aos
status: answered
question: Which way of fitting the hexapod ΔLUT to the visit pairs leaves the least wavefront (AOS FWHM) per rotator and elevation band?
answer: 'Adopted the polynomial fit to binned cell slopes, cells of 140 pairs or fewer filled by extrapolation (visit_pairs_lut v23post-cells-extrap140): median AOS FWHM left 0.041 arcsec (elevation pairs) and 0.119 (rotator pairs).'
uses:
  bounce_aba: d14s-batoid-22_12@20261206
  fitted_smatrix: sparse_with22@20261114
  visit_pairs_lut: v23post-2step@20261216, v23post-cells-extrap140@20261217, v23post-cells-extrap@20261217, v23post-cells-m2cam@20261216, v23post-cells5_5-extrap140@20261217, v23post-cells@20261216, v23post-el10_10-rot5_5@20261216, v23post-el10_8-rot5_5@20261216, v23post-el22_12-rot5_5@20261216, v23post-wf10_8@20261216
started: 2026-12-16
---

# `dlut_fit_method`

## Question

Which way of fitting the hexapod ΔLUT to the visit pairs leaves the least wavefront (AOS FWHM) per rotator and elevation band?

## Current answer

Adopted: the polynomial fit to binned cell slopes, with sparse cells filled by extrapolation
(`visit_pairs_lut v23post-cells-extrap140@20261217`, cells of 140 pairs or fewer; method in
[cell_fit_method.md](cell_fit_method.md)). With the cells filled, the median AOS FWHM left is
0.041 arcsec for the elevation pairs and 0.119 for the rotator pairs. Without filling
(`v23post-cells`) it was as follows. Median AOS FWHM left: 0.044 arcsec for the elevation
pairs and 0.125 for the rotator pairs, against 0.050 and 0.134 for the per-pair fit, 0.046 and
0.129 for the joint wavefront fit (10/8), 0.049 and 0.141 for the two-step fit; 0.104 and 0.214
needed. The methods differ by 0.01 arcsec or less. The cell fit is the simplest to follow and
check. It loses at 50-60 deg over all rotator angles (0.042 against 0.010 arcsec), read as the
non-repeatability the bounce tests also show.

## Log

### 2026-12-18 — LUT v24 file names; paused

`bde4316`: the adopted build `visit_pairs_lut v23post-cells-extrap140@20261217` names its
files LUT v24: `MTHexapod_v7_init_LUTv24.yaml` (full CSC configuration),
`laser_rotation_elevation_plus_visit_pairs_v24.yaml` (start-up override with only the
elevation_rotation_coeffs) and `delta_lut.yaml` (the ΔLUT with errors). The coefficients of
`laser_rotation_elevation_v23.yaml` and develop `_init.yaml` match v0.24.2, the base used.
Work paused here; state in `aos/docs/status/lut_bounce_pairs_handoff.md`.

### 2026-12-17 — Camera-only ΔLUT (5/5 elevation pairs) tested: worse

Aaron asked whether to change only the Camera LUT, with the elevation pairs also in Camera
5/5. Tested as `visit_pairs_lut v23post-cells5_5-extrap140@20261217`: cell fit, both pair
kinds in Camera 5/5, M2 ΔLUT fixed at zero (`m2_fixed`), cells as in `v23post-cells-extrap140`.

Median AOS FWHM left (score.py measure):

| | v23post-cells-extrap140 (arcsec) | Camera only, 5/5 (arcsec) |
|---|---|---|
| elevation pairs | 0.0408 | 0.0765 |
| rotator pairs | 0.1185 | 0.1177 |
| elevation pairs, all rotator, at 30 deg El | 0.017 | 0.076 |
| elevation pairs, all rotator, at 40 deg El | 0.015 | 0.084 |
| elevation pairs, all rotator, at 50 deg El | 0.024 | 0.067 |

The M2 ΔLUT is small in DOF but not in wavefront. At 30 deg El it is −79 µm in M2 dx and
+36 µm in M2 dz, and alone makes 0.42 arcsec of AOS FWHM. Dropping it with the Camera fit
kept leaves 0.405 arcsec at 30 deg.

In 5/5 the Camera takes up only what the corner sensors see of the M2 motion:

- Cam dz loses its El dependence (−5 against −39 µm at 30 deg). M2 dz and Cam dz move
  together in focus, so the 22/12 pair (+36, −39 µm) is largely invisible as focus.
- Cam dx grows by −85 µm at 30 deg.

The rest of M2's field pattern stays uncorrected. This repeats the `v23post-2step` result
(0.049 / 0.034 arcsec at 30 / 40 deg against 0.018 / 0.022), where M2 came out near zero.
Kept: the M2 ΔLUT stays.

### 2026-12-17 — cut at 140 pairs: v23post-cells-extrap140 adopted

Cut raised to cells with 140 pairs or fewer (Aaron): `visit_pairs_lut
v23post-cells-extrap140@20261217`. `fill_cells` now counts copied cells as full.

- Fills the El 25–35 deg, RotAng −80 to −60 deg elevation cell (140 pairs). Also fills El
  75–85 deg, RotAng 0–20 deg (135 pairs) and four more rotator edge cells.
- Cam dy at El 25 deg, RotAng −80 deg: 2107 µm, from 2355 µm with the 100-pair cut.
- Median AOS FWHM left (run `20261217_score`): 0.0408 arcsec for the elevation pairs, from
  0.0418; 0.1185 for the rotator pairs, from 0.1266. Rotator pairs at RotAng ±60 deg trade up to
  0.019 arcsec.
- `MTHexapod_v7_init.yaml` comments now name the data and method, and keep the v23 block
  comments under "Base (v0.24.2) comments".

### 2026-12-17 — sparse cells filled: v23post-cells-extrap adopted

Sparse cells filled before step 2 (Aaron, 2026-12-17). Variant
`visit_pairs_lut v23post-cells-extrap@20261217` (`rubinwork.visit_pairs.copy_wide_cells`,
`fill_cells`); method in [cell_fit_method.md](cell_fit_method.md), section "Sparse cells".

- The three wide rotator cells at 25–35 deg El are copied into 20-deg cells, error × sqrt(copies).
- Cells with fewer than 100 pairs, or none, are replaced by a linear extrapolation of the two
  nearest full cells: along El for elevation cells, along RotAng for rotator cells. The error is
  propagated from the two.
- Filled: 3 elevation cells and 5 rotator cells.

Corners, v23post-cells → v23post-cells-extrap:

| point | v23post-cells | v23post-cells-extrap |
|---|---|---|
| Cam dy at El 25 deg, RotAng 80 deg (µm) | 4130 | 456 |
| Cam rx at El 25 deg, RotAng −80 deg (10⁻³ deg) | 10 | 5 |

Median AOS FWHM left (run `20261217_score`), v23post-cells → v23post-cells-extrap:

| pairs | v23post-cells (arcsec) | v23post-cells-extrap (arcsec) |
|---|---|---|
| elevation | 0.0443 | 0.0418 |
| rotator | 0.1252 | 0.1266 |

No scored point gets worse by more than 0.004 arcsec. Each build now also writes
`MTHexapod_v7_init.yaml`, the ts_config_mttcs v0.24.2 hexapod file with the fitted coefficients.
The deck uses the new variant.

### 2026-12-16 — v23post-cells kept; deck presents it

Aaron: the M2-to-Camera transfer is not worth the second step; `v23post-cells` stays the proposed ΔLUT. Deck slides 31-44 now present it (`aad03f2`):

- the method, typeset
- the cells
- the cell slopes chained per band, with the fitted ΔLUT on top
- the ΔLUT maps and lines
- v23 against v23 + ΔLUT for each hexapod DOF

### 2026-12-16 — M2 leftover to the Camera: tested

Aaron asked whether the cell fit misses the rotator dependence that the 22/12 elevation pairs put on M2 (deck slide 37), and proposed letting the Camera ΔLUT absorb it.

- Product option `m2_to_camera` and variant `v23post-cells-m2cam@20261216` (`f14306f`): M2 elevation-only is fit first. Then, per elevation pair, the Camera change plus the Camera 5/5 recovery of the corner wavefront that M2's leftover makes, refit in the Camera elevation cells.
- `code/m2_to_camera.py`, run `20261216_m2_to_camera` (`9856dc3`): the transfer by M2 DOF and by projection, scored. With no transfer it reproduces `v23post-cells`.

Median AOS FWHM left (arcsec), elevation and rotator pairs:

| transfer | elevation | rotator |
|---|---|---|
| none (`v23post-cells`) | 0.044 | 0.125 |
| all M2, corner (`v23post-cells-m2cam`) | 0.048 | 0.125 |
| M2 dz only, corner | 0.047 | 0.125 |
| M2 decenter and tilt, corner | 0.046 | 0.125 |
| all M2, field | 0.046 | 0.123 |
| M2 decenter and tilt, field | 0.043 | 0.122 |

- The M2 dz transfer hurts: 43 µm nMAD per pair onto a Cam dz with cubic elevation terms. At 30 deg in the −5 to 20 deg band, 0.125 left against 0.095.
- Decenter and tilt through the field projection helps a little: 0.021 to 0.014 at 30 deg over all rotator angles, and 0.002-0.010 better within bands at 30-40 deg.
- The transfer moves the Cam dx elevation slopes by 1.7 µm/deg rms, against cell errors of 3.1 µm/deg.
- Within bands at 30-40 deg, 0.04-0.09 is left, against 0.005-0.045 for a Camera free in each band. M2's rotator dependence is a small part of that leftover.

Next:
- Aaron to choose: keep `v23post-cells`, or make the field-projection decenter-and-tilt transfer a product variant.
- Aaron to describe the slide changes.

### 2026-12-16 — cell-slope fit adopted: product v23post-cells and deck

Aaron adopted the cell-slope fit. He reads the 50-60 deg loss as the non-repeatability the bounce tests show: thermal changes or hysteresis in the TMA structure changing how the Camera and M2 sag, beyond the controllable DOF.

- Product: `visit_pairs_lut v23post-cells@20261216` (`fit_space: cells`, binning in `variants.yaml`, new table `cells`), current (`5db98b4`). Cell functions moved to `rubinwork.visit_pairs` (`cell_slopes`, `fit_cell_slopes`); `cell_fit.py` uses them. The build reproduces the analysis 3 coefficients (largest relative difference 2e-8).
- Method write-up: [cell_fit_method.md](cell_fit_method.md) (`166f8d7`).
- Evaluation rerun, `20261216_evaluation`, with pages for `v23post-cells`, `v23post-wf10_8` and `v23post-2step`. The run overwrote the earlier PDF of the same date; the rerun includes its two variants. Median AOS FWHM left, elevation and rotator pairs (arcsec): cells 0.044 and 0.125; per-pair 0.050 and 0.134; wavefront 10/8 0.046 and 0.129; two-step 0.049 and 0.141; needed 0.104 and 0.214. Over all 36 points, 0.070 against 0.064 for the per-pair fit.
- Along elevation at 30 deg (binned over all rotator angles): Cam dy 66 µm fit against 68 ± 5 µm binned (the per-pair fit gave 95 µm); Cam dx −465 against −518 ± 6 µm; Cam dz −32 against −45 ± 1 µm. The binned points weight by pairs, the fit weights cells by their errors.
- Deck: ΔLUT slides redrafted for the cell fit (`e507742`).

Next:
- Revamp the deck's installation slide.
- Installation of v23 + ΔLUT from `v23post-cells` `lut_candidate.yaml`.

### 2026-12-16 — analysis 3: ΔLUT from binned cell slopes

Option 2: fit the LUT polynomial's derivatives to per-cell slopes, `cell_fit.py` (`f7f512b`), run `20261216_cell_fit` (`cell_fit.pdf`).

- Cells: elevation pairs 10 deg mean El (25-85) x 20 deg mean RotAng (-80 to 80), slope dDOF/dEl; rotator pairs (Camera 5/5, all 49,947 passing the rotator cut) 10 x 10 deg above 45 deg El, 10 x 20 deg at 35-45, three cells at 25-35 (138, 150, 105 pairs). At least 50 pairs; Huber slopes, night-clustered errors. 46 elevation cells and 74 rotator cells per DOF.
- Fit per DOF: weighted least squares, weights 1/(σ² + floor²), floor per slope type for χ²/dof = 1. Camera: v23 terms, Cam dz elevation terms plus a linear rotator slope. M2: El powers 1-4, elevation cells only.
- Floors: Cam dx, dy rotator cells 4.1 and 6.8 µm/deg (the 23-term polynomial does not follow them); elevation cells need none for Cam dx, dy (χ²/dof = 0.93, 0.56 with no floor). M2 dx elevation floor 2.4 µm/deg.

Median AOS FWHM left over all scored points: 0.070 arcsec for 22/12 elevation cells, 0.070 for 10/8, against 0.064 for the current per-axis fit and 0.059 for the joint wavefront fit; 0.141 needed. The elevation scheme makes no difference. The loss is at 50-60 deg El over all rotator angles: 0.042-0.044 arcsec left against 0.004-0.010 for the current fit. At 30-40 deg the cell fit equals the current one (0.016-0.021 arcsec). Within rotator bands it is better at -5 to 20 deg and worse at -90 to -30 deg.

The cell and current ΔLUTs differ by at most 38 µm (Cam dx at 30 deg El, rotator 0). Mixing them, Camera from one and M2 from the other, leaves 0.078-0.094 arcsec: M2 and Camera compensate each other, so each fit's two hexapods go together.

Aaron: the cell method is simpler and easier to explain than fitting every pair with mixed 22/12 and 5/5; a small loss is acceptable.

Next:
- Find the 50-60 deg loss: cell weighting against the pair-weighted score, or the cross terms.
- If it holds up, make it a product variant and a deck slide.

### 2026-12-16 — analysis 2: more M2 terms in the two-step fit

Two-step ΔLUT with more M2 elevation terms (run `20261216_m2_terms`, `m2_terms.py`): the
Camera ΔLUT of `v23post-2step` kept, M2 refit to the stored step-2 data.

| option | median AOS FWHM left (arcsec) | elevation pairs, all rotator, at 30 / 40 deg |
|---|---|---|
| current per-axis (22/12 + 5/5) | 0.064 | 0.018 / 0.022 |
| two-step, M2 linear | 0.069 | 0.049 / 0.034 |
| two-step, M2 dz cubic, others linear | 0.069 | 0.049 / 0.034 |
| two-step, M2 quadratic | 0.068 | 0.037 / 0.034 |
| two-step, M2 quartic | 0.068 | 0.036 / 0.035 |

The M2 dz explanation is rejected: a cubic M2 dz changes nothing. The loss is the method:
one pass of Camera then M2 is not the least-squares answer when the Camera and M2
wavefronts overlap, because the Camera never re-adjusts to the M2 correction.

Next:
- Iterate the two steps (Camera, M2, Camera, ...) on the stored recoveries; the projections
  Π_cam(M2 change) and Π_M2(Camera change) are fixed linear maps, so no new pair recovery.

### 2026-12-16 — analysis 1: four ΔLUT fit methods scored

Moved the ΔLUT method scoring here from the AOS LUT deck (`59f1399`): `mode_iq.py`,
`score.py`, `evaluate.py`. Runs `20261216_mode_iq` and `20261216_evaluation`
(`dlut_fit_method_evaluation.pdf`, `score.csv`).

Score: AOS FWHM left after each candidate ΔLUT, measured against the 10/8 needed DOF of
every pair (`visit_pairs_lut v23post-wf10_8`), measurement and prediction binned and
chained the same way. Elevation pairs per rotator band at 30, 40, 50, 60 deg; rotator
pairs per elevation band at -60, -30, +30, +60 deg.

| candidate (visit_pairs_lut, build 20261216) | median left (arcsec) |
|---|---|
| v23post-el22_12-rot5_5: per axis, 22/12 elevation, Camera 5/5 rotator | 0.064 |
| v23post-el10_8-rot5_5: per axis, 10/8 elevation | 0.065 |
| v23post-wf10_8: joint fit to the 8-mode wavefront, ridge on dropped modes | 0.059 |
| v23post-2step: Camera 5/5 fit, then M2 elevation-linear to the remainder | 0.069 |

- Floor with an elevation-only M2 and a free Camera at each point: 0.005-0.045 arcsec
  (elevation pairs per rotator band), 0.03-0.14 (rotator pairs at ±60 deg). The model form
  is not the limit; the Camera polynomial or the fit weighting is.
- The joint fit's M2 / Camera split along near-degenerate directions is set by the ridge,
  not the data; its DOF curves look odd though the wavefront is as good.
- Two-step: M2 coefficients consistent with zero except a small M2 rx slope; Cam dz takes
  the focus (linear El term 8.3 against 3.8 µm/deg); the Cam dz rotator slope is 0.023 ±
  0.032 µm/deg. Elevation pairs averaged over rotator leave 0.017-0.049 arcsec, against
  0.004-0.022 for the per-axis fit: likely the curved M2 dz / Cam dz focus mode, which an
  elevation-linear M2 cannot follow.
- In 10/8 the rotator pairs carry 1.5-3 arcsec of M2 motion that the Camera cancels, and
  Cam dz to +300 µm at ±80 deg rotator.

Next:
- Two-step with M2 elevation quadratic or cubic, to test the M2 dz explanation.
- Fit the polynomial to binned cell values in wavefront space, each cell weighted equally.

### 2026-12-16 — started

Study created.
