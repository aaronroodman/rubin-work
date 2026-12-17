# ΔLUT from binned cell slopes: method

Status: adopted 2026-12-16; product `visit_pairs_lut` variant `v23post-cells-extrap140` (sparse cells filled, 2026-12-17).

The change to the hexapod look-up table (ΔLUT) is fit in two steps: a robust slope in each
cell of mean elevation (El) × mean camera rotator angle (RotAng), then the slopes of the
LUT polynomial fit to those cell slopes. Code: `rubinwork.visit_pairs.cell_slopes`,
`rubinwork.visit_pairs.fit_cell_slopes`, and the builder's `fit_space: cells`.

## Inputs

Visit pairs and their needed degrees of freedom (DOF) are as in the other variants
(`rubinwork.visit_pairs.need_pairs`). Per visit, need = R(Dev) + Π(Trim + ΔLUT used). The
recovery R and projection Π use one scheme per pair kind:

- **Elevation pairs** (ΔEl ≥ 2.5 deg, ΔRot < 5 deg): 22 DOF / 12 modes (22/12), all 10
  hexapod DOF used.
- **Rotator pairs** (ΔRot 2–15 deg, ΔEl < 5 deg): Camera hexapod 5 DOF / 5 modes (5/5).

A pair passing both cuts is in both sets, recovered each way: 102,311 elevation pairs and
49,947 rotator pairs, v23 post (2026-04-20 to 2026-11-14, less the non-nominal LUT
nights).

## Step 1: cell slopes

Cells are binned on the pair's mean El and RotAng (deg), with at least 50 pairs each:

| pair kind | El bands | RotAng cells |
|---|---|---|
| elevation | 25–85 in 10 | −80 to 80 in 20 |
| rotator | 25–85 in 10 | 10 above 45 El; 20 at 35–45; (−80, −40], (−40, 0], (0, 80] at 25–35 |

In cell k, for each DOF, a Huber fit

  DOF₂ − DOF₁ = a_k + b_k (El₂ − El₁) + d_k (RotAng₂ − RotAng₁)

with a night-clustered sandwich covariance. An elevation cell keeps b_k, a rotator cell
d_k, each with its error σ_k. The offset a_k absorbs any common change between the two
visits. The result is 46 elevation cells (10 DOF) and 74 rotator cells (5 Camera DOF).

## Step 2: polynomial slopes to the cell slopes

ΔLUT(El, RotAng) = Σ c_ij Elⁱ RotAngʲ, over each axis's (i, j) terms. Its slopes at the
cell's mean (El_k, RotAng_k) are linear in c_ij:

  ∂ΔLUT/∂El = Σ c_ij i El^(i−1) RotAng^j,  ∂ΔLUT/∂RotAng = Σ c_ij j Elⁱ RotAng^(j−1).

Per axis, weighted least squares minimizes

  Σ_{El cells} (b_k − ∂_El ΔLUT_k)² / (σ_k² + f_El²) + Σ_{Rot cells} (d_k − ∂_RotAng ΔLUT_k)² / (σ_k² + f_Rot²).

The floors f_El and f_Rot are iterated so each kind has χ²/dof = 1. A floor is zero when
the errors alone give χ²/dof ≤ 1. The fit is done in the scaled terms (El/90)ⁱ (RotAng/90)ʲ,
then converted to the CSC's per-deg units. The constant c₀₀ has no slope; it is set so
ΔLUT(70°, 0°) = 0.

Terms:

- **Camera axes:** the (i, j) terms of the v23 axis. Cam dz has elevation terms plus a
  linear RotAng term (0, 1). Fit to both cell kinds, 120 cells.
- **M2 axes:** El powers 1–4, fit to the elevation cells only, 46 cells.

Floors (µm per deg): Cam dx 0 (El) and 4.1 (RotAng), Cam dy 0 and 6.8, Cam dz 1.0 and
0.3, M2 dx 2.4, M2 dy 1.3, M2 dz 0.9. The tilt axes need floors of 10⁻⁵ deg per deg or
less.

## Sparse cells (`v23post-cells-extrap`, adopted 2026-12-17)

Where there are few pairs the polynomial is free to curve: in `v23post-cells` Cam dy reaches
4130 µm at El 25 deg, RotAng 80 deg, against 1346 µm at 45 deg, with no pairs in that
cell. Before step 2 (Aaron, 2026-12-17):

1. The three wide rotator cells at 25–35 deg El are copied into 20-deg cells, each with the
   wide cell's slope at its own centre and error × sqrt(number of copies), so the copies
   weigh as the one cell (`rubinwork.visit_pairs.copy_wide_cells`).
2. Every cell with fewer than 100 pairs, or none, is replaced by a linear extrapolation of
   the two nearest cells with at least 100: along El for elevation cells (the same RotAng
   cell), along RotAng for rotator cells (the same El band). The line runs through the two
   slopes at their mean angles and is evaluated at the cell centre; the error is propagated
   from the two (`rubinwork.visit_pairs.fill_cells`).

That fills three elevation cells (El 25–35 deg, RotAng 60–80; El 75–85, RotAng −80 to −60
and 60–80) and five rotator cells (edge cells at 35–45, 45–55 and 75–85 deg). Table
`cells` column `source` marks them. Results:

| point | `v23post-cells` | `v23post-cells-extrap` |
|---|---|---|
| Cam dy at El 25 deg, RotAng 80 deg (µm) | 4130 | 456 |
| Cam dy at El 30 deg, RotAng 75 deg (µm) | 2341 | 644 |
| Cam rx at El 25 deg, RotAng −80 deg (10⁻³ deg) | 10 | 5 |

Median AOS FWHM left (`score.py`, run `20261217_score`): 0.0418 arcsec for the elevation
pairs, from 0.0443; 0.1266 for the rotator pairs, from 0.1252. No scored point gets worse by
more than 0.004 arcsec. The rotator floors fall: Cam dx 4.1 to 3.5 µm per deg, Cam dy 6.8 to
3.9.

### Cut at 140 pairs (`v23post-cells-extrap140`, adopted)

Aaron raised the cut to cells with 140 pairs or fewer, to fill the El 25–35 deg, RotAng −80
to −60 deg elevation cell (140 pairs). Copied cells are kept as they are. That also fills an
elevation cell at El 75–85 deg, RotAng 0–20 deg (135 pairs) and four more rotator edge
cells. Results:

- Cam dy at El 25 deg, RotAng −80 deg: 2355 µm with the 100-pair cut, 2107 µm now.
- Median AOS FWHM left: 0.0408 arcsec for the elevation pairs and 0.1185 for the rotator
  pairs, against 0.0418 and 0.1266 with the 100-pair cut.
- The rotator pairs at RotAng +60 deg improve by up to 0.019 arcsec, and those at −60 deg
  lose up to 0.019 arcsec.

Each build writes `MTHexapod_v7_init_LUTv24.yaml` (LUT v24; v7 is the CSC's configuration
schema), the ts_config_mttcs file with these
coefficients.

## M2's leftover to the Camera (`v23post-cells-m2cam`)

In 22/12 the M2 decenter and tilt from the elevation pairs depend on rotator angle, and
the Camera's depend on it in the opposite way; the two cancel in the wavefront. The M2
ΔLUT has elevation terms only, so it drops its part, while the Camera polynomial follows
its part. The variant hands M2's part to the Camera in two steps:

1. Fit M2, elevation terms only, to the M2 slopes of the elevation cells, as above.
2. For each elevation pair, form ΔDOF_Cam + Π(ΔDOF_M2 − ΔF_M2), where ΔF_M2 is the change
   in the M2 ΔLUT between the two visits and Π the Camera 5/5 recovery of the corner
   wavefront an M2 offset makes (`rubinwork.visit_pairs.project_dofs`). That is the same
   projection through which the rotator pairs see M2. The Camera elevation cells are the
   robust slopes of this sum; the rotator cells are unchanged. Fit the Camera as above.

The transfer is done pair by pair, not on the cell slopes, so the night-clustered errors
cover the strong M2/Camera correlation within a cell.

Result (`code/m2_to_camera.py`, run `20261216_m2_to_camera`; AOS FWHM left, arcsec): the
corner projection of all five M2 DOF, as built in `v23post-cells-m2cam`, makes things
worse. The median for the elevation pairs goes from 0.044 to 0.048, with up to 0.125 left
at 30 deg in the −5 to 20 deg rotator band, from 0.095. The M2 dz transfer causes it:
43 µm nMAD per pair goes onto a Cam dz with only cubic elevation terms. Transferring
decenter and tilt alone through the field-Zernike projection helps a little. The
elevation-pair median goes from 0.044 to 0.043, and 0.021 to 0.014 at 30 deg over all
rotator angles. Within rotator bands at 30-40 deg it is 0.002-0.010 better. The
leftover within bands, 0.04-0.09, stays well above the 0.005-0.045 that a Camera free in
each band reaches.

## Against fitting every pair

The per-pair fits put each pair into one equation over the whole polynomial,
DOF₂ − DOF₁ = a + Σ c_ij (El₂ⁱ RotAng₂ʲ − El₁ⁱ RotAng₁ʲ). For a small step this is the
same slope, taken at the pair's own El and RotAng. The cell fit takes it at the cell mean
instead. It weights cells by their errors rather than pairs by their number. Each cell
slope can be plotted and checked, and no cell needs a neighbour, so no chaining is needed.

Scores (`score.py`, AOS FWHM left after the ΔLUT, median over the scored points, arcsec):

| method | elevation pairs | rotator pairs |
|---|---|---|
| cell slopes (`v23post-cells`) | 0.044 | 0.125 |
| every pair, per axis (`v23post-el22_12-rot5_5`) | 0.050 | 0.134 |
| every pair, both hexapods, 10/8 wavefront (`v23post-wf10_8`) | 0.046 | 0.129 |
| two steps (`v23post-2step`) | 0.049 | 0.141 |
| no ΔLUT | 0.104 | 0.214 |

The cell fit loses at 50–60 deg El over all rotator angles: 0.042–0.044 arcsec left,
against 0.004–0.010 for the per-pair fit. Aaron reads this as the same non-repeatability
the bounce tests show. Thermal changes or hysteresis in the Telescope Mount Assembly
(TMA) structure may change how the Camera and M2 sag with elevation, beyond the
controllable DOF.
