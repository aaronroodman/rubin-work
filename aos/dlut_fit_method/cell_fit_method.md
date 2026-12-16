# ΔLUT from binned cell slopes: method

Status: adopted 2026-12-16; product `visit_pairs_lut` variant `v23post-cells`.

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
