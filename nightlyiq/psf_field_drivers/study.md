---
study: psf_field_drivers
topic: nightlyiq
status: answered
question: Which wavefront (ConsDB and Danish 1.4 sparse corner Zernikes and 22/12 optical states), pointing (elevation, azimuth, rotator), airflow and thermal quantities drive the psf_field focal-plane fit coefficients of PSF size, anisotropy, coma, trefoil and kurtosis?
answer: 'Wavefront terms explain little of the psf_field shape: the best spin-matched corner feature gives complex Pearson r 0.12 to 0.35; seeing (donut blur, r = 0.80) sets T. d14s beats ConsDB for ellipticity (Tε a00 r 0.26 vs 0.15, a10 0.30 vs 0.12). Camera-fixed terms carry about 1% of the power; environment adds at most 7% (20% for the T-gradient imaginary part).'
uses:
  cwfs_science: d14-sparse_rso1224@20261202
  value_added: v1@live
started: 2026-12-19
---

# `psf_field_drivers`

## Question

Which wavefront (ConsDB and Danish 1.4 sparse corner Zernikes and 22/12 optical states), pointing (elevation, azimuth, rotator), airflow and thermal quantities drive the psf_field focal-plane fit coefficients of PSF size, anisotropy, coma, trefoil and kurtosis?

## Current answer

Run `output/20261220_drivers/` (`psf_field_drivers.pdf`, CSVs), 143,067 exposures, day_obs
20250424 to 20261218; 127,356 with both corner wavefronts. Fractions are of robust power
(nmad², dimensionless).

- **The PSF field terms follow the telescope, not the camera.** The camera-fixed term
  B·exp(iσψ) carries about 1% of the power of every spin-carrying coefficient.
- **Size.** T a00 tracks donut blur (Pearson r 0.80, Spearman ρ 0.79, n = 122,230) and
  tan z (ρ 0.18 to 0.33 by band). Rotator, tan z, band and the three best wavefront terms
  explain 83% of its power.
- **Ellipticity is weakly tied to the corner wavefront.** Best spin-matched features
  (complex r, dimensionless):

  | target | ConsDB | d14s |
  |---|---|---|
  | Tε a00 (σ 2) | Z4 × astig a0, 0.15 | Z4 × astig a0, 0.26 |
  | Tε a10 (σ 1) | Z4 gradient, 0.12 | Z4 × coma k0, 0.30 |
  | Tε a20 (σ 0) | AOS_FWHM, 0.35 | Z11, 0.35 |
  | T a10 (σ −1) | Z4 × Z4 gradient, 0.18 | Z4 × Z4 gradient, 0.21 |
  | coma a00 (σ 1) | coma k0, 0.13 | astig a1, 0.15 |
  | trefoil a00 (σ 3) | trefoil t0, 0.18 | trefoil t0, 0.18 |

  With the wavefront added, rotator, tan z and band explain 19% of the Tε a00 power, 9% of
  a10 and 30% of a20. Tε a00 also grows with tan z (ρ 0.24 to 0.52 by band).
- **The 22/12 DOF do no better** than the corner terms (best r 0.09 to 0.36).
- **Environment on the residuals is small.** Night-grouped cross-validated R² is at most 7%,
  except the T-gradient imaginary part, 20% (M1M3 r² temperature coefficient, truss minus
  outside temperature, M1M3 z gradient), and trefoil a00 imaginary part, 19% (sonic wind,
  only 4,406 exposures).
- **ConsDB and d14s corner astigmatism and coma disagree.** Spearman ρ 0.18 to 0.67 per
  corner for Z5 to Z10, with median offsets up to 0.5 µm (Z6 at R04 and R44); Z4 and Z11
  agree (ρ 0.80 to 0.96). ConsDB uses the dense Zernike fit, whose first and second
  aberration terms are anticorrelated and biased; the cause is unknown. The sparse fit
  gives an MIW closer to the Batoid expectation, so the d14s values are taken as the
  better ones.
- **Ellipticity follows elevation** (Az/El e1, stretched along elevation at low
  elevation; ρ 0.22 for ε a00 e1). It is strongest in u and g, as differential chromatic
  refraction (DCR) would give, but the r to y trend is larger than DCR alone. Aaron
  suspects tube seeing between M2 and L1, or convection cells above M3; that needs its
  own study (todo item 22).

## Log

### 2026-12-28 — the two open questions

From Aaron:

- The ConsDB and d14s corner astigmatism and coma differ because ConsDB uses the dense
  Zernike fit. Its first and second aberration terms are anticorrelated, with a bias in
  each; the cause is unknown. The sparse fit yields an MIW closer to the Batoid
  expectation, a sign that the dense fit is biased.
- The r to y elevation trend in ellipticity is unexplained. Candidates: tube seeing
  between M2 and L1, or convection cells above M3. Recorded as todo item 22.

### 2026-12-20 — PSF shape against elevation, rotator, azimuth and wind

Asked after Elana found ellipticity correlated with elevation. `code/pointing.py` →
`output/20261220_pointing/` (`psf_pointing.pdf`, `pointing_stats.csv`), 143,067 exposures.
Commits ecb0b2c and this one.

- **No new variables were needed.** `psf_shape` `psf_e{1,2}_azel_p50` are the CCD medians
  of ε in Az/El; the `psf_field` a00 terms match CCD medians of ε, Tε, coma, trefoil, e4,
  kurtosis and T at Spearman ρ 0.93–1.00 (20261027, 690 exposures), and the pixel frame is
  the Az/El value times exp(−isψ). `code/fetch_ccd_medians.py` computed those medians from
  ConsDB; it was removed (unused).
- **The elevation trend is Az/El e1, fixed to the telescope:** the PSF is stretched along
  the elevation direction, more at low elevation. ρ(psf_shape e1 Az/El, elevation) = 0.27
  over all exposures, 0.29 within night; Tε a00 e1 0.28 and 0.31. Az/El e2 shows none
  (ρ 0.05). In the pixel frame the same term appears against the rotator instead
  (ρ(ε pix 2, rotator) 0.27, harmonic fit removes 15% of the power).
- **Strongest in g and u**, the signature of differential chromatic refraction. Median
  psf_shape e1 Az/El (dimensionless) at elevation 20–35 deg and 75–90 deg: u −0.102 and
  +0.008, g −0.163 and +0.012, r −0.060 and +0.015, i −0.063 and +0.009, z −0.058 and
  0.000, y −0.034 and +0.028. ρ against elevation per band: u 0.47, g 0.45, r 0.24,
  i 0.24, z 0.25, y 0.28. The r to y trend (−0.03 to −0.06 at low elevation) is larger
  than DCR alone would suggest; not resolved here.
- **ε itself, not only Tε, follows elevation** (`analyze.py` elevation pages in
  `output/20261220_drivers/psf_field_drivers.pdf`, `elevation.csv`). Huber lines over all
  143,067 exposures: ε a00 e1 −0.071 at elevation 30 deg to −0.004 at 80 deg
  (dimensionless; r 0.16, ρ 0.22); ε a00 e2 −0.002 to +0.011 (ρ 0.06); Tε a00 e1
  −0.039 to +0.003 arcsec² (ρ 0.28); T a00 0.62 to 0.35 arcsec² (ρ −0.25). Per band ρ of
  ε e1: u 0.43, g 0.40, r 0.22, i 0.15, z 0.24, y 0.28; g reaches −0.16 at 25–35 deg.
- **Higher order:** e4 a00 Az/El 1 ρ −0.32 and trefoil a00 Az/El 2 ρ −0.32 against
  elevation; T a00 −0.25 (larger PSF at low elevation).
- **Azimuth and angle into the wind** remove at most 7% of the power of any of these
  (harmonic Huber fits). The joint fit of all four drivers removes 10% of the power of
  ε Az/El e1 and 18% of |Tε a00|.

### 2026-12-20 — first full pass

- Inputs: `code/fetch_inputs.py` → `output/cache/inputs.parquet`, 143,067 exposures × 622
  columns; 110,698 with the complete ConsDB corner wavefront, 129,612 with d14s (22 min).
- Analysis: `code/analyze.py` → `output/20261220_drivers/`. Commits ee1e368, 12fa38d.
- Corner sensors ride the camera: their OCS field position is the rotator-zero position
  times exp(+i·rotator angle). That sign makes the corner w² astigmatism constant over
  rotator angle (−0.23 µm ConsDB, −0.15 µm d14s, OCS); the other sign and no rotation
  both make it rotate. Field terms (Z4 gradient, astig a1, am1, a2) use it.
- Complex correlations are outlier-driven without clipping (coma and trefoil r about 0.3
  with ρ about 0.02); rows beyond 6 robust sigma are dropped before each fit.
- Figure: [best feature per target](figures/best_wavefront_features.png).
- The d14s optical state was not built by Slurm jobs 50261101 to 50261117, as the plan
  entry says: 16 of 17 shards failed in two submissions (exit code 1, no traceback). It
  was built in one local process and merged into `v1/live` (191,294 exposures).
- Open: why ConsDB and d14s corner astigmatism differ by up to 0.5 µm; a quartic edge-ring
  term (todo item 13) may change the Tε a20 result.

### 2026-12-19 — plan agreed

Agreed with Aaron on 2026-12-19:

- **Targets** (`psf_field`, Az/El): Tε a00, a10, a20; T a00, a10, a11; coma a00, a10;
  trefoil a00; kurtosis a00; `pf_eps_frac`. Tε rather than ε, because Tε adds under
  convolution. Coma, trefoil and kurtosis exist from 202603 only.
- **Wavefront**, both sources:
  - ConsDB corner Zernikes and the `optical_state` variant `v22_12__batoid__consdb_v1`;
  - Danish 1.4 sparse (d14s) raft Zernikes from `cwfs_science` `d14-sparse_rso1224`, and
    the `optical_state` variant `v22_12__miw__d14s_rso1224`. Its intrinsic is the MIW
    `d14s-A_50_34_i_fsm_with22_5rot@20261203`, on the matrix `fitted_smatrix`
    `sparse_with22@20261114`, so its v-modes are in that matrix's basis. Compare it
    with ConsDB through the DOF.
  - Field terms from the four corners (OCS): Z4 mean and gradient, astigmatism mean and
    linear terms, coma, trefoil and Z11 means. Also AOS_FWHM and donut blur.
- **Pointing:** tan z, azimuth, rotator angle, band. **Air:** `sonic`, wind,
  `into_wind_deg`, louvers. **Thermal:** the 23 `iq_environment` inputs.
- **Analysis:**
  1. Rotator decomposition q = A + B·exp(iσθ_rot) per elevation bin.
  2. Telescope-fixed part against tan z, per band.
  3. Spin-matched complex correlations of the PSF terms (converted to OCS with
     a_OCS = conj(a_AzEl)) with wavefront terms and bilinear products, ConsDB beside
     d14s.
  4. Environment on the residuals: within-night and all-night Spearman, forward
     selection with night-grouped folds, variance budget.
- **Fits:** Huber (real RLM; complex Huber IRLS on |r|). Report Pearson r and Spearman
  rho. Each target uses its largest overlap, plus a check on the common sample.
- **Output:** one PDF with a summary table first, then CSVs.

Built for it: the `optical_state` variant `v22_12__miw__d14s_rso1224` (builder 8c793c9),
as Slurm jobs 50261101 to 50261117, merged into `v1/live`.
