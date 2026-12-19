# PSF field metrics: definitions, coordinate frames and fits

> **Status:** current (code in `rubinwork.psf_field`; group `psf_field` of `visit_telemetry`, built 20250415 to 20261218) · **Last updated:** 2026-12-19 · **Kind:** reference (definitions)

Definitions behind the `psf_field` group of the value-added database (`visit_telemetry`
columns `pf_*`, code `rubinwork.psf_field`). Each
quantity measured per CCD by the Rubin pipelines is fit across the LSST Camera
(LSSTCam) focal plane with a low-order polynomial in field position. The PSF (point
spread function) quantities are:

- the second-moment ellipticity;
- the size;
- their product, the anisotropy;
- the full width at half maximum (FWHM);
- the higher moments: coma, trefoil, fourth-order ellipticity and kurtosis.

All of them come from the Consolidated Database (ConsDB) table
`cdb_lsstcam.ccdvisit1_quicklook`, one row per CCD per visit. The table also carries
the Z1–Z6 fits of the Times Square nightly report notebook, computed that notebook's
way, and the formulas linking those fits to the ones defined here.

## 1. Coordinate frames

| frame | axes | units | where it is used |
|---|---|---|---|
| CCD pixel | x = column, y = row of one CCD | pixel | ConsDB moments |
| DVCS focal plane | afw `FOCAL_PLANE` | mm | the notebook fits |
| field angle | afw `FIELD_ANGLE`, axes parallel to DVCS | deg | CCD positions before rotation |
| **Az/El** | +x toward increasing azimuth, +y toward increasing elevation | deg (positions), arcsec (sizes) | **every fit in this table** |
| OCS | +x = +Az, +y = −El | | the Active Optics System (AOS) |

DVCS is the camera's data visualization coordinate system. All 189 science CCDs have
yaw 0 deg, so every CCD's pixel axes are parallel to the DVCS and field-angle axes. Field
angle is 0.005552 to 0.005556 deg per mm of focal plane, with no axis flip.

**Az/El is the frame of the RubinTV `psf_shape_azel` plots** and of the existing
`psf_shape` table. A whisker along +x is elongated in azimuth, so e1 > 0. A whisker
along +y is elongated in elevation, so e1 < 0. The study
[`psf_shape_frame`](../psf_shape_frame/study.md) checked this frame against four RubinTV
plots and the visit World Coordinate System (WCS).

### From DVCS to Az/El

The map from DVCS to Az/El is a pure rotation, with determinant +1:

```
R(ψ) = [[cos ψ, −sin ψ], [sin ψ, cos ψ]],    ψ = −(90° + θ_rot)
```

Here θ_rot [deg] is ConsDB `visit1_quicklook.physical_rotator_angle`, which is within
0.4 deg of rotTelPos. The rotation is `rubinwork.psf_shape.azel_rotation(θ_rot)`.

### OCS

The OCS (optical coordinate system, SITCOMTN-003) is Az/El mirrored in elevation. For
any complex quantity q and position w defined below:

- q_OCS = conj(q_AzEl) and w_OCS = conj(w_AzEl);
- so every fit coefficient obeys a_OCS = conj(a_AzEl).

For the ellipticity this is the familiar e1_OCS = e1_AzEl, e2_OCS = −e2_AzEl.

### Why Az/El and not the camera frame

The mirrors, and so the optical patterns fixed to them, keep a fixed orientation in
Az/El. Patterns fixed to the camera turn with the rotator. Section 4 uses this to tell
the two apart.

## 2. Per-CCD quantities

### Second moments, ellipticity, size and anisotropy

ConsDB `psf_ixx`, `psf_iyy`, `psf_ixy` [pixel²] are the Gaussian-weighted adaptive
moments of the PSF model image at the CCD centre (`Psf.computeShape` in
`ComputeExposureSummaryStatsTask`). Each CCD gives one sample.

The pixel moments M_pix are mapped to Az/El with the camera model's local Jacobian
J = ∂(field angle)/∂(pixel) [arcsec/pixel] at the CCD centre, then rotated:

```
M_AzEl = R(ψ) · J · M_pix · Jᵀ · R(ψ)ᵀ          [arcsec²]
```

J is not a plain 0.2 arcsec/pixel scale. Over the 181 CCDs used, the mean scale runs
from 0.19970 to 0.20006 arcsec/pixel. That changes T by at most 0.36% of T, which is
negligible. But at 1.79 deg the radial scale is 0.18% smaller than the tangential one, so
a PSF that is round on the sky has a pixel-frame |e| of 0.0036 (0.0011 at 1.0 deg). That
fake pattern is radial and grows as r², so it would land entirely in a20 of section 3.
Applying J removes it. The existing `psf_shape` table uses the rotation only.

**Sources of the pixel scale.**
- J comes from the camera model (afw `PIXELS` → `FIELD_ANGLE`), which is static.
- ConsDB per-CCD `pixel_scale` and visit-level `pixel_scale_median` are empty for every
  month. The RubinTV sidecar metadata has no pixel scale either.
- The fitted WCS scale is in the Butler `preliminary_visit_summary` column `pixelScale`,
  one value per CCD (collection `LSSTCam/runs/nightlyValidation`). On visit 2026041500332
  it runs from 0.20029 arcsec/pixel at the field centre to 0.19985 beyond 1.6 deg (188
  CCDs). That is about 0.1% above the camera model, with the same radial trend.
- `pixelScale` is isotropic, so it cannot replace J for the radial/tangential
  anisotropy.

With Ixx, Iyy, Ixy now the elements of M_AzEl:

| quantity | definition | units | spin |
|---|---|---|---|
| size | T = Ixx + Iyy (a round Gaussian has T = 2σ²) | arcsec² | 0 |
| anisotropy | Tε = (Ixx − Iyy) + 2i·Ixy | arcsec² | 2 |
| ellipticity | ε = e1 + i·e2 = Tε / T | dimensionless | 2 |
| FWHM | 2.3548 · (Ixx·Iyy − Ixy²)^{1/4} | arcsec | 0 |

The ellipticity is the *distortion*, |ε| = (a² − b²)/(a² + b²) for axes a and b, not the
reduced shear (a − b)/(a + b). The FWHM uses the determinant radius, the same quantity as
ConsDB `psf_sigma`.

**Why the anisotropy is kept.** Unweighted second moments add under convolution. So for
PSF = atmosphere ⊗ optics:

- T = T_atm + T_opt;
- Tε = (Tε)_atm + (Tε)_opt.

A near-uniform atmosphere then only shifts the constant term of Tε. In ε, by contrast, it
also scales the optical pattern down by T_opt / T. Adaptive moments are weighted, so the
sum is exact only for Gaussians and close to exact otherwise.

### Higher moments

ConsDB `psf_coma_*`, `psf_trefoil_*`, `psf_e4_*` and `psf_kurtosis` are per-CCD medians
over PSF stars. They are not from the PSF model. Each is built from the HSM (Hirata and
Seljak 2003) standardized moments M_pq of `ext_shapeHSM_HigherOrderMomentsSource`. Each
star's position offsets are whitened by its own adaptive second moments,
u = M^{−1/2}·(x − x̄). This uses the symmetric square root (Hirata and Seljak 2003, eq.
6). The Gaussian weight is exp(−|u|²/2), and M_pq is the weighted mean of u_x^p·u_y^q.

The source docstring says these coordinates are along the star's major and minor axes.
The code does not rotate: M^{−1/2} is symmetric, so u keeps the pixel orientation.

| ConsDB pair | complex form | value | spin |
|---|---|---|---|
| `psf_coma_1`, `_2` | ⟨(u_x + i·u_y)·\|u\|²⟩ | (M30 + M12) + i(M21 + M03) | 1 |
| `psf_trefoil_1`, `_2` | ⟨(u_x + i·u_y)³⟩ | (M30 − 3M12) + i(3M21 − M03) | 3 |
| `psf_e4_1`, `_2` | ⟨(u_x + i·u_y)²·\|u\|²⟩ | (M40 − M04) + i·2(M31 + M13) | 2 |
| `psf_kurtosis` | ⟨\|u\|⁴⟩ | M40 + 2M22 + M04 | 0 |

All four are dimensionless. A Gaussian has coma = trefoil = e4 = 0 and kurtosis = 2.
These columns are filled from 202603 on, not before.

**Frame change for the higher moments.** The whitening absorbs any linear map up to a
rotation. For a map A, M'^{−1/2}·A is orthogonal (the polar decomposition), so u
transforms by a rotation only. The anisotropic pixel scale therefore does not affect these
moments. The only change of frame needed is

```
q_AzEl = e^{i·s·ψ} · q_pix
```

for a complex quantity of spin s. The Jacobian is symmetric to 10⁻³ (R30_S20: off-diagonal
0.00017 against diagonal 0.1996 arcsec/pixel), so it has no rotation part to include.

**RubinTV coma and trefoil are not in Az/El.** The RubinTV `psf_shape_azel` page
(`summit_extras` `makeAzElPlot`) rotates e1, e2 and the positions into Az/El, but draws
coma and trefoil with the pixel-frame values. Its coma arrows match ConsDB pixel-frame
coma to a median axial difference of 5 to 20 deg on four visits, against 32 to 58 deg for
the Az/El values, where chance gives 45 deg
([`psf_shape_frame`](../psf_shape_frame/study.md), 2026-12-19). To compare with RubinTV,
undo the rotation: q_pix = e^{−i·s·ψ}·q_AzEl.

## 3. The field fit

### CCDs used

The fits use the 181 science CCDs that remain after removing the 8 corner CCDs, which
receive almost no light: R01_S00, R03_S02, R10_S00, R14_S02, R30_S20, R34_S22, R41_S20 and
R43_S22 (detectors 0, 20, 27, 65, 123, 161, 168, 188). Their centres are at 1.894 deg
field radius. The next ring is at 1.790 deg.

### Model

The position of CCD i is its centre field angle, rotated into Az/El and normalized:

```
w_i = (x_i + i·y_i) / R0,      R0 = 1.75 deg
```

A field q of spin s is fit with six complex terms:

```
q(w) = a00 + a10·w + a01·w̄ + a20·w² + a11·w·w̄ + a02·w̄²
```

Each a_mn multiplies w^m·w̄^n, so a spin field has 12 real parameters. Fitting a complex
q this way is the same as a general quadratic in x and y for each of Re q and Im q. The
grouping by w and w̄ only sorts the terms by pattern.

### Scalar fields

A scalar field (T, FWHM, kurtosis) is real, so a01 = conj(a10) and a02 = conj(a20). That
leaves 6 real parameters:

```
q(w) = a00 + 2·Re(a10·w) + a11·|w|² + 2·Re(a20·w²)
```

with a00 and a11 real.

### Fit method

The fit is iteratively reweighted least squares with Tukey bisquare weights, as in the
notebook's `fit_zernike_irls`:

- weight W_i = (1 − (|r_i| / (c·ŝ))²)² for |r_i| < c·ŝ, and 0 beyond, with c = 3;
- r_i is the residual at CCD i;
- for scalar fields, ŝ = 1.4826 · median|r_i − median r|;
- for complex fields, ŝ = median|r_i| / √(ln 2), the robust root mean square (RMS) of
  |r| for a circular Gaussian;
- iterate until the coefficients change by less than 10⁻⁶ (at most 50 passes).

Each fit also reports:
- the RMS of |r| over CCDs with W_i > 0;
- the number of CCDs used and the number rejected;
- the fraction of the signal the model carries, over CCDs with W_i > 0
  (dimensionless). For spin fields it is f = 1 − Σ|r_i|² / Σ|q_i|², about zero, since
  the mean is itself a pattern term. For scalar fields it is f = 1 − Σr_i² / Σ(q_i − q̄)²,
  about the CCD mean q̄, since a large constant would otherwise make f near 1.

### Fields

| field | per-CCD input | spin | real params | dates |
|---|---|---|---|---|
| ε | PSF model | 2 | 12 | all |
| Tε | PSF model | 2 | 12 | all |
| T | PSF model | 0 | 6 | all |
| coma | star medians | 1 | 12 | 202603 on |
| trefoil | star medians | 3 | 12 | 202603 on |
| e4 | star medians | 2 | 12 | 202603 on |
| kurtosis | star medians | 0 | 6 | 202603 on |

The FWHM is summarized by percentiles over the 181 CCDs: p05, p50, p95 and
sqrt(p95² − p05²) [arcsec].

## 4. What each term means

### Pattern of each term

Write w = r·e^{iφ}. The pattern each term draws, for a spin-s field:

- **a00:** uniform over the field.
- **a10·w and a01·w̄:** amplitude ∝ r. Together they are the four gradients ∂Re q/∂x,
  ∂Re q/∂y, ∂Im q/∂x and ∂Im q/∂y.
- **a11·|w|²:** amplitude ∝ r², with the same orientation everywhere.
- **a20·w² and a02·w̄²:** amplitude ∝ r², with the orientation turning as +2φ and −2φ
  around the field.

For a spin-2 field, the whisker angle is β = arg(q)/2. Then:

| term | whisker angle β | pattern |
|---|---|---|
| a00 | arg(a00)/2 | uniform |
| a10·w | (arg a10 + φ)/2 | |
| a01·w̄ | (arg a01 − φ)/2 | |
| a20·w² | arg(a20)/2 + φ | radial if arg a20 = 0, tangential if π, a pinwheel otherwise |
| a11·\|w\|² | arg(a11)/2 | one direction everywhere |
| a02·w̄² | arg(a02)/2 − φ | quadrupole |

### Behaviour under rotation

If the frame rotates by α, then w → e^{iα}·w and q → e^{isα}·q. So a_mn → e^{iσα}·a_mn,
with coefficient spin σ = s − m + n:

| field spin s | a00 | a10 | a01 | a20 | a11 | a02 |
|---|---|---|---|---|---|---|
| 0 (T, kurtosis) | 0 | −1 | (1) | −2 | 0 | (2) |
| 1 (coma) | 1 | **0** | 2 | −1 | 1 | 3 |
| 2 (ε, Tε, e4) | 2 | 1 | 3 | **0** | 2 | 4 |
| 3 (trefoil) | 3 | 2 | 4 | 1 | 3 | 5 |

For scalar fields, a01 and a02 are not free; they are shown in brackets.

A coefficient with σ = 0 is the same in every frame. These are:
- the radial/tangential term a20 of a spin-2 field;
- the radial term a10 of coma (field coma ∝ w);
- the constant and the bowl of a scalar field.

Trefoil has none at this order; that would need a w³ term.

A pattern fixed to the camera has a_mn in Az/El turning as e^{−iσ·θ_rot}. A pattern
fixed to the telescope optics has steady a_mn. Coefficients with σ = 0 cannot tell the two
apart.

## 5. The Times Square nightly report fits

The notebook `nightly_report_ts_version.ipynb` fits Z1–Z6 to two scalars per visit, with
the same Tukey IRLS:

- |e| on 157 CCDs. It drops a 32-CCD edge list, which includes the 8 corner CCDs above.
- FWHM on all 189 CCDs, with FWHM = `psf_sigma` × 2.3548 × 0.2 arcsec/pixel.

Its moments are in the pixel frame, with no Jacobian. Positions are DVCS mm divided by
1.9, so the normalized radius ρ reaches about 166 (dimensionless), not 1. Its basis, with
x' = x_mm / 1.9 and y' = y_mm / 1.9:

```
Z1 = 1, Z2 = 2x', Z3 = 2y', Z4 = √3(2ρ² − 1), Z5 = √6·2x'y', Z6 = √6(x'² − y'²)
```

The table stores its coefficients c1…c6 for both fits, computed exactly this way. Its
plotted values are:

- gradient x = c2 / 0.0055556;
- gradient y = c3 / 0.0055556;
- bowl = c4 / 0.0055556².

The /0.0055556 conversion omits factors of 2/1.9 = 1.05 on the gradients and
2√3/1.9² = 0.96 on the bowl.

### Approximate link to the spin fit of ε

|e| is not linear in ε, so the link is first order in the field terms around the mean
whisker a00.

1. Let û = conj(a00)/|a00|.
2. For each term a_mn other than a00, form g_mn = û·a_mn·e^{i(m−n)ψ}. The factor
   e^{i(m−n)ψ} moves the positions back to the DVCS frame; |e| itself does not depend on
   the frame.
3. In DVCS coordinates (x, y in units of R0):

   ```
   |e| ≈ |a00| + A_x·x + A_y·y + A_r·r² + A_c·(x² − y²) + A_s·2xy
   ```

   with:
   - A_x = Re g10 + Re g01 and A_y = Im g01 − Im g10;
   - A_r = Re g11;
   - A_c = Re g20 + Re g02 and A_s = Im g02 − Im g20.
4. With S = R0 / (1.9 × 0.0055556) = 165.8 (dimensionless):
   - c1 = |a00| + A_r/(2S²);
   - c2 = A_x/(2S) and c3 = A_y/(2S);
   - c4 = A_r/(2√3·S²);
   - c5 = A_s/(√6·S²) and c6 = A_c/(√6·S²).

Step 4 is exact, because Z1–Z6 span the same quadratic. All the approximation is in
step 3. The notebook's Z2/Z3 gradient is the ε gradient projected on the mean whisker
direction. A gradient through zero, such as ε = g·x, gives |e| = g·|x|: a V that shows
up as a bowl, with no Z2 or Z3.

### Test of the formulas

Night 20260415, 610 science visits. The spin fit used all 189 CCDs, ordinary least
squares and pixel moments. ρ is the Spearman correlation with the notebook value, over
n = 610 visits.

| notebook coefficient | ρ, formulas | ρ, \|fitted ε\| at the 157 CCDs, refit |
|---|---|---|
| Z1 | 0.99 | 0.99 |
| Z2 | 0.87 | 0.92 |
| Z3 | 0.87 | 0.88 |
| Z4 | 0.66 | 0.80 |
| Z5 | 0.50 | 0.55 |
| Z6 | 0.58 | 0.65 |

- **Where the formulas work:** in the 540 visits where |a00|² ≥ 0.5 of the mean |e|²,
  Z2/Z3 reach ρ = 0.90–0.91.
- **Where they fail:** in the other 70 visits, the formulas give ρ = 0.13–0.73.
- **What limits Z4–Z6:** even the numeric route reaches only ρ ≤ 0.80. The notebook's
  quadratic terms of |e| also pick up |·| of structure beyond quadratic order, which is
  10–19% of the ellipticity power, plus noise bias.

This is why the table stores the notebook's coefficients directly rather than deriving
them.

The equivalent Z1–Z6 fit applied to e1 and e2 separately, instead of to |e|, is exactly
the spin fit of ε: the fractions of power carried agree to 2 × 10⁻¹⁶. The coefficients
map as follows, with c_j = c_j[e1] + i·c_j[e2] in units of R0:

- a00 = c1 − √3·c4 and a11 = 2√3·c4;
- a10 = c2 − i·c3 and a01 = c2 + i·c3;
- a20 = √6(c6 − i·c5)/2 and a02 = √6(c6 + i·c5)/2.
