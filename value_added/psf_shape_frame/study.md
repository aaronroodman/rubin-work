---
study: psf_shape_frame
topic: value_added
status: active
question: Do the ConsDB per-CCD PSF moments, rotated to Az/El, reproduce the RubinTV psf_shape_azel whiskers, and do the ConsDB sonic-anemometer values agree with the raw EFD?
answer: 'Yes to both (e1, e2). RubinTV coma and trefoil are drawn in the pixel frame, not Az/El (coma axes match pixel-frame ConsDB coma to 5-20 deg median on 4 visits, 32-58 deg if rotated). ConsDB per-CCD moments rotated to Az/El match the RubinTV whiskers on 4 visits (rotator -45.7 to +50.9 deg), with |e| quartiles within 0.004 of RubinTV and a WCS check within 0.0038. The AOS OCS is Az/El mirrored in elevation (e2_ocs = -e2_azel). Raw-EFD sonic means equal ConsDB to 0.0000 m/s (median, 2 nights).'
uses:
  value_added: v1@snapshots/20261025b
started: 2026-11-04
---

# `psf_shape_frame`

## Question

Do the ConsDB per-CCD PSF moments, rotated to Az/El, reproduce the RubinTV psf_shape_azel whiskers, and do the ConsDB sonic-anemometer values agree with the raw EFD?

## Current answer

Yes to both.

- ConsDB `ccdvisit1_quicklook` per-CCD moments, rotated by `rubinwork.psf_shape.azel_rotation`, give the same whiskers, e1 and e2 maps as the RubinTV `psf_shape_azel` plots for `day_obs` 20261027 seq 109, 111, 119 and 131 (rotator angle -45.7 to +50.9 deg). The |e| quartiles over CCDs are within 0.004 (dimensionless) of the RubinTV quartiles over stars.
- A boresight WCS gives the same Az/El directions to 0.0038 (dimensionless, largest element difference of unit vectors).
- The AOS OCS is not the Az/El frame: +x_OCS = +Az, +y_OCS = -El. So `e1_ocs = e1_azel` and `e2_ocs = -e2_azel`.
- RubinTV draws coma and trefoil in the pixel (camera) frame, not Az/El. `summit_extras` `makeAzElPlot` rotates e1, e2 and positions but not `coma1/2` or `trefoil1/2`. The RubinTV coma arrow axes match ConsDB per-CCD pixel-frame coma to a median 5 to 20 deg on the same 4 visits, against 32 to 58 deg for coma rotated to Az/El (chance 45 deg). True Az/El coma and trefoil are `exp(i s psi)` times the pixel values (s = 1, 3; psi = -(90 deg + rotator angle)).
- Raw-EFD sonic means (value-added `sonic` group) equal ConsDB `mt_salindex<idx>_wind_speed_<a>_mean` to a median 0.0000 m/s for salIndex 110 and 123-126, on 20260410 and 20261027 (723 and 1,502 visits).

## Log

### 2026-12-19 — coma and trefoil against RubinTV

`code/coma_trefoil_vs_rubintv.py`, run `output/20261219_coma_trefoil_vs_rubintv/`
(`coma_trefoil_vs_rubintv.pdf`). ConsDB `psf_coma_1/2` and `psf_trefoil_1/2` (per-CCD
medians over PSF stars, HSM standardized moments, pixel frame) on 181 CCDs, drawn at
Az/El positions both unrotated and rotated by `exp(i s psi)`, beside the RubinTV page,
for 20261027 seq 109, 111, 119 and 131.

Reading `summit_extras` `psfPlotting.makeAzElPlot`: e1, e2 and positions are rotated to
Az/El (the same rotation as `azel_rotation`), coma and trefoil are not. The test: each
RubinTV coma arrow's axis (mod 180 deg, from its pixels in the PNG) against the nearest
CCD's ConsDB coma axis, for CCDs with |coma| above the visit median.

| seq | rotator [deg] | RubinTV arrows | median axial difference, pixel frame [deg] | median axial difference, Az/El [deg] |
|---|---|---|---|---|
| 109 | -45.7 | 167 | 10.0 | 37.5 |
| 111 | -41.0 | 114 | 5.0 | 49.2 |
| 119 | -40.5 | 153 | 20.5 | 58.4 |
| 131 | 50.9 | 83 | 14.2 | 32.5 |

Chance gives 45 deg. RubinTV's Az/El coma panel shows pixel-frame directions; trefoil
uses the same unrotated code path (not measured from the PNG). The RubinTV kurtosis
median is 2.13 on seq 109, near the Gaussian value of 2 for these standardized moments.

### 2026-11-04 — started

Study created.

`notebooks/psf_shape_azel_check_v1.ipynb`, PDF in `output/20261104_azel_vs_rubintv/`. Library `rubinwork/psf_shape.py`; value-added groups `psf_shape` and `sonic` added to `build_efd_db`.

- Per-CCD whiskers match the four RubinTV plots. Rotator angle from ConsDB `physical_rotator_angle`, 0.2 to 0.4 deg from rotTelPos.
- |e| p25/p50/p75 over CCDs against RubinTV over stars: seq 111 (0.148, 0.193, 0.243) against (0.148, 0.190, 0.242).
- WCS test and OCS relation as in the answer.
- Raw ξ at 2 and 6 CCDs: seq 111, the most coherent, has xi_e1e1 0.0257 and 0.0160, xi_e2e2 0.0123 and 0.0116 (dimensionless; 904 and 1,904 CCD pairs).
- Sonic: EFD means equal ConsDB. The EFD has 107 visits for 110 and 25 for 123-126 that ConsDB lacks (2 nights).
- The EFD answers from milano batch nodes once `EXTERNAL_INSTANCE_URL` is set (`code/efd_batch_probe.py`, job 43082426). `make_efd_client` now does that.
