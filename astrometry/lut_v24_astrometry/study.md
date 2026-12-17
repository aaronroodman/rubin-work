---
study: lut_v24_astrometry
topic: astrometry
status: active
question: How large is the astrometric and pointing change from the v23 hexapod LUT to v24 (visit_pairs_lut v23post-cells-extrap140), as a function of elevation and rotator angle?
answer: 'v24 moves the boresight by ca -32 to +57 arcsec (cross-elevation) and ce -42 to +3 arcsec (elevation) over El 25-80 deg, Rot -80 to +80 deg, nearly all from the Camera hexapod and strongly rotator-dependent; in-field change is negligible (scale <= 22 ppm, rotation < 0.001 arcsec).'
uses:
  lut_astrometry: v24-cells-extrap140@20261217
  visit_pairs_lut: v23post-cells-extrap140@20261217
started: 2026-12-17
---

# `lut_v24_astrometry`

## Question

How large is the astrometric and pointing change from the v23 hexapod LUT to v24 (visit_pairs_lut v23post-cells-extrap140), as a function of elevation and rotator angle?

## Current answer

v24 moves the boresight by ca -32 to +57 arcsec (cross-elevation) and ce -42 to +3 arcsec (elevation) over El 25-80 deg, Rot -80 to +80 deg, nearly all from the Camera hexapod and strongly rotator-dependent; in-field change is negligible (scale <= 22 ppm, rotation < 0.001 arcsec).

## Log

### 2026-12-17 — started

Study created.

### 2026-12-17 — v24 report

Run `20261217_v24_report` (`code/lut_v24_report.py`, PDF `lut_v24_astrometry.pdf`), on
`lut_astrometry v24-cells-extrap140@20261217`.

- Sign convention checked on the deployed MTAOS `pointing_correction_matrix` (ts_config_mttcs
  v0.24.4, sky-tested signs): with batoid DOF = −d and dy, Ry negated again, batoid's
  boresight image shift matches all 8 collimation rows in sign; magnitudes agree within 0.1 %,
  Cam Rx and Ry within 0.9 % (17.70 vs 17.54 mm/deg). No image-frame flip is needed.
- Boresight change as collimation offset: ca −32.5 to +56.7 arcsec, ce −42.5 to +2.7 arcsec.
  Camera hexapod |(ca, ce)| up to 70.0 arcsec, M2 up to 3.6 arcsec. Batoid and the MTAOS
  matrix agree within 0.017 arcsec. ca falls by about 0.55 arcsec per deg of rotator angle.
- In-field: scale −3.5 to +21.7 ppm, field rotation < 0.0007 arcsec, non-affine residual
  nMAD < 0.83 µm (0.017 arcsec) on the 3x3 grid. Batoid is linear: direct trace minus
  sensitivity × ΔDOF < 0.008 µm.

![Boresight ca, ce: total, M2, Camera](figures/pointing_maps.png)

Under v23 the Trim carried this and MTAOS sent it as collOffset each visit. With v24 the
Trim shrinks, so the TPOINT model must take it over, rotator dependence included:
`astrometry/lut_v24_pointing`.
