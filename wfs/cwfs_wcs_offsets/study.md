---
study: cwfs_wcs_offsets
topic: wfs
status: answered
question: Do the corner-sensor WCS offsets agree with the RubinTV central-CCD pointing offsets, and do the chief-ray angle and plate scale from Batoid explain the per-sensor offsets and the 2-3% slope?
answer: The CWFS sensor-mean WCS offset equals the RubinTV central-CCD offset to slope 1.0007-1.0010 and 0.11-0.12 arcsec nMAD once a 0.71 arcsec camera-fixed offset (CCS x -0.67, y +0.24 arcsec) is removed; that offset made the apparent 2-3% slope. Extra minus intra radial offset is -7.08 arcsec against -7.24 from the Batoid non-telecentric beam; plate scale changes 0.1-0.35% centre to edge.
uses:
  value_added: v1@snapshots/20261223
started: 2026-12-23
---

# `cwfs_wcs_offsets`

## Question

Do the corner-sensor WCS offsets agree with the RubinTV central-CCD pointing offsets, and do the chief-ray angle and plate scale from Batoid explain the per-sensor offsets and the 2-3% slope?

## Current answer

- The CWFS sensor-mean WCS offset equals the RubinTV central-CCD pointing offset to a
  slope of 1.0007-1.0010 (dimensionless) and 0.11-0.12 arcsec nMAD per axis, once a
  0.71 arcsec offset fixed in the camera frame is removed (CCS field angle x −0.67,
  y +0.24 arcsec; 36 µm). That offset, turning with the camera on the sky, is what made
  the apparent 2-3 % slope.
- Extra-focal sensors sit −5.3 to −6.3 arcsec radially and intra-focal +1.2 to +1.7 arcsec
  from the visit mean. The difference, −7.08 arcsec, is the non-telecentric beam (Batoid:
  −7.24 arcsec for ±1.5 mm, inward tilt). A common −2.1 arcsec inward term is unexplained.
- Plate scale changes 0.1-0.35 % from centre to the CWFS radius, and the camera model
  follows Batoid to 0.1 %.

## Log

### 2026-12-23 — analysis 1: CWFS offsets vs RubinTV, telecentric shift

Run `20261223_wcs_vs_rubintv` (`wcs_offsets.py`, `447f4ed`). Data: the per-sensor
raw-minus-refit WCS offsets in the `zernikes` metadata of the d14_sparse_unpaired runs
(ts_wep `a381e7df`), 7,170 visits over 19 nights (20261110, 20261126-20261219), read from
the Butler once and then from the run's `sensors.parquet`; RubinTV central-CCD offsets
from `value_added` v1@snapshots/20261223. Visit mean of the 6-8 sensors with a good refit;
n = 6,396 visits with RubinTV.

- **The 2-3 % slope against RubinTV is a camera-fixed offset, not a scale.** CWFS − RubinTV
  in east/north is an arc of radius about 0.7 arcsec ([figure](figures/delta_el_vs_delta_xel.png)).
  Rotated by `boresightRotAngle` it is constant: (−0.239, −0.671) arcsec with nMAD 0.120,
  0.112 arcsec; in CCS, field-angle offset x −0.670, y +0.239 arcsec, 0.71 arcsec = 36 µm
  ([figure](figures/delta_ccs_fixed.png)). This offset turns with the camera's angle on the
  sky, which is correlated with the pointing errors, and so it made the slopes (east 1.0237,
  north 1.0287; cross-el 0.9827, el 0.9838, dimensionless) and frame-dependent intercepts.
- With it removed, CWFS = (1.0007 ± 0.0001) × RubinTV east and (1.0010 ± 0.0001) north
  (Huber); cross-el 0.9979 ± 0.0004, el 1.0009 ± 0.0003. Pearson r 0.9953-0.9996, Spearman
  rho 0.9941-0.9995, n = 6,396. CWFS − RubinTV nMAD 0.11-0.12 arcsec on each axis.
- **Telecentricity.** Per-sensor CCS offset less the visit mean, radial (+ outward), median
  over visits: extra-focal (SW0) −5.3 to −6.3 arcsec, intra-focal (SW1) +1.2 to +1.7 arcsec,
  nMAD 1.5-1.8 arcsec per visit. Batoid (`LSST_r.yaml`, 622 nm): the donut centroid on a
  sensor 1.5 mm beyond focus moves −3.59 arcsec (inward; centroid ray 6.84 deg, chief ray
  6.28 deg at 1.637 deg), and 1.5 mm before focus +3.66 arcsec (at 1.729 deg). **Extra minus
  intra: −7.08 arcsec measured, −7.24 predicted.** The tilt points inward.
- A common −2.1 arcsec (inward) radial term on both sides is not explained: the design
  optics put the in-focus image 1.6-1.9 arcsec *outward* of the camera model at the CWFS
  field angles (80-95 µm). Tangential terms −0.6 to −1.8 arcsec (SW0), ±0.8 (SW1).
- **Plate scale** is not the slope: Batoid centre 20.0064 arcsec/mm, at the CWFS radius
  radial 19.937-19.944 and tangential 19.984-19.986; cameraGeom 20.0059, 19.956-19.961 and
  19.989-19.991 arcsec/mm. Centre to edge 0.1-0.35 %, and the camera model follows it to
  0.1 %.
- Per-sensor slopes against RubinTV (0.79-1.27, dimensionless) are biased by each sensor's
  own camera-fixed offset in the same way; not used.
- Open: the WCS scale term per sensor (median −770 ppm SW0, −240 ppm SW1) does not match
  the Batoid defocused-centroid scale (−211, −749 ppm) in sign of the difference; the
  sign convention of the comparison needs checking.

Next:
- The as-built optics (`Rubin_v3.14_r.yaml`) for the common −2.1 arcsec radial term.
- Use the CWFS mean less the 0.71 arcsec CCS offset as the pointing datum in
  `aos/astro_state` 3c, once RubinTV is in place.

### 2026-12-23 — started

Study created.
