---
study: pointing_residuals
topic: astrometry
status: active
question: What patterns in elevation, camera rotator angle and azimuth do the per-exposure pointing-model errors (encoder-derived minus plate-solved boresight) show since the MTAOS pointing correction started on 2026-06-01?
answer: 'Since 2026-06-01 (28,635 plate-solved exposures, 53 nights) the error, encoder-derived minus plate-solved, is dominated by offsets of median -11.6 arcsec cross-elevation and -11.2 arcsec elevation that drift from about -5 to -10 arcsec in June to -13 to -18 arcsec in November and December, with an azimuth pattern in both axes and an unsigned rotation error that grows to about 140 arcsec at rotator -75 deg.'
uses:
  rubintv_metadata: lsstcam@live
  value_added: v1@snapshots/20261217
started: 2026-12-17
---

# `pointing_residuals`

## Question

What patterns in elevation, camera rotator angle and azimuth do the per-exposure pointing-model errors (encoder-derived minus plate-solved boresight) show since the MTAOS pointing correction started on 2026-06-01?

## Current answer

Since 2026-06-01 (28,635 plate-solved exposures, 53 nights) the error, encoder-derived minus plate-solved, is dominated by offsets of median -11.6 arcsec cross-elevation and -11.2 arcsec elevation that drift from about -5 to -10 arcsec in June to -13 to -18 arcsec in November and December, with an azimuth pattern in both axes and an unsigned rotation error that grows to about 140 arcsec at rotator -75 deg.

## Log

### 2026-12-17 — started

Study created.

### 2026-12-17 — first heat maps, from 2026-06-01

Data: RubinTV's per-exposure pointing offsets, copied from the Summit as product
`rubintv_metadata lsstcam@live` (439 nights, 20241003 to 20261217) and stored in the
value-added database as the new `pointing` group (snapshot `20261217`). Elevation, azimuth
and camera rotator angle from ConsDB. Sign: encoder-derived (TPOINT model plus the MTAOS
collimation offset) minus plate-solved. RubinTV published no offsets on 23 of the 76 nights
since 2026-06-01, among them 20261209 to 20261212.

Run `20261217_heatmaps_from_20260601` (`code/pointing_heatmaps.py`): 28,635 exposures,
4 dropped with a total offset above 300 arcsec.

| quantity [arcsec] | median | nMAD |
|---|---|---|
| cross-elevation ΔA cos E | −11.6 | 5.4 |
| elevation ΔE | −11.2 | 7.0 |
| ΔRA cos Dec | −12.4 | 9.4 |
| ΔDec | −0.1 | 9.6 |
| ΔRot (unsigned) | 23.7 | 21.6 |

- Nightly medians drift: about −5 to −10 arcsec in both axes in June and July, −13 to
  −18 arcsec from late October on (no nights in August and September).
- Against azimuth: the cross-elevation error is most negative at azimuth 0 to 120 deg
  (about −15 to −20 arcsec) and near −5 arcsec at 150 to 200 deg; the elevation error is
  near 0 at azimuth 50 to 180 deg and −10 to −20 arcsec at 200 to 360 deg. Both look like
  azimuth-axis tilt terms (AN, AW) that have moved since the 2026-02-17 fit.
- |ΔRot| grows toward negative rotator angle, to about 140 arcsec at −75 deg and low
  elevation, and is about 10 to 20 arcsec at positive rotator angle.
- The maps mix epochs: the sky and rotator coverage differ between June to July and
  October to December, so part of a pattern can be the drift.

![Pointing error vs elevation and azimuth](figures/el_az_maps.png)
