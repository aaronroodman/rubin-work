# wcs

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [default_camera_wcs](default_camera_wcs/study.md) | parked | 2026-12-22 | What camera-geometry file gives a default WCS that matches the typical on-sky plate scale, with fixed offsets for the guider CCDs? |
| [guider_wcs_platescale](guider_wcs_platescale/study.md) | answered | 2026-12-20 | Yes, there is a real radial term beyond the per-CCD boresight offset (0.06-0.09 px/mm after mean-subtraction), but it is not a stable, fully-characterized camera distortion: a one-offset-plus-one-plate-scale corrected WCS cuts the median corner residual from 23.6 to 4.0 arcsec but does not reach zero, and the fitted slope and zero-crossing both drift across one night. |

<!-- END generated -->
