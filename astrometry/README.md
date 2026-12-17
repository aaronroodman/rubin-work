# astrometry

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [astrometry_residual_field](astrometry_residual_field/study.md) | parked | 2026-08-14 | Does the per-visit astrometric residual field (single-frame WCS minus Gaia, before the turbulence correction) carry a coherent atmospheric pattern, and how does it compare with the PSF ellipticity field of the same visit? |
| [lut_v24_astrometry](lut_v24_astrometry/study.md) | active | 2026-12-17 | v24 moves the boresight by ca -32 to +57 arcsec (cross-elevation) and ce -42 to +3 arcsec (elevation) over El 25-80 deg, Rot -80 to +80 deg, nearly all from the Camera hexapod and strongly rotator-dependent; in-field change is negligible (scale <= 22 ppm, rotation < 0.001 arcsec). |
| [lut_v24_pointing](lut_v24_pointing/study.md) | active | 2026-12-17 | No standard (azimuth-elevation) TPOINT change absorbs it: the v24 pointing change is mostly rotator-dependent, and elevation-only terms leave 20.0 arcsec rms in ca and 5.2 in ce (visit-weighted). Ten rotator-term shapes per axis would leave 0.5 and 0.6 arcsec. |

<!-- END generated -->
