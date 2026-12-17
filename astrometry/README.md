# astrometry

Astrometry and telescope pointing for the Rubin Observatory: the per-visit astrometric residual field, and the pointing effect of the hexapod look-up table (LUT) with the TPOINT pointing-model changes it needs.

## Docs

- [docs/tpoint_primer.md](docs/tpoint_primer.md) — TPOINT terms, the TCSpk kernel, Rubin's pointing component (MTPtg), its offsets and the AOS pointing correction, with the signs measured on sky.

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [astrometry_residual_field](astrometry_residual_field/study.md) | parked | 2026-08-14 | Does the per-visit astrometric residual field (single-frame WCS minus Gaia, before the turbulence correction) carry a coherent atmospheric pattern, and how does it compare with the PSF ellipticity field of the same visit? |
| [lut_v24_astrometry](lut_v24_astrometry/study.md) | active | 2026-12-17 | v24 moves the boresight by ca -32 to +57 arcsec (cross-elevation) and ce -42 to +3 arcsec (elevation) over El 25-80 deg, Rot -80 to +80 deg, nearly all from the Camera hexapod and strongly rotator-dependent; in-field change is negligible (scale <= 22 ppm, rotation < 0.001 arcsec). |
| [lut_v24_pointing](lut_v24_pointing/study.md) | active | 2026-12-17 | Without rotator terms, the best change is ΔIA +14.4, ΔIE −2.1, ΔCA −1.2, ΔTF +12.0 arcsec (visit-weighted; collOffset ca acts as +CA, ce as +IE, measured on sky), but it leaves 20.1 arcsec rms in ca and 5.6 in ce: the v24 change is mostly rotator-dependent. Rotator terms would leave about 0.5. |
| [pointing_residuals](pointing_residuals/study.md) | active | 2026-12-17 | Since 2026-06-01 (28,635 plate-solved exposures, 53 nights) the error, encoder-derived minus plate-solved, is dominated by offsets of median -11.6 arcsec cross-elevation and -11.2 arcsec elevation that drift from about -5 to -10 arcsec in June to -13 to -18 arcsec in November and December, with an azimuth pattern in both axes and an unsigned rotation error that grows to about 140 arcsec at rotator -75 deg. |

<!-- END generated -->
