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
| [pointing_residuals](pointing_residuals/study.md) | active | 2026-12-18 | The 2026-02-17 TPOINT model fits its own epoch except AW, which is about 6 arcsec too large in every epoch since (AW change -6.6 to -4.3 arcsec, Huber fits). Since the MTAOS collimation offset began, TF needs about -10.4 arcsec (it had absorbed the uncorrected Trim pointing), and after the shutdown the constants moved (IE +9.0, CA -15.2 arcsec). Fit residuals are 2.3 to 3.3 arcsec nMAD per axis; the signed rotation error reaches -100 arcsec at rotator -70 deg. With the v24 LUT, TPOINT terms alone leave 23.7 arcsec nMAD cross-elevation; adding the TCSpk rotator terms PSR1, PSR2, PZR1, PZR2 brings epoch C + v24 to 2.8 and 2.9 arcsec (proposed models in epoch_c_tpoint.pdf). |

<!-- END generated -->
