# camera

Studies of LSSTCam sensor and detector behavior using on-sky images from the Vera C.
Rubin Observatory. The work here concerns features of the raw and Instrument Signature
Removal (ISR) corrected pixel data that are properties of the sensors themselves rather
than of the sky or the optics.

<!-- BEGIN generated: python -m rubinwork.studies index -->

## Studies

Generated from each `<study>/study.md`; edit those, not this table.

| study | status | last log | answer |
|---|---|---|---|
| [cbp_crosstalk](cbp_crosstalk/study.md) | parked | 2026-12-22 | Image galleries only. ISR without crosstalk correction, then per-amplifier cutouts around each CBP spot, for 6 CCDs in exposures 2025051100239 and 2025051800726. No crosstalk coefficients were fit here. |
| [cosmic_diffusion](cosmic_diffusion/study.md) | active | 2026-11-04 | Median per-track k (dimensionless, sigma0 prior 2.89 +- 0.5 um), R21: S01/S02 0.0689 at 8.8 V (20261102) and 0.0660 at 11.3 V (20261103), REB1 0.0415-0.0421 at 50 V both nights; S00 0.0885-0.0889 at both voltages. k drops 4% from 8.8 to 11.3 V against 12% for 1/sqrt(V): most of the excess over sqrt(2kT/eV) does not scale with back bias. |
| [defect_gallery](defect_gallery/study.md) | done | 2026-12-22 | Image gallery of seven defect types in exposure 20250813 seq 333, reprocessed with the DRP w_2025_39 calibrations; see figures/. |
| [focal_plane_layout](focal_plane_layout/study.md) | done | 2026-12-22 | Reference notebooks and figures for the LSSTCam focal-plane layout and pixel/amplifier/focal-plane coordinate conversion, using the camera from lsst.obs.lsst. |
| [itl_dip](itl_dip/study.md) | active | 2026-10-16 | About 3 to 4% of sky deep (50 to 72 counts against 1630 to 1735 counts, i band, 30 s) and 10 to 19 pixels wide on ITL detectors; an e2v control shows 1.3 counts. Measured on one exposure only. |

<!-- END generated -->

## Data access

Images come from the `/repo/main` Butler repository: raw frames from `LSSTCam/raw/all`
and calibrations from `LSSTCam/calib`. Visit selection uses the Consolidated Database
(ConsDB) through its REST interface.

Preliminary Visit Images (PVIs) for the 2026 nights are in the numbered
`LSSTCam/runs/nightlyValidation/<n>` collections; the collections named by `day_obs` end
in September 2025. PVIs are background subtracted, with the background model stored as a
separate dataset, so they are not usable directly for sky-level studies — but they
supply the World Coordinate System (WCS) and photometric calibration.
