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
| [eo_tma_vs_run7](eo_tma_vs_run7/study.md) | parked | 2026-12-22 | Notebooks only: eo_pipe results for LSSTCam on the TMA merged with the Run 7 EO table (E1110, E1363, E1880, E2025, E2233), the bad read-noise amplifiers, and a by-hand read-noise and bias look at the two bad channels on raws. |
| [flats_vs_pseudoflats](flats_vs_pseudoflats/study.md) | parked | 2026-12-22 | Notebook and figures only: the DM flat flatGen-i.20250417a against the Run 7 nm750 flat-illuminator flat (E2233) and its illumination fit, compared in 32 × 32 pixel blocks. |
| [focal_plane_layout](focal_plane_layout/study.md) | done | 2026-12-22 | Reference notebooks and figures for the LSSTCam focal-plane layout and pixel/amplifier/focal-plane coordinate conversion, using the camera from lsst.obs.lsst. |
| [itl_dip](itl_dip/study.md) | active | 2026-10-16 | About 3 to 4% of sky deep (50 to 72 counts against 1630 to 1735 counts, i band, 30 s) and 10 to 19 pixels wide on ITL detectors; an e2v control shows 1.3 counts. Measured on one exposure only. |
| [run7_calibs](run7_calibs/study.md) | parked | 2026-12-22 | Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16). |
| [run7_defects_persistence](run7_defects_persistence/study.md) | parked | 2026-12-22 | Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16). |
| [run7_eo_comparisons](run7_eo_comparisons/study.md) | parked | 2026-12-23 | Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16). |
| [run7_eo_pipe_outputs](run7_eo_pipe_outputs/study.md) | parked | 2026-12-22 | Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16). |
| [run7_mosaics](run7_mosaics/study.md) | parked | 2026-12-22 | Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16). |
| [run7_runinfo](run7_runinfo/study.md) | parked | 2026-12-22 | Run 7 notebooks (LSSTCam EO testing at the summit, 2024-25) with their saved outputs; not yet rerun against today's Butler (todo item 16). |
| [sequencer_optimization](sequencer_optimization/study.md) | parked | 2026-12-22 | Notebooks and plots only, June-July 2025: read noise, PTC gain, a00, turnoff, divisadero tearing and serial/parallel CTI per amplifier for the 3 s sequencer variants (3sISO2, 3sParallel, 3sRT, 3sRTIC) against v33 and Run 7 (E1880, E2016), the 2 s against 3 s bias runs (E6522, E7285, E7372, E7535, E7662), and EMI on/off runs (RF1, RF2). |
| [si_bandpass](si_bandpass/study.md) | parked | 2026-12-22 | A short calculation of the silicon band gap against temperature from a published formula, and the CCD red-edge cutoff wavelength it implies. |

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
