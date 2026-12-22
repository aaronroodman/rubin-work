---
study: psf_vs_ccd_height
topic: psf
status: parked
question: Do measured PSF moments correlate with the CCD focal-plane height map?
answer: "not started"
uses: {}
started: 2026-12-20
---

# `psf_vs_ccd_height`

## Question

Do measured PSF moments correlate with the CCD focal-plane height map?

## Current answer

not started

## Log

### 2026-12-20 -- seeded from FP_Height.ipynb, question not yet addressed

Moved in `~/notebooks/PSF/FP_Height.ipynb` as `notebooks/fp_height.ipynb` (seed only,
not a finished analysis). It builds a KNN interpolator for CCD height from a metrology
table (`make_metrology_table`, `get_height_interpolator`), converts `refit_psf_star`
star centroids from pixel to focal-plane coordinates (`pixel_to_focal`), evaluates the
height map there, and makes one position-colored-by-height scatter plot. It imports
`scipy.stats.pearsonr` but never calls it, and touches no PSF moment column (ixx, iyy,
e1, e2, FWHM) -- the actual question (does a PSF moment correlate with height) was
never asked, let alone answered. The height-map *mechanics* (same KNN-from-metrology
approach, same focal-plane transform) are documented more thoroughly in
`aos/docs/ts_wep_zernike_intrinsics.md` ("The batoid_rubin CCD height map" section), but
that correlates Z4 against height inside MIW fitting, not measured PSF *shape* moments
against height on-sky -- that test is not done anywhere in `aos/`, `psf/`, `optatmo/`,
`nightlyiq/`.

Copied `~/notebooks/PSF/metrology/` (33 MB, two per-sensor CMM height FITS tables,
`cold_a` and `cold_b`) into `output/metrology/`. `cold_b`
(`LSST_FP_cold_b_measurement_4col_bysurface.fits`, 16 MB) is byte-identical (md5
`f8b464af...`) to the copies already in `~/notebooks/AOS/metrology/` and in
`rubin-work`'s `notes/status/phase6_ccd_height_sign/`. `cold_a` (17 MB) is not
duplicated anywhere else found in `~/notebooks` or `rubin-work`.

A future pass would need: a PSF-moments source (`refit_psf_star` from a DRP collection,
pixel centroid + ixx/iyy/e1/e2/FWHM per star, as `fp_height.ipynb` already reads) and a
height map (either the raw per-sensor metrology FITS archived here, or the
batoid_rubin `ccd_height_map.fits.gz` Zenodo package the AOS MIW fitting uses --
note its axes are transposed against afw `FOCAL_PLANE`, see
`aos/docs/ts_wep_zernike_intrinsics.md`), cross-matched by detector and focal-plane
position, with a robust (Huber) fit of each moment against height.

### 2026-12-22 — metrology moved to the shared calibration area

`cold_a` and `cold_b` now live once, in `<data root>/calibration/fp_metrology/`, beside the
other external reference inputs; `output/metrology/` is gone. Both are in DocuShare, so the
copy on `/sdf/data` (not backed up) is enough. `fp_height.ipynb` and
`notes/status/phase6_ccd_height_sign/ccd_height_sign_v1.ipynb` read them through
`data_root()`.
