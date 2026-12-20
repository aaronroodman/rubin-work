---
study: guider_wcs_platescale
topic: wcs
status: answered
question: Does the guider-CCD initial sky WCS from the boresight need a radial plate-scale correction beyond the per-CCD offset, and is that correction stable night to night?
answer: 'Yes, there is a real radial term beyond the per-CCD boresight offset (0.06-0.09 px/mm after mean-subtraction), but it is not a stable, fully-characterized camera distortion: a one-offset-plus-one-plate-scale corrected WCS cuts the median corner residual from 23.6 to 4.0 arcsec but does not reach zero, and the fitted slope and zero-crossing both drift across one night.'
uses: {}  # no rubin-work products; reads Butler raw.wcs / preliminary_visit_image.wcs directly
started: 2026-12-20
---

# `guider_wcs_platescale`

> **Notebooks:** `notebooks/` (`wcsstudy_part1/2/3`, `wcs_comparison`, records) ·
> **Code:** `code/radial_platescale.py`, `code/wcs_geom.py` · **Output:** `output/`

## Question

Does the guider-CCD initial sky WCS from the boresight (`createInitialSkyWcsFromBoresight`) need a radial plate-scale correction beyond the per-CCD offset, and is that correction stable night to night?

## Current answer

The per-CCD mean offset between `raw.wcs` (boresight only) and `preliminary_visit_image.wcs`
(astrometrically calibrated) is pointing error -- already quantified far more rigorously by
`astrometry/pointing_residuals` (2.3-3.3 arcsec nMAD/axis, TPOINT). What is new here is the
part left after that mean is removed: a radial term that grows with focal-plane radius,
0.06-0.09 px/mm (RANSAC, three exposures on 20250519, rerun 2026-12-20), matching the
0.06-0.10 px/mm the original notebooks found across different 2025 nights. The plate scale at
the focal-plane center is close to the nominal 20.0 arcsec/mm (20.006 arcsec/mm for `raw.wcs`,
20.012 arcsec/mm for the calibrated WCS, rerun) and its radial falloff (even quartic fit,
pooled over the three exposures) is not significantly different from zero -- the data do not
pin down a higher-order radial distortion.

A corrected initial WCS built from one boresight offset plus one adjusted overall plate scale
(no higher-order radial term) removes most, not all, of the systematic difference: median
corner-by-corner |residual| against the calibrated WCS drops from 23.6 arcsec (`raw.wcs`) to
4.0 arcsec (seq_num 450, rerun 2026-12-20). The 4 arcsec that remains is the radial/distortion
part a single plate-scale number cannot absorb. Night-to-night stability is not established:
within the one night rerun, the radial slope varies by about 30% (0.061-0.080 px/mm) and the
angular zero-crossing by over 40 deg between exposures -- consistent with the original
notebooks' finding that the per-night boresight offset itself varies by a factor of several
(20250425: dX -393 to -403 px; a later night: dX -43 to -45 px), i.e. this is dominated by
pointing error, not a fixed camera distortion.

## What each notebook measured

- **`wcsstudy-part1.ipynb`** (6 May 2025, DRP `w_2025_18/DM-50628`, day_obs 20250425, 3
  exposures): first version of the per-CCD offset calculation; RANSAC radial slope and
  angular zero-crossing per exposure; offset dX -393 to -403 px, dY -105 to -109 px (dRA +75
  to +85 arcsec, dDec -52 to -57 arcsec at the center CCD).
- **`wcsstudy-part2.ipynb`** (20 May 2025, nightly processing, day_obs 20250519, many
  exposures): same offset calculation pooled over a night, joined to RubinTV metadata and the
  AOS optical state (M2/Camera dz); adds the `lmfit` 4th-order (even-only) plate-scale-vs-radius
  fit -- about 20.0 arcsec/mm nominal scale for both `raw.wcs` and the calibrated WCS, the
  quartic term poorly constrained (coefficient uncertainty about 149% in the original fit).
  This is the piece converted into `code/radial_platescale.py`.
- **`wcsstudy-part3.ipynb`** (12 Jul 2025, edited Oct 2026, day_obs 20250523, DRP
  `w_2025_26/DM-51580`): most complete version -- builds a corrected camera
  (`mk_new_camera`, now `code/wcs_geom.py`) with an adjusted overall plate scale, applies the
  center-CCD boresight + rotation offset to get a corrected initial WCS, and checks the
  corner-by-corner residual against the calibrated WCS across all 189 science CCDs. This is
  the piece converted into the `corrected_wcs_check` step of `code/radial_platescale.py`.
- **`WCS_comparison.ipynb`** (20241109, background, kept as a record only): a single-exposure
  sanity check of imsim vs DM WCS; one printed RA/Dec tuple, no quantified result.

None of the three records a final "the correction is X" conclusion -- this study's rerun
confirms that absence rather than resolving it.

## Log

### 2026-12-20 — converted from wcsstudy-part1/2/3, reran the radial fit

Moved in from `~/notebooks/Commissioning/WCS/`: `wcsstudy-part1/2/3.ipynb` and
`WCS_comparison.ipynb` copied as-is into `notebooks/` (outputs preserved, renamed
snake_case); `wcsutils.py`'s geometry helpers (`radec_to_azalt`, `focal_to_pixel`,
`pixel_to_focal`, `fit_linear_ransac`) and part3's `mk_new_camera` moved into
`code/wcs_geom.py`, local to this study.

Wrote `code/radial_platescale.py`: fetches `raw.wcs`/`preliminary_visit_image.wcs` for all
189 science CCDs of a few exposures, fits the mean-subtracted radial offset (RANSAC) and the
plate-scale-vs-radius even quartic (`lmfit`), then builds one corrected camera + boresight and
checks the corner residual against the calibrated WCS.

Note on data location: the 2025 LSSTCam data used by the original notebooks has rolled off
`/repo/embargo` onto `/repo/main`; the DRP weekly collections (`w_2025_18/DM-50628`,
`w_2025_26/DM-51580`) resolve there but carry no `preliminary_visit_image` for these day_obs --
`LSSTCam/runs/nightlyValidation` does, and that is what the rerun used instead.
`mk_new_camera`'s camera file is the package copy
(`lsst.utils.getPackageDir('obs_lsst') + '/policy/lsstCam.yaml'`), not Aaron's private copy, so
nothing here depends on a path under `~/notebooks`.

Ran `20261220_radial_platescale` (day_obs 20250519, seq_nums 200/300/400 for the radial fit,
seq_num 450 for the corrected-WCS check; `~90 s` of Butler `get`s per exposure, about 6 min
total): numbers above, PDF and `detector_offsets.csv` in the run directory. `raw.wcs` resolved
for all 189 detectors each exposure; `preliminary_visit_image.wcs` for 109-123/189 (the rest:
likely non-science or failed-ISR detectors on this reprocessing). Figures:
`figures/offset_quiver_seq200.png` (mean-subtracted offset vs focal-plane position, one
exposure), `figures/plate_scale_vs_radius.png` (pooled fit), `figures/corrected_wcs_residual.png`
(before/after the boresight + plate-scale correction).

Left for later, if resumed: a per-night stability check over multiple nights (this rerun used
one night only, for time); `guider/code/guider_utils.py`'s `get_science_wcs`/
`calc_pointing_offset` duplicate the per-CCD offset calculation but nothing calls them -- left
as-is per Aaron's note, not removed here.
