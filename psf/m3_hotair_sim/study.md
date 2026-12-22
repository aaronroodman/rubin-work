---
study: m3_hotair_sim
topic: psf
status: answered
question: How much does a hot-air column over M3, set by its temperature excess and thickness, degrade the Rubin PSF (Strehl ratio, FWHM) as a batoid phase screen?
answer: "At the (1, 1) deg field point, a half-pupil hot-air step on M3 grows the PSF smoothly with single-pass OPD up to about 1 um: EE80 radius 0.071 -> 0.087 arcsec and e1 0.00 -> 0.43 (dimensionless) at 1 um; at 50 nm the EE80 radius grows by 0.8%. Peak Strehl is not a usable metric on this aberrated baseline."
uses: {}
started: 2026-12-20
---

# `m3_hotair_sim`

## Question

How much does a hot-air column over M3, set by its temperature excess (K) and
thickness (cm), degrade the Rubin PSF (Strehl ratio, FWHM) as a batoid phase screen?

## Current answer

Field point (1, 1) deg, 622 nm. The screen is a step of single-pass OPD over the half of
M3 at x > 0. The no-screen baseline already carries 1.66 waves RMS of design wavefront
error, so it is a speckled geometric PSF, not an Airy pattern.

| OPD (nm) | EE80 radius (arcsec) | FWHM from moments (arcsec) | e1 | e2 |
|---|---|---|---|---|
| 0 | 0.0709 | 0.170 | 0.000 | 0.097 |
| 51 | 0.0715 | 0.172 | 0.004 | 0.123 |
| 102 | 0.0736 | 0.177 | 0.015 | 0.150 |
| 203 | 0.0786 | 0.189 | 0.056 | 0.202 |
| 254 | 0.0807 | 0.197 | 0.082 | 0.224 |
| 508 | 0.0836 | 0.244 | 0.216 | 0.282 |
| 1017 | 0.0868 | 0.291 | 0.431 | 0.171 |
| 2034 | 0.0968 | 0.243 | 0.293 | 0.040 |
| 4067 | 0.1140 | 0.290 | 0.348 | -0.011 |

OPD = 10.17 nm per K of deltaT per cm of thickness; only the product matters. e1, e2 are
dimensionless. FWHM = 2.355 sqrt(T/2) from unweighted moments in a 1 arcsec aperture.
Growth is smooth up to about 1 um. Beyond that the step phase wraps (1 um = 1.6 waves)
and FWHM and e stop growing, while EE80 keeps rising. The step splits the PSF along x,
so the response is mostly e1. Full grid: `output/20261222_metrics/strehl_fwhm_grid.csv`.

## Log

### 2026-12-20 -- converted from the old notebook, metrics bug fixed, grid run

Moved in from `~/notebooks/PSF/rubin_psf_simulation.ipynb` (3.8 MB, copied as-is into
`notebooks/` with outputs; status "In Progress" in its own header).

**The old notebook's PSF-metrics stage was broken**, reporting FWHM 2.00 -> 908.00
pixels (+45300%) for a 5 K / 5 cm screen while EE50 barely moved -- not credible. Root
causes, found by direct testing against this batoid version (0.9.0):

1. `batoid.wavefront()` returns values in **waves** (per its docstring), not meters.
   The old `wavefront_to_psf` computed `phase = 2*pi*wf/wavelength`, dividing by
   wavelength a second time and corrupting the phase by a factor of ~1/wavelength.
2. The old code built its pupil amplitude mask from `~np.isnan(wavefront_array)`.
   This batoid version returns **no `NaN`s** at all -- every point on the square
   sampling grid is finite, including the central obscuration and the grid's square
   corners, which are not part of the true annular pupil. The mask was a no-op, and
   the FFT integrated nonsense wavefront values from roughly half the grid.
3. The old notebook's FWHM measure (`calculate_fwhm`) took a single row at the
   array's fixed geometric center, thresholded at half of *that row's* max, and
   measured the pixel span above threshold. With bugs 1-2 already corrupting the
   PSF into an off-center, speckled pattern, that row rarely passed through the
   real peak, so the "half max" was set by sidelobe noise and the "FWHM" spanned
   nearly the whole padded array.

Fixed in `code/m3_hotair_opd.py` (`fraunhofer_psf`: phase `2*pi*wf` with no
`/wavelength`; pupil mask from `wavefront().coords` and
`optic.pupilSize`/`pupilObscuration`, not `NaN`) and `code/m3_hotair_psf_metrics.py`
(FWHM from GalSim HSM adaptive moments on a 128x128 pixel stamp cropped to the PSF
peak, as in `psf/zernike_psf_moments`, not a fixed-row threshold).

**A third, separate bug surfaced while testing an on-axis (0, 0) field point**: the
hot-air screen's edge sits at M3 x=0, and the on-axis chief ray's M3 footprint is
exactly (0.0, 0.0) m (verified by ray trace), landing `batoid.wavefront`'s chief-ray
OPD reference exactly on the screen's Bicubic-surface discontinuity. That corrupts
every wavefront value in the array (RMS inside the pupil balloons from ~0.1 to ~5
waves, for a screen that should add only ~0.2 wave RMS). At the original notebook's
field point, (1, 1) deg, the chief ray's M3 footprint is (0.42, 0.42) m, away from the
edge, and the wavefront difference (screen - no screen) RMS comes out at ~0.195 waves,
matching the top-hat estimate (half the single-pass OPD in waves, since half the pupil
sees the full step and half sees none). This is why both scripts default to 1 deg, not
on-axis.

Ran `code/m3_hotair_opd.py` (OPD/wavefront diagnostics, one case) and
`code/m3_hotair_psf_metrics.py` (Strehl/FWHM over deltaT in {1,5,10,20} K x thickness
in {1,5,10,20} cm, 16 combinations plus the no-screen baseline), each under a minute.
Output: `output/20261220_opd/` (`m3_hotair_opd.pdf`), `output/20261220_metrics/`
(`m3_hotair_psf_metrics.pdf`, `strehl_fwhm_grid.csv`). Figures:
`figures/m3_hotair_wavefront.png`, `figures/m3_hotair_strehl_fwhm_grid.png`.

Left for a future pass: a field-angle sweep (this used one field point only, chosen to
avoid the chief-ray-on-edge singularity); a smoother screen edge (the hard step is
itself why the Strehl/FWHM trend isn't monotonic in OPD); cross-check against
`batoid.fftPSF` (tried during debugging, gives a consistent, well-centered PSF with the
same pixel-scale bookkeeping, not adopted here only to keep the fix close to the
original code's structure).

### 2026-12-22 -- metrics replaced: aperture moments and EE80

The 2026-12-20 grid was still unsound. A 10 nm OPD (0.1 rad of phase) moved e2 by 0.39
(dimensionless), peak Strehl went above 1, and FWHM fell as OPD grew. The baseline e1 and
e2 were hard-coded to 0, and HSM locked onto different lobes of the speckled baseline.
`code/m3_hotair_psf_metrics.py` now takes unweighted moments in a 1 arcsec aperture about
the centroid, plus the EE80 radius, and measures the baseline the same way. Reran:
`output/20261222_metrics/`; `figures/m3_hotair_strehl_fwhm_grid.png` replaced. The
results now vary smoothly with OPD (table above). Peak Strehl stays in the CSV but is
not used: it is above 1 for OPD up to 250 nm.
