---
study: lateral_color
topic: starcolor
status: answered
question: How does DECam and LSST lateral color (focal-plane position against wavelength) from Zemax compare with Batoid, and what plate scale and distortion does Batoid give?
answer: "Batoid gives a DECam plate scale of 17.6013 arcsec/mm (matches the 2024 notebook's 17.6014) and 19.4788 arcsec/mm for LSST v3.14 g-band; DECam lateral color from Batoid tracks the Zemax model's shape but runs 10-15% smaller in amplitude at the field edge."
uses: {}  # no rubin-work products; optical-model comparison only
started: 2026-12-20
---

# `lateral_color`

> **Notebooks:** `notebooks/batoid_lateralcolorshift_v1.ipynb`,
> `notebooks/opticalmodel_lateralcolorshift_v1.ipynb`,
> `notebooks/decam_zernikemaps_v1.ipynb` (original records, outputs kept);
> `notebooks/zernikemaps_batoid_v1.ipynb` (unfinished, kept for reference)
> **Scripts:** `code/batoid_lateral_color.py`, `code/zemax_zernikemaps.py`,
> `code/compare_zemax_batoid.py`; unfinished dev reference `code/batoid_wcs_dev.py`

## Question

How does DECam and LSST lateral color (focal-plane position against wavelength) from
Zemax compare with Batoid, and what plate scale and distortion does Batoid give?

## Current answer

Batoid's DECam r-band (620nm) plate scale fit gives 17.6013 arcsec/mm with odd-order
radial distortion polynomial (mm -> rad, DM convention)
`[0, 1, 0, -9.111e-8, 0, 2.747e-13, 0, 8.007e-18]` — both match the original 2024
notebook's recorded values (17.6014 arcsec/mm; same coefficients) to 4-5 significant
figures, confirming the Batoid DECam model is unchanged. LSST v3.14 g-band gives
19.4788 arcsec/mm.

For DECam g-band lateral color (radial shift vs. field angle, relative to 460nm),
Batoid tracks the Zemax Zernike-map shape at all 8 sampled wavelengths (400-550nm) but
runs smaller: at the field edge (1.1 deg) Batoid gives 85-88% of the Zemax shift
(e.g. 400nm: Zemax -33.89 micron vs. Batoid -29.06 micron; 550nm: Zemax +27.93 micron
vs. Batoid +23.62 micron). The sign and the wavelength ordering agree; this ~12-15%
amplitude gap between the independent Zemax and Batoid optical models is not resolved
in this study. The unfinished `zernikemaps_Batoid.ipynb` / `batoid_wcs_dev.py` found
about 0.05 arcsec of centroid motion remaining after removing Z2/Z3 (tip/tilt) from the
Batoid wavefront — tip/tilt reduces but does not eliminate the lateral color shift.

## Log

### 2026-12-20 — moved in from ~/notebooks/StarColor and ~/notebooks/Zemax, converted and rerun

Moved in from `StarColor/Batoid_lateralcolorshift.ipynb`,
`StarColor/opticalmodel_lateralcolorshift.ipynb`, `StarColor/zernikemaps_Batoid.ipynb`
and `Zemax/DECam_ZernikeMaps.ipynb` (all 2024, Aaron Roodman; `Batoid_lateralcolorshift`
credits Josh Meyers for the original Batoid-WCS approach).

Converted into three runnable scripts, one shared `mypolyfit` (was duplicated across
all three source notebooks; canonical copy now in `batoid_lateral_color.py`):
- `code/zemax_zernikemaps.py` — regenerates the 8 g-band Zemax radial-shift pickles
  from the raw `ZernikeMaps/*.fits`; verified byte-identical (`drfp` max abs diff =
  0.0) to the original 2024 pickles.
- `code/batoid_lateral_color.py` — `get_position_from_angle`, `get_spots_at_angle`,
  `mypolyfit`, the plate-scale fit and the DECam/LSST v3.14 wavelength scans. Skipped
  the plain `LSST_g.yaml` run the notebook flagged "BUGGY" (centroid vs. chief-ray
  issue); v3.14 is the maintained model.
- `code/compare_zemax_batoid.py` — the Zemax-vs-Batoid comparison plot and the
  field-edge shift table above.
- `code/batoid_wcs_dev.py` — the unfinished Batoid-WCS-as-ZernikeMaps-replacement
  dev code, ported as-is (not run; needs `piff`; several names used before being
  defined, left exactly as the interactive notebook had them).

Data carried in: `output/zemax/ZernikeMaps/` (34 MB raw Zemax Zernike-map FITS,
licensed Zemax model, not regenerable — original stays at `~/notebooks/Zemax`),
`output/zemax/*.pkl` (the 8 regenerated pickles), `output/zemax_lateralcolor_txt/`
(6 MB, the Zemax text-table exports `opticalmodel_lateralcolorshift` reads).

Ran all three scripts (`--n-angle 40` for the wavelength scans; the plate-scale fits
use the original `n_angle=100`, `order=7`). `batoid_lateral_color.py` took about 7 min
in the background (ray-traces 100+2x8x40 field-angle samples at nrad=200,naz=1200);
`zemax_zernikemaps.py` and `compare_zemax_batoid.py` each run in seconds. Outputs:
`output/20261220_batoid_lateral_color/batoid_lateral_color.pdf` +
`batoid_wavelength_scans.npz`, `output/20261220_compare_zemax_batoid/
compare_zemax_batoid.pdf`. Figures: `figures/decam_lateralcolor_batoid.png`,
`figures/decam_lateralcolor_zemax_vs_batoid.png`.

Left for a future pass: the 12-15% Zemax/Batoid amplitude gap is unexplained (could be
a DECam-model difference, e.g. corrector-glass dispersion data, or a ray-density/
centroid-definition difference) and the unfinished WCS dev code's open TODOs (get a
working Batoid WCS/wavefront interpolation, compare to Zemax, combine position and
wavefront shift in one star-simulation pass).
