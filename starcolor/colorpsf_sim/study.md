---
study: colorpsf_sim
topic: starcolor
status: answered
question: How much does a star's SED change its simulated PSF size and shape (T, e1, e2) for DES and TRILEGAL star samples?
answer: "At the DECam/DES field edge (1.1 deg, 66 arcmin), the bluest g-i color bin (0.0-0.6) has T 2.5% larger and e1 0.014 higher than the mid bin (0.6-2.2); DES Y6 and TRILEGAL have similar g-i color distributions."
uses: {}  # no rubin-work products; simulation only
started: 2026-12-20
---

# `colorpsf_sim`

> **Notebook:** `notebooks/des_colorpsf_simulation_v1.ipynb` (original record, outputs kept)
> **Script:** `code/simulate_colorpsf.py`

## Question

How much does a star's SED change its simulated PSF size and shape (T, e1, e2) for DES and TRILEGAL star samples?

## Current answer

A GalSim Von Karman PSF summed over 8 g-band narrow-band SED components (400-550nm),
each shifted radially by the DECam Zemax lateral-color offset for that wavelength,
shows a color-dependent PSF: at the field edge (1.1 deg = 66 arcmin), the bluest g-i
color bin (0.0 <= g-i < 0.6, n=416 of 2000 simulated stars) has mean T 2.5% larger
(delta T/T = 0.0249, dimensionless) and mean e1 0.0137 higher (dimensionless) than the
middle bin (0.6 <= g-i < 2.2, n=643). DES Y6 g-band PSF-reserve stars (first 1e6 of
22,503,685 rows) and the TRILEGAL/NOIRLab SED sample (2000 of 10,000 stars) have
similar g-i color distributions, so the TRILEGAL SEDs are a reasonable stand-in for
simulating the DES/LSST star population's chromatic PSF.

## Log

### 2026-12-20 — moved in from ~/notebooks/StarColor, converted and rerun

Moved in from `~/notebooks/StarColor/des_colorpsf_simulation.ipynb` (2024 notebook,
no numeric conclusion recorded there). Converted the bandpass loading, SED-to-flux
(`makeStarMagsFlux`), PSF-sum-and-shift (`psfSumShift`/`simulate_stars`), and T/e1/e2
binning-by-color into `code/simulate_colorpsf.py`. Dropped the notebook's healsparse/
skyproj all-sky color map (not needed for the chromatic-PSF question, and those two
packages are a later-version risk not worth carrying forward).

Data carried in: `output/trilegal_spectra_region1.pkl` (30 MB, the TRILEGAL/NOIRLab SED
sample, all 10,000 stars) and `output/prior_des_colorpsf_simulation_i1.pkl` (36 MB, the
original notebook's full-sample output, kept for reference, not read by the script).
The 8 DECam Zemax lateral-color pickles (`decam_2012-gband-<nm>nm.pkl`, ~160 KB each)
are in `output/zemax_decam_gband/` (`*.pkl` is gitignored). The same files can be
regenerated with `starcolor/lateral_color/code/zemax_zernikemaps.py`.

DES Y6 catalog path fixed: the notebook's `/home/s/schutt20/...` paths do not exist;
the readable path is `/sdf/data/rubin/user/schutt20/data/psf_catalogs/des_y6/
y6a2_piff_v3_HOMs_BFD_v1_foot+fg-131k-v2_goodexp_g_collated.fits` (5.9 GB, 22.5M rows).
Read only `GI_COLOR`/`G_MAG` for the first 1,000,000 rows via `fitsio` column
selection (0.5s) — left in place per instructions, not copied.

Ran `python starcolor/colorpsf_sim/code/simulate_colorpsf.py --n-stars 2000
--n-des-rows 1000000` (background, ~6 min; a full 10,000-star x 11-field run would be
~30 min at ~0.017s per PSF-sum-and-HSM call, over this node's budget, so subsampled to
2000 stars). Output: `output/20261220_colorpsf_sim/colorpsf_sim.pdf` (6-page PDF) and
`.../des_colorpsf_simulation.pkl`. Figures: `figures/t_vs_field_radius_by_color.png`,
`figures/delta_t_over_t_vs_field_radius.png`.

Left for a future pass: switching `calc_t`/HSM to `rubinwork.hsm_moments` for
consistency with the guider/optatmo moment estimator (optional per the proposal, not
required since this study doesn't share data with that comparison).
