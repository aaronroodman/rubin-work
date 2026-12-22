---
study: monster_guide_catalog
topic: guider
status: answered
question: How is the Monster guide-star catalog organized on disk, and how do I read the stars around a pointing?
answer: One CSV per HEALPix pixel (nside 32, ring order, 12288 pixels) in /sdf/home/s/shuang92/rubin-user/Monster_guide/<pixel // 100>/<pixel>.csv. Columns coord_ra and coord_dec are in rad; guide_flag is a bit mask, bit 0 = u through bit 5 = y, values above 63 mark Gaia stars.
uses: {}
started: 2025-03-17
---

# `monster_guide_catalog`

## Question

How is the Monster guide-star catalog, as organized by Shuang Liang, laid out on disk, and
how do I read the stars around a pointing?

## Current answer

- One CSV per HEALPix pixel, nside 32 (12288 pixels, ring order), in
  `/sdf/home/s/shuang92/rubin-user/Monster_guide/<pixel // 100>/<pixel>.csv`.
  On the RSP the root is `/home/s/shuang92/rubin-user/Monster_guide`.
- Columns include `coord_ra` and `coord_dec` (rad), `mag_u` to `mag_y` (synthetic LSST
  magnitudes), `gaia_G` and `guide_flag`.
- `guide_flag` is a bit mask: bit 0 (value 1) is u, through bit 5 (value 32) is y, set
  when the star is a good guide star in that band. Values above 63 mark Gaia stars.
- To cover a pointing, read its pixel and the 8 neighbours from `healpy.get_all_neighbours`.

`notebooks/read_cat.ipynb` does this for (RA, Dec) = (10, −20) deg and plots the
magnitude histograms per band. `notebooks/Read_guide_star_cat.ipynb` gathers every pixel
under a field region around (9.9, −20.8) deg and histograms the Gaia G and per-band
guide-star magnitudes. `rubinwork/guider_catalog.py` reads the same files for the
ROI selection.

## Log

### 2026-12-22 — moved from `~/notebooks/Commissioning/WCS/read_cat.ipynb`

The catalog moved from flat `<pixel>.csv` files into subdirectories `<pixel // 100>/`.
The read paths in the notebook were changed to match, and the default root changed to the
S3DF path. The read cells run: pixel 8131 holds 321 stars. The plot cells were not
rerun.

### 2026-12-22 — `Read_guide_star_cat.ipynb` added

Moved from `~/notebooks/Guider/`, with the S3DF catalog root made the default. It stacked
each HEALPix pixel twice, so every star appeared twice: 2414 rows for 1207 stars over 4
pixels. The duplicate `vstack` is removed; the saved histogram outputs still show the
doubled counts, with unchanged shapes. Its markdown states the good-guide-star rule
(brighter than a magnitude cut, no neighbour within the ROI brighter than the cut + 2),
but the notebook does not apply it.

