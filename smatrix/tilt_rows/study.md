---
study: tilt_rows
topic: smatrix
status: answered
question: What are the Z2 and Z3 (image position) rows of the fitted sensitivity matrices per DOF, as G-tilt, Z-tilt and ts_wep donut centre, for in-focus stars and intra- and extra-focal donuts, and how does a ts_wep donut recentering offset map to ΔZ2, ΔZ3 in OCS?
answer: Noll 2, 3 rows are now in fitted_smatrix *_astro@20261222b as the Danish fitted image shift. At ± the allowed range they differ from G-tilt by at most 133 µm of image (2.7 arcsec, M2 tilt at 0.12 deg; 0.8-0.9% of the shift) for hexapods and 0.7 µm (0.014 arcsec) for bending modes; dense21 follows Z-tilt to about 2 µm. A ts_wep donut position is x_det + Danish fit shift (+CCS x, +CCS y, 50 µm per arcsec).
uses:
  fitted_smatrix: dense21@20261114, dense21_astro@20261222b, sparse_no22@20261114, sparse_no22_astro@20261222b, sparse_with22@20261114, sparse_with22_astro@20261222b
  lut_astrometry: v24-cells-extrap140@20261217
started: 2026-12-22
---

# `tilt_rows`

## Question

What are the Z2 and Z3 (image position) rows of the fitted sensitivity matrices per DOF, as G-tilt, Z-tilt and ts_wep donut centre, for in-focus stars and intra- and extra-focal donuts, and how does a ts_wep donut recentering offset map to ΔZ2, ΔZ3 in OCS?

## Current answer

Noll 2, 3 rows are now in fitted_smatrix *_astro@20261222b as the Danish fitted image shift. At ± the allowed range they differ from G-tilt by at most 133 µm of image (2.7 arcsec, M2 tilt at 0.12 deg; 0.8-0.9% of the shift) for hexapods and 0.7 µm (0.014 arcsec) for bending modes; dense21 follows Z-tilt to about 2 µm. A ts_wep donut position is x_det + Danish fit shift (+CCS x, +CCS y, 50 µm per arcsec).

- Star G-tilt equals −(lut_astrometry sensitivity) to 0.1% at the field centre (M2 dx 1.128 µm/µm, Cam dx 1.002 µm/µm, M2 rx −1.34e5 µm/deg).
- Donut and star G-tilt agree to 0.0002 (hexapods), 0.004 (M1M3), 0.02 (M2) rms of the row (dimensionless), side-averaged FAM.
- G-tilt = chief + Σ g_j z_j (Z2/Z3 −4.21, Z7/Z8 −15.4, Z16/Z17 −5.8 µm of image per µm), to 1-2%.
- Rows j = 2, 3 differ between fit sets: sparse_no22 − dense21 up to 38 µm of image at full M2 decenter stroke; sparse_with22 equals sparse_no22 within 0.4 µm.

## Log

### 2026-12-22 — Noll 2, 3 rows built; Danish shift against G-tilt at full range

Steps 1-2 of the approved plan are done.

- Traced chief, ray centroid (G-tilt), chief + Noll 2, 3 (Z-tilt) and template positions
  for all 940 scan configurations (Slurm 50576850; runs `20261222_trace`, `20261222_rows`;
  `4f274a3`, `59edce1`, `77593b6`). Z2 calibration −4.208 µm of image per µm of Noll 2 in
  the batoid Zernike sign; the first traces held the opposite sign, corrected in
  `analyze_rows.py`.
- Star G-tilt per ts_ofc DOF unit equals −(lut_astrometry sensitivity) to 0.1% at the
  field centre. Donut and star G-tilt agree to 0.0002 / 0.004 / 0.02 rms of the row
  (hexapods / M1M3 / M2, dimensionless, side-averaged FAM).
- Aaron chose Danish-shift rows (the Danish fitted image position, per fit set) after the
  subset test in sparse_fit. Built `fitted_smatrix` `dense21_astro`, `sparse_no22_astro`,
  `sparse_with22_astro` @20261222 (`65020d9`, `1609c6e`); rows j >= 4 equal the @20261114
  builds exactly.
- `compare_astro.py` (`0597800`, run `20261222_astro_compare`): at ± the allowed range,
  median over 385 FAM points of |row − G-tilt|: M2 rx, ry 117-133 µm of image (G-tilt
  shift 16082 µm), M2 dx, dy 27-65 µm (of 7560), Cam dx, dy 21-26 µm, Cam rx, ry 11-13 µm;
  bending modes at most 0.7 µm (0.014 arcsec). dense21 follows Z-tilt to about 2 µm.
- ts_wep: donut position = `x_det` + Danish fit shift (+CCS x, +CCS y, Huber slope against
  the stamp light centroid 0.84 and 0.81 arcsec/arcsec, 1,419 donuts, 20260713). Blitz does
  not persist its refit WCS; offsets are rebuilt as `corner_offsets.py` does.
- Corner points of the 2026-11-10 scan are in DVCS; `scan_points.configs(corner_frame=
  "dvcs")` reproduces them (`0ffecdc`).

Next: `aos/astro_state` 3a, observability of the joint fit with the `*_astro` rows.

### 2026-12-22 — started

Study created.
