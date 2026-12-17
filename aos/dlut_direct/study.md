---
study: dlut_direct
topic: aos
status: answered
question: Does binning each science visit's 22/12 hexapod DOF directly in elevation and camera rotator angle reproduce the ΔLUT from the visit-pair cell fit?
answer: In Camera 5/5, the binned per-visit ΔLUT matches the v23post-cells ΔLUT to 0.155 arcsec median AOS FWHM, one free constant per DOF (direct alone 0.278); in 22/12, 0.218 against 0.692, with the rotator dependence on M2 dx. Thermal correction takes focus scatter from about 310 to 45 µm.
uses:
  dlut_maps: old-22_12@20261217, old-cam5_5@20261217, v23post-22_12@20261217, v23post-cam5_5@20261217, v23pre-22_12@20261217, v23pre-cam5_5@20261217
  fitted_smatrix: sparse_with22@20261114
  visit_dof: d14s-22_12@20261217, d14s-cam5_5@20261217
  visit_pairs_lut: v23post-cells-extrap140@20261217, v23post-cells-extrap@20261217, v23post-cells@20261216
started: 2026-12-16
---

# `dlut_direct`

## Question

Does binning each science visit's 22/12 hexapod DOF directly in elevation and camera rotator angle reproduce the ΔLUT from the visit-pair cell fit?

## Current answer

Largely yes in Camera 5/5, with one free constant per DOF. Per-visit need binned in 5 deg El ×
10 deg RotAng (v23post, 156 bins) matches the `v23post-cells` ΔLUT to 0.155 arcsec median
AOS FWHM. That compares with 0.278 arcsec for the direct ΔLUT itself. The Cam dz, dx, dy
and ry pulls have nMAD 0.9–1.0 (dimensionless), so they agree within the night-resampled
errors.

In 22/12 the match is 0.218 arcsec, against 0.692 for the direct ΔLUT. There the rotator
dependence lands on M2 dx (±300 µm, pull nMAD 5.4), which the elevation-only M2 ΔLUT does
not have. Thermal correction takes the per-visit focus scatter (M2 dz + Cam dz in 22/12,
Cam dz in Camera 5/5) from about 310 to 45 µm nMAD within bins.

## Log

### 2026-12-17 — compare rerun on v23post-cells-extrap140

Rerun against `visit_pairs_lut v23post-cells-extrap140@20261217` (run
`20261217_compare_cells_extrap140`; the run label now names the variant). Median AOS FWHM of
direct − cell fit, one constant per DOF freed, v23post: 0.159 arcsec in Camera 5/5, 0.215
in 22/12 (0.155 and 0.216 against `v23post-cells-extrap`).

### 2026-12-17 — compare rerun on v23post-cells-extrap

Rerun against `visit_pairs_lut v23post-cells-extrap@20261217`, the cell fit with sparse
cells filled (run `20261217_compare`). Median AOS FWHM of direct − cell fit, one constant per
DOF freed, v23post:

| scheme | before (arcsec) | now (arcsec) |
|---|---|---|
| Camera 5/5 | 0.155 | 0.155 |
| 22/12, 10 hexapod DOF | 0.218 | 0.216 |

The filled cells sit where there are few visits, so the comparison barely moves.

### 2026-12-16 — analysis 1: direct maps against the cell fit

Products built (`194cdc7`):

- `visit_dof d14s-22_12` and `d14s-cam5_5@20261217`: need = R(Dev) + Π(Trim + ΔLUT) per
  science visit, 99,760 visits from 20250415 to 20261114, with the thermal focus
  prediction projected the same way. The new `rubinwork.visit_pairs.need_visits`, which
  `need_pairs` now calls, matches the stored `visit_pairs_lut v23post-cells` pairs exactly.
- `dlut_maps`, six variants `{old,v23pre,v23post}-{22_12,cam5_5}@20261217`: median need per
  5 deg El × 10 deg RotAng bin, at least 30 visits. Each map is less its anchor bin
  (67.5–72.5 deg El, −5 to 5 deg RotAng). Errors come from 200 resamples of nights.

M2 dz and Cam dz are need − thermal. Visits without truss temperature or with a truss
above 20 °C are left out of those two DOF only (Aaron). Truss temperature is missing in
ConsDB before 2025-10, so only 19% of old-epoch visits keep dz.

Run `20261216_compare` (`461848a`, `code/compare.py`, `dlut_direct.pdf`), v23post:

| comparison | median AOS FWHM, direct ΔLUT (arcsec) | median AOS FWHM, direct − cell fit − constant (arcsec) | 90th pct of the latter (arcsec) |
|---|---|---|---|
| 22/12, 10 hexapod DOF | 0.692 | 0.218 | 0.573 |
| Camera 5/5 | 0.278 | 0.155 | 0.482 |

- **A free constant per DOF is needed.** Without it, direct − cell fit is as large as the
  direct ΔLUT (0.693 arcsec in 22/12). The anchor bin's noise is a common offset of every
  bin, and in dz it is about 150 µm.
- **Camera 5/5 agrees within errors.** Pull nMAD is 0.9–1.0 (dimensionless) for Cam dz,
  dx, dy and ry, and 1.4 for Cam rx, which is offset by +1.6×10⁻³ deg. The per-bin errors
  are large, about 170–220 µm in Cam dx and dy, against much smaller cell-slope errors.
- **22/12 puts rotator dependence on M2.** M2 dx swings ±300 µm and M2 ry by about
  ±1.5×10⁻³ deg with rotator angle. The Camera tilts carry less rotator dependence than in
  5/5. This is the same near-degeneracy as the deck's M2-by-band slide.
- **Thermal correction works on focus, not on the dz split.** Within-bin nMAD for v23post:

  | quantity | without thermal (µm) | with thermal (µm) |
  |---|---|---|
  | M2 dz + Cam dz, 22/12 | 312 | 45 |
  | Cam dz, Camera 5/5 | 308 | 45 |
  | M2 dz alone, 22/12 | 327 | 235 |
  | Cam dz alone, 22/12 | 259 | 250 |

  The single-DOF dz maps in 22/12 are limited by the near-degenerate M2 dz / Cam dz split.
- **Rotator-dependent focus.** The thermal-corrected 22/12 focus sum shows +40 to +60 µm at
  RotAng −45 to −25 deg at all El. The cell fit's Cam dz has only a linear rotator term and
  does not follow it.
- **Epochs.** Along El in the RotAng bin at 0, the three epochs roughly agree in M2 dx and
  rx and in Cam dx and rx. v23pre Cam ry sits about −1.5×10⁻³ deg below the others.

Figures: [Camera 5/5 maps](figures/maps_cam5_5_v23post.png),
[AOS FWHM](figures/fwhm_v23post.png).

Next:

- Decide whether the rotator-dependent focus is real; compare it with the Camera 5/5 Cam dz
  rotator cuts.

### 2026-12-16 — started

Study created.
