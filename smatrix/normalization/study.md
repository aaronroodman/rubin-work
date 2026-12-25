---
study: normalization
topic: smatrix
status: done
question: "Can the 50-DOF normalization weights w_j = r_j^0.5 f_j^-0.5 of the OFC v13 configuration be rebuilt from the range and PSF-width sensitivity of each DOF?"
answer: "Yes: rebuilt weights match v13 to < 0.1% (relative), but only with f_j computed over Noll Z4 to Z22. The canonical weights are the ones stored in the v13 OFC config; read them, do not recompute."
uses:
  full_smatrix: bend_full@20261225, bend_zemax@20261225
started: 2026-08-01
---

# `normalization`: the per-DOF SVD normalization weights

> **Code:** `code/make_normalization.py`, `code/full_normalization.py`, `code/validate_normalization.py` (library `rubinwork.smatrix.normalization_weights`) · **Reference:** [`../docs/vmode_normalization.md`](../docs/vmode_normalization.md) · **Output:** `smatrix/output/` (topic data)

## Question

Can the 50-DOF normalization weights w_j = r_j^0.5 f_j^-0.5 of the OFC v13 configuration be rebuilt from the range and PSF-width sensitivity of each DOF?

## Current answer

- The rebuilt 50-DOF weights `w_j = r_j^0.5 f_j^-0.5` (`r_j` allowed range, `f_j` field-averaged PSF FWHM response in arcsec per DOF unit) **match v13 to < 0.1%** (relative), and only when `f_j` uses Noll Z4 to Z22.
- The weight choice changes which mode is v1: with the v13 weights v1 is focus; with `OFCData()` built without `config_dir` it is M2 tilt (the old OLR and nightly-report bug).
- **Read the stored v13 `normalization_weights`; do not recompute them.** Details, the 50 values and the degenerate v-modes are in [`../docs/vmode_normalization.md`](../docs/vmode_normalization.md); open items go to `../docs/status/future_issues.md`.

## Log

### 2026-12-25 — `full_normalization`: M2 forces in N, OFC column map

Two fixes to `full_normalization.py`. The M2 ZEMAX forces are now converted from lbf to N
(through `normalization_weights.normalization` and `load_force_zemax`): M2 range r changes by
a factor 0.2248 = 1/4.448 and M2 weight w by 0.4741 = 1/sqrt(4.448) (dimensionless,
after over before); f and every M1M3 and rigid-body value are unchanged. The v13 comparison
now takes the OFC's 50 columns from `full_smatrix.reader.ofc_dof_columns`, so M1M3 b19 is raw
mode 26 and M2 b17-b19 are raw 25-27, instead of the contiguous raw 0-19. Against v13, the
B1-B20 median weight ratio is now 1.032 for M1M3 and 1.000 for M2 (dimensionless, full over
v13); it was 2.109 for M2. Rigid-body weights agree to 0.08%. Run
`20261225_full_normalization`, overwritten in place.

### 2026-12-25 — scripts read the `full_smatrix` product; one old bug found

`make_normalization`, `full_normalization` and `validate_normalization` now read the
matrices and ZEMAX forces from `full_smatrix@20261225` and write into dated runs
(`20261225_make_normalization`, `20261225_full_normalization`,
`20261225_validate_normalization`) instead of the old `smatrix/output`. The OFC 50-DOF
matrix is the `bend_zemax` build's 50 OFC columns, equal to the Zenodo-mode 50-DOF matrix
to 7e-9 (relative). The IM and ZEMAX force loading and the f, r, w computation moved into
`rubinwork.smatrix.normalization_weights` (`load_force_im`, `load_force_zemax`,
`normalization`), so `smatrix/full_modes` computes the same weights instead of reading
`normalization_all.npz`.

Rerun: the rebuilt 50-DOF weights match v13 to 0.086% at most (50 of 50 within 0.2%,
relative). The ZEMAX over IM range ratio of the 50 DOF is median 1.065 (0.94 to 1.75) for
M1M3 and 1.000 for M2 (dimensionless). `full_normalization` gives an M2 B1-B20 median weight
ratio against v13 of 2.109 (dimensionless) = sqrt(4.448): it does not convert the M2 ZEMAX
forces from lbf to N, which `make_normalization` does. Not fixed yet.

### 2026-09-07 — backfilled from docs and history

Backfilled 2026-10-18 from `docs/vmode_normalization.md` and `docs/plots.md` section 5. Done in the phase 5 triage; the reference doc stays in `smatrix/docs/`. The three scripts moved here from `smatrix/code/` and now import `rubinwork.smatrix.normalization_weights` instead of the shim.
