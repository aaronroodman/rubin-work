---
study: fit_telemetry
topic: optatmo
status: active
question: Do the optical state and atmosphere fitted to PSF moments (optatmo_fits), and their departure from the CWFS, correlate with temperature, wind or pointing telemetry?
answer: ''
uses:
  cwfs_science: d14-sparse_rso1224@20261202
  cwfs_tables: d14s-fam_infocus@20261202
  value_added: v1@snapshots/20270101
started: 2027-01-01
---

# `fit_telemetry`

## Question

Do the optical state and atmosphere fitted to PSF moments (optatmo_fits), and their departure from the CWFS, correlate with temperature, wind or pointing telemetry?

## Current answer

None yet.

## Log

### 2027-01-01 — first pass: fits against telemetry

`assemble.py`, run `output/20270101_assemble`: 2,974 `d14s-se22_12-ftf` visits (2,095
science, 879 FAM in-focus; 125 nights; stars on at least 150 detectors) joined to 61
predictors from `value_added` (snapshot 20270101) and ConsDB. Angle to the wind enters
as cos, sin and |angle|, headwind and crosswind, and wind speed times cos and sin of
twice the angle.

`correlate.py`, run `output/20270101_correlate` (`fit_telemetry.pdf`): 39 targets (fit,
CWFS start and fit minus CWFS for v1-v12; atmosphere FWHM, g1, g2) against the 61
predictors; Spearman rho with a night-block bootstrap error; Benjamini-Hochberg q.

- The strongest telemetry dependence is on the rotator angle, in the CWFS v-modes:
  pooled, elevation removed, rho(cwfs_v8, rotator) +0.74, cwfs_v4 -0.67, cwfs_v2 -0.62
  (n 2,974), and as strong within nights. Huber fit on cos and sin of the rotator angle,
  science: the sin term of cwfs_v8 is +0.17 (nmad of cwfs_v8 0.11), of fit_v8 +0.04. The
  cos term of v9 is -0.23 in the CWFS and +0.25 in the fit (StateEstimator units). The
  CWFS state rotates with the camera and the PSF fit does not follow it: a physical camera
  misalignment fixed in CCS, or a frame error in one of the two. Not yet resolved.
- Fitted atmosphere FWHM against donut blur: rho +0.66 (all, elevation removed), +0.77
  between nights; against DIMM +0.24 within nights.
- Wind angle: no within-night effect. Between nights, science (100 nights): atmosphere
  FWHM against cos(into wind) rho -0.37 (smaller FWHM on nights pointed into the wind),
  against headwind -0.40; fit_v4 and fit_v2 against crosswind -0.41 and -0.36; atm_g2
  against crosswind -0.38.
- Fit minus CWFS: humidity (dfit_v3 +0.44, dfit_v9 +0.46, dfit_v5 -0.42) and glass minus
  air (dfit_v9 +0.42) lead, pooled and elevation removed; both track the season, so these
  are between-night effects. Within nights only |rho| 0.2 to 0.3 survives (rotator;
  M1M3 z gradient with dfit_v9 -0.22).
- Telemetry explains little of the fit minus CWFS: Huber fits on four predictors cut its
  nmad by 10 to 25 % (dfit_v5 0.067 to 0.050, dfit_v8 0.153 to 0.136).
- Sonic 110 (deployable platform) reads up to 23 m/s inside the dome and correlates with
  cwfs_v3, v5, v9 between nights (|rho| 0.55-0.60); check where the platform was.


### 2027-01-01 — started

Study created.
