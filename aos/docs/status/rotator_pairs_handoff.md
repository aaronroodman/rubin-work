# Handoff: rotator bounce (multi-angle T724) and rotator pairs

> **Status:** superseded by `lut_bounce_pairs_handoff.md` (2026-12-18) · **Last updated:** 2026-12-13 · **Kind:** working state (handoff)

**Done and committed.**
- Library `rubinwork/visit_pairs.py` (`6539ad7`): the pair helpers moved out of
  `aos/elevation_pairs/code/pairs_lib.py`, which now re-exports them. `find_pairs` takes
  |ΔEl| and |ΔRot| windows and an optional azimuth cut. `project_dofs(..., source_estimator=)`
  gives Π = R·S for a recovery on fewer DOF than the Trim. `aos_state.DOF_SETS` gains
  `camera_hexapod_5`.
- Products (`c0eb1d1`), all built 20261209 and set current:
  - `fam_tables d14-sparse_rotstab` (`/repo/embargo`, w_2026_49 `rotator_stability`):
    57 visits, 55 pass the quality cuts;
  - `cwfs_tables d14s-fam_infocus_rotstab`;
  - `bounce_aba d14sr-batoid-T724multi-cam_5_5` and `-22_12` (bounce `T724_rotator_multi`
    in `aos/analysis_config.yaml`), and `d14s-batoid-T724-22_12` (the old nights on 22/12).
- `aos/bounce/code/rotator_aba.py` (`5fd796a`): run `20261209_rotator_aba_multi`.
- Study `aos/rotator_pairs` (`c0eb1d1`, `5fd796a`): `rotator_pairs_bins.py`, `run_cases.sh`;
  runs `20261209_bins4_d14s_{cam_5_5,22_12}_dt5min_drot2to15_del5_{v23,old,all}`.

**In progress, not committed.** `aos/rotator_pairs/code/corner_bounce.py` (the bounce
recovered from the corner sensors) and the label fix in `rotator_pairs_bins.py`.

**Results.**
- Rotator bounce, cam_5_5, B − A against 0 deg, 70 deg elevation. 20261205 gives the
  −60, −30 and +30 deg legs; 20261206 and the two old nights give +60 deg. The 20261205
  +60 deg leg is lost to the bounce's 1.2 arcsec blur cut (its B visits: 1.27–1.51 arcsec).
  - Cam dx −1,206 ± 58, −871 ± 49, +691 ± 51 and +1,054 ± 20 µm at −60, −30, +30 and
    +60 deg.
  - Cam dy +95, +194, +103 and +547 µm, about ±40 µm (an even function of angle).
  - Cam ry +0.00127, +0.00174, −0.00137 and −0.00329 deg, about ±0.00016 deg.
  - +60 deg over three nights: Cam dx and dy repeat (chi2/dof 1.4/2 and 2.3/2); Cam ry does
    not (38/2, 20261206 −0.00231 deg against −0.0034 deg).
- Rotator pairs, v23, cam_5_5: 88,793 pairs over 131 nights, 20,469–24,493 per bin. The
  chain from 0 deg has the bounce sign for Cam dx, dy and ry at every leg, but is
  1.3–3.4× larger (Cam dx −2,111 ± 79 against −1,206 ± 58 µm at −60 deg).
  - 98% of the slope is ΔR(Dev); Π(Trim + dLUT) is under 2%, so the Trim sign does not matter.
  - The fitted elevation term for Cam dx, +13 µm/deg, matches the elevation-pair slope.
- The same bounce visits recovered from their corner sensors give 1.3–1.5× the full-array
  value at ±60 deg and 1.0–1.2× at ±30 deg (Cam dx −1,785 ± 97 µm at −60 deg). Most of
  the pair/bounce gap is corner sensors against full array; the pairs remain 1.2–1.3×
  the corner bounce.

**2026-12-13: elevation × rotator cross-term** (`code/cross_term.py`, `cross_term.md`; run
`20261213_cross_term_22_12`). One harmonic model per camera DOF, fit on 22/12 to the
elevation pairs, the rotator pairs and both together, for old, v23pre and v23post. It is then
evaluated at the bounce angles: rotator 0 deg for the elevation bounce, elevation 70 deg for the
rotator bounce. The figures are in `figures/20261213_cross_term_*.png`.
- **The cross-term is real.** The v23 Cam dx elevation slope rises from about +2 to +25 µm/deg
  across rotator angle, and the model follows it.
- **Cam dx agrees between fits.** The elevation-only and rotator-only fits agree within errors
  in every epoch.
- **Cam ry agrees less well.** v23pre r1 is +0.0044 ± 0.0027 deg from elevation pairs alone
  against −0.0039 ± 0.0018 deg from rotator pairs alone.
- **The rotator-bounce gap stays.** Evaluating at the bounce angles does not close it: Cam dx
  model (v23post) −1,552 ± 68 and +1,268 ± 62 µm at −60 and +60 deg, against a 22/12 bounce of
  −1,077 and +838 µm.
- **The elevation comparison barely moves.** Cam dx at 30 deg: model −508 ± 28 µm, against
  −523 µm for the all-rotator chain and −379 µm for the bounce.

**2026-12-13 (later): validation, CWFS bounce, thermal dz.**
- **Validation pages in `cross_term.pdf`** (`8ee7a04`): pair counts per (elevation, rotator)
  cell for each epoch; local-slope pull maps (v23post Cam dx chi2/dof 185/57 on the
  elevation-pair cells, 274/49 on the rotator-pair cells); the coefficients fit three ways;
  the second harmonic (v23post Cam dx sin 2t +243 ± 35, cos 2t +270 ± 80 µm, significant);
  night bootstrap at 0.86–1.24× the clustered errors; band split.
- **`bounce_aba` source `cwfs_tables`** (`3790fb9`): `aba.CornerRecovery`, the pairs' linear
  recovery on the in-focus corners. Five variants `d14s-cwfs-*` and `d14sr-cwfs-*`, built
  20261213 and set current. Report `aos/bounce/code/bounce_report.py`, run
  `20261213_bounce_report_fam_cwfs`. CWFS/FAM weighted slopes (dimensionless):
  - elevation bounce: 0.9–1.1 for most hexapod DOF; Cam dy 0.62, Cam ry 0.67;
  - rotator bounce: Cam dx 1.24–1.31, Cam dy 1.53, M2 dx and dy 1.5–1.7.
- **The CWFS rotator bounce lands on the v23post rotator pairs and joint model.** For example
  Cam dx at −60 deg is about −1,750 µm in both. So the pair/bounce gap is FAM against corner
  sensors (`figures/20261213_*_fam_cwfs.png`).
- **dz.** FAM and CWFS split the bounce dz between M2 and the camera differently: on the
  rotator bounce at 22/12, CWFS M2 dz is −104 to −161 µm and Cam dz +89 to +153 µm, against
  about ±10 µm on FAM. The M2 dz + Cam dz sum agrees (for example −14.6 against −14.0 µm).
  The rotator-pair Cam dz follows CWFS.
- **Thermal LUT as a library** (`0f1374b`, `rubinwork.thermal_focus.thermal_lut`; sign
  checked, v1 maps back to +0.9998). `code/thermal_dz.py`, run `20261213_thermal_dz`:
  - The A–B–A thermal change is at most 2.5 µm in M2 dz + Cam dz, so it is negligible.
  - Pairs, v23post: the thermal slope of the sum is −0.053 ± 0.002 µm/deg of elevation, and
    the sum's elevation slope moves from −0.066 to −0.022 µm/deg after correction.
  - The thermal features cover only 13,541 of the 61,127 old-epoch elevation pairs.

**Next concrete action.** Aaron reviews the three PDFs; then `/wrap aos/rotator_pairs` and
`/wrap aos/bounce` with a Current answer he approves.

**Tried and rejected.**
- cos(elevation) scaling of the rotator slope (the bounce is at 70 deg, the pairs span all
  elevations). The Cam dx slope is flat at +36.7 to +41.7 µm/deg from 35 to 72 deg median
  elevation.
- Non-linearity in step size. Cam dx is +37.2, +40.2 and +39.8 µm/deg for |ΔRot| of 2–5,
  5–10 and 10–15 deg.
- Run labels must be snake_case: `2-15` fails `study_run`, so the label uses `2to15`.
