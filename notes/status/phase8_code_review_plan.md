# Phase 8 plan: code review in the new layout

> **Status:** C1 done 2026-10-25; Tier 1.1 and 1.2 done 2026-11-15; Tier 1 done 2026-12-19; Tier 2 items 7 to 10 done 2026-12-20; item 6 fixes done 2026-12-30, the LUT fill (backlog V1) in progress · **Last updated:** 2026-12-30 · **Kind:** plan

Part C of the old plan (`notes/status/reorg_review_plan_2026-09.md` at tag
`pre-products-reorg-2026-10-09`, sections C1–C4) applied to the products, libraries and
studies of `organization_plan.md` section 2. Part C's rules carry over: review by unit, not
by file; one unit is one commit; verify each finding against the source before acting;
behavior-changing fixes go in a backlog with the reasoning, not straight into the code.

## What changed since Part C was written

- **C4's premise is gone.** Part C said there were no tests. `pytest rubinwork` now runs
  432 tests (count; 10 more skip) plus the per-study tests, and every product has a `compare_builds.py`
  that checks two builds column by column at zero tolerance. The missing piece is
  narrower: a fixed, small reference build per product that a refactor can be checked
  against in minutes, without a batch rebuild.
- **The worst hotspot has moved.** `aos/code/science_lut/` (9,476 lines, count) became
  `thermal_focus`: `run_thermal_focus_analysis.py` (3,630 lines) plus the library
  `rubinwork.thermal_focus` (`fit.py` 1,300, `lib.py` 304, `sample.py` 218).
- **Code to review is mostly in `rubinwork/` now:** 39,377 lines (count) of non-test
  Python. The largest: `products/value_added/reader.py` 1,858; `thermal_focus/fit.py`
  1,300; `products/guider_moments/guiderMoments.py` 1,040;
  `products/coadds/builders/run_coadd_blocks_miw.py` 993;
  `products/fam_tables/builders/blitz_reader.py` 992; `bounce/legs.py` 959;
  `products/value_added/builders/build_optical_state.py` 958;
  `common/FocalPlaneInterpolator.py` 929; `products/catalog.py` 721.

## Regression references (from phases 2–3)

Each product was rebuilt with the moved code and matched its pre-move reference at zero
tolerance. Those references are the regression tests. They sit under
`/sdf/data/rubin/user/roodman/LSST/rubin-work/_phase2_refbuild/`: 2.30 GB for the references,
4.60 GB with the work areas.

| product | reference | result it reproduced | commits |
|---|---|---|---|
| `fam_tables` | `_phase2_refbuild/danish_1_2/` (one chunk, Snakemake path, 380 MB); `danish_1_3_v1000/` (blitz path, 164 MB) | 0 differing columns of 48/600/653 and 66/23/448 | `58a6606`, `b355446`, `0781229` |
| `cwfs_tables` | `_phase2_refbuild/cwfs_tables/` (one night, 41 MB) | 0 differing columns of 20 (donuts) and 8 (visits) | `71a345f`, `b880f2d` |
| `miw` | `_phase2_refbuild/miw/ref/` with `mi_config_ref.yaml` (1.4 GB) | 0 differing columns across 12 tables | `d81cc3d`, `b9756aa` |
| `coadds` | `_phase2_refbuild/coadds/` (139 MB) | 0 differing columns across 2 tables, 0 differing arrays across 2 npz files | `3f607ab`, `d0e4182` |
| `dof_lut` | `_phase2_refbuild/dof_lut/`; stack-move copy in `studies/phase3c_validation/stack_move/w39/` | md5 equal on all 3 parquet files (w_2026_39 against w_2026_42) | `d54e5bd` |
| `bounce_tables` | `_phase2_refbuild/bounce_tables/` (17 MB) | 0 differing columns across 4 tables | `884fb18`, `3adce0f` |
| `value_added` | `_phase2_refbuild/value_added/` (94 MB) | 0 unexpected differences | `fb14ab5` |
| `guider_moments` | `_phase2_refbuild/guider_moments/` (3.4 MB) | exact | `b4ca14d`, `8b488c9` |

The `_scratch*` and `_timing_step5` directories beside them are work areas, not references.

**Before the review starts:** write down, per product, the one command that rebuilds its
reference into a scratch directory and runs its `compare_builds.py` against the reference.
Most are in the phase 2 and 3 handoffs; collect them in one place
(`rubinwork/products/REGRESSION.md` or a `--regression` flag on each `compare_builds`).
For studies, the regression check is the study's own printed numbers: the
`thermal_focus` analysis (`--no-pdf`, 46 s of wall clock), the `trim_calculator` check
(3 s), and each study's Log values.

## Units of review, in order

Order by risk times rate of change, as in C2. Run C1 first.

**C1. One review backlog. Done 2026-10-25:** `code_review_backlog.md` is the one backlog, every 2026-06-27 item re-located; 7 open (A2, B1, B8, D4, D13, D19, the bounce NaN error bars); by 2026-10-28, 3 open (A2, B1, D19). Original text: `aos/docs/status/code_review_findings.md` (2026-06-27, stale
anchors) and `code_review_backlog.md` (2026-09-14) still both exist. Re-anchor the
still-real findings into one backlog, retire the stale file. Known still-real items: the
silent `np.nan_to_num` in `aos/bounce/code/bounce_lib.py` (lines 405, 700–701, 890, 900)
and `aos/closed_loop/code/run_closed_loop.py:126`, and the row-count guard in
`analyze_miw_field_order.py`. The 1.2533 median-SEM factor is fixed
(`aos/bounce/bounce.md:529`).

**Tier 1, libraries that several studies or products import.** A defect here biases
every reader.

1. `rubinwork.thermal_focus` (`fit.py`, `lib.py`, `sample.py`) with
   `thermal_focus/thermal_focus/code/run_thermal_focus_analysis.py`. The former
   `science_lut` hotspot. Check: `trim_calculator/code/check_against_fit.py` (max
   difference 0.0034 µm of equivalent hexapod dz, count 68,079 visits) and the analysis's
   printed sections.
   **Done 2026-11-15:** no wrong number; dead block code deleted, two docstrings fixed,
   `check_against_fit.py` source flags made exclusive, backlog T1 added. Both checks
   unchanged. Tag `pre-thermal-focus-review-2026-11-14` marks the code before.
2. **The three `assign_blocks`**, same name, three behaviors:
   `rubinwork/products/coadds/builders/run_coadd_blocks_miw.py:191`,
   `rubinwork/thermal_focus/fit.py:1150`, `aos/miw_origin/code/analyze_dz_goodness_of_fit.py:100`.
   Rename or unify. Check: the `coadds` reference.
   **Done 2026-11-15:** the `thermal_focus` copy was dead and is deleted; the `miw_origin`
   one is a lookup, renamed `blocks_from_summary`. The `coadds` builder keeps the only
   `assign_blocks`, unchanged, so its reference was not rerun.
3. `rubinwork.aos_state` and `rubinwork.smatrix` (the v-modes, DOF sets, SVD). Check: the
   `miw`, `dof_lut` and `bounce_tables` references, and the smatrix study numbers.
   **Done 2026-12-19**, including the RBR IRLS weight (backlog S2, closed: rubinwork
   `9ff901e`, ts_ofc `729da51` on `tickets/RSO-1007`; RBR builds are rebuilt when next
   needed).
   `corner_recovery_basis` caches on the estimator instead of on `id()`; the
   `vmodes_from_dofs` guard counts active DOF; `DOF22` is a copy; the ConsDB corner check
   uses `pd.isna`; one wrong comment; `N_MODES` and `compute_f_legacy` deleted (0 callers,
   count). `dof_lut` imports neither library. The October `bounce_tables` builds no
   longer match HEAD in the RBR columns (750 rows, count) because
   `rubinwork/bounce/analysis.py` changed after them, so the reference is a rebuild at
   HEAD, in `$RUBINWORK_DATA/../_phase2_refbuild/_phase8_tier13/`. After the edits: 518
   of 518 snapshot outputs (count) identical, both `bounce_tables` rebuilds match, the
   three `fitted_smatrix` matrices differ by 0 µm per DOF unit, 71 tests pass, the
   `thermal_focus` analysis and calculator output identical. Backlog S1
   (`recover_optical_state` caps `n_modes` silently) stays open. `aos/rbr_dof_bimodality`
   run `20261219_fixed_irls`: the fixed weight reaches the minimum but leaves the
   bimodality.
4. `rubinwork.common` (`utils.py`, `FocalPlaneInterpolator.py`, `telemetry_clients.py`,
   `ess_telemetry.py`, `visit_telemetry.py`). Check: the full pytest.
   **Done 2026-12-19** (`6632d24`), all 14 modules, `scripts/` excluded. Clear errors for
   zero-scale covariance input and an empty detector list; one warning when DOF lookups
   fail; 8 unused helpers removed (count); `optatmo` uses the one
   `dvcs_to_ccs_field`. Offline snapshot of 73 outputs (count) unchanged, in
   `$RUBINWORK_DATA/../_phase2_refbuild/_phase8_tier14/`; the full pytest has only the
   variant-pin and missing-file failures other work caused. Open: backlog C1
   (`FocalPlaneInterpolator` weights unused) and C2 (`ess_telemetry` EFD index flag,
   Aaron's decision).
5. `rubinwork.hsm_moments`: shared by guider and science-CCD moments on purpose. Check:
   the `guider_moments` reference.
   **Done 2026-12-19.** The `weight` mask now reaches the HSM fit (it reached only the
   moment sums); no caller passes it, and the 48-case offline snapshot (count) is
   unchanged, so the `guider_moments` reference was not rebuilt (it needs a Butler read).
   Docstrings to the DM standard. Backlog H1: the variances use PIFF's older correction
   factors; no fit reads them.

**Tier 2, product builders and readers.** Results are pinned by the references, so these
are the safest to refactor.

6. `products/value_added` (`reader.py` 1,858 lines; `build_optical_state.py`,
   `build_efd_db.py`). Check: the `value_added` reference.
   **Fixes done 2026-12-30** (`a63f7f51` to `f634a4c6`): `--miw-build` registers a pinned
   `intrinsic_ref`; `--resume` refetches the inputs of a pending derived group; a failed
   turbulence query raises; thermal shards read exposures from `--telemetry-db`; the shard
   merge upgrades the main schema first and lists only main's columns; the backfill fills
   rows missing only the Trim; `wrap180` maps onto (-180, 180]; `catalog_db_path` returns
   `None` only for a missing build. A scratch build of 20251116 and 20251117, before against
   after, is identical apart from `into_wind_deg` (at most 2.8e-14 deg) and `git_commit`.
   Open: backlog V1 (the hexapod LUT fill) and V2 to V4.
   **V1 rebuild, 2026-12-31.** Fix `9939fa15`, merge option `f99975da`, `--inputs-db`
   `eca1ff00`. Slurm jobs 51783647 to 51783670 refetched `trim,lut,dlut,hexhist` into
   `v1/_work/shards/telemetry_20261231_094825_*.duckdb`; 15 of 18 hit the 1 h limit, all
   on the Trim refetch (median 88 s per night, up to 1,914 s), with 211 of 416 nights done.
   The other 205 nights ran locally without the Trim (`--groups lut,dlut,hexhist
   --inputs-db` snapshot `20261226b`) into `telemetry_20261231_rest.duckdb`. Next: compare
   the shards with `v1/live` on science, acq and cwfs visits only (Aaron), show Aaron, then
   merge all 19 shards with `--replace-groups lut,dlut,hexhist` (the rest shard sorts last
   and wins), run `backfill_commanded_vmodes --force`, and let the nightly run snapshot.
   All 416 nights done (one transient `dlut` mismatch on 20250903, redone). Against
   snapshot `20261226b`, science/acq/cwfs only: camera z LUT changes on 1,411 visits (98
   nights), M2 z on 4,973 (104 nights, 3,354 of them NaN to 0 µm in 2025-04/05); Trim
   unchanged (45 visits gain a value); `cum_hex_dz_um` changes on 111,790 visits, median
   +1,177 µm, because the compensation-on move after a night's calibrations is now counted.
   Aaron chose on-sky-only `hexhist` (`0f9297bd`). Merged into `v1/live` (`lut,dlut` from
   the 19 shards, then `hexhist` rederived from live with no EFD), and the commanded
   v-modes re-projected (715,760 rows). V1 closed. Snapshot `20270101` of live is current.
   `fam_tables` `danish_1_2@20270101` (`refresh_hexlut.py`, `c6653337`) is current; it
   agrees with value_added to 0.001 µm on 3,383 of 3,385 FAM visits. thermal_focus rerun
   on the same 69,348 visits: one ablation line moves, 58.2 to 58.1 µm nMAD. The 20250903
   anomaly is the USDF EFD, which intermittently returns a subset of that night's events
   (1,474 instead of 4,052 `compensatedPosition` rows, 2025-09-04 03:00–10:30 UTC). Left:
   refetch 20250903 keeping the fuller answer; deleting the shards (Aaron).
7. `products/fam_tables` (`blitz_reader.py`, `run_blitz_mktable.py`, Snakemake builders)
   and `products/cwfs_tables`. Check: both `fam_tables` references and `cwfs_tables`.
   **Done 2026-12-19.** `run_wfs_mktable` raises when a visit's Noll list differs from
   the first visit's, which its remap assumes; its pre-phase-3 `--param-set` route is
   gone. `write_pair_cut` and `merge_sidecars` raise on a null Zernike and on a visit in
   two sidecars, which they passed silently; no current build has either. The build
   comparators report a row-count mismatch as not compared, give integer differences a
   size, and the `fam_tables` one checks its key. Checks, in
   `$RUBINWORK_DATA/../_phase2_refbuild/_phase8_tier2_7/`: the one-night `cwfs_tables`
   rebuild (Butler, 171 donuts and 6 visits, count) matches the phase-3a rerun before and
   after; the pair cut on `d14-sparse_rotstab` is identical; 110 product tests pass (count).
   The `fam_tables` references were not rebuilt: no fix touches the mktable or the fit.
   Refuted on the data: the ConsDB rotator fallback (no visit uses it) and an OCS-only
   intrinsic check letting non-finite CCS through (0 rows, count). A rebuild of a
   multi-collection variant (`d12-refitWcs`, `d13-blitz_unpaired`) now stops if its
   collections carry different Noll lists, which would mean its current build is wrong.
8. `products/coadds`, `products/miw`, `products/dof_lut`, `products/bounce_tables`,
   `rubinwork/bounce`. Check: their references.
   **Done 2026-12-19.** `rubinwork.bounce` stops on a failed SVD build (only a missing
   package skips the v-mode and DOF sections) and reports failed per-pair and per-visit
   solves; three unused helpers removed; `DOF22`, `CAM_HEX_DOF` and the nMAD come from
   `aos_state` and `rubinwork.common`. `dof_lut` raises when it cannot drop bad fits; a
   `miw` `build_from` manifest records its parent as `variant@build`; the `coadds` and
   `miw` comparators reuse the shared key helpers. HEAD rebuilds before and after match
   at zero tolerance, in `$RUBINWORK_DATA/../_phase2_refbuild/_phase8_tier2_8/`: two
   `bounce_tables` variants, `coadds` on the staged 3a slice (which also matches the 3a
   rerun), `dof_lut` on its current inputs; 188 tests pass (count). The current
   `bounce_tables` builds predate the RBR weight fix (`delta_rbr` moves by up to 305 in
   each DOF's unit); not rebuilt, as the bounce test uses 22/12 and 5/5 (Aaron). Backlog
   M3 (`miw` dry run writes the MAP noise covariance) and P1 (coadds plot shading fixed
   to `d12`).
9. `products/guider_moments` (`guiderMoments.py`). Check: its reference.
   **Done 2026-12-20.** `n_missing_stamps` (and `gm_n_missing_stamps`) carry
   `GuiderData.nMissingStamps`, not 0; the HSM coadd pass masks non-finite pixels instead
   of counting them as zero flux; a failed moment decomposition gets a `FAILED` marker and
   its own line in `skipped_visits.txt`, not "no tracked stars". No v6 night was built
   before these, so v6 has one definition. The 3-exposure 20260706 build (Butler) at HEAD
   matches the 3a rerun to 4.0e-9 (dimensionless, largest difference; a newer stack) and
   is identical before and after, in
   `$RUBINWORK_DATA/../_phase2_refbuild/_phase8_tier2_9/`; its 3 exposures have 0
   missing stamps and no non-finite pixel in an HSM cutout, so neither change shows
   there. 31 tests pass (count). Backlog G5 (`frac_Q*_static` unbounded).
10. `products/catalog.py` and `rubinwork/studies`. Check: `rubinwork/products/tests`,
    `rubinwork/studies/tests`, and `/review` output unchanged.
    **Done 2026-12-20.** `parse_uses` reads a YAML-list `uses:` value (it split the list's
    `str()` into junk, 8 `check` errors (count) in `smatrix/ladder_slopes` and
    `aos/m1m3_forces`); wrap-gather counts a run as cited only on a whole-name match (2 runs
    of `aos/giant_donut_pupil` were hidden); `catalog.register` refuses to rewrite a
    complete build. A `live` build (value_added `v1`, rubintv_metadata `lsstcam`), rewritten
    in place: a run that reads one records its manifest time under `live_states` in
    `run.json`, and `PRODUCTS.md` lists it apart and keeps it out of the latest build and the
    date (Aaron's option B). Six unresolvable `uses:` pins in 4 studies (count) corrected;
    `stage_scratch_product.py` deleted. Before and after in clean worktrees, in
    `$RUBINWORK_DATA/../_phase2_refbuild/_phase8_tier2_10/`: `check` errors 24 to 0
    (count), the regenerated indexes change only in those studies' rows; 177 tests pass
    (count). Backlog R1 (the rule scan does not see f-string paths or `importlib`).

**Tier 3, active studies.** Each in its own sitting, folded into the next real work on
it, not reviewed cold: `aos/intra_extra`, `aos/cwfs_lut`, `aos/miw_compare_rbr`,
`guider/*` (four active), `smatrix/sparse_fit`, `smatrix/regularized_inversion`,
`blocks/image_quality_trending`. The C2 warm-up item belongs here:
`aos/cwfs/code/run_wfs_dof_compare.py` reimplements `zj_to_fwhm` and `fp_grid`
(`rubinwork/aos_fwhm.py`) and `corner_matrix_at` (`rubinwork/psf_maps_lib.py`).

**Not reviewed:** done, parked and dropped studies, unless they are rerun. The 82 files
(count) `/review` lists as covered by no study are mostly tooling; review one when it is
next used.

## Method per unit (C3, updated)

1. `/code-review` scoped to the unit's directory; effort `high` for Tier 1.
2. Verify every finding against the source.
3. Fix the mechanically safe items; record behavior-changing ones in the backlog with the
   reasoning.
4. Bring the touched docstrings to the Rubin DM standard (`rubin-docstrings`).
5. Run the unit's regression check above. A product whose output changes gets a new
   build, not an edit, and the readers that pin it are listed for a rerun.
6. One commit per unit; a Log line in each affected study.
