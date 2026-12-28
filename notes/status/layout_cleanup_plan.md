# Layout cleanup: what is left of the old topic layout

> **Status:** done 2026-12-28 · **Last updated:** 2026-12-28 · **Kind:** plan

Phase 5 (`organization_plan.md` section 8) moved every study into `<topic>/<study>/`, but
the old layout (`<topic>/code/`, `<topic>/notebooks/`, `<topic>/output/`) survives for
shared modules, a pipeline, loose notebooks, output written by code that still names
the old paths, and empty markers. Topic `docs/` and `docs/status/` are allowed
(`rubin-doc-style` skill) and stay. `phase7_cleanup_plan.md` removed the old output trees
behind the `<topic>/output` symlinks; what is listed here is newer.

## Steps

1. **Stale instructions.** Done 2026-12-22. Root `CLAUDE.md`: the layout lines, five moved
   doc paths, the `parents[N]` idiom section, the shim mentions; `guider/CLAUDE.md` shim
   lines; one broken link in `aos/intra_extra`.
2. **`aos/code/` shared modules into `rubinwork/`.** Done 2026-12-22. `aos_fwhm`,
   `dz_plotting` and `psf_maps_lib` are `rubinwork.<name>`; `test_open_loop.py` is in
   `rubinwork/tests/`; 20 study scripts, two libraries and two tests no longer put
   `aos/code` on `sys.path`. `test_m1m3.py` is dropped (Aaron, 2026-12-22), deleted by
   hand.
3. **Guider pipeline.** Done 2026-12-22. `guider/code/` split three ways: the QA runners
   and the one-off checks to `guider/nightly_qa/code/`; `guider_utils.py` to
   `guider/roi_quality/code/`, its only importer; the adjacent-CCD PSF moments to a new
   product (3b). The Snakefile, `run_snake.sh` and `snake_config.yaml` stay at the guider
   root. Checked: the dry run over the 9 nights with output plans the same 209 jobs for the
   same reasons, and the 20260706 QA PDF is the same (4 pages). Left:
   `guider/code/.gitkeep` and `__pycache__/` (Aaron deletes).
3b. **`guider_adjacent_moments` product.** Done 2026-12-22 (Aaron: its own product, not a
   `psf_star_moments` variant). `extract_adjacent_psf_moments.py` became
   `builders/build_night.py`, with its settings in `variants.yaml` (`v1`); a one-rule
   `Snakefile` builds a night, and `run_snake.sh` runs it after `guider_moments`. The 9
   nights 20260512–20260712 (43056 rows) were copied, byte-identical, from
   `guider_vs_ccd_moments`'s output, which ends the ensemble notebook's cross-study read.
   A 20-visit rebuild of 20260706 from the Butler matches the copy exactly (160 rows, every
   column). Left: the study's old copies (Aaron deletes).
4. **Loose code into studies** (Aaron to choose each home). The rule for each file, by
   what it does rather than where it sits (Aaron, 2026-12-22): imported and writes nothing
   goes to a library in `rubinwork/`; writes data other work reads goes to a product
   builder in `rubinwork/products/<name>/builders/`; used by one study and writing only
   into it goes to that study's `code/`.
   - **`full_smatrix` product** (decided 2026-12-22; builders done 2026-12-25).
     `rubinwork/products/full_smatrix/`: `builders/modes_im.py` (was
     `smatrix/code/build_full_modes.py`), `builders/zemax/` (was `zemax_build/`) driven by
     `builders/modes_zemax.py`, and `builders/build.py` (`--stage modes`, interactive,
     about 1 min; `--stage smatrix`, batch, `run_build.sbatch`). Variants `bend_full` (156 +
     72 modes, 238 DOF) and `bend_zemax` (153 + 69, 232 DOF); a build holds `bend/` and
     `smatrix_dz_31_29_<ndof>_r.{npy,fits}`, DOF in raw mode order
     (`reader.ofc_dof_columns` gives the OFC's 50). Checked: the IM builder equals the old
     script bit for bit; the `bend_zemax` flags that reproduce the Zenodo `bend/` modes
     (first 30 per mirror to 4.3e-6 of the largest value) are `--M1ptt 0 --M3ptt 0`,
     `--M2ptt 6`, annular per-mirror decomposition, no swap, `--nkeep 153`/`69` (the last 3
     modes per mirror are NaN, the null modes); needs `pip install --user asdf-astropy`.
     `compute_smatrix --output-dir` is now required. Builds `20261225` of both variants are
     current. **Readers done 2026-12-25:** `smatrix/full_modes` (7 scripts),
     `smatrix/normalization` (3) and `aos/miw_origin` (`thermal_sensitivity.py`,
     `pupil_zernike_study.py`, `camera_gravity.py`) read the catalog and write study runs;
     the 50-DOF matrix is the `bend_zemax` OFC columns and the normalization is computed
     from `rubinwork.smatrix.normalization_weights`. All reproduce their recorded numbers.
     Left: `smatrix/regularized_inversion/code/run_penalty_matrix_compare.py` (a laptop
     script) still reads `smatrix/output/normalization_50dof.npz`; `smatrix/README.md`
     still names `build_full_modes.py`, waiting for another session's uncommitted edits.
   - **Done 2026-12-22:** `consdb_vs_efd_aos_dof_20260513.ipynb` into
     `value_added/compare_trim_consdb` (todo 16 checks whether ConsDB can replace the
     value-added Trim).
   - **Done 2026-12-22, `cwfs_visit_blur` product** (Aaron: a product, so later
     correlations of the intra - extra blur start from it): per-visit blur derived from
     `cwfs_science@20261026`; `aos/cwfs_blur_intra_extra`'s `per_visit()` reads it (44 study
     outputs identical before and after), and `cwfs_visit_blur_v1.ipynb` moved into that
     study. Aaron deleted the exporter and the old `wfs/output/cwfs_blur/` export (`80ddc13`).
   - **Done 2026-12-23:** `value_added_db_validation.ipynb` into a new study,
     `value_added/db_validation`; it opens the catalog build with `connect` (the old-tree
     database it hardcoded is gone). `querying_efd_consdb.ipynb` into
     `value_added/compare_trim_consdb` (the phase 5 triage call). Left: the identical
     `blocks/` copy (Aaron deletes), and `value_added/README.md`'s two links to the
     validation notebook, which wait for the other session's uncommitted README edits.
   - **Done 2026-12-23:** `blocks/ImageCount.ipynb`, `locate_test_blocks.ipynb` and
     `code/find_long_exposures.py` into a new study, `blocks/block_census`.
     `test_block_names.txt` became the `block_names` product (Aaron consults it): its
     builder does the Zephyr Scale lookups. Build `20261223` is the old file; `20261223b`,
     current, adds the 4 names it lacked. The notebook's FAM chunk check, which read the
     gone `aos/output` tree, is dropped (Aaron). `blocks/stack_probe.sh`, a check that a
     non-interactive shell loads the stack, is in `rubinwork/common/scripts/`. Left: the
     `blocks/querying_efd_consdb.ipynb` copy (Aaron deletes); the old `blocks/output/`
     files (step 6).
   - **Done 2026-12-25:** `guider/guider_centroid_check.ipynb` and
     `guider_star_detection_demo.ipynb` (kept as a walkthrough) into `guider/nightly_qa`.
   - **Done 2026-12-25:** `wfs/notebooks/wfs_donut_selection_stages.ipynb` into a new
     study, `wfs/donut_selection_stages`, as v1 (paired pipeline); v2 reads the Danish
     1.4 blitz products through `cwfs_science`. Left: the `wfs/README.md` row, which
     waits for another session's uncommitted README edits; the old
     `wfs/output/wfs_donut_*_20260327.*` files (step 6).
   - **Done 2026-12-25:** `optics/code/batoid_single_ray.py` and
     `optics/notebooks/lsst_perturbations.ipynb` into a new study, `optics/batoid_examples`.
     Left: the committed `optics/code/batoid_single_ray.pdf` (Aaron deletes); the script
     now writes it into a study run.
5. **Code that names the old output trees:**
   - **Done 2026-12-26 (`39860778`, with `latest_run(holding=)` in `d12217b1`):**
     thermal_focus. The build writes `<date>_tables`, and the analysis reads each table from
     the newest `tables` run holding it and writes `<date>_analysis`. `thermal_vmodes`
     writes `<date>_mode_tables`, and the `corner_z4` notebook writes `<date>_corner_z4`.
     `trim_calculator/code/check_against_fit.py` read the thermal_focus study's cached
     table; it now builds the sample from value_added over the fitted span
     (`FIT_DAY_OBS_RANGE`, 20251103–20260713). Checks:
     - analysis, old code against new on the same tables: printed output the same
       apart from the new `read` lines, and the PDF byte-identical (17,143,529 bytes);
     - check_against_fit, by default: 68,079 visits, max calculator-minus-refit
       difference 0.0034 µm of equivalent hexapod dz, the same as from the cached
       table, in 51 s.

     The old tables moved into dated runs (step 6), and the analysis default reads them.
   - **Done 2026-12-26 (`0c700094`):** `maskParams_v1000.yaml` is committed in
     `rubinwork/giant_donuts/` as `rubinwork.giant_donuts.MASK_PARAMS_V1000`;
     `pupil_override` uses it for v1000 by default, and the `aos/intra_extra` notebook
     passes `None`. `pupil_override` gives the same pupil as from the study-output copy.
   - **Done 2026-12-26 (`a1308d92`):** `package_versions.py` usage text and
     `docs/package_versions.md`;
   - **Done 2026-12-26 (`4f1bcf29`), value_added** (Aaron: go ahead while iq-plots waits):
     `default_db_path` raises instead of falling back to `value_added/output`;
     `build_fam_dz` (`--prefer`, `--aos-output`) and `build_optical_state`
     (`--miw-param-set`) read only the catalog, as no `aos/output` exists; `run_build.sh`
     writes shards to `v1/_work/shards` and its merge hint names the live database. Checks:
     value_added tests 61 passed (7 old-tree tests dropped, 3 added); `run_build.sh --what
     state --dry-run` on one night; `build_fam_dz --dry-run` on the three registered FAM
     variants (3,268, 1,988 and 1,854 visit pairs); both registered MIW variants resolve
     to their catalog builds. `value_added/docs/colleague_lut_dof_access.md` still names the
     old database; left to the iq-plots session.
6. **Old untracked output.** Done 2026-12-26 (Aaron). Each group went into a dated run of
   the study whose code wrote it, dated by its newest file; 5,683 files with thermal_focus:
   - thermal_focus 54 MB: `thermal_focus/thermal_focus/` runs `20260928_tables`,
     `20261001_tables`, `20261008_tables` and `20261008_analysis`, and
     `thermal_vmodes/20261007_mode_tables`;
   - psf mosaics to `psf/wavefront_to_psf/20260319_psf_mosaics` (403 files, 40 MB);
     nightlyiq to `nightlyiq/guider_iq/20260714_byband`; smatrix to
     `smatrix/regularized_inversion/20261001_danish_1_2_A_50_34_i_5rot_july`,
     `smatrix/sparse_fit/20260908_sparse_fit_study` and
     `aos/miw_origin/20260907_demo_field_order`; wfs to
     `wfs/cwfs_sky_foreground/20260613_sky_foreground`,
     `wfs/donut_selection_stages/20260614_donut_stages` and
     `aos/intra_extra/20260615_giant_donut_fit`; blocks to
     `blocks/block_census/20261028_locate_test_blocks`;
   - the optatmo old tree (2.1 GB) to `optatmo/psf_vs_cwfs/` runs `20260910_famcwfs_prod`,
     `20260813_focus_then_full`, `20260813_focus_then_full_migrad` and `20260821_miw_maps`;
     `compare_rerun.py` and `validate_refactor.py` read famcwfs_prod with `latest_run`
     (926 fits found);
   - files whose writer is gone (psf `ofc_svd_22_12_k6.npz`, the two smatrix sparse PDFs,
     optatmo `old/` and `older/`, 222 files) to `<data root>/archive/old_topic_output/`.

   `common` was already gone. Byte-identical or superseded copies were left for Aaron to
   delete: `wfs/output/giant_donuts` (same as `aos/intra_extra/output/giant_donuts`) and
   `blocks/output/test_block_names.txt` (every line is in the `block_names` product).
   `optatmo/data` (2026-12-27, Aaron): the 927 old corner tables and the 2 SVD-basis files
   (40 MB) moved to `optatmo/psf_vs_cwfs/20260815_famcwfs_inputs/{cwfs,svd}`; the 928
   `psfmoments_<visit>.parquet` (2.07 GB) are the `psf_star_moments` `nv-s80-c45`
   partitions, identical in all 30 star columns once `thx/thy_ccs_deg` is read as
   `thx/thy_dvcs_deg` (their per-star `rot_deg` was NaN), so they are left for Aaron to
   delete. `compare_rerun.py`, `refit_diag.py`, `validate_refactor.py` and
   `plot_whiskers_frames.py` read the inputs run and the product; the old campaign scripts
   are recorded in `study.md` as not runnable.
7. **Deletions and the /review rule.** Done 2026-12-28. Aaron's commit `e4a95ee3` removed the
   20 old `.gitkeep` files, the 14 topic `__init__.py` markers and `aos/docs/studies.md`
   (its one link repointed first, `f63f7631`), then the 32 old `code/`, `notebooks/` and
   `output/` folders (caches and checkpoints only), `optatmo/data` and two topic
   `__pycache__`; `des/` and `alerts/`, which held only markers, are gone. The old campaign's
   `optatmo/pipelines` logs (1,293 files, 23 MB) moved to
   `optatmo/psf_vs_cwfs/20260910_famcwfs_prod/pipeline_logs/`. `/review` now flags a
   topic-level `code/`, `notebooks/` or `output/` directory and a `sys.path` insert reaching
   topic-level or another study's code (backlog R1); on the repo it finds none, and it does
   find the three reaches in the `bounce_tables` test when run on that file (tests are not
   scanned). Checks: pytest 657 passed, 1 skipped, before the rule; `rubinwork/studies`
   tests 58 passed with it.

## Decisions

- `aos/docs/studies/miw.md` stays where it is: twelve files link to it, and topic `docs/`
  are allowed.
- The moved modules keep their names (`rubinwork.psf_maps_lib`, not a rename), so a grep
  for the old name still finds them.
- `rubinwork.bounce.analysis._aos_fwhm()` stays as a function returning
  `rubinwork.aos_fwhm`; four callers outside `rubinwork` use it.
- Dated notes, handoffs, status docs and study Log entries keep the old paths; they record
  what was true then.
- `guider/code/` is not one study: its QA runners went to `nightly_qa`, `guider_utils.py`
  to `roi_quality`, and the adjacent-CCD moments became a product. The two one-off checks
  (`check_rotator_field.py`, `test_galsim_centroid_convention.py`) went to `nightly_qa`
  (Aaron).

## Tried and rejected

- The thermal_focus analysis reading only the newest `tables` run: a stage rerun alone
  (`--only-truss-all`) makes a run holding one table, which would then hide the rest.
  Hence `latest_run(holding=)`, which keeps the old folder's mix of build dates.
- `check_against_fit.py` reading the newest thermal_focus `tables` run: a study reading
  another study's output. The value_added route gives the same sample.
- `MASK_PARAMS_V1000` defined in `fit_giant_donut`: importing that module puts the blitz
  checkout first on `sys.path` for the whole process, which made
  `rubinwork/tests/test_frames.py::test_instrument_uses_obscuration_file` fail when a test
  imported it first. The constant is in the package `__init__.py`.

- Building `guider_adjacent_moments` from `run_snake.sh` by calling the builder directly:
  a `run_snake.sh ... -n` dry run would then run the Butler build. A one-rule Snakefile
  keeps `-n` a dry run and skips a built night.

- A clean-worktree check with `PYTHONPATH=<worktree>` alone drops the stack's own
  `PYTHONPATH` (EUPS sets it), so `lsst.ts.intrinsic` and `lsst.obs` vanish. Prepend:
  `PYTHONPATH=<worktree>:$PYTHONPATH`.
