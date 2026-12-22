# Layout cleanup: what is left of the old topic layout

> **Status:** steps 1 and 2 done 2026-12-22; paused before step 3 (Aaron) · **Last updated:** 2026-12-22 · **Kind:** plan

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
3. **Guider pipeline.** `guider/code/` (14 files) runs from `guider/Snakefile` and belongs
   to the `guider/nightly_qa` study: move it to `guider/nightly_qa/code/` and set the
   Snakefile's `CODE`. The Snakefile, `run_snake.sh` and `snake_config.yaml` stay at the
   guider root, so the batch commands in `CLAUDE.md` are unchanged. `guider_utils.py` is
   also used by the `roi_quality` notebook. `extract_adjacent_psf_moments.py` is named in
   the `guider_moments` tests. Check: a Snakemake dry run, then one night (Butler read,
   ask first).
4. **Loose code into studies** (Aaron to choose each home):
   - `smatrix/code/build_full_modes.py`, `smatrix/code/zemax_build/` (8 files) to
     `smatrix/full_modes`;
   - `blocks/ImageCount.ipynb`, `blocks/locate_test_blocks.ipynb`,
     `blocks/querying_efd_consdb.ipynb`, `blocks/code/find_long_exposures.py`;
   - `guider/guider_centroid_check.ipynb`, `guider/guider_star_detection_demo.ipynb`;
   - `value_added/notebooks/` (3 notebooks);
   - `wfs/notebooks/cwfs_blur/cwfs_visit_blur_v1.ipynb` (likely
     `aos/cwfs_blur_intra_extra`), `wfs/notebooks/wfs_donut_selection_stages.ipynb`;
   - `optics/code/batoid_single_ray.py` and its PDF.
5. **Code that names the old output trees:**
   - `thermal_focus/thermal_focus/code/run_thermal_focus.py` and
     `run_thermal_focus_analysis.py` default to `thermal_focus/output`, not a `study_run`
     directory;
   - `rubinwork/giant_donuts/fit_giant_donut.py` (and `gen_mask_params.py`, and the
     `aos/intra_extra` notebook `giant_donut_radial_profiles.ipynb`) read
     `wfs/output/giant_donuts/maskParams_v1000.yaml`; commit the yaml beside the library;
   - `rubinwork/products/cwfs_science/builders/export_visit_blur.py` writes
     `wfs/output/cwfs_blur/`;
   - `rubinwork/common/scripts/package_versions.py` usage text names
     `value_added/output/`;
   - value_added: `builders/run_build.sh` writes shards to `value_added/output/shards`
     (339 MB, in use), and `default_db_path` falls back to the old-tree DB. Do this with
     phase 8 Tier 2 item 6, after the iq-plots session's value_added work lands.
6. **Old untracked output, about 170 MB:** thermal_focus 54 MB (last written 2026-10-08),
   psf 40 MB (2026-07-09), wfs 35 MB (2026-12-03), common 26 MB, blocks 13 MB, nightlyiq
   1.5 MB, smatrix 1 MB; and `optatmo/output`, a symlink into the old data tree. Move each
   into its study's output or an archive directory under the data root. Moves, not
   deletions; ask first.
7. **Deletions, run by Aaron:** the tracked `.gitkeep` files in old `code/` and `output/`
   directories (22 before step 2); the 14 topic `__init__.py` package markers, which no
   tracked `.py` imports (`olr`'s can shadow `olr/olr_pipeline/code/olr.py` if the repo
   root comes first on `sys.path`); the empty old directories; the superseded pointer
   `aos/docs/studies.md`. Then teach the `/review` scan to flag `<topic>/code`,
   `<topic>/notebooks`, `<topic>/output` and `sys.path` inserts of topic code (backlog R1).

## Decisions

- `aos/docs/studies/miw.md` stays where it is: twelve files link to it, and topic `docs/`
  are allowed.
- The moved modules keep their names (`rubinwork.psf_maps_lib`, not a rename), so a grep
  for the old name still finds them.
- `rubinwork.bounce.analysis._aos_fwhm()` stays as a function returning
  `rubinwork.aos_fwhm`; four callers outside `rubinwork` use it.
- Dated notes, handoffs, status docs and study Log entries keep the old paths; they record
  what was true then.

## Tried and rejected

- A clean-worktree check with `PYTHONPATH=<worktree>` alone drops the stack's own
  `PYTHONPATH` (EUPS sets it), so `lsst.ts.intrinsic` and `lsst.obs` vanish. Prepend:
  `PYTHONPATH=<worktree>:$PYTHONPATH`.
