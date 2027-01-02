# rubin-work organization plan: products, libraries and studies

> **Status:** current; phases 0-7 done; phase 8 Tiers 1 and 2 done, Tier 3 goes with study work · **Last updated:** 2027-01-01 · **Kind:** working state (plan)

The plan for reorganizing `rubin-work` around **products** (data that other work reads),
**libraries** (code that other work imports) and **studies** (work that asks a question,
mostly by making plots from products). It records the decisions Aaron made on 2026-10-07
to 2026-10-09, the target layout of the repository and of the data on S3DF (SLAC Shared
Scientific Data Facility), and the migration order. It replaces
`reorg_review_plan_2026-09.md`, `step1_structure_decisions.md` and `notes/status/todo.md`,
which remain readable at tag `pre-products-reorg-2026-10-09`:

```bash
git show pre-products-reorg-2026-10-09:notes/status/reorg_review_plan_2026-09.md
```

## Contents

1. [Decisions](#1-decisions)
2. [Concepts and rules](#2-concepts-and-rules)
3. [Target layout](#3-target-layout)
4. [Products](#4-products)
5. [Versions, manifests and the catalog](#5-versions-manifests-and-the-catalog)
6. [The value-added database](#6-the-value-added-database)
7. [Studies and the logbook skills](#7-studies-and-the-logbook-skills)
8. [Migration phases](#8-migration-phases)
9. [Output mapping, first draft](#9-output-mapping-first-draft)
10. [Carried-over open items](#10-carried-over-open-items)
11. [Open questions](#11-open-questions)
12. [Autonomy contract](#12-autonomy-contract)

## 1. Decisions

| decision | outcome |
|---|---|
| unit of work | the study, below a topic; a topic is a folder of studies |
| products | 9: value-added database, FAM tables, CWFS tables, MIW and sidecar, coadds, guider moments, HSM moments, DOF LUT, bounce tables |
| libraries | `common`, `aos_state` (includes the v-modes), `smatrix` (`compute_smatrix`, `normalization_weights`, `regularized_inversion`), `open_loop` |
| package | one installable package `rubinwork/` at the repo root, `pip install -e .`, holding all libraries and all product code |
| data root | `/sdf/group/rubin/u/roodman/LSST/rubin-work/` with `products/` and `studies/`; not in git |
| laptop data | syncs chosen parts of `studies/` only, never `products/` |
| version naming | `<product>/<variant>/<build>`; variant = named configuration; build = date `YYYYMMDD` |
| derived products | variant name prefixed by the short code of its main upstream variant, e.g. `d12-A_50_34_i_5rot` |
| incremental products | value-added database and guider moments: `v<schema>`, provenance per night |
| official MIW | Guillem's `ts_intrinsic_wavefront` calibrations registered in the catalog as external variants |
| MIW sidecar | anything the official MIW needs stays in `ts_intrinsic_wavefront` and its sidecar, which cannot depend on the private database; per-donut data stays in parquet |
| old output | left untouched during the reorg and kept as the "before" for comparing rebuilds; Aaron zips it for temporary backup afterwards |
| populating the new tree | **revised 2026-10-10: rebuild, do not copy.** Code moves for all products first (mechanical, checked by small reference builds); then the intended fixes; then every product is rebuilt fresh into the new tree and compared with the old one. No existing build is copied or registered |
| obsolete builds | never rebuilt or registered ("virtual archive"): they stay only in the old tree. Includes FAM `danish_1_0`, `danish_1_1_1`, `danish_1_2_0_wep17_7_0_2025` |
| package name | `rubinwork`: personal use only; anything Rubin adopts officially moves to a `ts_*` package |
| HSM moments | product deferred until its study restarts |
| code review | after the reorg; a reference-run check guards each move |

Acronyms: Full Array Mode (FAM), Corner Wavefront Sensor (CWFS), Measured Intrinsic
Wavefront (MIW), Degree Of Freedom (DOF), Look-Up Table (LUT), Engineering Facility
Database (EFD), Consolidated Database (ConsDB), Double Zernike (DZ), Higher-order Shape
Moments as computed by galsim (HSM).

## 2. Concepts and rules

- **Product**: code that writes data other work reads. It has variants, builds and a
  manifest, and is read only through the catalog.
- **Library**: code that other work imports. It writes no data of its own.
- **Study**: answers a question, usually by plotting product data. It ends with an answer
  and a status, and nothing imports it.

Dependency rules, enforced by `/review`:

1. Studies may import libraries and read products. Products may import libraries.
2. Libraries never import products. Nothing imports a study.
3. A study never reads another study's output. If two studies need the same data, it
   becomes a product (or a small one: see the DOF LUT and bounce tables).
4. Code finds product data only through `rubinwork.products.catalog`, never by building a
   path.
5. A product build directory is never edited after it completes. A rerun makes a new
   build.

Wrong-way imports found on 2026-10-08, to remove during migration:

| importer | imports from | fix |
|---|---|---|
| `aos/code/psf_maps_lib.py` | `run_wfs_mimic._wedge_medians` (CWFS study) | move `_wedge_medians` into a library |
| ~~`smatrix/code/regularized_inversion/`~~ | ~~`aos/code/bounce/` (4 imports)~~ | **done 2026-10-12** (`884fb18`): the reduction is the library `rubinwork.bounce` and the tables are the `bounce_tables` product |
| `aos/code/closed_loop/`, `aos/code/psf/` | `aos/code/cwfs/` | shared code into a library |
| `optatmo` | reads `wfs_corner_compare.parquet` (CWFS study output) | promote to a small product or recompute |
| `blocks` | reads `t<N>_closedloop_aos_*.parquet` from `aos` | same |

## 3. Target layout

### Git repository

```
rubin-work/
  pyproject.toml
  CLAUDE.md  README.md
  STUDIES.md                    generated: every study, status, answer, products used
  PRODUCTS.md                   generated: every product, variants, latest build, size
  .claude/skills/               start-study, wrap, review, plus the style skills
  data@                         gitignored symlink to the data root
  rubinwork/
    common/                     library (today's common/)
    aos_state/  smatrix/  open_loop/          libraries
    products/
      catalog.py                load() / path() / register(); reads manifests
      manifest.py               writes manifest.json for a build
      fam_tables/
        __init__.py             load(variant, build="current")
        build_*.py  Snakefile   python -m rubinwork.products.fam_tables.build
        variants.yaml           short variant name -> full configuration
        tests/  README.md       schema and version history
      cwfs_tables/  miw/  coadds/  value_added/
      guider_moments/  hsm_moments/  dof_lut/  bounce_tables/
  aos/                          topic: studies only; README.md is a generated index
    coadd_vs_miw/
      study.md                  front matter, question, current answer, dated log
      code/  notebooks/
      figures/                  a few committed PNGs cited by the log
      output@                   gitignored symlink to studies/aos/coadd_vs_miw
    ...
  guider/  thermal_focus/  wfs/  optics/ ...      topics, studies only
  notes/                        outward-facing drafts (Slack posts, tech notes)
```

Imports become `from rubinwork.common import utils` and
`from rubinwork.products.fam_tables import load`. The `sys.path.insert` idiom and the
`parents[N]` rule in `CLAUDE.md` go away.

### Data root on S3DF

```
/sdf/group/rubin/u/roodman/LSST/rubin-work/
  products/
    fam_tables/danish_1_2/
      current@ -> 20261005
      20261005/  manifest.json  donuts.parquet  visits.parquet  fits.parquet  _work/
    miw/d12-A_50_34_i_5rot/20261007/   intrinsic_grid, intrinsic_split_*, zk_intrinsic
    miw/official-<release tag>/        manifest only, pointing at the official output
    value_added/v1/  live/  snapshots/<YYYYMMDD>/  current@  _work/
    guider_moments/v6/nights/<YYYYMMDD>/
    ...
  studies/<topic>/<study>/<YYYYMMDD>_<label>/   PDFs, PNGs, run.json, study-only scratch
```

This is a new tree, separate from today's `.../LSST/notebooks/rubin-work/<topic>/output/`
so the two layouts never mix.

## 4. Products

| product | kind | code today | output today | first variants |
|---|---|---|---|---|
| `value_added` | incremental | `value_added/code/` | `value_added/output/aos_efd.duckdb` (2.80 GB) + shards | `v1` |
| `fam_tables` | snapshot | `aos/code/fam_processing/`, Snakefile rules `mktable`, `fit`, `combine_*`, `attach_telemetry` | `aos/output/<param_set dir>/` | today's `param_sets.yaml` `dir_name`s: `danish_1_0`, `danish_1_2`, `danish_1_3_test`, `danish_1_3_v1000`, ... |
| `cwfs_tables` | snapshot | `aos/code/cwfs/run_wfs_mktable.py`, rule `wfs_mktable` | `.../wfs/<wep version>/` under each param_set | per param_set and CWFS collection |
| `miw` | snapshot + external | `aos/code/miw/`, rules `build_intrinsic`, `intrinsic_split`, `intrinsic_sidecar`; `ts_intrinsic_wavefront` | `aos/output/miw/<param_set>_<mi_name>/` | `mi_config.yaml` entries, prefixed: `d12-A_50_34_i_5rot`, `d13v1000-A_50_50_i_rbr`, ... |
| `coadds` | snapshot | `rubinwork/products/coadds/` (moved in 3a; the study stays in `aos/code/coadd/`) | `aos/output/coadd/<P>/50_34*/` | `d12-A_50_34_i_5rot`, `d12-A_50_34_i_5rot_v2` — named for the MIW upstream, not `50_34` |
| `guider_moments` | incremental | `rubinwork/products/guider_moments/` (moved in 3a; the study rules stay in `guider/Snakefile`) | per-night `<seq>_moments`, `_stars`, `_metrics` parquet (4,763 files each) | `v6` (the `guiderMoments` schema version) |
| `hsm_moments` | deferred | the estimator became the library `rubinwork.hsm_moments` in 3a; the product is not started | none yet | defined when the study restarts |
| `dof_lut` | snapshot | `aos/code/lut/` | `lut`, `lut_dz`, `lut_by_rotbin` parquet | per MIW variant |
| `bounce_tables` | snapshot | `aos/code/bounce/` (table-writing part) | `bounce_fwhm_metric`, `bounce_dof_stats` parquet | per MIW variant |

Snapshot products are built whole; incremental products grow night by night. External
products are written elsewhere and only registered.

## 5. Versions, manifests and the catalog

**Variant.** A named configuration, defined in the product's `variants.yaml`. Lowercase,
at most 32 characters, never reused for a different configuration. Changing the
configuration (collections, programs, rotator bins, correction scheme) makes a new variant.
(Raised from 24 on 2026-10-10: two `miw` variants are 27 —
`d13v1000-A_50_34_i_rbr_5rot` and `d13v1000-A_50_50_i_rbr_5rot` — and they have to
round-trip to their `mi_config.yaml` `dir_name`, so shortening them would break the
mapping.)

**Build.** One run of a variant, named by date (`20261007`, then `20261007b` for a second
run that day). A code change that alters results, run on the same configuration, makes a
new build; the two manifests show why the numbers differ. `current@` names the default
build.

**Derived products** prefix the variant with the short code of their main upstream variant
(`d12` for FAM `danish_1_2`). Every other input is named only in the manifest. This
replaces the 59-character joined `<param_set>_<mi_name>` directory names.

**Incremental products** carry a schema version, `v<N>`, instead of dated builds. Each
night's provenance is recorded per night. An incompatible schema change (a column renamed,
removed or redefined) starts `v<N+1>`; added columns, added variants and appended nights do
not.

**`manifest.json`**, written by `rubinwork.products.manifest` at the end of every build:

```json
{
  "product": "miw", "variant": "d12-A_50_34_i_5rot", "build": "20261007",
  "status": "complete", "created": "2026-10-07T14:02:11",
  "git_commit": "6377e5b", "git_dirty": false,
  "config": {"...": "the full variants.yaml entry, expanded"},
  "inputs": {"fam_tables": "danish_1_2@20261005"},
  "files": {"intrinsic_grid.parquet": {"rows": 1234, "bytes": 5678}}
}
```

**The catalog.** `rubinwork.products.catalog` reads the manifests:

- `load(product, variant, build="current")` returns the data (DataFrame, DuckDB connection
  or path, by product).
- `path(product, variant, build="current")` returns the build directory.
- `list()` lists everything; `PRODUCTS.md` is generated from it.
- The data root comes from one environment variable, `RUBINWORK_DATA`, defaulting to the
  S3DF path, so the same code runs on the laptop, the RSP (Rubin Science Platform) and
  batch nodes.
- External variants (`miw/official-<tag>`, Butler collections) are manifests with a
  `location` field and no files.
- Later, `load()` can return DuckDB views over the parquet files, so one connection
  reaches every product without copying. Not needed for the first version.

**Study runs.** Every study run writes `run.json` into its dated directory: git commit,
the product builds it read, and the command or notebook. `/wrap` copies the builds into
the study's `uses:` front matter.

## 6. The value-added database

An incremental product. Its builders already run per night, append with `--resume`,
record fetches in `fetch_log`, and keep variants as rows (`state_variant`, `fam_variant`).
That design stays.

```
products/value_added/v1/
  live/aos_efd.duckdb          only the builders and the nightly job write here
  snapshots/<YYYYMMDD>/aos_efd.duckdb
  current@ -> snapshots/<latest>
  _work/shards/
```

- DuckDB's file lock excludes readers while a writer is open (`value_added/code/run_build.sh`).
  So after each update the job copies `live` to a dated snapshot and moves `current`;
  studies and notebooks open `current` read-only.
- Retention: the last 7 nightly snapshots plus one per month, about 50 GB at 2.8 GB per
  snapshot. Pruning is listed for Aaron to approve, never automatic.
- Provenance: add the code git commit and build time to `fetch_log`.
- Registry rows (`state_variant.intrinsic_ref`, `fam_variant.param_set`,
  `fam_variant.fits_path`) refer to catalog names such as `miw:d12-A_50_34_i_5rot@20261007`
  instead of absolute paths and full `param_set` names. This removes the silent join
  breakage on renames that `value_added/docs/schema.md` warns about.
- An occasional full rebuild is built in `_work/`, compared with `live`, then swapped in.
  It is a new snapshot, not a new schema version, unless the schema changed.
- Nightly job, once observing resumes: process the previous `day_obs` with `--resume`,
  then redo the 2–3 nights before it to catch late ConsDB and quicklook data. The state
  builder can run under Slurm `scrontab`. The telemetry builder today reaches the EFD only
  from interactive nodes (`slacrd`, `sdfiana*`). Aaron has been told the EFD can be reached
  from batch nodes after some setup; if so, both builders run under `scrontab`. Otherwise
  the telemetry builder needs a scheduled job on an interactive node. To be checked.

## 7. Studies and the logbook skills

A study is a directory `<topic>/<study>/`. Small studies can be `study.md` plus one
notebook.

`study.md` front matter:

```yaml
---
study: coadd_vs_miw
topic: aos
status: active            # active | parked | done | dropped
question: Why do per-block FAM coadds disagree with the pooled MIW?
answer: Retrieval bias in the Danish fit redistributes power among radial orders.
uses:
  fam_tables: danish_1_2@20261005
  miw: d12-A_50_34_i_5rot@20261007
started: 2026-08-02
---
```

Then the sections **Question**, **Current answer** (kept true, with numbers and units),
and **Log** (dated entries, newest first: what was done, results with units, links to
`figures/` and to dated run directories, git commit). Handoffs become log entries. Longer
derivations sit beside `study.md` as their own `.md` files.

Skills:

| skill | does |
|---|---|
| `/start-study` | takes a short description; proposes topic, name and products used; on confirmation creates the directory, `study.md`, the `output@` symlink and the data directory, and adds it to `STUDIES.md`. Also handles "this is a product change" by pointing at the product's `variants.yaml`. Replaces `rubin-new-study` |
| `/wrap [study]` | from git log since the last entry plus new runs: appends a dated log entry, updates the answer, status and `uses:`, copies the key PNGs the Log cites to `figures/` (up to 10; ask before more), commits. On an old study the first run rebuilds a starting entry from history and existing docs |
| `/review [topic]` | regenerates `STUDIES.md` and `PRODUCTS.md`; flags active studies untouched for more than 14 days, done studies without a conclusion, code not covered by any study, rule violations from section 2, studies pinned to superseded builds |

`rubin-output-layout` is replaced by sections 3 and 5; `rubin-notebooks` and
`rubin-doc-style` are updated for the study layout.

## 8. Migration phases

Each phase ends with a commit and a push. A topic being migrated is frozen for other
sessions until its phase is pushed (see `notes/status/parallel_claude_sessions.md`).

**Phase 0 — done 2026-10-09.** Tag `pre-products-reorg-2026-10-09`; old plan docs removed.

**Phase 1 — package skeleton and libraries. Done 2026-10-09**, commits `c932808`,
`ee89a96`, `30502ae`, `547fc63`, `2918a2b`, `cee055e`.

1. `pyproject.toml` — `rubinwork`, setuptools, `requires-python = ">=3.11"`, no
   dependencies (everything comes from the stack environment). `packages.find` includes
   only `rubinwork*` and excludes its `tests`, so the topic directories that carry an
   `__init__.py` (`aos/`) do not install. (`c932808`)
2. `common/` moved to `rubinwork/common/` (`ee89a96`); `aos_state`, `open_loop` and three
   `smatrix` modules moved into `rubinwork/` (`30502ae`). Shims at every old path.
3. `rubinwork/products/catalog.py` and `manifest.py`, 26 tests passing against a pytest
   `tmp_path` data root. (`547fc63`)
4. Data root created: `/sdf/group/rubin/u/roodman/LSST/rubin-work/{products,studies}`,
   both empty; `catalog.list_products()` reads them and returns `[]`.
5. Installed with `pip install --user -e .` in the stack environment (`w_2026_39`, Python
   3.13.15). `import rubinwork, rubinwork.common, rubinwork.products.catalog` verified in
   **three of the four** environments: the USDF terminal, an RSP notebook cell, and a
   Slurm batch node (`rubinwork/common/scripts/check_batch_import.sl`, commit `2918a2b`,
   job 40395908 on `sdfmilan257`, `RESULT: pass`, which also checked the `common` and
   `aos_state` shims there). Laptop: done, `/opt/local/bin/pip3 install --user -e .` into
   MacPorts Python 3.13; the imports pass from outside the repo and both shims give the
   same module objects. The laptop has no `pytest` or `rg`, so the catalog tests and the
   import smoke test run on S3DF only.

**Which `smatrix/code` modules are libraries.** The three that code outside the smatrix
study imports, and that are import-safe (constants and functions, work behind
`__main__`):

| module | imported by |
|---|---|
| `compute_smatrix.py` | `aos/miw_origin/code/camera_gravity.py`, `aos/miw_origin/code/thermal_sensitivity.py`, three smatrix plot scripts (for `CONFIG_TAG`) |
| `normalization_weights.py` | `regularized_inversion.py`, `make_normalization.py`, `full_normalization.py`, `validate_normalization.py`, `vmode/plot_vmode_dof_matrix.py` |
| `regularized_inversion.py` | `value_added/code/build_optical_state.py` (and its test), `aos/code/test_open_loop.py`, `aos/bounce/code/bounce_lib.py`, `aos/code/miw/{check_dof_ranges,test_rbr_against_prototype}.py` |

Everything else in `smatrix/code/` is a study script and stayed: the `plot_*` and
`mode_gallery*` scripts, `compare_ofc.py`, `detailed_comparison.py`,
`demo_field_order.py`, `full_mode_analysis.py`, `miw_ocs_analysis.py`,
`pupil_zernike_study.py`, `thermal_sensitivity.py`, `thermal_study.py`,
`build_full_modes.py`, `validate_normalization.py`, and the `vmode/` and
`regularized_inversion/` subdirectories.

The **v-modes library named in section 3 does not exist in `smatrix/code`**:
`smatrix/code/vmode/` is a study (two analysis scripts, `docs/studies/vmode.md`), and the
v-mode code other topics actually import is `aos_state`, already moved. `optatmo` imports
`vmode_fit`, which is in `optatmo/code/`. Nothing extra to move.
`make_normalization.py` and `full_normalization.py` *write* `normalization_all.npz`, so
they are product builders for a later phase, not libraries.

**How the shims work.** `common/__init__.py` imports `rubinwork.common`, copies its
`__path__`, and registers each submodule in `sys.modules` under the old `common.*` name,
so `common.utils is rubinwork.common.utils`. The five bare-name libraries
(`aos/code/aos_state.py`, `aos/code/open_loop.py`, and three in `smatrix/code/`) are
module files that bind the real module's namespace and then set
`sys.modules[__name__] = _real`, since every caller imports them by bare name after a
`sys.path.insert`. No shim holds a copy of anything.

**Regression smoke test** (`rubinwork/common/scripts/import_smoke_test.py`, committed in
`c932808`): imports every repo module that touches a moved library, one per subprocess, in
script mode. Before: 72 modules, 69 ok. After: 64 modules, 64 ok. **No module's import
regressed.** Accounting for the renames, two outcomes changed, both improvements:
`aos/code/bounce/{bounce_lib,run_bounce}.py` went from timeout to ok (warm caches, not the
move). The 8 modules that dropped out of the match set are the moved files themselves,
whose imports became intra-package; each was verified to import directly.

**Fixed in passing, not planned.** `rubinwork/common/psf_moments_consdb.py` imported
`common.telemetry_clients` by absolute name, which failed before the move too
(`ModuleNotFoundError`); it is a relative import now and the module imports.
`rubinwork/common/FocalPlaneInterpolator.py` still fails on `numpy.lib.index_tricks`,
removed in numpy 2 — a pre-existing break, untouched, and the shim propagates it
unchanged.

**Tried and rejected.**
- *Making the shim a one-line `from rubinwork.common import *`.* It does not give module
  identity: `common.utils` would be a different object from `rubinwork.common.utils`, so
  monkeypatching or module-level state would silently split. The `sys.modules`
  registration is what keeps them the same object.
- *Keeping the `sys.path.insert` + `parents[1]` hack inside the moved `common` modules.*
  `parents[1]` is one level too shallow after the move. The three intra-package sibling
  imports (`consdb_efd`, `dof_telemetry`, `visit_telemetry`) became relative instead,
  which is correct inside an installed package and removes the hack.
- *Letting `packages.find` default.* It picks up `aos/`, which has an `__init__.py`, and
  would install a topic directory as a package. `include = ["rubinwork*"]` is required,
  not cosmetic.
- *Naming the catalog listing function `list`.* Section 5 calls it `list()`; it is
  defined as `list_products` and aliased, so the builtin is not shadowed for callers of
  the module's other functions.

**Left open.**
- `smatrix/code/regularized_inversion/` is a namespace package (no `__init__.py`) sitting
  next to `regularized_inversion.py`. The `.py` wins, so imports resolve to the module —
  but that was already true before the move and is worth removing in phase 5 when the
  study directories are reshaped.
- `common/notebook_template.ipynb` and `common/output/` stayed at the old path, since
  `CLAUDE.md` and the output-layout convention point at them. They move in phase 5.

**Phase 2 — pilot product: `fam_tables`, end to end. Done 2026-10-10**, commits `58a6606`,
`b355446`, `d3f44a5`, `cbe3b12`, `c757462`, `29dbebc`, `ed3417f`, `26dd61c`, `7137ea3`,
`06039ab`, `0781229`, `f33b0ab`, `2b50ed0`, `04a8871`. State in
`notes/status/phase2_fam_tables_handoff.md`.
1. **Done.** Two reference runs before the move, one per builder: `danish_1_2`, chunk
   `20251116_20251130`, 6 nights (Snakemake path), and `danish_1_3_v1000`,
   `day_obs=20260428` (blitz path). Both built with the unmoved code.
2. **Done.** The four builders moved into `rubinwork/products/fam_tables/builders/` with
   shims at the old paths, and the six build rules into the product's own `Snakefile`.
   `variants.yaml` carries both the FAM and the WFS/CWFS halves — the FAM/CWFS triplet
   link is one fact and needs one home — and `aos/param_sets.yaml` is a **generated**
   file. It cannot be deleted, even in phase 5: the external
   `intrinsics_lib.load_param_sets()` reads it by name from the cwd, which is also why the
   product's `mktable` rule runs with `aos/` as its cwd. `snakemake -n` in `aos/` went
   212 → 199 jobs, the drop being exactly the four moved rules' 13 pending jobs.
3. **Done, exact match.** Both references reproduced with the moved code and compared at
   zero tolerance: **0 differing columns** of 48/600/653 (Snakemake path) and 66/23/448
   (blitz path). `mktable` was deliberately **not** rerun (it stays in
   `ts_intrinsic_wavefront`, and its EFD thermal loop is 47 of the reference's 53 min), so
   the known `rotator_angle` non-reproducibility could not surface — a future comparison
   that does rerun it will see up to 0.188 deg of camera rotator angle differ on the 19
   visits where ConsDB `physical_rotator_angle` is NULL.
4. **Dropped 2026-10-10** (revised route): existing builds are not copied or registered;
   every product is rebuilt fresh in phase 3c.
5. **Done.** Both FAM builders write `manifest.json` (`status: complete`, expanded config
   with per-chunk collections) as their last step, through the shared
   `fam_tables/write_manifest.py`; the catalog skips builds without a complete manifest;
   `current` moves only through `python -m rubinwork.products.catalog set-current`, never
   as a side effect of a build. Both references rerun with the final code and still match
   at zero tolerance: **0 differing columns** on all three tables of both paths. Studies
   switch to `load()` in phase 5, once rebuilt products exist.

**Phase 3 — the other products: move, fix, rebuild.** Revised 2026-10-10 from "copy and
register" to three passes over all products. State in
`notes/status/phase3_products_handoff.md`, which holds the measured 3c feasibility numbers.

*3a. Move the code, mechanically.* In dependency order: `cwfs_tables` (**done**); `miw`
(**done**, plus the official-MIW registrations, which are manifests only); `coadds`
(**done**); `dof_lut` (**done**) and `bounce_tables` (**done**); `value_added` (**done**,
code only; the `v1/live` + snapshots layout comes with the rebuild); `guider_moments`
(**done**). **3a is COMPLETE.** Imports and paths only, no change in results. Each product is
checked by a small reference build made with the unmoved code and reproduced with the
moved code at zero tolerance, plus `snakemake -n` job-list identity and the import smoke
test. Every builder writes its manifest. Split the shared `aos/Snakefile` as each
product's rules leave it; what remains are study rules, which move with their studies in
phase 5. `hsm_moments` stays deferred.

**`cwfs_tables` done 2026-10-10**, commits `71a345f` (reference build) and `b880f2d` (the
move). `run_wfs_mktable.py` and the `wfs_mktable` rule moved; the other five
`aos/code/cwfs/` scripts are the CWFS-vs-FAM study and stayed, as did
`wfs_intrinsic_sidecar`, which is a `miw` rule. `cwfs_tables/variants.yaml` now owns the
FAM/CWFS triplet link with five registered variants plus one provenance-only entry;
`gen_param_sets.py` merges it with `fam_tables/variants.yaml` and `aos/param_sets.yaml` is
**byte-identical** (md5 `0f72da651cf9319cc283754c614051fd`). The reference reproduced
exactly: 0 differing columns of 20 in `donuts.parquet` and of 8 in `visits.parquet`, at
zero tolerance. `snakemake -n` in `aos/` went 199 -> 189 jobs; 5 of the 10 are the moved
rule and the other 5 are the never-built `refitWcs_2025` variant's study jobs, which lost
their producer — see the phase 3 handoff, which records the `wfs_variants()` filter that
fixes it and warns that `miw` and `coadds` should expect the same. Two items deferred to
3b: folding `d12-refitWcs_2025` into `d12-refitWcs`, and retiring `danish_1_0` whole.

**`miw` done 2026-10-10**, commits `d81cc3d` (reference build) and `b9756aa` (the move).
Five rules moved — `build_intrinsic`, `intrinsic_split`, `intrinsic_sidecar`,
`wfs_intrinsic_sidecar` and `refit_mi`, the last because its `fits.parquet` is a function
of the MIW variant alone while `fam_tables` owns the plain `fit`. No builder code moved:
the runners are external, in `ts_intrinsic_wavefront/bin/`. `miw/variants.yaml` owns the
twelve measured-intrinsic configurations and **generates `aos/mi_config.yaml`**, whose body
is byte-identical, because the external package opens `Path('mi_config.yaml')` relative to
the working directory and ten things read it that way. The configuration is held as
**literal text blocks** rather than parsed data: `safe_dump` discards the comments inside
entries and a `ruamel` round-trip through a reshaped structure moves them, so
concatenating text makes identity true by construction. `aos/code/miw_io.py` became the
product reader and `aos/code/miw_corner_intrinsic.py` the `rubinwork.miw_corner` library,
with shims at both old paths; `decomp_path` was **broken** before the move (it joined the
two long keys as a layout the tree lost when `dir_name` arrived) and is fixed. The official
MIW and the staged in-repo copy are three **external** variants — manifests with a
`location` and no files. The reference reproduced exactly: **0 differing columns across 12
tables** at zero tolerance. `snakemake -n` in `aos/` went 189 -> 37 jobs; 77 are the moved
rules and the other 75 are nine incomplete MIW builds and `tarts`'s missing corner sidecar
losing their study jobs, every one enumerated in the phase 3 handoff.

**The `aos/` study rules were bridged to the catalog 2026-10-10**, commit `fec3741`, before
`coadds` and out of the step order above, because the three moves had left those rules
reading product data only from the old tree — so a product rebuilt into the new tree stayed
invisible to them until phase 5, and nine of the twelve MIW variants, having no complete
old-tree build, had simply lost every study job. One resolver now serves every study-rule
input and every `--tables-dir` / `--miw-dir` / `--wfs-dir` argument: old-tree path if its
required files are there, else the catalog's `current` build of the matching variant, else
the old-tree path so the existing gates skip and report it as before. Which source each
variant resolved to is printed at DAG time. No study output path changes, and `snakemake
-n` still plans exactly 37 jobs; with a staged complete `miw` build of
`d13v1000-A_50_34_i_5rot` in a scratch data root it plans 44, that variant's seven study
jobs reappearing.

**`coadds` done 2026-10-10**, commits `3f607ab` (reference build) and `d0e4182` (the move).
`run_coadd_blocks_miw.py` moved to `rubinwork/products/coadds/builders/` with a shim; the
other eight `aos/code/coadd/` scripts are the coadd-against-MIW study and stayed, as did
the `fam_coadd_miw` rule, which renders a plot no code reads back. **The moved script had
no Snakefile rule at all** — it was run only from `aos/run_coadd_blocks_miw.sbatch` — so
this is the first move that changes no `aos/` job count: still **37**. The variants are
`d12-A_50_34_i_5rot` and `d12-A_50_34_i_5rot_v2`, named for the **MIW** upstream rather
than the plan's `d12-50_34` pair, because `50_34` names the `n_dof`/`n_keep` setting rather
than a MIW and would be ambiguous once a second MIW variant gets a coadd; `50_34_v2` has no
build in the old tree (only an `archive/`). `coadds/variants.yaml` owns the
block-selection settings, which previously existed only as argparse defaults plus a
`DEFAULTS` array in the sbatch, and no generated file is needed because nothing external
reads a coadd configuration by a bare relative path. This is the **first product with two
real upstreams**: `write_manifest` records both the `fam_tables` and the `miw` build and
refuses to record only one. The one behaviour change is the same bug class as `miw`'s
`decomp_path`: three study scripts built `output/<long param_set>/coadd_50_34/`, a layout
the tree lost when `dir_name` arrived, so all three resolved nothing on disk; each now
reaches the build through the catalog. The reference reproduced exactly: **0 differing
columns across 2 tables and 0 differing arrays across 2 npz files** at zero tolerance.

**`dof_lut` done 2026-10-11**, commits `d54e5bd` (reference builds, with
`bounce_tables`') and `ed53b39` (the move). `run_build_lut.py` moved to
`rubinwork/products/dof_lut/builders/` with a shim, and `rule build_lut` left
`aos/Snakefile`: **37 → 34 jobs**, −3 for the rule, with the averaged LUT no longer a
`rule all` target. Three variants, matching the three jobs the rule planned. Each entry
names one thing, `miw_variant`, and the reader derives `param_set`, `mi_name` and
`fam_variant` from it through the `miw` product, which already owns that mapping — copying
it would be a second place to edit that could drift from the generated `mi_config.yaml`
silently. **The LUT fits the plain FAM DZ**: it reads a `fam_tables` build and opens no
intrinsic map, so `fam_tables` is the manifest's only upstream and the `miw` entry, which
supplies SVD and selection settings only, sits under `config` rather than `inputs`.
Recorded rather than changed, Aaron's call 2026-10-11; a later switch to the post-MIW DZ
would make `miw` the upstream, which is a variant-definition change. The product rule
declares **5 outputs against the 3 the `aos/` rule declared**, since
`lut_by_rotbin.parquet` and `lut_config.yaml` were written but undeclared. The comparison
is the first to check data **outside** the table rows: the 8 parquet schema-metadata
fields, where a LUT's mode counts and visit count are recorded and nowhere else, and the
11 keys of the frozen `lut_config.yaml`. One pre-existing defect fixed in passing — the
DOF page of `compare_fam_processings.py` built `output/<long param_set>/<mi>/lut/`, the
same dead layout as `miw`'s `decomp_path`, and now resolves old tree then catalog. The
reference reproduced exactly: **0 differing columns across 3 tables, 0 differing fields
across 16 schema-metadata fields and 11 provenance keys** at zero tolerance.

**`bounce_tables` done 2026-10-12**, commits `884fb18` (the shared library) and `3adce0f`
(the split, verification and comparison). The only product that is **split** rather than
moved: `run_bounce.py`'s four tables became the product and its nine PDFs stayed, so
**`rule bounce` survives in `aos/Snakefile`** as the plotting half — the first moved
product whose rule is not removed, and the reason `snakemake -n` in `aos/` is **unchanged
at 34 jobs** rather than the predicted 31. Only the file `rule all` names changed, from
`bounce_kj_stats.parquet` to `bounce_summary.pdf`. The reduction became the library
`rubinwork.bounce` (`legs` plus `analysis.run_analysis`), which both halves call — route
(a), confirmed by Aaron 2026-10-12, because three of the nine pages plot per-visit arrays
no table carries; it costs a second 170 s run of the analysis when both halves are built,
and writing those arrays as a fifth table is the recorded later option.
`aos/bounce/code/bounce_lib.py` keeps the ~20 plotters and re-exports every moved name, so
the four `smatrix/code/regularized_inversion/` imports — the last of the five wrong-way
imports in section 2's table — now reach the library, and `rbr_module()`'s `sys.path`
insert is gone. Four variants keyed on **(`miw_variant`, `fits`)**: `_july` is its own
variant rather than a build, Aaron's call 2026-10-11, because its input is a different fit
table. The manifest's one upstream is **`miw`**, not `fam_tables` — the opposite
assignment from `dof_lut`, since this build reads the MIW build's fit table. Four table
outputs are declared against the 2 of 13 files the `aos/` rule declared, but only **two of
the nine PDFs** are declared by the surviving study rule: seven are conditional on what the
run finds, so declaring them would fail a legitimate run. The reference reproduced exactly:
**0 differing columns across 4 tables** (17, 24, 9 and 11 columns) at zero tolerance, and
all nine PDFs identical in size.

**`value_added` done 2026-10-12**, commits `fb14ab5` (the step-1 plan and the
expected-difference list), `102cef7` (the move) and `21e8bf0` (the verification). The
largest move of the phase — eleven files and about 5,100 lines — and the **first
incremental product**. Nine builders plus `run_build.sh` moved to
`rubinwork/products/value_added/builders/` and `efd_db.py` became the product reader, with
shims at every old path that register the real module under the old name, so the five
bare-name importers and three notebooks work unchanged; module **identity** is asserted in
a fresh interpreter per shim, since in one process a sibling's path bootstrap can load the
same file twice. The one thing the move genuinely broke was the **default database path**:
the reader resolved `parents[1]` of its own file, which was the topic directory and from
the products package is something else entirely, so the anchor became the **repository
root** rather than the hop count being adjusted. `default_db_path` now resolves
`AOS_EFD_DB`, then the old tree, then the catalog — the `aos/Snakefile` precedence — with
`connect()` as the catalog route for after 3c. A **scratch build writes no manifest**:
`is_catalog_build` decides by path, so a reference build or a shard cannot be registered.
`snakemake -n` in `aos/` is **unchanged at 34 jobs** (this product has no rule there, the
first move with no job-count change to explain) and `run_build.sh --dry-run` gives an
identical shard plan in both telemetry and state mode, including the variant-flag
resolution out of `state_variant`. The reference reproduced exactly: **0 unexpected
differing columns across 8 tables and registries**, with only the seven build-time
timestamp columns differing, all on a list committed before the build ran; the merge path
and both shards match too.

Three items were discovered by this move, all the same class as `miw`'s `decomp_path` — a
path built from the long `param_set` key, a layout the tree lost when `dir_name` arrived.
Two are **3b** items, recorded and not fixed: `build_fam_dz.resolve_paths` names a
directory that does not exist (so the registered `fam_variant` cannot be rebuilt as
recorded), and `fam_variant.fits_path` records that same dead path.

The third, **`build_optical_state --intrinsic miw`**, was **fixed on 2026-10-12**
(`6d6553a`) rather than deferred: it was a **regression of this reorganization**, broken by
`b9756aa` making `decomp_path` take the long `(param_set, mi_name)` keys when the builder
passes the joined `dir_name` the registry holds, so restoring it belongs to 3a's
no-change-in-results contract. `decomp_path` now accepts the joined build directory name
too. Verified by rerunning the step-1 MIW reference command as `run_build.sh` issues it:
13 value columns over 1,017 `optical_state` rows match at zero tolerance, only
`computed_at` differing.

**`guider_moments` done 2026-10-12**, commits `b4ca14d` (reference build) and `8b488c9`
(the move, verification and comparison) — the **last product of 3a**, and the second
incremental one. Three builders plus `guiderMoments.py`, which carries `SCHEMA_VERSION`
and so *is* the variant, moved to `rubinwork/products/guider_moments/`; the per-night
layout is `v6/nights/<YYYYMMDD>/` with **one manifest per night**. Two modules became
**libraries** rather than product code, both shared across topics by the section 2 test:
`guiderEdgeRecovery.py` → `rubinwork.guider_edge_recovery` (the builder and two study
runners) and `optatmo/code/moments_hsm.py` → `rubinwork.hsm_moments` (three scripts in two
topics), which also removed a `sys.path.insert(__file__/../../optatmo/code)` relative hop
that the move would have broken silently. `hsm_moments` the **data product stays
deferred**. The three product rules — `discover_night`, `moments`, `combine` — left
`guider/Snakefile`, where the remaining study rules now resolve the product old tree then
catalog. Two consequences no earlier product had: moving a **checkpoint** moved the movie
and rtvplot fan-out, which now reads the product's `exposures.txt` instead of re-querying
the Butler, and `run_snake.sh --day-obs N` became two sequential runs — the product build
from the repository root, then the study rules. `summit_utils` is external, unchanged, and
its commit (`e57e0f4` on `u/aaronroodman/guider-fixes`) is recorded in each night's
manifest. One shared-code change: `catalog.list_products` now descends into a partition
layer, without which an incremental product's nights were invisible to `list()`. The
reference reproduced exactly: **0 differing columns across 3 tables** (169, 52 and 50
columns) at zero tolerance, both text sidecars and `exposures.txt` byte-identical, and all
9 per-exposure files identical.

*3b. Apply the intended fixes*, each as its own commit with its own before/after check on
the reference builds. **Status 2026-10-12: 3b is COMPLETE — all six items done and
committed.** Item 1 is `a6394e7` on the `ts_intrinsic_wavefront` branch
`tickets/rubinwork-rottelpos` (**pushed 2026-10-13**, no PR) plus `5bdd5f8`, `6dc9480`
and `77eb9d6` here; item 5 is `662f91a`. Each item, its measured numbers and the two
findings 3b turned up are in `notes/status/phase3_products_handoff.md`.

Two results 3b produced that this section did not predict:

- **No visit changes MIW rotator bin** — 0 of 169 on the `miw` reference nights and 0 of
  53 on the `danish_1_2` chunk, with the minimum margin to a bin edge 2.631 deg against a
  maximum change of 0.4446 deg of camera rotator angle. But the **per-bin split angle
  theta** does move, by a median 0.3387 deg, because `run_intrinsic_split` sets it to the
  mean `rotator_angle` of each bin's visits. That rotates the camera-fixed maps: CCS RMS
  change 7.8e-5 to 9.2e-4 µm of wavefront (1.9 to 6.1% of each term's own RMS), OCS at
  most 7e-6 µm (0.02%). Expected — O is theta-independent, C lives in the rotating frame.
- **A pre-existing defect: `visits.parquet` row order is not deterministic**, and
  `tweak_dof0..49` and `image_idx` are computed from it, so the stored Tweak is wrong
  whenever the table is not time-ordered. The value-added database is unaffected (it
  builds its spine with `ORDER BY`). Logged as a decision for Aaron, recommended fix one
  sort in `run_attach_telemetry`, **before 3c** so the rebuilt column is right. The one result that departed from this
section's prediction: `rotTelPos` moves **every** FAM visit of the reference chunk by a
median 0.129 deg of camera rotator angle (max 0.456 deg), not the ~19 ConsDB-NULL visits
by up to 0.188 deg — 0 of 53 visits agree with the old column to 1e-5 deg, and the stored
`rotTelPos` is **not wrapped** to (−180, 180]. **Aaron confirmed it 2026-10-12** and the
item list below now records the measured numbers and the reason (rotator tracking during
the exposure). The item list:
- `rotator_angle`: **the donut table's `rotTelPos` metadata first**, ConsDB
  `physical_rotator_angle` as the fallback (Aaron, 2026-10-11: the column must hold the
  angle the CCS → OCS rotation actually used). `rotTelPos` is radians in
  `aggregateAOSVisitTableRaw.meta`, degrees (`Quantity`) in `donutBlitzFamResults.meta`
  `rot_tel_pos`; convert explicitly. Drop the EFD window-mean and `visitInfo` fallbacks;
  if both sources are missing, `rotator_angle` is NaN and the visit is reported. Record
  the source per visit (`rotator_angle_source`). Rename `skyAngle` to `rotTelPos` in
  `intrinsics_lib.py`. In `ts_intrinsic_wavefront`, so `scons` follows. Measured effect,
  **correcting this item's earlier prediction** (Aaron confirmed 2026-10-12): **every**
  FAM visit moves, not only the ConsDB-NULL ones — median 0.129 deg and max 0.456 deg of
  camera rotator angle over the 53 visits of the reference chunk, with 0 of 53 agreeing
  with the old column to 1e-5 deg. The earlier "visits with ConsDB agree to about 1e-5
  deg" came from **one** visit of another night and does not generalize. The sources
  differ because the camera rotator turns during the exposure to keep the sky stationary
  on the focal plane, so each source samples the angle at a different moment: expected
  tracking motion, not a pipeline error. It does not matter downstream because
  `rotator_angle` only selects FAM visits within a degree or two of the nominal angles
  (0, ±15, ±30 deg and similar), so only a visit already at a rotator-bin edge can change
  MIW bin. Using the value the donut code itself used is right, and fetching the angle
  from elsewhere is wasted effort. Blitz visits still move by about 0.30 deg.
  The per-visit **DZ fits do not change**: they run on OCS coordinates the pipeline
  already rotated with `rotTelPos`, so which number the `rotator_angle` column reports
  does not move a fit. Only the column, the new `rotator_angle_source` column, and
  bin-switching visits downstream.
  The value-added database **stays on ConsDB** `physical_rotator_angle` for
  `optical_state.rotator_angle_deg` (Aaron, 2026-10-11): science visits have no donut
  table, so ConsDB is the only per-visit source there. `value_added/docs/schema.md`
  documents the difference: for FAM visits the FAM tables' `rotator_angle` (`rotTelPos`)
  and the database's angle can differ by up to about 0.30 deg (blitz path) or be NULL in
  the database (ConsDB gaps); a study joining the two says which it uses.
- The FAM **telemetry** sidecar — the eight `attach_telemetry` groups in a `fam_tables`
  `visits.parquet`, plus the thermal columns `mktable` writes — shrunk to what studies
  still read from `visits.parquet` (section 10), and `mktable` run with `--no-thermal`
  if the MIW needs only elevation, camera rotator angle and band. Not the `miw`
  `zk_intrinsic` sidecar, which is untouched. Checked against the **`fam_tables`**
  phase 2 reference. This removes the EFD from the FAM build, so it runs in batch.
- The `combine_fits` loss of the `cam_*` sidecar columns.
- `cwfs_tables`: fold `d12-refitWcs_2025` into `d12-refitWcs` as a date-keyed collection
  list, so one variant covers 2025 and 2026 as the FAM `danish_1_2` already does. Needs
  the builder to open a Butler per collection instead of one per variant.
- **The three `value_added` dead long-`param_set` paths**, found by the 3a move
  2026-10-12 and all the same class as `miw`'s `decomp_path`:
  `build_fam_dz.resolve_paths` builds `<aos_output>/<param_set>/fits.parquet`, which has
  named nothing on disk since `dir_name` arrived; `fam_variant.fits_path` records that
  same dead path for the one registered variant; and **`build_optical_state --intrinsic
  miw` raises `KeyError`** because it passes `intrinsic_ref` as `MiwCornerLookup`'s
  `mi_name` while the fixed `decomp_path` wants the long `(param_set, mi_name)` keys. The
  cleanest fix for all three is to resolve the build through the catalog, which
  `decomp_path`'s own docstring now recommends; the registry half of it is already
  scheduled for 3c by section 6's move to catalog names.
- ~~Retire `danish_1_0` whole~~ **Narrowed by Aaron 2026-10-12, and done (`662f91a`):
  only the `d10-wep17_3_0` CWFS entry is retired. The FAM variant `danish_1_0` STAYS** as
  `registered: false`, because the four live references to its long param_set key all
  still resolve and the plan allows `registered: false` where removal would break a
  reader. The `d12-refitWcs_2025` fold landed in the same commit as a date-keyed
  `collections` list, which needed the builder to cache a Butler per collection and
  resolve per visit's `day_obs`.

*3c. Rebuild every product fresh into the new tree*, in dependency order: `fam_tables`
and `cwfs_tables` → `miw` and its sidecar → `coadds`, `dof_lut`, `bounce_tables` → the
`value_added` rows that depend on them (`fam_dz` and the MIW-route `optical_state`
variants), either rebuilt from the new FAM fits or checked to give the same results.
**Pre-flight done 2026-10-10** (`refbuild/check_collections.py`, commit `f7985db`): all 15
`fam_tables` collections resolve and hold data; the 20260713 chunk is **still only in
`/repo/embargo`** (24 datasets there, 0 in `/repo/main`), so no `variants.yaml` change.
Sizes: `danish_1_2` 3,523 Butler visits over ten chunks, both blitz variants 966 each.
`mktable` costs 258 s fixed per chunk plus 39.1 s/visit, so `danish_1_2` is 39 h of serial
CPU with an 8.9 h wall-clock floor from its largest chunk; the blitz variants are about an
hour each. The thermal loop costs **2.5 s/visit, not the 19 s/visit in section 10** — see
the phase 3 handoff. Each rebuilt product is compared with its old-tree
build, and every difference is explained (expected: `rotator_angle` on visits where
ConsDB is NULL, the dropped sidecar columns, the restored `cam_*` columns). Then
`set-current`.

Decided 2026-10-10: `danish_1_2` is rebuilt in full (option 1), with `mktable` run as
Slurm jobs **split by night** (`--no-thermal`, after 3b), then `fit`, `combine_*` and
`attach_telemetry` interactively, and the manifest written only after `attach_telemetry`.
The submit script for that split is written and dry-run —
`rubinwork/products/fam_tables/submit_mktable_nights.sh`, **138 jobs**, one per night
with `cwfs` visits — and **not submitted**; Aaron has not seen it yet. It needed a
`nights=` Snakefile override so each night inherits its parent chunk's collection, since
five of the ten chunks carry one.
Measured costs: 258 s fixed per `mktable` run, 39.1 s/visit donut reading, 3.0 s/visit
`attach_telemetry`; 3,523 Butler visits. Reusing the old chunk donuts was the rejected
alternative. Confirm `/repo/embargo` is readable from batch nodes before submitting.

**3c STARTED 2026-10-13.** Three fixes are committed before any rebuild: the
`visits.parquet` row-order sort so the stored Tweak is time-ordered (`83df1b4`), the
per-night chunk split preferring the narrowest matching chunk (`2f5da5c`, which had to be
fixed in the Snakefile as well as the submit script), and `dof_lut`'s input switched to
the post-MIW `refit_mi` DZ (`733c01d`, a variant-definition change; not rebuilt). The
`ts_intrinsic_wavefront` branch is pushed as `a6394e7`, the hash every 3c manifest
records. The dry run is now **137 `sbatch` lines over 137 distinct nights**.

**3c: `fam_tables` REBUILT AND COMPARED, 2026-10-13.** The batch partition moved to
`milano` (`8703074`) because `rubin:developers@roma` caps the account at 960 CPUs and had
held the probe `PENDING` for 6.6 h; the milano association has no `GrpTRES` cap, the
probe then **passed from a milano node in 11 s** (24 of 24 embargo datasets for `day_obs`
20260713, URI resolving). The first 137-job set lost 118 jobs to two defects, both
artifacts of splitting by night and both now settled:

- **31 nights** have 1 to 4 FAM pairs and die on mktable's own per-`day_obs`
  `< 5 visit_pairs` filter. **Not a data loss** — verified against the old tree, which
  holds **0 visits on all 31**. The filter applied inside the old chunk builds too.
- **87 nights** killed `OUT_OF_MEMORY` because `mem_mb = 3000 * workers` was **3x too
  low**: `mktable` needs **9.2 to 10.8 GB per donut worker**, measured by a worker-count
  scan, so 8 workers need ~74 GB not 24 GB. Corrected to **11 GB/worker**. The earlier
  "memory does not track pair count" reading came from `/usr/bin/time -v`, which reports
  the **largest single process**, not the tree; use `sacct` for a multi-process job.

All 70 resubmitted nights then completed at 96G (`MaxRSS` 63.48 to 83.79 GB), so **106 of
137 nights have tables and the other 31 are the verified-empty ones** — an exact
partition. `finish_mktable_rebuild.sh` ran the interactive tail, and the two blitz
variants were rebuilt with `run_blitz_mktable`. **All nine tables of the three variants
match the old tree's row counts exactly** (`danish_1_2` 3,385 visits over 106 nights,
2,528 fits; both blitz variants 966 visits, 873 fits), `donuts.parquet` is identical at
zero tolerance for all three, and every DZ coefficient agrees to **1.5e-13 or better**, so
the fits are unchanged. One difference was **not** predicted — the four M1M3 bulk thermal
gradients and `lut_dof5..9`, a live-EFD-at-build-time change rather than a code change.
Aaron ruled on it 2026-10-13: all three variants were **promoted to `current@20261013`**
anyway, and the gradients are fixed at source instead (section 10, commit `bef17ba`), with
`danish_1_2@20261014` the corrected build. Details, measurements and the exclusions behind
that diagnosis are in the phase 3 handoff.

**3c: `cwfs_tables` REBUILT, COMPARED AND PROMOTED, 2026-10-14.** All four variants are
`current@20261013`, each confirmed resolving through `catalog.load()` (which needs `file=`
here, a build holding three files). `d12-tarts` (7,813 donut rows, 977 visits),
`d12-paired_3mm` (1,223, 134) and `d12-ai_donut` (37,198, 1,122) reproduce the old tree with
**equal row counts, identical column sets and exactly one differing column** —
`rotator_angle`, max abs **0.4446 deg** of camera rotator angle on all four variants, which
is expected difference 1 and under its predicted 0.456 deg bound. **`d12-refitWcs` grows**,
as the 3b fold intends: 34,631 → **97,185** donut rows and 1,122 → **3,290** visits, with
**every old row kept**, every added row in **2025** (+62,554 donut, +2,168 visit) and the
shared 2026 rows showing the same single `rotator_angle` difference. Promotion is under the
section 12 pre-approval. Per-variant numbers in the phase 3 handoff, "`cwfs_tables` rebuilt
and compared", including the warning that `compare_builds` compares **no columns** when row
counts differ, so its "values: identical" line is vacuous there.

A per-night split also made a **second** instance of the sparse-night mechanism reachable
one stage later: the external `run_dz_fit.py` raises `IndexError` on a chunk where no
visit passes the quality cut, which happens on **8 of the 106 nights**. Those nights
contribute 0 fit rows to the old tree as well, so `run_fit_chunk.py` writes a 0-row
sentinel for them and `fits.parquet` keeps its 2,528 rows.

Two findings worth
carrying: `image_idx` is **not** fixed by the row-order sort (it is written by the
external fit, upstream of `attach_telemetry`), and the `dof_lut` switch does **not** make
the recovered DOF physically plausible, because the plain FAM fit already subtracted the
batoid design intrinsic — both measured, in the phase 3 handoff. The full 3c comparison
plan, product by product with its expected differences, is in that handoff.

**3c prepared 2026-10-12** (`6dc9480`), nothing submitted. The dry run reconfirms **138
`sbatch` lines**, with a longest-night wall clock of at most 3.23 h and **0 nights over
the 8 h limit**; the probe `refbuild/check_embargo_from_batch.py` passes interactively
(24 of 24 datasets for the 20260713 chunk, URI resolving) and waits on one tiny batch job
to prove the same from a `roma` node. `finish_mktable_rebuild.sh` holds the interactive
tail and stops before `set-current`. **One defect to fix before submitting:** night
20260713 is planned **twice**, once under the broad `[20260514, 20260731]` chunk and once
under its own embargo chunk, and both target the same output directory — `night_plan`
must prefer the narrowest matching chunk, giving 137 jobs.

**Phase 3 — done 2026-10-16.** 3c ended with the `value_added` cutover: `v1/current` ->
`snapshots/20261016`, readers moved by `0ad5820`. State and deferred items in
`notes/status/phase3_products_handoff.md`.

**Phase 4 — skills and generators. Done 2026-10-16** (`f516212`..`9fa422a`). `/start-study`, `/wrap`, `/review`, the `STUDIES.md`
and `PRODUCTS.md` generators, updated style skills, and an updated `CLAUDE.md`. State in
`notes/status/phase4_skills_handoff.md`.

**Phase 5 — studies, topic by topic.** Convert each study to `<topic>/<study>/` with
`study.md` (from `docs/studies/*.md`, handoffs in `docs/status/` and `notes/status/item*`
files, and `/wrap` backfill). Fix the wrong-way imports in section 2. Remove the shims.
No topic is retired (Aaron, 2026-10-18): `camera`, `des`, `starcolor`, `survey`, `wcs`,
`alerts`, `scratch`, `nightlyiq` and `psf` stay as they are, since he may come back to
any of them. The triage answers are in `notes/status/phase5_study_triage.md`, "Decisions
taken"; the conversion state is in `notes/status/phase5_convert_handoff.md`.

Status 2026-10-24: every topic is converted (64 studies, count). Done 2026-10-24, from
Aaron's answers in `notes/status/phase5_convert_handoff.md`: the 41 shim files (count)
removed (`d5dc3ef`); `rubinwork` reinstalled from `/sdf/home/...` and the repo-root
`sys.path` inserts dropped (`9096408`); `load_science` to `rubinwork.thermal_focus.sample`
(`79ec197`); `psf/wavefront_to_psf` and `optatmo` read the products (`00da2f5`, `b0617e6`).
Later the same day: `wfs_corner_compare` became a product and `ALLOWED` is empty; the six
shims and `_exectest.ipynb` are deleted. Phase 5 is done.

**Phase 6 — memory into the repo. Done 2026-10-11** (`7cbb76c`): 17 laptop memory notes moved into their study and reference docs, the memory files cut to pointers. The two checks, 2026-10-24: the summit_utils branch state is refetched and updated (`d58ca7f`, `guider/summit_utils_branch/summit_utils_branch_state.md`). The CCD-height sign is checked (`07dd4d4`, `notes/status/phase6_ccd_height_sign.md`): both sides add the height term with the same sign on intra and extra, so the doc's "extra +, intra −" is wrong. The doc fix is applied (`79fda9b`); phase 6 is done.

**Phase 7 — cleanup, Aaron's call.** The old output trees are whole copies of the
pre-reorg state; Aaron zips them for temporary backup and removes them when satisfied.
The laptop's synced output copies (about 60 GB) can go. Prepared 2026-10-24 (inventory, readers, zip and removal
commands): `notes/status/phase7_cleanup_plan.md`. Nothing zipped or removed. Later on 2026-10-24
the `aos/` and `guider/` readers were moved to the catalog first, the study rules to their
`output@`, and the guider moments registered as `guider_moments/v4`; `optatmo/output` stays
as study data. 2026-10-27: `aos/output` is backed up and removed, and the 10 Danish 1.3 test/v1000 MIW
builds are deleted from the `miw` product. `aos/output-archive-2026-06-11`, `blocks/output` and
`value_added/output` are backed up and removed. 2026-10-28: the laptop copies, the dangling repo symlinks, the old data-root site and the scratch directories are removed. 2026-11-14: `guider/output` is removed without a backup; see
`notes/status/phase7_cleanup_plan.md`.

**Phase 8 — code review.** Part C of the old plan (C1–C4, at the tag), applied to the new
layout. The reference runs from phases 2–3 are its first regression tests. Planned 2026-10-24 (scope, references, order):
`notes/status/phase8_code_review_plan.md`. C1 done 2026-10-25 (`7790da2`), Tier 1 2026-12-19, Tier 2 2026-12-31. Open defects: `aos/docs/status/code_review_backlog.md`.

## 9. Output mapping, first draft

From the S3DF inventory of 2026-10-08 (`common/scripts/inventory_data_files.py`): 597
distinct file names, 110.2 GB in total. Since the revised route rebuilds rather than copies,
this table now says which old-tree build each rebuilt product is compared against, and
what is never rebuilt.

| today (under `aos/output/` unless noted) | becomes | note |
|---|---|---|
| `fam_danish_1_2_0_wep17_6_1_refitWCS_bin2x/` donuts, visits, fits | `fam_tables/danish_1_2/<build>/` | build date from file mtime |
| `fam_danish_1_0_wep17_3_0_bin2x/`, `archive/fam_danish_1_0_*` | not copied | obsolete, virtual archive |
| `fam_danish_1_1_1_*`, `fam_danish_1_2_0_wep17_7_0_2025/` | not copied | obsolete, virtual archive |
| `fam_danish_v1_triplets_bin_1x/`, `_bin_2x/`, `output-archive-2026-06-11/` | stay, zipped later | read by no code |
| `.../wfs/<wep version>/` donuts, visits | `cwfs_tables/<variant>/<build>/` | |
| `miw/danish_1_2_A_50_34_i*/` intrinsic_grid, intrinsic_split_*, zk_intrinsic | `miw/d12-A_50_34_i*/<build>/` | sidecar stays with its MIW build |
| `coadd/danish_1_2/50_34*/` block_grids | `coadds/d12-A_50_34_i_5rot*/<build>/` | `50_34_v2` has only an `archive/`, no build to copy |
| `lut/danish_1_2_A_50_34_i/` | `dof_lut/d12-A_50_34_i/<build>/` | |
| `bounce/danish_1_2_A_50_34_i_5rot_july/` tables | `bounce_tables/d12-A_50_34_i_5rot/<build>/` | plots go to the bounce study |
| `value_added/output/aos_efd.duckdb`, `shards/` | `value_added/v1/live/`, `_work/shards/` | `aos_efd_archive_*_pre_vmode_rebuild.duckdb` (0.54 GB) not copied |
| guider per-night parquet | `guider_moments/v6/nights/<night>/` | `old/` night dirs not copied |
| every PDF and PNG | `studies/<topic>/<study>/<YYYYMMDD>_<label>/` | or left in the old tree |

505 file names (23.0 GB) are read by no code. Most are old FAM table formats in
`output-archive-2026-06-11` and `old/` directories.

## 10. Carried-over open items

From the removed `todo.md` and `reorg_review_plan_2026-09.md`:

| item | where it goes |
|---|---|
| outputs that predate a code change and need regenerating | `aos/docs/status/rerun_needed.md`; fold into the phase 2–3 rebuilds |
| `blocks/` rerun (rules `build_table`, `night_table`, `plots`) after the ESS and DOF telemetry moves | phase 5, `blocks` |
| `FocalPlaneInterpolator.py`: delete, or keep | kept in `rubinwork.common`, fixed for numpy 2 (`0aea305`) |
| empty topics: retire or document | phase 5: none retired (Aaron, 2026-10-18) |
| output provenance helper (old A1) | replaced by `manifest.py` and `run.json` |
| per-study logbook (old B5) | replaced by `study.md` and `/wrap` |
| systematic code review (old Part C1–C4) | phase 8 |
| **The FAM sidecar carries telemetry the build does not need** — see below | phase 3, after `value_added` is registered |
| ~~**The FAM sidecar must read the four M1M3 bulk thermal gradients from the value-added database**~~ | **DONE 2026-10-13**, commit `bef17ba`, in 3c rather than after it — see below |

**Shrink the FAM telemetry sidecar; let the downstream studies read ConsDB and DuckDB.**
Aaron's position, recorded 2026-10-10: building the measured intrinsic wavefront (MIW)
needs only **elevation (deg), camera rotator angle (deg) and filter band** — all ConsDB
quantities. So neither `ts_intrinsic_wavefront` nor the MIW build needs the EFD. Everything
else in the sidecar is there to serve *downstream* studies, and those studies could query
ConsDB and the value-added DuckDB themselves instead of having the telemetry baked into
`visits.parquet`.

What that means for the two build halves:

- `run_attach_telemetry.py` attaches eight groups — `thermal`, `gradients`, `wind`,
  `camera`, `lut`, `hexlut`, `trim`, `tweak` — which is why `danish_1_2`'s `visits.parquet`
  is 405 columns against 23 for the blitz variants that never had it run. None of those
  groups is needed to build the MIW. The question for phase 3 is which of them any study
  still reads from `visits.parquet` rather than from DuckDB, and the sidecar keeps only
  those.

  **Surveyed 2026-10-12, and the answer is "most of them", so no group was dropped in
  3b** (full table in the phase 3 handoff, "Item 2"). Three groups are read as real
  input and must stay: `camera`, because `aos/miw_origin/code/recompute_coadd_metrics.py`
  discovers `cam_*` **by prefix** and makes each a per-block ML feature; `thermal` and
  `gradients`, because `run_coadd_blocks_miw.py` — a **product builder**, not a study —
  reads them per chunk. The other five (`wind`, `lut`, `hexlut`, `trim`, `tweak`) are
  read only by the `run_chunk_status.py` audit page and a history notebook, both by
  prefix with hard-coded expected counts, and were **kept provisionally** rather than
  dropped: it is the cheap reversible default, and repointing those two readers is a
  change to a sibling study's code. So the width did not shrink; what 3b bought is
  `mktable --no-thermal`.
- `run_mktable.py` takes `--no-thermal`, and with `no_thermal: false` (today's
  `snake_config.yaml`) its per-visit ESS-temperature loop queries the EFD. **Measured
  2026-10-10 at 2.5 s/visit**, from 466 s against 453 s over the same 5 visits — not the
  19 s/visit estimated earlier, which this supersedes. It is about 6% of a chunk's cost;
  the 39.1 s/visit donut read dominates. If the MIW needs only the three ConsDB columns,
  the loop is still a candidate for removal, but **because it is what keeps the EFD in
  `mktable` and so keeps the chunk out of batch**, not because it is slow.

Why it matters beyond width and speed: the EFD resolves only from interactive nodes, which
is why the Snakefile drops `attach_telemetry` under `--mode batch`
(`attach_telemetry=0`). A sidecar that needs no EFD is what would let the whole FAM build
run in batch. Blocked until `value_added` is a registered product (phase 3), so DuckDB
coverage can be checked per group rather than assumed, and so the studies have a sanctioned
path to read instead.

**The four M1M3 bulk thermal gradients come from the value-added database. DONE
2026-10-13**, commit `bef17ba`, brought forward into 3c because the `coadds` rebuild reads
the gradients as a prefix-discovered ML feature and would have baked the bad values in.
`run_attach_telemetry.fetch_gradients` joins
`visit_telemetry.m1m3_{x,y,z,radial}_gradient_c_per_m` on (`day_obs`, `seq_num`) through
`rubinwork.products.value_added.reader`, read-only; a visit the database has no row for
gets NaN and is counted. Coverage is unchanged — the database has gradients for exactly the
same 3,006 of 3,385 `danish_1_2` visits, NaN pattern identical on all four columns — so
only values move, and `gradients` is no longer an EFD-querying group. Verified on night
20250706: new equals the database at **max abs difference 0.0 degC/m** on all four columns
with **0 of 385 other sidecar columns differing**, where the old values were off by up to
**0.668 degC/m** (`y_gradient`). Rebuilt as `danish_1_2@20261014`, which reuses
`20261013`'s `mktable` and `fit` outputs by hard link and reruns only the six steps below
them. Measured numbers in `notes/status/phase3_products_handoff.md`, "The gradient fix and
the `20261014` rebuild". The problem it fixed, for the record:

`rubinwork/common/ess_telemetry.get_m1m3_gradients` recomputed them at build time: it calls
`ThermocoupleAnalysis.load(start, end, time_bin=30)` over the visits' span and interpolates
`xyz_r_gradients` onto each `obs_start`. The per-bin plane fit
(`ts_m1m3_utils`, `fit_plane_gradients`) drops non-finite sensors and fits as soon as more
than 4 survive, so a 30-second bin with a reduced thermocouple set is fitted but badly
constrained — sign flips and 2.5x excursions against the neighbouring full-complement bins.
In the 3c build that corrupted **1,539 of 3,006** visits with gradients, every one of them
a visit with fewer than 146 sensors, while the value-added database's own
`visit_telemetry` gradients agree with the pre-3c values to 5.0e-05 to 3.0e-04 degC/m.
Measured numbers in `notes/status/phase3_products_handoff.md`, "The three-way gradient
check". The gradient columns of `fam_tables@20261013`, and of anything derived from it,
stay **known-bad**; `20261014` onward are correct.

`notes/todos/todo-ideas.md` stays as Aaron's idea queue. Items there that become studies
get a `study.md`, and the item number is recorded in its front matter.

## 11. Open questions

Resolved 2026-10-09: HSM moments deferred; existing builds copied, not moved; obsolete FAM
variants left in the old tree only; package name `rubinwork`.

1. **Nightly job**: can the EFD be reached from S3DF batch nodes after setup? If not, is a
   scheduled job on `sdfiana`/`slacrd` allowed for the telemetry builder? Needed before
   observing resumes, not before phase 1.

## 12. Autonomy contract

Agreed 2026-10-11. Every session working on this plan reads this section. Its purpose is
to let sessions run with as little of Aaron's time as possible, and to make the few
places that need him explicit. The hard stops in `CLAUDE.md` apply on top of it and win
any conflict.

### Continue without asking

- A step whose zero-tolerance comparison matches, or whose differences are all explained
  and expected (listed in the handoff before the step ran).
- A job-count change in `snakemake -n` that is accounted for rule by rule.
- Any decision the rules of sections 2–7 already settle: product vs study, library vs
  product, variant naming, shims, manifests, the old-tree-then-catalog resolver.
- A choice that is easy to reverse and has a recommended default: take the default, mark
  it **provisional** in the handoff's "Decisions for Aaron" list, and keep going.
- The next step of the same phase, once the current one is committed, pushed and recorded
  in the handoff. Clear-friendly: everything the next step needs is in the handoff.

### Stop and wait for Aaron

- A comparison difference that is not explained, or a test or import regression.
- Deleting any file (list candidates in the handoff instead).
- A batch job outside a set Aaron has approved by its exact submit command.
- Any change to `ts_intrinsic_wavefront` or another external package, beyond what an
  approved 3b item describes.
- A change to science results outside phase 3b/3c, or a 3b/3c result that differs from
  what the plan predicts.
- Spend: stop at the end of the current step once a session has spent more than $50.
  The monthly-pace stop is suspended (Aaron, 2026-10-14: a quota increase is requested).
  Keep sessions cheap: narrow reads, no re-reading of long handoff sections, terse
  results.

### Queue, don't block

Questions that need Aaron's judgment but do not block the rest of the step go into a
**"Decisions for Aaron"** list at the top of the current handoff, each with the options,
a recommendation, and what is waiting on it. The session continues with whatever does not
depend on the answer. Aaron answers the list when available; answered items move to
"Decisions taken".

### Pre-approved, so they need no further ask

- **Phase 3b approach**: the `rotTelPos` fix in `ts_intrinsic_wavefront` and the sidecar
  shrink with `mktable --no-thermal`, as section 8 describes them. Show Aaron the diff
  only if it departs from that description.
**Phase 3c batch set**: once 3b lands, the session writes one submit script for the
  `danish_1_2` `mktable` jobs split by night and shows it once. Aaron's OK on that script
  covers every job it submits, including resubmitting nights that failed for a transient
  reason (node or filesystem error). Anything else is a new ask.
- **Phase 3c `set-current`** (Aaron, 2026-10-13): a rebuilt build may be promoted with
  `catalog set-current` without asking when its comparison against the old tree is
  **clean**: every difference is on that product's expected-difference list, written
  before the comparison ran, and row counts in and out are explained. Record the
  comparison and the promotion in the handoff. Any unexplained difference, or a
  difference recorded as a known defect rather than an expected difference, means no
  promotion and a stop.
- **Phase 5 triage**: per topic, the session proposes a status for every study (convert,
  `done`, `dropped`) in one list. Aaron approves the list; only studies marked convert are
  converted, and the others get a short `study.md` with their status and final answer.

