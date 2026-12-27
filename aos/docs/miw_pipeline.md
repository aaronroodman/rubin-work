# MIW pipeline — step-by-step reference

> **Status:** current · **Last updated:** 2026-10-24 · **Kind:** reference (pipeline)

The Snakemake pipeline that produces the FAM donut tables, the Double-Zernike (DZ)
fits, and the Measured Intrinsic Wavefront (MIW), plus the analyses that hang off it.
Moved out of `../README.md` in the Phase 4 reorganization so the README can be an
index; the content is unchanged.

For which *study* each step belongs to, see the Studies table in [`../README.md`](../README.md). Launch with
`./run_snake.sh` from `aos/` — see [Running](#running).

## Pipeline overview

The pipeline (`Snakefile`) processes each `param_set` (a FAM Butler
collection + processing variant, e.g. `fam_danish_1_0_wep17_3_0_bin2x`)
end-to-end. Launch with `./run_snake.sh` on the RSP (see [Running](#running)).

```
Phase 1 (per param_set)                Phase 2 (per param_set × mi_name)
─────────────────────────              ──────────────────────────────────
mktable ──► fit          (per chunk)   build_intrinsic   (per rotator bin)
   │         │                              │
   ▼         ▼                              ├──► study_radialbins (WFS-radius
combine_{donuts,fits,visits}               │         vs rotator, pre-split)
   │                                        ▼
   ├──► plots                          intrinsic_split (OCS + CCS)
   ├──► dz_fit_check                        │
   ├──► aberration_pairs                    │
   └──► (feeds Phase 2) ──────────►         ▼
                                       intrinsic_sidecar (per-donut zk)
                                            │
                                            ▼
                                       refit_mi (DZ refit, measured intrinsic)
                                            │
Phase 3 — analyses (per param_set × mi_name)│
────────────────────────────────────────────│
                              ┌─────────────┼──────────────┬──────────┐
                              ▼             ▼              ▼          ▼
                          build_lut   dz_correlations   thermal_   bounce
                                                      correlations
```

**Which Snakefile each step is in.** The reorganization
(`notes/status/organization_plan.md`) is moving the product builders out of
`aos/Snakefile` into one Snakefile per product; the step names, their arguments and their
outputs are unchanged, only the file they live in and the root they write into. The steps
below run from `aos/Snakefile` except:

| step | now in |
|---|---|
| `mktable`, `fit`, `combine_*`, `attach_telemetry` | `rubinwork/products/fam_tables/Snakefile` (phase 2) |
| `wfs_mktable` | `rubinwork/products/cwfs_tables/Snakefile` (phase 3a) |
| `build_intrinsic`, `intrinsic_split`, `intrinsic_sidecar`, `wfs_intrinsic_sidecar`, `refit_mi` | `rubinwork/products/miw/Snakefile` (phase 3a) |

Their outputs are then **inputs** `aos/Snakefile` does not build. It enumerates only the
param_sets and MIW builds whose product output is on disk, and reports every one it skips.

| Phase | Step | Granularity | Short description |
|-------|------|-------------|-------------------|
| 1 | `mktable` | per chunk | Butler → per-donut Zernike table + per-visit table |
| 1 | `fit` | per chunk | Double-Zernike fit of (data − batoid intrinsic) per visit |
| 1 | `combine_*` | per param_set | Concatenate chunks → one donuts/fits/visits table each |
| 1 | `plots` | per param_set | Trio validation plots (data / model / residual) on the combined tables |
| 1 | `dz_fit_check` | per param_set | Residual metrics and plots for the k<=3 and k<=6 DZ fits |
| 1 | `residual_movie_chunk` | per (ps, chunk) | Per-visit residual-map movie, one mp4 per chunk (not in `rule all`) |
| 1 | `residual_movies` | per param_set | Aggregate target requesting every chunk's movie |
| 1 | `aberration_pairs` | per param_set | Per-donut primary→secondary aberration-pair correlations |
| 2 | `build_intrinsic` | per (ps, mi, rotator bin) | Measured-intrinsic focal-plane grid (Path-A U-mode constrained) |
| 2 | `intrinsic_split` | per (ps, mi) | Decompose the grids into telescope-fixed (OCS) + camera-fixed (CCS) parts |
| 2 | `study_radialbins` | per (ps, mi) | OCS measured intrinsic in 4 WFS radial shells, overlaid by rotator bin (pre-split) |
| 2 | `intrinsic_sidecar` | per (ps, mi) | Per-donut measured-intrinsic Zernikes, row-aligned to `donuts.parquet` |
| 2 | `wfs_mimic` | per (ps, mi) | FAM-mimicked 4-corner WFS deviation covariance (84×84 + 21×21), image-sampled |
| 2 | `refit_mi` | per (ps, mi) | DZ refit subtracting the *measured* intrinsic instead of batoid |
| 3 | `build_lut` | per (ps, mi) | Averaged-DOF look-up table from the per-visit DZ fits |
| 3 | `dz_correlations` | per (ps, mi) | DZ↔DZ Pearson correlations on the MI-refit residuals |
| 3 | `thermal_correlations` | per (ps, mi) | DZ↔EFD-temperature correlations on the MI-refit residuals |
| 3 | `bounce` | per (ps, mi) | FAM bounce-test paired Δ (DZ / v-mode / DOF) with significance maps |
| cwfs | `wfs_mktable` | per (ps, cwfs) | Butler → in-focus corner-WFS per-donut table (`wfs/<cwfs>/donuts.parquet`); multi-collection |
| cwfs | `wfs_corner_compare` | per cwfs variant | A product since 2026-10-24 (`rubinwork/products/wfs_corner_compare/Snakefile`): corner-by-corner CWFS vs FAM measured-OPD vs azimuth (GP interpolation) |
| cwfs | `wfs_intrinsic_sidecar` | per (ps, mi, cwfs) | CWFS measured-intrinsic at the corner donuts (reconstruct_at + SW1/SW0 half-sensor Z4 height) |
| cwfs | `wfs_dof_compare` | per (ps, mi, cwfs) | CWFS-vs-FAM optical state (v-modes + DoF) per image, + AOS-FWHM contributions |

The **cwfs** track (real corner-WFS data) is distinct from `wfs_mimic` (which
*mimics* the corner WFS from FAM donuts). It fans out over CWFS-collection
variants — see [Corner-WFS track](#corner-wfs-cwfs-track).

Planned additions: port `study_compare_donuts.ipynb` to a pipeline script and add
it to the Snakemake DAG. The WFS-mimic *covariance* core is the `wfs_mimic`
step, and the SVD / DOF-recovery / FWHM comparison (against *real* corner WFS) is
the `wfs_dof_compare` step.

## Pipeline steps in detail

### Phase 1 — donut tables and DZ fits (per `param_set`)

**`mktable`** — `code/run_mktable.py` (library: `intrinsics_lib.py`). Per date
chunk: queries ConsDB for FAM visits, extracts per-donut Zernikes via the
Butler, attaches OCS/CCS field angles and the tabulated batoid intrinsic
(`zk_intrinsic_{OCS,CCS}`), and writes
`output/fam_processing/<P>/chunks/<dmin>_<dmax>/{donuts,visits}.parquet`. The expensive
Butler step — deliberately *not* re-triggered by code edits (see Snakefile
comments). Requires RSP (Butler + ConsDB).

**`fit`** — `code/run_dz_fit.py` (library: `dz_fitting.py`). Per chunk: robust
(Huber) Double-Zernike fit of the per-donut residual
`zk_data − zk_intrinsic_<coord>` for each visit, producing per-visit DZ
coefficients, errors, and quality flags in `chunks/<d>_<d>/fits.parquet`.
`coord_sys` (OCS default) set per param_set in `snake_config.yaml`.

**`combine_donuts` / `combine_fits` / `combine_visits`** —
`code/combine_parquets.py`. Concatenate the chunk tables into one
param_set-level table each: `output/fam_processing/<P>/{donuts,fits,visits}.parquet`.
**All downstream steps use the combined tables.** Adding data = adding/editing
a chunk in `snake_config.yaml`; Snakemake re-runs combine + everything
downstream automatically.

**`plots`** — `code/miw/run_dz_plots.py` (library: `dz_plotting.py`). Validation
trio plots (data / DZ model / residual across the focal plane) on the combined
tables → `dzfit/output/<P>/trio_comparison_all.pdf`. Memory-heavy (loads the
full donut table); the Snakefile's `mem_mb` throttle serializes it.

**`dz_fit_check`** — `dzfit/code/run_dz_fit_check.py`. Recomputes the residual of the
stored k<=3 and k<=6 DZ fits, writing robust residual metrics per (visit, prefix, pupil
Zernike) plus coefficient and residual-map pages →
`dzfit/output/<P>/dz_fit_check.{pdf,parquet}`. Streams the donut table by row group.

**`residual_movie_chunk`** — `dzfit/code/run_dz_plots.py` with `--no-fit-params
--no-trio --movie-prefix z1toz6`. One residual-map frame per visit of the k<=6 fit
residual, rendered by ffmpeg →
`dzfit/output/<P>/movies/<dmin>_<dmax>/residuals_z1toz6_<dmin>_<dmax>.mp4`,
one movie per date chunk, each in its own subdirectory so the concurrent jobs do not race
on the intermediate frame files. Reads the per-chunk `chunks/<dmin>_<dmax>/{donuts,fits}.parquet`
rather than the combined tables, which bounds the memory and lets the ten chunks render in
parallel. **`residual_movies`** is the aggregate target for all of them. Neither is in
`rule all`; request them explicitly.

**`aberration_pairs`** — `correlations/code/run_aberration_pairs.py`. Per-donut
primary→secondary aberration-pair analysis (e.g. defocus→spherical, astig→2nd-astig):
quartile-of-primary OLS slope/r plus density pages →
`correlations/output/<P>/aberration_pairs.pdf` + `aberration_pairs_summary.parquet`.
Knobs in `analysis_config.yaml`.

### Phase 2 — measured intrinsic (per `param_set` × `mi_name`)

Each `mi_name` entry in `mi_config.yaml` (e.g. `pathA_50_34_i`) defines one
measured-intrinsic build: path, `n_dof`/`n_keep`, band/program/elevation
selection, rotator bins, and build/split parameters. Outputs live under
`output/miw/<P>_<M>/`. RSP-only (needs `lsst.ts.ofc`/`wep`,
`$TS_CONFIG_MTTCS_DIR`, batoid height maps).

**`build_intrinsic`** — `code/run_build_intrinsic.py` (libraries:
`measured_intrinsic.py`, `intrinsic_build_plots.py`). Per rotator bin: builds
the empirical focal-plane intrinsic Zernike grid from the FAM donuts via the
Path-A U-mode-constrained method (iterated DZ removal of the reachable
wavefront), with CCD-height Z4 handling →
`output/miw/<P>_<M>/build/rot_<lo>_<hi>/intrinsic_grid.parquet` + validation
plots. (Script version of `build_measured_intrinsic.ipynb`.)

**`intrinsic_split`** — `code/run_intrinsic_split.py` (library:
`intrinsic_split.py`). Decomposes the per-rotator-bin grids into a
telescope-fixed component **O** (OCS frame) and a camera-fixed component **C**
(CCS frame, rotating with the rotator) for every Noll Zernike in use (4–19,
22–26). Spin-aware: astig/coma/trefoil doublets are combined as
Z_cos + i·Z_sin and decomposed with the spin model; hole-aware least-squares
keeps O hole-free → `intrinsic_split.parquet`, `intrinsic_split_decomp.npz`,
`intrinsic_split.pdf`. (Script version of
`intrinsic_camera_telescope_split.ipynb`.)

**`study_radialbins`** — `rubinwork/products/miw/qa/run_study_radialbins.py`. Reads the per-rotator-bin
grids *before* the split and, for each pupil Zernike j, makes one page of four
full-width panels = the four WFS radial shells, each overlaying the rotator-angle
samples (median OCS measured intrinsic vs focal-plane azimuth, one colour+marker
per rotator bin) → `study_radialbins.pdf`. Shows how consistent the intrinsic is
across rotator at the radius the wavefront sensors see. The shell inner edge is
the extra-focal `SW0` inner-corner field radius from the `PIXELS→FIELD_ANGLE`
camera transform (1.5178°; derivation documented in the script docstring), the
outer edge the AOS-online 1.725° limit; 4 equal-width bins. Knobs in
`analysis_config.yaml` (`study_radialbins`).

**`intrinsic_sidecar`** — `code/run_make_intrinsic_sidecar.py`. Evaluates the
O + C decomposition at every donut's field position (full spin reconstruction,
C evaluated at the donut's CCS coordinates so the camera term rotates
correctly; plus CCD-height Z4) → `zk_intrinsic.parquet`, row-aligned to the
combined `donuts.parquet`.

**`wfs_mimic`** — `wfs_mimic/code/run_wfs_mimic.py`. Mimics the four corner wavefront
sensors from FAM donuts: per image, donuts in four annular wedges at the WFS
radius (centred `delta + [0,90,180,270]°`) give four pseudo-WFS Zernike vectors,
and the per-donut deviation (measured − `zk_intrinsic` sidecar, so the OCS/CCS
intrinsic is subtracted at each image's rotator) is median-pooled per wedge.
Covariance over **images** (not donuts) → `wfs_mimic_cov84.parquet` (84×84
cross-corner `Z{j}_c{0..3}`), `wfs_mimic_cov21.parquet` (21×21 = mean of the four
diagonal corner blocks), `wfs_mimic_cov_bins.parquet` (per rotator-subset, tidy),
and `wfs_mimic.pdf`. Image (rotator-angle) selection via the `analysis_config.yaml`
`wfs_mimic.rotator_keep` ranges drops out-of-family rotator points, independent of
`split.rotator_select`. The 84×84 needs ≥84 images for full rank (logged).

**`refit_mi`** — `code/run_dz_fit.py --intrinsic-sidecar`. Re-runs the DZ fit
subtracting the *measured* intrinsic instead of the batoid column →
`output/miw/<P>_<M>/fits.parquet`. Why re-fit rather than patch: DZ fitting is
linear, so swapping the intrinsic is cleanest as a recompute. Note for
difference analyses (bounce): any intrinsic fixed in the fitting frame cancels
in a Δ — it is the rotating camera term **C** that changes the rotator-bounce
result, which is why the O + C split matters.

### Phase 3 — analyses on the MI-refit fits (per `param_set` × `mi_name`)

`dz_correlations`, `thermal_correlations`, and `bounce` run on the *residual*
(measured-intrinsic-subtracted) DZ in `output/miw/<P>_<M>/fits.parquet`;
`build_lut` currently projects the Phase-1 `fits.parquet`. Knobs in
`analysis_config.yaml`.

**`build_lut`** — **moved to the `dof_lut` product in phase 3a**
(`rubinwork/products/dof_lut/Snakefile`); it is no longer a rule here, and the
averaged-DOF LUT is no longer a `rule all` target. Averaged-DOF look-up table: projects
the per-visit DZ fits onto the OFC sensitivity-matrix SVD (settable `n_dof`/`n_keep`),
recovers DOF per visit, and collapses over **all** elevation and rotator angle (median by
default) → `lut.parquet` (per-DOF) + `lut_dz.parquet` (per-(k, j) raw/fit/residual DZ) +
`lut_by_rotbin.parquet` + `lut.pdf` + `lut_config.yaml`, under
`<products>/dof_lut/<variant>/<build>/`. (Supersedes the removed `study_50dofLUT.ipynb`.
Uses the Phase-1 `fits.parquet` of a `fam_tables` build.) See
[`../lut/lut.md`](../lut/lut.md).

**`dz_correlations`** — `correlations/code/run_dz_correlations.py` (port of
`study_doublezernike.ipynb` §7–§10). DZ_kj ↔ DZ_k'j' Pearson heatmap, top-|r|
pair scatters, astigmatism-symmetry pairs, per-correlation **conjugate-orbit
scatter grids** (rows/cols = independent focal-k / pupil-j doublet-flips of each
endpoint, up to 4×4), and **significance** (Fisher-z σ, with `n`/`se_r`) in the
pairs parquet; optional exhaustive (k1, j1)×(k2, j2) scan →
`correlations/output/<P>_<M>/dz_correlations.pdf` + `_pairs.parquet`.

**`dz_correlations_optcorr`** — same analysis on the DZ that *remains after the
n_dof/n_keep OFC correction* (`W_resid = (I − U_eff U_effᵀ)·W`, SVD from the
mi_config entry) → `correlations/output/<P>_<M>/dz_correlations_optcorr.pdf` +
`_pairs.parquet`. Sits beside the raw analysis for before/after comparison.
RSP-only (builds the OFC SVD via `lsst.ts.ofc`).

**`thermal_correlations`** — `correlations/code/run_thermal_correlations.py` (port of
`intrinsics_thermal_correlations.ipynb`). DZ_kj × EFD temperature-variable
Pearson heatmap plus per-term scatter pages →
`correlations/output/<P>_<M>/thermal_correlations.pdf` + `_summary.parquet`.

**`bounce`** — `bounce/code/run_bounce.py` + `bounce_lib.py` (port of
`study_bounce.ipynb`). FAM bounce-test paired Δ (BLOCK-T720 elevation 40↔70°,
BLOCK-T724 rotator 0↔60°): time-ordered within-night comp−ref pairs for DZ
coefficients, OFC v-modes, and physical DOF, with significance/pass heatmaps,
vs-ordinal pages, and night cross-scatter; optional EFD MTAOS Trim overlay
(`add_dof_trim`) → `bounce/output/<P>_<M>/bounce_*.pdf` +
`bounce_kj_stats.parquet`.

### Corner-WFS (cwfs) track

For `param_set`s paired with real in-focus corner-wavefront-sensor collections,
this track ingests the CWFS data and compares the optical state it recovers to the
FAM "truth". A `param_set` may carry several CWFS reductions, listed under
`wfs_collections` in `param_sets.yaml`; each is a named **variant** `<cwfs>`
(e.g. `refitWcs`, `paired_3mm`, `ai_donut`). The variant is the innermost directory of
each of the studies this track writes — `wfs_ingest/<P>/<cwfs>/` for the ingested tables,
the `wfs_corner_compare` product for the comparison against FAM, and
`wfs_dof_compare/<P>_<M>/<cwfs>/` for the recovered optical state, which also depends on
the MIW build — so variants sit side by side within each study. RSP-only (Butler). Each `wfs_collections` entry is either a bare
collection string or a dict `{collection, seq_offset, dataset_type}`:

- `seq_offset` — added to the FAM seq_num (the extra exposure) to find the paired
  CWFS exposure: **+1** in-focus (default), **0** extra, **−1** intra. Determined
  per collection by Butler introspection (e.g. `paired_3mm`'s aggregate is keyed to
  the extra exposure → `0`).
- `dataset_type` — `aggregateAOSVisitTableRaw` (default; the joined table carrying
  positions) or `aggregateZernikesRaw` (selects the `ai_donut` reader).

**`wfs_mktable`** — `code/cwfs/run_wfs_mktable.py` (`--wfs-name <cwfs>`). For each FAM
visit, reads the paired corner-WFS exposure's aggregate Zernikes, attaches OCS/CCS
field angles + centroids, and writes `wfs/<cwfs>/{donuts,visits}.parquet` + a
validation plot. The `ai_donut` product has no joined AOS table, so its reader
(`get_aidonut_zernikes`) joins `aggregateZernikesRaw` (zk in µm) with the four SW0
per-detector `zernikes` tables (positions) and rotates the field angles to OCS
(x↔y swap + deg→rad → CCS, then `R(rotTelPos)` → OCS; convention fixed by
`determine_wfs_field_frame.py`).

**`wfs_corner_compare`** — a product, `rubinwork/products/wfs_corner_compare/`, with
the computation in `rubinwork.corner_compare`. Corner-by-corner CWFS vs FAM
measured-OPD: per corner, the CWFS Zernikes against the FAM wavefront interpolated to
that corner (Gaussian-process azimuth fit by default; `fourier` / `wedge-median`
alternatives, set per variant). A build holds the matched table and the per-(corner, j)
stats. The plots (per-corner scatter, time history, summary, azimuth validation) are
`cwfs/code/run_wfs_corner_compare.py --variant <v>`, written to the `aos/cwfs` study
output.

**`wfs_intrinsic_sidecar`** — `code/run_make_intrinsic_sidecar.py
--wfs-corner-height`. The same measured-intrinsic reconstruction as
`intrinsic_sidecar`, evaluated at the corner-WFS donut positions (paired OCS
position; Z4 CCD-height averaged over the SW1-intra / SW0-extra half-sensors) →
`wfs_dof_compare/<P>_<M>/<cwfs>/zk_intrinsic.parquet` — beside the comparison that
consumes it, not in the MIW directory, which holds the FAM sidecar of the same name.

**`wfs_dof_compare`** — `cwfs/code/run_wfs_dof_compare.py` (library `ofc_svd.py`). Per
FAM triplet, extracts the optical state two ways and compares: **FAM** by
projecting the full-field DZ fit onto the OFC SVD; **CWFS** from the 4 corner
medians via the corner OFC inverse (`pinv(B·U_eff)`), MIW- and offset-subtracted.
For both the 50-DOF/34-v-mode and 22-DOF/12-v-mode schemes it emits v-mode + DoF
time histories, CWFS-vs-FAM scatter, a per-mode v-mode summary and a grouped DoF
recovery summary (point = fit offset, error bar = robust RMS), plus **AOS-FWHM**
pages: the CWFS−FAM recovery error → residual wavefront → PSF FWHM (`ts_wep
convertZernikesToPsfWidth`, Z4+ quadrature), reported as a focal-plane average and
a CWFS-corner average (the ConsDB `AOS_FWHM` analog), with a contributions page
overlaying the MIW baseline, the FAM excursion beyond MIW, CWFS-22/12
(recovery + truncation vs FAM-50/34), CWFS-50/34 (recovery only), and the
truncation-only term → `wfs_dof_compare/<P>_<M>/<cwfs>/wfs_dof_compare_offsets.pdf` (per-(Zj,corner)
CWFS−FAM offsets applied) or `_nooffset.pdf` (`--no-offsets`).

## Configuration

| File | Contents |
|------|----------|
| `param_sets.yaml` | Butler repo / FAM collection definitions per param_set (referenced by name). Optional `wfs_collections:` map (name → collection string, or `{collection, seq_offset, dataset_type}`) drives the corner-WFS track's `<cwfs>` variants |
| `snake_config.yaml` | Which param_sets to build, their date chunks, and `coord_sys` |
| `mi_config.yaml` | Measured-intrinsic entries per param_set: path, `n_dof`/`n_keep` (scalar or explicit index list), band/program/elevation selection, rotator bins, build + split parameters. `defaults:` block applies to every entry |
| `analysis_config.yaml` | Analysis-only knobs (`lut`, `aberration_pairs`, `dz_correlations`, `thermal_correlations`, `bounce`), deep-merged: `defaults` ← per-param_set ← per-(param_set, mi_name) overrides. Kept separate from `mi_config.yaml` so editing analysis knobs never re-triggers the slow intrinsic builds |

A param_set may appear in `mi_config.yaml` **without** appearing in
`snake_config.yaml`. That is the case when its combined
`output/fam_processing/<P>/{donuts,visits,fits}.parquet` were written outside this
pipeline — as `danish_1_3_test` was, by the Danish 1.3 recast. Those tables are then
terminal inputs: the param_set declares no chunks, so `combine_*` and `mktable` have
nothing to build, and any rule that fans out over chunks (`residual_movie_chunk`) cannot
be requested for it. The measured-intrinsic rules read the combined tables directly and
work unchanged. Snakemake reports such tables as having "missing provenance/metadata",
which is expected and not an error.

Rules consume the **resolved per-entry config as a Snakemake `params` value**,
not the config *file* as an input. The `params` rerun-trigger then fires only
when *that* entry's resolved settings change — adding or editing one param_set
(or one analysis section) never invalidates another's cached outputs via the
shared file's mtime. (Editing a shared `defaults:` block still propagates to
every entry, as it should.)

## Running

### Package dependency (`ts_intrinsic_wavefront`)

The core measured-intrinsic library and runners live in the official LSST-TS
package **`ts_intrinsic_wavefront`** (`lsst.ts.intrinsic.wavefront`), not in this
repo — `aos/code/` holds only the analysis / WFS / study scripts.  The Snakefile
imports the package library and calls its built `bin/` runners via
`$TS_INTRINSIC_WAVEFRONT_DIR`.  Before running the pipeline (or importing any
`code/` script) the package must be **set up and built** once:

```bash
# already wired into ~/notebooks/.user_setups and ~/u/LSST/setup.sh:
setup -r ~/u/LSST/packages/ts_intrinsic_wavefront -j
# build the version.py + bin/ runner shims once per fresh clone / after edits:
cd ~/u/LSST/packages/ts_intrinsic_wavefront && scons
```

`scons` generates the gitignored `version.py` (needed for import) and the `bin/`
shims (needed by the Snakefile).  Without it, imports fail on
`No module named 'lsst.ts.intrinsic.wavefront.version'` and rules fail on missing
`bin/run_*.py`.

On the RSP (Butler, ConsDB, `lsst.ts.ofc`/`wep`, `$TS_CONFIG_MTTCS_DIR`
required):

```bash
./run_snake.sh                  # detached run (survives dropped SSH), logs to logs/
./run_snake.sh -n               # dry-run: show what is stale / would run
./run_snake.sh --until combine_donuts
snakemake --dag | dot -Tpng > dag.png
```

`run_snake.sh` uses `-j 4 --resources mem_mb=14000 --keep-going`, tuned for
the RSP terminal allocation (~4 usable cores, 16 GiB); per-rule `mem_mb`
declarations throttle the memory-heavy steps. `git pull` (or `sync.sh`) first
to pick up code changes.

## Output layout

Study outermost, then one data directory: `<P>` for the `param_set` alone, `<P>_<M>` where
the product also depends on which MIW build was used. Both are the short `dir_name` forms
from `param_sets.yaml` and `mi_config.yaml` (`danish_1_2`, `A_50_34_i_5rot`), while the
long keys stay the identity the `--param-set` and `--mi-name` arguments take.

```
output/
  fam_processing/<P>/
    chunks/<dmin>_<dmax>/ {donuts,fits,visits}.parquet   # per chunk
    {donuts,fits,visits}.parquet                         # combined (downstream input)
    chunk_status.{parquet,pdf}  visits_check.pdf  telemetry_attached.txt
  dzfit/<P>/                                             # trio validation, dz_fit_check
  dzfit/<P>/movies/<dmin>_<dmax>/residuals_z1toz6_<dmin>_<dmax>.mp4   # one per chunk
  correlations/<P>/                                      # aberration_pairs
  processing_compare/<P>/ compare_vs_*.pdf
  coadd/<P>/{50_34,50_34_v2}/ blocks_summary.parquet  coadd_metrics.parquet
  wfs_ingest/<P>/<cwfs>/ {donuts,visits}.parquet  wfs_mktable_validation.pdf
  wfs_corner_compare/<P>/<cwfs>/ wfs_corner_compare.{pdf,parquet}
  wfs_fam_compare/<P>/ fam_wfs_triplet_compare.pdf
  miw/<P>_<M>/
    build/rot_<lo>_<hi>/intrinsic_grid.parquet            # per rotator bin
    build/rot_<lo>_<hi>/intrinsic_cov_edge.parquet        # FoV-edge 21x21 (per-donut residual)
    intrinsic_split_{maps,decomp,rms}.parquet  intrinsic_split.pdf
    study_radialbins.pdf                                  # MI at WFS radius vs rotator
    zk_intrinsic.parquet                                  # per-donut sidecar (FAM)
    fits.parquet                                          # MI-refit DZ fits
  correlations/<P>_<M>/ {dz_correlations,dz_correlations_optcorr,thermal_correlations,
                         vmode_correlations*,dz_explained}.{pdf,parquet}
  bounce/<P>_<M>/ bounce_kj_stats.parquet  bounce_*.pdf
  lut/<P>_<M>/ {lut,lut_dz,lut_by_rotbin}.parquet  lut.pdf  lut_config.yaml
               # written here before phase 3a; now <products>/dof_lut/<variant>/<build>/
  psf/<P>_<M>/ psf_fp_maps_<case>_<band>.pdf
  closed_loop/<P>_<M>/ psf_fp_maps_loop*.pdf
  wfs_mimic/<P>_<M>/ wfs_mimic_cov{84,21}.parquet  wfs_mimic_cov_bins.parquet  wfs_mimic.pdf
  wfs_dof_compare/<P>_<M>/<cwfs>/ zk_intrinsic.parquet  wfs_dof_compare_offsets.pdf
```

Two things to read carefully in that tree:

- **`fits.parquet` appears twice, and the two are different products.**
  `fam_processing/<P>/fits.parquet` is the phase-1 per-visit DZ fit against the tabulated
  intrinsic; `miw/<P>_<M>/fits.parquet` is the refit referenced to the MIW. Several rules
  read both, so check which one a path names before reusing it.
- **`zk_intrinsic.parquet` also appears twice.** `miw/<P>_<M>/` holds the FAM sidecar,
  row-aligned to `fam_processing/<P>/donuts.parquet`; `wfs_dof_compare/<P>_<M>/<cwfs>/`
  holds the CWFS-corner sidecar, row-aligned to that variant's ingested donuts.

The CWFS variant `<cwfs>` nests below the data directory rather than joining as a third
axis; `correlations/` appears at both data levels because the aberration-pair and truss
products do not depend on the MIW build while the DZ, thermal and v-mode correlations do.

