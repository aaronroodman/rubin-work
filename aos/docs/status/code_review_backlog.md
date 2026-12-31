# AOS code review — open backlog

> **Status:** current; the one review backlog · **Last updated:** 2026-12-31 · **Kind:** working state (review backlog)

The single list of known code defects in `aos/`, the `rubinwork` products it uses and the
`ts_intrinsic_wavefront` package (`W` below is `python/lsst/ts/intrinsic/wavefront/` in that
package, `WB` its `bin.src/`). On 2026-10-25 every item of the 2026-06-27 review
(`code_review_findings.md`, ids A1–D21) was re-located in the current source; the ones
still real are below with current anchors, and the rest are listed as closed. Outputs
needing regeneration are tracked in [`rerun_needed.md`](rerun_needed.md).

## Open

| id | defect | where (2026-10-25) | needs |
|---|---|---|---|
| A2 | A non-finite DZ coefficient is zero-filled before the SVD projection, biasing that visit's u-mode amplitudes toward 0. `run_dz_correlations` now logs the zero-filled fraction; the others do not | `W/ofc_svd.py:180` (`project_amplitudes`), `aos/correlations/code/run_dz_correlations.py:231`, `aos/correlations/code/run_dz_explained.py:54`, `rubinwork/products/coadds/builders/run_coadd_blocks_miw.py:381`, `aos/closed_loop/code/run_closed_loop.py:127` | Aaron 2026-10-28: a non-finite DZ means bad data. `run_dz_explained` now names the visits; no change to the package while its PR is open |
| B1 | Thermal correlations have no detrending and no caveat that slowly drifting quantities correlate through time alone | `aos/correlations/code/run_thermal_correlations.py` | deferred (Aaron 2026-10-28): revisit with the whole correlations analysis, rerun on the Danish 1.3 unpaired FAM |
| D19 | `merge_rotator_to_tables` has no callers; `merge_rotator_to_visit_info` is the live one | `W/intrinsics_lib.py:2282` | Aaron 2026-10-28: delete it, once the open ts_intrinsic_wavefront PR is merged |
| T1 | The thermal-focus PDF's Data Sample page types the hot-truss exclusion ("217 visits on 20251118 and 20251119"), though its comment says the counts are computed. The analysis stage cannot compute it: the build stage already removed those visits, so its own funnel counts 0 | `thermal_focus/thermal_focus/code/run_thermal_focus_analysis.py:3464` | carry the build-stage hot-truss count in the cache, or drop the claim from the comment (found 2026-11-15, phase 8 Tier 1.1) |
| S1 | `recover_optical_state` caps `n_modes` at the corner basis's mode count without saying so (`k = min(k, len(s))`), where `vmodes_from_dofs` and `CornerSvdShim` raise. A caller asking for 34 modes of the 22-DOF set gets 22 | `rubinwork/aos_state.py:559` | raise instead; check the callers first (found 2026-12-19, phase 8 Tier 1.3) |
| C1 | `FocalPlaneInterpolator` computes per-point weights (`calc_wgt_*` write `self.w`) that no interpolation method reads; `IDWInterp`'s default `epsilon` 0.0 gives NaN at a query point on a data point. The module has 0 callers (count) and is kept on purpose (phase 7) | `rubinwork/common/FocalPlaneInterpolator.py:355`, `:95` | use the weights, or drop the `calc_wgt_*` methods, when the module is next used (found 2026-12-19, phase 8 Tier 1.4) |
| H1 | `measure_hsm_moments` variances use PIFF's earlier fixed correction factors, not its current analytic propagation. Against the scatter of 400 noise draws (count) they are within 2 % for a Moffat star and 11 to 22 % high for a Gaussian; PIFF's current form is within 2 to 9 % for both (dimensionless ratios). Stored as `psf_star_moments` `*_err`; no fit reads them (the optatmo fits use the binned scatter) | `rubinwork/hsm_moments.py` errors block | switch to PIFF's form if per-star errors are ever used (found 2026-12-19, phase 8 Tier 1.5) |
| M3 | The `miw` Snakefile exports a MAP variant's DZ noise covariance at top level, not in a rule, so a dry run (`-n`) writes `<build>/_work/noise_covariance.npz` into the products tree. The file is outside the manifest, so no output changes | `rubinwork/products/miw/Snakefile` MAP_FLAG block | move the export into a rule the build depends on, when MAP work resumes (found 2026-12-19, phase 8 Tier 2.8) |
| P1 | The coadds timeseries PDF shades the "MIW build" blocks from limits fixed for `d12-A_50_34_i_5rot` (`BUILD_BANDS`, `BUILD_ALT_MIN/MAX`, `BUILD_DAY_MAX`), so for any other variant the shading is wrong. Plot only; no table or array uses it | `rubinwork/products/coadds/builders/run_coadd_blocks_miw.py` `_build_used` | read the limits from the variant's MIW build config (found 2026-12-19, phase 8 Tier 2.8) |
| G5 | `frac_Q1_static` and `frac_Q2_static` divide the stamp-mean shear by the signed sum of stamp-mean and motion shear, so a near-round star makes them unbounded (dimensionless ratios). Read only by `guider/guider_ellipticity_ensemble/notebooks/guider_moments_ensemble.ipynb` | `rubinwork/products/guider_moments/guiderMoments.py` `summarizeExposure` | a bounded definition (e.g. a ratio of magnitudes) at the next schema change (found 2026-12-20, phase 8 Tier 2.9) |
| R1 | The `/review` rule scan reads only literal strings and `import` statements: a path built with an f-string (`f"{topic}/output/..."`, `f"products/{p}/..."`), an `importlib.import_module` call or a relative import is not checked, so rules 2-4 can be broken unseen. No current code is missed (the only f-string `products/{...}` strings are HTML links in `site.py`) | `rubinwork/studies/review.py` `_strings`, `_imports` | check `JoinedStr` with a placeholder and `importlib` calls, with an allow-list for the links (found 2026-12-20, phase 8 Tier 2.10) |
| V1 | The hexapod LUT fill takes the last `MTHexapod.logevent_compensationOffset` event in [first visit − 6 h, `obs_start`]. That event is published only on a compensated move, and nothing is published when compensation stops. The camera hexapod drops compensation whenever it leaves ENABLED (a FAULT or a restart), mostly with no `compensationMode` event, until a script re-enables it, up to 7.2 h later (20260424). 449 science and 693 acq visits (count) had no LUT offset in the hexapod demand. So a visit before the night's first compensated move gets NaN, though for 9,394 of 9,642 such visits (count, snapshot `20261226b`) the camera-hexapod demand carried 0 µm of offset (compensation off, or the hexapod DISABLED, as all night on 20261101 and 20261102). And an offset from before compensation was switched off is carried forward: 27,177 visits (count; 782 science, acq or cwfs on 58 nights) store a camera-hexapod dz LUT where 0 µm was applied, median abs(stored − applied) 2,145 µm. 252 of them are in the thermal-focus fit sample (69,348 visits), on 20260118, 20260410, 20260424 and 20260427. Measured hexapod z confirms it: 20260424 seq 44, stored LUT + Trim −2,426.6 µm, measured −519.8 µm. `derive_hexhist` zero-fills the NaN steps. Checked for the camera hexapod only; the M2 hexapod uses the same fill | `rubinwork/common/dof_telemetry.py` `fetch_hexapod_lut_for_visits`, `_asof_rows_by_night`; `rubinwork/products/value_added/builders/build_efd_db.py` `derive_hexhist` | fixed 2026-12-31 in `dof_telemetry._lut_from_events`: the offset in the demand, `compensatedPosition − uncompensatedPosition`, falling back where the position events are missing (20261206) to 0 µm while compensation is off and the last `compensationOffset` otherwise; `dlut` is NaN where no LUT was applied. The M2 hexapod is affected too (20250504: 269 science visits). Open until the rebuild of `trim,lut,dlut,hexhist` for all nights is merged with `--replace-groups` and the commanded v-modes are re-projected (found 2026-12-29, phase 8 Tier 2.6) |
| V2 | `build_optical_state --resume` skips every night with at least one row for the variant, so a night interrupted partway stays partial | `rubinwork/products/value_added/builders/build_optical_state.py:1008` | skip a night only when all its eligible visits have rows (found 2026-12-29, phase 8 Tier 2.6) |
| V3 | `reader.optical_state()` and `compare_variants()` inner-join `visit_telemetry`, so an `optical_state` row with no telemetry row is dropped without notice; 0 of 715,791 rows (count) are dropped today | `rubinwork/products/value_added/reader.py:1498`, `:1683` | LEFT JOIN, or count and report the dropped rows (found 2026-12-29, phase 8 Tier 2.6) |
| V4 | The `optical_state` readers assume one `n_modes` per variant when they unpack the v-mode lists; no variant mixes lengths today | `rubinwork/products/value_added/reader.py` `optical_state` | check the list lengths when unpacking (found 2026-12-29, phase 8 Tier 2.6) |

Closed 2026-12-19: C2, `rubinwork/common/ess_telemetry.py` reads the raw EFD index (`convert_influx_index=False`) and takes its 0.2 s windows from `PAD_SEC`. Old minus new on 60 science visits (count) each of 20260420 and 20260513: air temperatures median at most 0.031 deg C, max 0.136 deg C (outside); TMA truss max 0.014 deg C; wind speed median 0.08 to 0.35 m/s, max 1.71 m/s; outside wind direction median 3.7 to 6.3 deg, max 177 deg. Callers: `olr/olr_pipeline` (dropped), `blocks/t539_closedloop` (parked).

Closed 2026-12-19: S2, the Range-Bounded Recovery (RBR) iteratively reweighted least squares (IRLS) weight now carries the factor `p` (ts_ofc `729da51` on `tickets/RSO-1007`, and `rubinwork/smatrix/regularized_inversion.py`), so both solvers reach the minimum; on the `d14s` 50/50 RBR build (301 triplets, count) the objective was a median 1.0497 times the minimum before (dimensionless). RBR builds made before the fix used the old weight; they are rebuilt when next needed (Aaron). The DoF bimodality stays: `aos/rbr_dof_bimodality`, run `20261219_fixed_irls`.

Closed 2026-10-28: D4 (`rubinwork/bounce/legs.py` `filter_visits` raises `KeyError` when a
program filter is asked for and `science_program` is missing); the bounce NaN error bars
(`aos/bounce/code/bounce_lib.py` keeps NaN errors, so no bar is drawn; the axis limits
treat them as 0). D13 won't fix (Aaron): an unpaired doublet member happens when data
taking is interrupted, and the printed skip is enough. B8 won't fix (Aaron): `'ocs'` for
every Zernike is the wanted assignment of the signal the rotator angles cannot resolve.

## Closed from the 2026-06-27 review

Fixed in the source, verified 2026-10-25: A1 (`rubinwork/bounce/legs.py:600, 715` use the
1.2533 median factor), A3 (`W/intrinsics_lib.py:1929` raises for CCS), A4
(`W/measured_intrinsic.py:1056`, exclusive upper edge), A5 (`W/intrinsic_split.py:640-645`),
B2 and B3 (`run_dz_correlations.py:292, 294`, per-pair n and a `near_unit` flag), B4
(`:357-363`, Bonferroni threshold printed), B5 (`decompose_auto_sign` removed,
`W/intrinsic_split.py:563`; the FFT path warns it is not hole-aware), B6
(`W/measured_intrinsic.py:508`, convergence report), B7 (`lut_by_rotbin.parquet`), C1
(`aos/code/dz_plotting.py:787`), C3 (`dz_plotting.py:12`), D1, D3, D16, D17
(`W/dz_fitting.py:214, 332, 241, 789`), D2 (no `arange(4, 29)` left), D5 and D21
(`WB/run_make_intrinsic_sidecar.py`), D6 (`aos/correlations/code/run_aberration_pairs.py:93-97`),
D7 (`rubinwork/products/fam_tables/qa/plot_visits_summary.py:40`), D8, D9, D18
(`W/intrinsics_lib.py:1368, 845, 676-678`), D10 (`rubinwork/compare_donuts.py:73-76`), D11
(with B3), D12 (`dz_plotting.py:1114`), D15 (`WB/combine_parquets.py:44-48`), D20
(`W/measured_intrinsic.py:419`).

Gone with the code: C2 (`run_wfs_build.py` no longer exists) and D14
(`_detect_fp_orientation` replaced by the fixed `BATOID_FP_ORIENTATION`,
`W/ccd_height.py:45`).

The `analyze_miw_field_order.py` row-count guard, open in the earlier version of this file,
is in place: `aos/miw_origin/code/analyze_miw_field_order.py:78-84` exits naming both files,
both counts and the band-selection cause.

## Resolved during the 2026-09 study reorganization

Kept so a later pass does not re-litigate them.

## Duplicated helpers that are not equivalent

### `quality_cut` — RESOLVED 2026-09-07

Was four copies under one name implementing **two different cuts**:
`run_dz_correlations.py` and `run_thermal_correlations.py` dropped visits flagged
`bad_fit` before the coefficient cut; `run_dz_explained.py` and
`run_vmode_correlations.py` did not, so they analysed ~24 known-bad fits that the other
two excluded. `bad_fit` marks visits with too few donuts to constrain the k=1..6
focal-plane terms, and it is nearly independent of the large-coefficient cut, so those
visits survived it.

Replaced by `fam_quality_selection` in `aos/correlations/code/fam_selection.py` (renamed from
`dz_columns.py`, which now also holds `dz_coeff_columns`). It is the single place that
decides which FAM visits are usable:

- **always** drops any visit with a true value in *any* `*bad_fit` column, combined with
  a logical OR rather than trusting one flag;
- **optionally** cuts on the maximum absolute DZ coefficient (`max_coeff_um`, µm of
  wavefront) and on the maximum per-visit median donut blur (`max_blur_arcsec`, arcsec).
  Both default to `None`, so adding a cut is an explicit choice visible at the call site;
- reports a count per cut applied.

All four scripts now call it, reading both thresholds from `analysis_config.yaml`, where
`max_blur_arcsec` is present but commented out in each of the four sections.

Verified on `miw/danish_1_2_A_50_34_i_5rot/fits.parquet` (1126 visits) at the configured
`max_coeff_um = 2.0` µm: `run_dz_correlations` and `run_thermal_correlations` are
**unchanged**, selecting the same 1101 visits with an identical index;
`run_dz_explained` and `run_vmode_correlations` go from 1125 to 1101, correctly losing
the 24 bad-fit visits. **Their existing output predates this fix and should be
regenerated.**

Blur, for reference on that param_set: range 0.62–1.41 arcsec, median 0.86. A
`max_blur_arcsec` of 1.0 would drop 185 of 1126 visits; 1.1 would drop 71.

### `load_miw` — RESOLVED 2026-09-07

Was four copies across `static_optics`. Three (`run_m3_backprojection_miw`,
`run_miw_backprojection_surfaces`, `run_miw_joint_fit`) were identical apart from
returning a 2- or 3-tuple; `camera_gravity_maps` used a laxer row cut.

Replaced by `load_miw` in `aos/code/miw_io.py`, which returns `(pts, zk, df)` — field
positions in degrees, Noll-indexed Zernikes in µm of wavefront, and the surviving rows.
`require=` controls which Zernikes must be finite for a row to be kept, defaulting to all
of `js`.

That parameter exists because the row cut genuinely differed, and for a good reason:
`camera_gravity_maps` plots only Z5–Z8, and requiring all 21 Zernikes finite would
discard **108 field points** where `Z4_OCS` (defocus, CCD-height sensitive) is non-finite
but Z5–Z8 are fine. It now passes `require=(5, 6, 7, 8)` and keeps the same 3969 rows as
before. The three back-projection scripts get a bit-identical grid — verified same rows,
same `pts`, same `zk` at stride 1 and 8 — so no output needs regenerating.

**Deliberately parquet-only.** The MIW also lives in a Butler as an
`lsst.ip.isr.IntrinsicZernikes` calibration (dataset type `intrinsicZernikes`, one per
detector). That is *not* wrapped, because its only consumer,
`aos_miw_cwfs_intrinsic_check.ipynb`, exists to verify that the ingested calibration
reproduces what ts_wep computes — so it must call `getIntrinsicZernikes` directly, per
detector, with the real `rotTelPos`, rather than through a wrapper that could mask the
behaviour under test. A future Butler-backed reader should be a separate
`load_miw_calib()` returning the calibration object, not a mode of this function.

## `combine_parquets.py` — RESOLVED 2026-09-07

The backlog said two versions; there were **three**, and the one the AOS pipeline
actually runs was neither of the ones being compared.

- `aos/code/combine_parquets.py` — **dead code**. Nothing referenced it: `aos/Snakefile`
  calls `{WF_BIN}/combine_parquets.py`, i.e. the external package's copy. Deleted.
- `ts_intrinsic_wavefront/bin.src/combine_parquets.py` — what the AOS pipeline runs, and
  it lacked the sentinel logic. **Patched** (branch `tickets/RSO-809`, commit `f4f23b6`),
  now byte-identical to the `olr/` version. `bin/` is a scons-generated copy of
  `bin.src/`, so `bin.src/` is the file to edit.
- `olr/code/combine_parquets.py` — already correct, independently invoked by
  `olr/Snakefile`. Unchanged.

The bug, demonstrated on two chunks with columns (a, b) plus a 0-row sentinel with only
(a): the unified schema is the **intersection** of all input schemas, so the sentinel
silently shrank the output from 2 columns to 1 — reported as a `note:`, not an error.
Real column loss.

```
before:  note: dropped column 'b' — absent from 1/3 inputs
         combined 3 files: 5 rows (1 columns, 1 dropped)
after:   note: skipping empty input empty.parquet (0 rows)
         combined 2 files: 5 rows (2 columns, 0 dropped)
```

Verified: with no sentinels the output is bit-identical to before (pyarrow
`Table.equals`); with every input empty, a valid readable 0-row file is written so the
DAG target exists.

**Not promoted to `common/`.** The packaged copy runs via a `bin/` shim and cannot import
from this repo, so it has to stay standalone; putting a third copy in `common/` would add
a file to keep in sync rather than remove one. The remaining duplication is
`olr/code/combine_parquets.py` against the package, and those two are now identical.

**Package commit is not pushed** — `ts_intrinsic_wavefront` is a separate repo.

## Live defects confirmed during the reorganization

### `run_psf_fp_maps.py` NaN-truthy colour scale — FIXED 2026-09-07 (`b5ac9c8`)

`v = np.nanpercentile(np.abs(m[key]), 98) or 0.01` looks like a guard but is not: NaN is
truthy, so an all-NaN input gave `NaN or 0.01` -> NaN, which propagated into `vmin`/`vmax`
and silently broke the e1/e2 colour scale. The `or` only ever caught an exact `0.0`.
Replaced with an explicit `np.isfinite` check that still catches zero:

| input | percentile | old | new |
|---|---|---|---|
| all-NaN | nan | **nan** | 0.01 |
| all-zero | 0.0 | 0.01 | 0.01 |
| normal | 2.96 | 2.96 | 2.96 |

### `analyze_miw_field_order.py` — missing row-count guard (FIXED by 2026-10-25)
The script masks `coadd_metrics_rebin3.parquet` with a boolean array sized from
`block_grids.npz`, with no check that the two agree, so mismatched products raise a bare
`IndexError` instead of naming the problem:

```
IndexError: boolean index did not match indexed array along axis 0;
size of axis is 130 but size of corresponding boolean axis is 221
```

**The mismatch cause is understood: band selection, not stale data.** `--bands` defaults to
the `mi_config.yaml` `defaults: filter: [i]`, and FAM data from 2025 is mostly r-band (1229
visits) rather than i-band (689), so an i-band run builds 130 blocks against an all-band
run's 216. Both counts are reproducible from the current chunk tables. Superseded products
now sit under `output/coadd/<P>/50_34/archive/` with their band selection recorded; see
[`../../miw_origin/coadd.md`](../../miw_origin/coadd.md).

**Fixed:** the script now exits when `len(mt) != len(Um)`, naming both files, both counts
and the band-selection cause.

This is the row-count/row-order invariant defect from the original review, occurring for
real. The general lesson for the review pass: **a count mismatch is caught, an order
mismatch is not** — sidecar tables row-aligned to `donuts.parquet` have an undocumented
ordering contract.

### Laptop paths — RESOLVED; no tracked code file carries `/Users/roodman`

`analyze_sensitivity_sparse.py` and `analyze_sparse_observability.py` set
`_PKG = "/Users/roodman/Astrophysics/Claude/packages"` and used it both as a
`TS_CONFIG_MTTCS_DIR` fallback and for a `sys.path` insert to find `ts_ofc` — a macOS path,
so neither script could run on S3DF at all. Both are now unnecessary: the DM stack, `ts_ofc`
and `ts_intrinsic_wavefront` all come from the environment on the RSP and the sdfiana nodes
alike, and that setup exports `TS_CONFIG_MTTCS_DIR`. The `sys.path` insert is deleted; the
config-dir fallback uses the `/sdf/group` form. **Verified by running both to completion on
S3DF**, which was not previously possible.

**FIXED 2026-09-07 as well** — outside `aos/`, the **11 tracked files** that did the same for
data directories — 3 in `filters/code/design_*.py` (throughput dir) and 8 in
`smatrix/code/` (`batoid_rubin_data`, `ts_config_mttcs`, `ts_ofc` policy) — now use
`$THROUGHPUTS_DIR`, `$BATOID_RUBIN_DATA_DIR` and `$TS_CONFIG_MTTCS_DIR` with `/sdf/group`
fallbacks, and every resolved path was checked to exist. There are no `/Users/roodman`
references left in tracked Python.

Two data gaps remain, recorded in
[`../../../smatrix/docs/status/data_provenance.md`](../../../smatrix/docs/status/data_provenance.md):
`bend_zemax/` is a locally generated dataset with **no recovery path** (4 smatrix scripts
need it), and `filters/` imports `tmmax`, which is installed on the laptop but not in the
S3DF stack. `bend_full/` was regenerated on S3DF, so that gap is closed.

### `svd._keep()` — WON'T FIX, and the original flag was inaccurate

Two call sites use it: `plot_vmode_dof_matrix.py:165` and `run_wfs_dof_compare.py:523`,
both to slice `svd.Sigma` down to the retained singular modes.

The original review described this as reaching into `ts_ofc`, a third-party package. It
is actually in **`ts_intrinsic_wavefront`**, Aaron's own package, and the package's own
`bin.src/run_build_intrinsic.py` calls `svd._keep()` in two places as well. So it was
already being used as public API in four call sites across two repositories — the leading
underscore was mislabelling, not a real stability boundary, and there is no failure mode
to fix.

A public `keep_indices()` was added and then **reverted 2026-09-07**: the branch is headed
for a PR against `lsst-ts/ts_intrinsic_wavefront`, and a cosmetic API addition with no
behaviour change is noise in that review. If the underscore is ever worth removing, it
belongs in a rename done inside the package for the package's own reasons, not driven from
here.

Left as-is deliberately. Do not re-flag.

## Notes for the file-by-file pass

- **`common/` candidates.** `common/` already holds `nmad`, `alt_to_deg`, `repo_root`,
  `FocalPlaneInterpolator`, and the text-histogram helpers. Further candidates, in
  rough order of how clearly they are generic:
  - **`psf_render.py`** — GalSim `OpticalPSF` + Kolmogorov atmosphere + HSM
    measurement. Nothing in it is AOS-specific: it takes Zernikes and a wavelength and
    returns rendered/measured moments. Already used by two studies (`psf`, `cwfs`) and
    would plausibly serve `optatmo/` and `guider/` too, both of which do their own PSF
    moment work. Strongest candidate.
  - **the parquet combiner** — see above; concatenating chunked parquet with schema
    unification is not topic-specific, and `olr/`'s implementation is the better one.
  - **a MIW reader** — via the four `load_miw` copies; settles which product is
    canonical at the same time. Probably `aos/code/miw_io.py` rather than `common/`,
    since the MIW is an AOS concept.
  - **focal-plane binning/gridding helpers** that recur across `static_optics` and
    `coadd`; worth a closer look during the file-by-file pass.
- **Docstrings:** numpydoc with backticked types, per the root `CLAUDE.md`. Only a
  handful of files currently comply. Units and frame (OCS/CCS) belong in the parameter
  and return descriptions.
- **`aos/code/` has no test suite** (true of `aos/code/`; `rubinwork/` has one, run by `pytest rubinwork`). The one `test_*.py` file, `test_m1m3.py`, is a
  manual command-line probe of M1M3 thermal-gradient retrieval, not a unit test, and it
  needs live EFD access. Each behaviour decision above (the quality cut, the MIW reader,
  the parquet combiner) is a natural place for the first real tests, since each is a pure
  function over a table.

## `psf` study review — RESOLVED 2026-09-07

Aaron's answer: the study looks at the **expected PSF due to the optical contribution
under given conditions**, it is worth keeping as one study, and it does depend on the MIW.
Acted on:

- **Output moved to `<ps>/<mi>/psf/`.** It is MI-dependent, so the `<param_set>`-level
  holding location was wrong.
- **Collapsed to a single `--mi`.** It previously read two builds: `--split-mi`
  (`pathA_50_34_i_5rot`) for the MIW split maps and `--fam-mi` (`pathA_50_34_i`) for the
  per-visit FAM fits. `pathA_50_34_i` is a superseded first-pass MIW, so every output was
  partly stale. One `--mi` now supplies both, defaulting to `_5rot`, which also carries the
  larger sample (1126 versus 960 visits).
- **Closed-loop split into its own [`closed_loop`](../../closed_loop/closed_loop.md) study.** 8 of
  the 14 cases were control simulations — how the loop *evolves* the state over a visit
  sequence, with its own gain/latency/intrinsic/order knobs — which is a different question
  from the single-shot forward calculation.
- **`psf_render.py` promoted to `common/`.** Nothing in it is AOS-specific: GalSim
  `OpticalPSF` + Kolmogorov + HSM, and `optatmo/` and `guider/` do similar moment work. The
  shared *AOS-specific* machinery went to `aos/code/psf_maps_lib.py` instead, used by both
  `psf` and `closed_loop`.
- The NaN-truthy colour-scale bug in this study was fixed separately (`b5ac9c8`).

`run_psf_fp_maps.py` went from 638 to 231 lines. Existing output predates all of this —
see [`rerun_needed.md`](rerun_needed.md).
