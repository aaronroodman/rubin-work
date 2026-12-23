# Build progress

> **Status:** current · **Last updated:** 2026-12-20 · **Kind:** working state (build log)

What has been built into the value-added database, what is known sparse, and what failed.
Row counts and spans read from the live database's `fetch_log` and `column_coverage` on
2026-09-24; the `optical_state` variant table and the item 2 section refreshed 2026-10-03.

## Contents

- [`visit_telemetry` coverage](#visit_telemetry-coverage)
- [What the 2025 nights do and do not carry](#what-the-2025-nights-do-and-do-not-carry)
- [Sparse columns to check before using](#sparse-columns-to-check-before-using)
- [`optical_state` and `fam_dz`](#optical_state-and-fam_dz)
- [`sonic` and `psf_shape`, added 2026-11-04](#sonic-and-psf_shape-added-2026-11-04)
- [`louvers`, added 2026-11-05](#louvers-added-2026-11-05)
- [`m1m3_support`, added 2026-12-04](#m1m3_support-added-2026-12-04)
- [`dlut`, added 2026-12-06](#dlut-added-2026-12-06)
- [`psf_field`, added 2026-12-19](#psf_field-added-2026-12-19)
- [Mirror LUT zero-fill on a dropped actuator](#mirror-lut-zero-fill-on-a-dropped-actuator)
- [`m1m3_thermal_r2` coverage](#m1m3_thermal_r2-coverage)
- [Corrupt `vt_day_obs` index — fixed in `v1/live`](#corrupt-vt_day_obs-index--fixed-in-v1live-2026-11-04)
- [Nightly update](#nightly-update)
- [Rebuilding](#rebuilding)

## `visit_telemetry` coverage

**366 nights**, `day_obs` 20250415 to 20260714, 213,704 exposures — every night that has
`lsstcam` exposures in the Consolidated Database (ConsDB) over that span. The eight original
groups are recorded `ok` for all 366 nights, with no night in `fetch_log` in the `error`
state. The ninth group, `twilight`, covers 365 of them: `day_obs` 20260620 is blocked by a
[corrupt `vt_day_obs` index](#corrupt-vt_day_obs-index-open).

`ok` means the fetch ran to completion, **not** that the telemetry existed: a group whose
source topic was not yet reporting stores NaN and is still `ok`. The next section gives the
one era boundary that matters.

## What the 2025 nights do and do not carry

Over the 154 nights from `day_obs` 20250415 to 20251101, 84,462 exposures, several
instrument subsystems were not yet publishing, so those columns hold NaN. One representative
column per group, counted as **non-null exposures** (dimensionless count, out of the era's
exposure total):

| representative column | 20250415–20251101 (of 84,462 exposures) | 20251102–20260714 (of 129,242 exposures) |
|---|---|---|
| `dof0` (Trim) | 84,440 | 129,240 |
| `cam_ChgrYMinusRtnAirTemp` (camera body) | 83,282 | 127,542 |
| `lut_dof0` (hexapod LUT) | 76,982 | 125,600 |
| `m1m3_z_gradient_c_per_m` | 64,271 | 128,883 |
| `turb123_speed_mag_ms` | **0** | 90,817 |

**The 2025 nights carry no turbulence data at all.** The four Telescope Mount Assembly
top-ring sonic anemometers (`ESS.airTurbulence`, salIndex 123 to 126) were not reporting, so
every `turb12*` column is NaN across all 84,462 exposures. A turbulence-conditioned analysis
is therefore restricted to `day_obs` 20251102 and later, and a join that does not check will
silently drop the whole 2025 sample.

M1M3 bulk thermal gradients are absent over 36 nights, 19,849 exposures, `day_obs` 20250415
to 20260221. Two causes, both genuine telemetry gaps that store NaN:

- No thermocouple reported at all — the in-glass grid was not publishing before roughly
  `day_obs` 20250513, with isolated later nights 20250610 and 20250713.
- A missing cold-junction reference channel on `day_obs` 20260217 (`coldJunction114`) and
  20260221 (`coldJunction117`).

193,154 of 213,704 exposures carry gradient values.

## Sparse columns to check before using

`column_coverage` tracks all 193 telemetry columns of `visit_telemetry`; the 194th column is
the `visit_id` primary key, which is never NULL and is not tracked.

Coverage is **not** uniform across those 193 columns. The `turbulence` group is the one that
bites: its columns range from 90,814 to 213,704 non-null values out of 213,704 exposures, so
a turbulence-conditioned analysis can silently lose up to **58%** of the sample without any
error. Most of that loss is the 2025 era above, where the anemometers read nothing.

`lut` is mildly sparse at 202,582–205,771 non-null, about 95% of exposures.

Check before trusting a column:

```sql
SELECT column_name, units, source, n_non_null, first_day_obs, last_day_obs
FROM column_coverage
WHERE group_name = 'turbulence'
ORDER BY n_non_null;
```

## `optical_state` and `fam_dz`

`optical_state` holds 406,220 rows over **four** built variants, `day_obs` 20250724 to
20260714, 231 nights — a genuinely narrower span than `visit_telemetry`, which reaches back
to 20250415. Nights before 20250724 have telemetry but no corner-WFS quicklook in ConsDB, so
there is no wavefront to invert and they carry no optical state; a join of the two tables
drops them. Four variants are **registered** in `state_variant`:

| variant_id | rows | state |
|---|---|---|
| `v22_12__batoid__consdb_v1` | 102,463 | built full span, item 2 vintage |
| `v50_34__batoid__consdb_v1` | 102,463 | built full span, item 2 vintage; replaced the 90,695 pre-item-2 rows |
| `v50_34_rbr__batoid__consdb_v1` | 102,463 | built full span, item 2 vintage |
| `v50_34__miw__consdb_v1` | 98,831 | built 2026-10-06, `day_obs` 20250728 to 20260713 |
| `v22_12__miw__d14s_rso1224` | 191,294 | built 2026-12-20, `day_obs` 20250415 to 20261114, 311 nights; 133,189 recovered |

96,278 rows per batoid variant (94.0%) carry a recovered optical state and so a
`fwhm_cwfs_arcsec`; the other 6,185 are per-visit recovery failures. The **same** visits
succeed and fail in all three batoid variants, so cross-scheme comparisons are paired
without further filtering — but `fwhm_cwfs_arcsec IS NOT NULL` is still the screen to apply, since
an unrecovered row stores NaN rather than NULL in the array columns.

**`v22_12__miw__d14s_rso1224`** was built 2026-12-20 from the `cwfs_science` d14s corner wavefront. It starts at 20250415, before the ConsDB quicklook, because the d14s product does. Two batch submissions failed (2026-12-19 and 2026-12-20, 16 of 17 and 16 of 16 shards, exit code 1 with no traceback; jobs on one node died together). The same nights ran clean in one local process writing to `/lscratch`, which was merged. The leading suspect is writes to the home file system (shard databases and job logs), unconfirmed.

**The Measured Intrinsic Wavefront (MIW) route IS built**, corrected 2026-10-12: it was
built on 2026-10-06, three days after the paragraph above was written for the batoid
build, in 12 shards over `day_obs` 20250728 to 20260713, and holds 98,831 rows. Its
`intrinsic_ref` is the explicit build name `danish_1_2_A_50_34_i_5rot`; the logs are
`logs/batch_state_20261006_001235_{01..12}.out`.

Two things about it that still hold, and one that broke and was fixed:

* The general trap is real for any **unbuilt** variant:
  `efd_db.optical_state(<variant>)` returns an empty DataFrame rather than raising, so an
  analysis that names a variant with no rows gets zero rows and no error.
* Its span is 4 nights shorter at each end than the batoid variants'
  (20250728–20260713 against 20250724–20260714), so a MIW-vs-batoid comparison must join
  on `visit_id` rather than assume a common night list.
* **`--intrinsic miw` was broken between 2026-10-10 and 2026-10-12, and is fixed.**
  `build_optical_state` passes `intrinsic_ref` as `MiwCornerLookup`'s `mi_name`, and the
  `miw` 3a move (`b9756aa`) made `miw_corner.decomp_path` take the **long**
  `(param_set, mi_name)` keys and join their `dir_name`s, so the joined directory name
  `state_variant.intrinsic_ref` actually holds — `danish_1_2_A_50_34_i_5rot` — raised
  `KeyError`. A regression of the reorganization, not a pre-existing defect, so it was
  fixed rather than deferred to 3b: `decomp_path` now also accepts the joined build
  directory name and resolves it to the same decomposition file. Verified by rebuilding
  the two-night `optical_state` reference with `--intrinsic-ref
  danish_1_2_A_50_34_i_5rot`, as `run_build.sh` issues it: 13 value columns over 1,017
  rows match the reference at zero tolerance, with only `computed_at` differing.

### Item 2 full-span build, done 2026-10-03

Three batoid variants built over the full span, 16 shards each at 24 nights per shard, 48
jobs. All three come from identical code against identical inputs. The results are in
[`../../../olr/scheme_comparison/scheme_comparison.md`](../../../olr/scheme_comparison/scheme_comparison.md); measured
wall clock on `day_obs` 20260318 (916 exposures, near the busiest night; the mean is 584)
was 39.8 / 39.1 / 59.0 s per night for `22_12` / `50_34` / `50_34_rbr`.

`resid_rms_um` means different things across the variants — subspace residual for the two
truncated schemes, achieved residual for the range-bounded one. See
[`../schema.md`](../schema.md).

**Twelve of the 48 jobs failed, all in the pre-20250724 era, and the fix was to skip it.**
Shards 01–04 of each variant covered `day_obs` 20250415–20250723, where ConsDB has exposures
but no corner-WFS quicklook. Two defects surfaced there, neither visible on any later night:

- `get_intrinsic_zernikes` raised `RuntimeError: Invalid filter name OTHER:PINHOLE` on
  engineering-mask exposures, crashing shards 01 and 04.
- A night with zero complete corner OPD still wrote rows whose recovered and open-loop
  columns were all NaN — shards 02 and 03 exited 0 having written 11,562 such rows.

Fixed in `80b5578`: the band is screened against `OFCData.intrinsic_zk` rather than an
enumeration of known-bad values, and a night with no complete corner OPD records `empty`.
Those 12 shard files were discarded rather than rerun, since with the fix every night in
their range yields zero rows. Covered by `code/test_build_optical_state.py`.

Three verifications:

- The rebuilt `50_34` deviation-recovered state reproduces the pre-item-2 variant to
  **6.0e-14** (dimensionless v-mode amplitude) and **3.4e-11** µm or deg in DOF across all
  915 matched visits of 20260318, so the rerun changed nothing but the added columns.
- `v_modes_olr = v_modes − v_modes_trim` to **1.3e-15** (dimensionless), and the optical
  state `Trim − Deviation` is its exact negative, matching the `thermal_focus`
  `MEASURED_SIGN = -1.0` convention.
- 20260318 reproduces its single-night costing values exactly in the full build, so that run
  was arithmetically sound — but it was a favourable night, and overstated the 50/34 image
  quality gain by about 50% against the full sample.

The pre-item-2 `v50_34__batoid__consdb_v1` rows are archived at
`output/scratch/archive/v50_34__batoid__consdb_v1_pre_item2.parquet` (90,695 rows verified,
95 MB, gitignored). The merge overwrote all of them in place — the new build is a strict
superset, with **0** rows left stale — so the archive is a rollback copy only and can be
deleted once the merged table has been checked.

`fam_dz` holds 2,528 visits over `day_obs` 20250415 to 20260713, under one registered
`fam_variant_id`. All 2,528 join to `visit_telemetry` on `visit_id`, and all 2,528 carry a
Trim value (`dof0` non-null), so a DOF-conditioned join loses nothing.

A **turbulence**-conditioned join is the one that costs: only 1,026 of the 2,528 FAM visits
have `turb123_speed_mag_ms`, because 1,000 of them fall in the pre-20251102 era where the
anemometers were not reporting. See
[What the 2025 nights do and do not carry](#what-the-2025-nights-do-and-do-not-carry).

**The apparent v-mode-1 sign error is resolved.** Both hexapod dz axes of v-mode 1 are
genuinely negative — camera degree of freedom (DOF) 5 is −8.9144254e-04 and M2 DOF 0 is
−9.1026032e-04, both dimensionless v-mode-1 amplitude per µm of hexapod dz — and the helper
that returns the conversion constant returns a magnitude only, 0.5 × (|c5| + |c0|), by
design: the sign is carried separately by a `MEASURED_SIGN = -1.0` (dimensionless) constant.
There was no sign error in that helper.

**One sign disagreement remains genuinely unverified.** `fam_dz.v_modes` is built by a
different engine than `optical_state.v_modes`, and the two disagree on the **sign of
v-mode 1**: `ofc_svd.vmodes()` divides by the positive singular values, while the arbitrary
per-mode sign convention on the other route comes out opposite. Do not compare or combine
v-mode 1 across the two tables without resolving the sign first. The diagnosis is in
[`../../aos/docs/status/rerun_needed.md`](../../aos/docs/status/rerun_needed.md) under "The
two v-mode engines disagree on the sign of v1";
[`../../thermal_focus/thermal_focus/thermal_focus.md`](../../thermal_focus/thermal_focus/thermal_focus.md)
carries the resolved half of this history.

A separate, earlier change to the v-mode basis also flips v1 for **every stored** `v1`,
`v1_lut` and `v1_trim` — see `rerun_needed.md`. Stored v-mode values therefore need
regenerating, not just reinterpreting.

## `sonic` and `psf_shape`, added 2026-11-04

`sonic` (salIndex 110 and 123–126 over each exposure, [schema](../schema.md)) is built into
`v1/live` for **375 nights, 20250415 to 20261103, 221,215 exposures**, by 16 batch shards
(`logs/batch_telemetry_20261104_031722_*.out`, about 5 min each). Exposures with a value,
by sensor:

| span | exposures | 110 | 123 | 126 |
|---|---|---|---|---|
| 2025-04 to 2026-01 | 110,423 | 110,347 | 6 | 6 |
| 2026-02 to 2026-07 | 91,281 | 91,281 | 90,812 | 91,279 |
| 2026-10 to 2026-11 | 7,511 | 0 | 7,511 | 7,511 |

The raw EFD gives 110 on nearly every exposure; ConsDB's transformed EFD has it on about half.
**The 7,511 October and November rows carry `sonic` only**: no other group has been run past
20260714. On 20261103, 123–126 often report `speedStdDev` of exactly 0 m/s and repeat
`speed1` values, so treat the October and November RMS with care.

`psf_shape` ([schema](../schema.md)) is built into `v1/live` for **290 nights, 131,510
exposures** (16 batch shards, `logs/batch_telemetry_20261104_090107_*.out`, 3 to 8 min
each). 72 nights return no rows because ConsDB has no `ccdvisit1` rows for them, among them
20250626, 20260429, 20260620, 20261026 and 20261028 to 20261103; rerun those once ConsDB
fills them. 20250705 hit a ConsDB 504 in batch and returned 0 rows on a local rerun.

ConsDB schema migrations after the 2026 shutdown (RSO-860, SSW-1777, SSW-2179, SSW-3007,
SSW-3100) need no code change here. The renamed PSF columns (`coma_1` to `psf_coma_1`
and so on) and the dropped `ccdvisit1_quicklook.s_ra`/`s_dec` are not read. SSW-3007 limits
the `visit1` and `ccdvisit1` views to `can_see_sky` true, and `fetch_psf_shape` joins
both, so a rebuild loses the science visits with `can_see_sky` false or null: 211 of
104,520 (dimensionless count) in `visit1` on 2026-11-11. The `optical_state` spine reads
`exposure` and is unaffected. RSO-860 adds higher-order PSF moments (`psf_`-prefixed) to
the LSSTCam quicklook tables, a possible `psf_shape` extension.

Snapshot `snapshots/20261104` (md5 `8ddc62a4a7ee62d3c7fb3552c05f3680`) holds both groups.
It is superseded by `snapshots/20261104b` (below).

## `louvers`, added 2026-11-05

Built for 375 nights, 20250415 to 20261103 (16 batch shards,
`logs/batch_telemetry_20261105_095603_*.out`, 3 to 4 min each), merged into `v1/live`.
141,872 of 221,215 exposures carry `louvers_n_open`. The EFD has no `MTDome.louvers` data
before 20250911, so earlier nights are NULL. 104,059 exposures on 204 nights have at least
one louver open; the most common set is B1,E1,E2,H1,H2,M1 (85,601 exposures, 156 nights).
None is open after 20261030.

Snapshot `snapshots/20261105` (md5 `87c8bd37d3ce2f315fc4c8723187bbcf`, 4,871,958,528 B) is
`current`.

Next build: add `louvers_pneumatic_n_open` [count] to the `louvers` group from
`reader.pneumatic_louvers_open(day_obs)` (`dome_interventions.yaml`, added 2026-11-11:
six pneumatic louvers open 20260423 to 20260614, no EFD record). Until then studies call
the function directly.

## `m1m3_support`, added 2026-12-04

Built for all 386 nights in `v1/live`, 20250415 to 20261114, and merged. Code `ee77721`.
Every night is `ok` in `fetch_log`. Of 228,565 exposures:

- 213,573 carry the balance forces (`m1m3_bal_mx`), 224,084 the IMS position, 225,163 the
  hardpoints and 214,850 a raise (330 distinct raises).
- 13,415 were taken with the mirror lowered (`m1m3_detailed_state` 1, 2, 5 or 9), mostly
  calibrations; the balance loop does not publish there.
- 1293 raised exposures have no balance values; 1161 of them are 0 s biases, which hold
  no samples.
- Samples per exposure, median: 1526 (balance, hardpoints) and 1277 (IMS).

Two batch passes. The first, 17 shards of 24 nights (`logs/batch_telemetry_20261204_131002_*`),
ran 16 shards into the 1 h limit after 222 nights: with 17 shards querying, a night took
about 4 min against 10 to 35 s alone, so the EFD, not the shard count, sets the rate (about
220 nights per hour overall). The second pass ran the 164 missing nights as 9 shards of 19
with `SB_TIME=02:00:00` (`logs/batch_telemetry_20261204_141844_*`, 37 to 56 min each). A
full rebuild needs about 2 h of wall time whatever the sharding; use 2 h shards.

Snapshot `snapshots/20261204` (md5 `7f61f77a61b1f629ad4f481f0b31d892`, 5,642,137,600 B) is
`current`.

## `dlut`, added 2026-12-06

Hexapod LUT minus the nominal LUT (schema: `dlut`). Test build on 20251110, 20251216 and
20260713 in a scratch database: on 20260713 `dlut` is 0.000 µm and 0.000 deg on all 10
DOF for 958 of 961 exposures; the other 3 follow a filter change (camera dz +690.6 µm,
the i-band offset not yet applied). On 20251216 the median is M2 dz +1195 µm, camera dz
+1455 µm, camera dx +1080 µm, camera dy −1564 µm.

Validation, 14-column version:
- Current LUT, 20261205: `dlut` is 0.000 µm and 0.000 deg on all 10 DOF for 611 of 614
  exposures; the other 3 follow a filter change (camera dz +690.6 µm).
- Old LUT, 20251021 (ts_config_mttcs v0.18.1 `MTHexapod/v6/_init.yaml` with the
  `laser_rotation_elevation_v19.yaml` overlay, from `configurationApplied`): that
  configuration reproduces all 5,748 `compensationOffset` events of the night to
  0.0000 µm and deg in x, y, u, v; z differs only by its own filter offset
  (−547.9 µm, z_20). So the event record matches the configuration log, and `dlut` on
  that night is the v19 − v23 difference: median M2 dz +647.6 µm, camera dz +2043 µm,
  camera dx +705 µm, camera dy −890 µm, with camera dx and dy varying by up to 5,240 µm
  and 4,230 µm with elevation and rotation.
- Coverage follows `lut`: 86 of 100 exposures on 20251021 have the M2 event and 69 the
  camera event.

**Backfilled 2026-12-06**: 17 batch shards, `--groups dlut`, 394 nights 20250415 to
20261205, all `ok`; merged into `v1/live`. Of the 228,536 exposures on fully built
nights, 209,024 have camera `dlut` and 205,705 M2 `dlut` (z is NaN for a filter not in
the nominal `filter_offsets`). By month: from 202601 on, every exposure has `dlut` = 0
on all DOF except camera dz after a filter change; before, monthly medians reach camera
dy −5911 µm (202505) and camera dx spans up to 7318 µm (1st to 99th percentile, 202509).

The merge also wrote `dlut`-only rows for the 8 nights 20261126 to 20261205, which have
no other group yet. `update_nightly` picks new nights by `trim`, so it will fill them; it
needs `--max-new 8`.

## `pointing`, added 2026-12-17

Pointing-model error per exposure from RubinTV's sidecar metadata (schema: `pointing`),
read from the new external product `rubintv_metadata lsstcam@live` (439 nights,
20241003 to 20261217, copied from the Summit). Test build on 20260710, 20261215 and
20261216 in a scratch database: 410, 352 and 488 exposures; the cross-elevation and
elevation offset keeps the on-sky size to 0.0092 arcsec.

**Backfilled 2026-12-17** into `v1/live`, `--groups pointing`, 20260601 to 20261217
(76 nights, about 15 min on an interactive node): 53 nights `ok`, 28,639 exposures; 23
`empty`, nights RubinTV published no offsets for (20260601 to 20260714: 12 nights;
20261026 to 20261103: 6; 20261209 to 20261212; 20261217). Nights before 20260601 are not
built in that pass; snapshot `snapshots/20261217` (md5
`663a80bbdf36e886811f435c4f2503dc`) was cut from it.

**Older nights, 2026-12-17**: 6 batch shards (`run_build.sh --what telemetry --groups pointing
--day-obs 20241003-20260531 --chunk 60`, about 40 s each on milano), merged into `v1/live`.
In all, 326 nights `ok` (20250415 to 20261216) and 85 `empty`; RubinTV's 2024-10 nights
have no LSSTCam exposures in ConsDB. Snapshot `snapshots/20261217b` (md5
`007c40932ee5e29bb517457615c10240`, 6,537,097,216 B) is `current`.

The backfill also wrote identity rows for 20261213 to 20261217, which have no other group
yet; `update_nightly` picks new nights by `trim`, so it will fill them. After each push of
new RubinTV files, run the group again for the pushed nights with `--refetch`.

## `psf_field`, added 2026-12-19

Low-order field fits of the ConsDB per-CCD PSF quantities in the Az/El frame (schema:
`psf_field`; definitions: [`psf_field.md`](../psf_field.md); code `rubinwork.psf_field`,
commit `6fdd99b`). 119 columns `pf_*` in `visit_telemetry`.

**Backfilled 2026-12-19** into `v1/live`, `--groups psf_field`, 20250415 to 20261218: 17
batch shards (Slurm 50217498 to 50217515, `logs/batch_telemetry_20261219_084219_*.out`,
2 to 11 min each), merged with `merge_db_shards --db .../v1/live/aos_efd.duckdb`.

- 318 nights `ok`, 89 `empty` (no ConsDB per-CCD rows), 0 `error`. 143,067 exposures have
  the ε fit (`psf_shape` has 141,477; it was last refreshed 20261208). 61,117 have coma,
  trefoil, e4 and kurtosis, from 202603 on.
- Shards 03, 05 and 06 died on a ConsDB `502 Bad Gateway` in the spine query, and nights
  20250515 and 20260318 logged the same error inside the group. The 41 nights were rerun
  locally into `output/shards/telemetry_20261219_084219_retry*.duckdb` and merged with the
  rest. `build_efd_db` now retries ConsDB 5xx errors three times (`c44299a`).
- Median fraction of the mean-square ellipticity the ε fit carries (`pf_eps_frac`,
  dimensionless): 0.89 to 0.94 by month through 202602, 0.85 to 0.89 from 202603.
- `current` still points to snapshot 20261217b, which has no `pf_*` columns; the next
  `update_nightly` snapshot carries them. `update_nightly` builds `psf_field` on new nights
  and refetches it on the redo nights.
- The 19 shard files (385 MB) are still in `output/shards/`.

## `colloffset`, added 2026-12-23

MTAOS collimation offset in force at `obs_start` and the timing of collOffset commands,
hexapod Trim changes and hexapod moves (schema: `colloffset`; code `7babcdc`). For the
`aos/astro_state` pointing study.

**Backfilled 2026-12-23** into `v1/live`, `--groups colloffset`, locally (the EFD does not
resolve from batch nodes): 20260415 to 20261222, 121 nights `ok`, 84,625 exposures (log
`value_added/logs/colloffset_backfill_20260415_20261222.log`). Snapshot
`snapshots/20261223` (md5 `6b0f4098f46983e655f194c73701efc5`, 7,887,663,104 B) is
`current`. Second pass 20250415 to 20260414 into `v1/live` (log
`colloffset_backfill_20250415_20260414.log`): 159,882 exposures; in all 411 nights `ok`,
244,507 exposures, 0 errors. The next `update_nightly` snapshot carries it. `update_nightly` builds the group on new nights (it is in `GROUP_ORDER`).

## Mirror LUT zero-fill on a dropped actuator

The forty mirror look-up-table (LUT) degrees of freedom `lut_dof10` to `lut_dof49` have no
published value: they are derived from the M1M3 and M2 axial forces, in newtons, through
`common/dof_telemetry.bending_modes_from_forces`. A single dropped actuator is routine on
M1M3, and the converter currently substitutes **0 N** for any actuator reporting NaN, which
is what every stored value was built with.

Zero force is not what the hardware does. M1M3's force-balance system redistributes a failed
actuator's load onto its neighbours, so the physical substitute is a redistributed force
pattern, not zero. The stored bending amplitudes (dimensionless) are therefore slightly
biased on exposures with a dropped actuator, by an amount that has not been quantified.

Modelling the redistribution, and rebuilding the affected `lut_dof10` to `lut_dof49` values,
is outstanding work. The alternative considered and rejected was propagating NaN, which
would discard every visit with one dead actuator.

## `m1m3_thermal_r2` coverage

**365 nights**, `day_obs` 20250415 to 20260714, 211,922 exposures, of which **192,079 carry a
fit**. Built by `code/build_m1m3_thermal_r2.py` over 331 nights with usable M1M3 thermocouple
telemetry; the remaining 34 nights hold NaN.

The NaN nights are 32 contiguous nights `day_obs` 20250415 to 20250518 (18,995 exposures),
where the in-glass thermocouple grid was not publishing at all, plus two isolated nights,
20250610 (9 exposures) and 20250713 (839 exposures). The reason is logged per night as the
build runs.

**The quadratic terms cover more exposures than the bulk gradients do** — 192,079 against
193,154 over the whole database, but on the thermal-focus science sample 100.0% of visits
against 99.9%. The bulk gradients come from
`lsst.ts.m1m3.utils.ThermocoupleAnalysis.calculate_gradients_xyz_r`, which returns NaN for a
whole time bin if any one thermocouple dropped out; the quadratic fit instead groups the time
bins by their unique finite-sensor pattern and fits each group against the sensors it actually
has, so a single dropped thermocouple costs one column of the design matrix rather than the
row. The two nights 20260217 and 20260221, which the bulk gradients lose to a missing
cold-junction reference channel, are for the same reason still absent here: that channel is
needed to convert any thermocouple at all.

Two nights failed transiently during the first pass, `day_obs` 20260424 and 20260628, both
with `ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception)` out of the
Engineering Facility Database (EFD) query. Each night is wrapped in its own `try`/`except`
so one bad night does not stop the build, and both succeeded on a `--refetch` retry — 822 and
958 exposures fitted respectively. No nights remain failed.

Rebuilding is per night, and one night per EFD query is a hard constraint rather than a tuning
choice, since a multi-night thermocouple span times out:

```bash
cd ~/notebooks/rubin-work
python -u value_added/code/build_m1m3_thermal_r2.py --day-obs 20250415-20260714 --resume
python -u value_added/code/build_m1m3_thermal_r2.py --day-obs 20260424 --refetch
```

Redirect the output and Python buffers it, so use `python -u` or the per-night progress lines
do not appear until the run ends.

## Corrupt `vt_day_obs` index — fixed in `v1/live` 2026-11-04

**Fixed 2026-11-04 in `v1/live`** (the index was dropped and rebuilt, and the equality count
for 20260620 is now 1,782). The merge of the `sonic` build hit it on shard 15. Snapshots up
to `20261025b` still carry the bad index. The `twilight` columns for 20260620 are still to
fill. History below.

**Status as of 2026-10-08: open, one night affected, no data lost, low priority.** The equality
index on `visit_telemetry(day_obs)` is corrupt for `day_obs` 20260620. The symptom is that the
two query paths disagree:

```sql
SELECT COUNT(*) FROM visit_telemetry WHERE day_obs = 20260620;                      -- 0
SELECT COUNT(*) FROM visit_telemetry WHERE day_obs BETWEEN 20260620 AND 20260620;   -- 1782
```

The equality predicate uses the index and returns nothing; the range scan bypasses it and
finds all 1,782 rows. The rows are intact — the archive copy agrees, and `fetch_log` records
all eight original groups `ok` at 1,782 rows. **Only the index is wrong.**

A write that touches the night fails with

```
FATAL Error: Invalid Input Error: Failed to delete all rows from index.
Only deleted 0 out of 561 rows.
```

because `upsert_visits` deletes before inserting and the delete matches nothing. That is why
the `twilight` backfill covers 365 of 366 nights: 20260620 is the one it could not write.

**Why this is low priority.** Two things limit the damage. The reader API builds range
predicates — `_day_obs_clause` emits `day_obs >= ? AND day_obs <= ?` — so `efd_db.visits()` and
everything downstream of it already return this night correctly; that is why
`thermal_focus_truss_all.parquet` carries all 1,782 rows. And the night is **all calibration**
(1,766 cbp, 10 dark, 3 bias, 3 flat, no science, acq or cwfs), so the columns it is missing are
meaningless for it anyway.

What remains is a latent trap rather than an active bug: hand-written SQL of the form
`WHERE day_obs = 20260620` returns 0 rows with no error, so a loop over nights would skip it
silently. Prefer a range predicate over an equality one when scanning nights, which the reader
API already does.

The fix is to rebuild the index, which needs a write handle and is a DDL change on the shared
database, so it has not been run:

```bash
cd ~/notebooks/rubin-work/value_added && \
    python -c "
import sys; sys.path.insert(0, 'code')
import efd_db
con = efd_db.open_db(None, readonly=False)
con.execute('DROP INDEX vt_day_obs')
con.execute('CREATE INDEX vt_day_obs ON visit_telemetry(day_obs)')
con.execute('FORCE CHECKPOINT')
print('20260620 rows:', con.execute('SELECT COUNT(*) FROM visit_telemetry WHERE day_obs = 20260620').fetchone()[0])
con.close()"
```

Then fill the night's twilight columns:

```bash
cd ~/notebooks/rubin-work/value_added && \
    python code/build_efd_db.py --day-obs 20260620 --groups twilight
```

Most likely cause, not proven: 20260620 is a 1,782-exposure night, among the largest in the
span, and the `trim` group on a night that size has taken close to an hour. An interrupted
write on such a night is the documented hazard in [Rebuilding](#rebuilding) — the rollback
leaves no committed rows, and here it appears to have left the index inconsistent with the
rows instead.

**It is the only affected night.** All 366 were checked by comparing the equality count
against the range-scan count per night; 20260620 is the single disagreement.

**The rows belong in the table even though the night is all calibration.** `visit_spine` applies
no `img_type` filter by design, so the table is one row per exposure and selecting on-sky types
is the consumer's job — which is how a 68,079-visit science sample comes out of 213,704 rows.
Calibration is not a special case here: 54 of the 366 nights carry no science, acq or cwfs
exposure at all, and calibration is about 32 per cent of the table (flat 36,364, dark 16,929,
bias 13,081, cbp 2,248 over the span). Those rows also carry real telemetry — the truss has a
temperature whether or not the shutter is open on sky, and 20260620 sits at 6.68 to 8.65 °C —
which is what the database-wide truss page of the `thermal_focus` report plots.

## Time-anchor errors in `lut`, `hexhist`, `turbulence`, `camera` — `lut` and `hexhist` fixed

Found 2026-10-20; details and numbers in `aos/docs/telemetry.md` §7.

- `lut_dof0..9`: the last `compensationOffset` event ≤ `obs_start` + 37 s, not
  ≤ `obs_start`. It differs on 52–89% of exposures; camera dz by a median 14.5 µm. `hexhist`
  inherits the error.
- `turb*`: averaged ±15 s about `obs_start` + 74 s, not about `obs_start`.
- `cam_*`: averaged ±120 s about `obs_start` + 37 s; at most 0.011 °C, negligible.
- `dof*` / `tweak_dof*` (Trim) are correct.

The code is fixed (2026-10-20) in `rubinwork/common/dof_telemetry.py`,
`rubinwork/common/visit_telemetry.py` and `build_efd_db.fetch_turbulence`, with tests in
`rubinwork/common/tests/test_time_anchors.py`.

**`trim`, `lut` and `hexhist` rebuilt 2026-11-04** for 375 nights, 20250415 to 20261103
(47 batch shards, `logs/batch_telemetry_20261104_093426_*.out`, up to 5 h 14 min each,
merged into `v1/live`). The commanded `v_modes_lut` and `v_modes_trim` were then
re-projected for all four state variants with
`builders/backfill_commanded_vmodes.py --force` (405,796 `optical_state` rows; about 1 min).
That is all a LUT change needs: the measured state does not depend on the LUT. Snapshot
`snapshots/20261104b` (md5 `2a7397b48fab5786bd719f7147cc59f8`, 4,677,709,824 B) is
superseded by `snapshots/20261105`. On 20260711 the rebuilt values match Rodrigo's fixed ConsDB extract
exactly (`compare_trim_consdb`, 2026-11-04 Log).

Still open: rebuild `turbulence` and `camera` with the fixed anchor.

## Nightly update

### State on 2026-12-09: `current` is `snapshots/20261209b`, through 20261208

`snapshots/20261209b` (md5 `eb7993b35d1b715e2393fa13715378a1`, 6,117,142,528 B) adds the
11 nights 20261126 to 20261208 (7,143 exposures; 235,708 in all), every group,
`m1m3_thermal_r2` and `optical_state` for all 4 variants, plus the 3-night redo
(20261112 to 20261114).

How it ran, as a sharded catch-up (2 h overall):

- Telemetry: 8 `run_build.sh --what telemetry` batch shards, 1 or 2 nights each, 3 to
  43 min (20261129, 1,493 exposures, the longest). Shards
  `v1/_work/shards/telemetry_20261209_*.duckdb`.
- One job held on `--dependency=afterok` merged them into `live`, then ran
  `update_nightly --from 20261126 --max-new 11 --telemetry-done` (new option, `9352a6e`).
  Times: `psf_shape` redo 53 s, thermal 451 s, `optical_state` 949 / 1354 / 1459 /
  1628 s for `22_12` / `50_34` / `50_34` miw / `50_34_rbr`. The four `optical_state`
  steps are 1.5 h of the 1.7 h job; shard them next time.
- `m1m3_thermal_r2` for 20261129 failed on an EFD connection reset (`ClientPayloadError`)
  and the builder still exited 0, so `snapshots/20261209` was cut without it. Rerun for
  that night on an interactive node, then `snapshots/20261209b`. **The thermal builder's
  failures are not in `fetch_log`**, so the update's end-of-run error list misses them;
  grep the log for `FAILED`.
- Left: `snapshots/20261209` (superseded by `20261209b`), `20261016` and `20261025` are
  outside retention; remove with Aaron's OK.

### State on 2026-12-06: `current` was `snapshots/20261206`, through 20261114

`snapshots/20261206` (md5 `31e3cfb2acb74023f14aecd0a4d2433f`, 6,018,314,240 B) is
`20261204` plus the `dlut` group; the nights 20261126 to 20261205 carry `dlut` only.

### State on 2026-12-04: `current` was `snapshots/20261204`, through 20261114

`snapshots/20261204` is `20261118` plus the `m1m3_support` group; no new nights.

### State on 2026-11-21: `current` was `snapshots/20261118`, through 20261114

- `snapshots/20261118` (md5 `f0b739dc5d196550cfed03d311e7981b`) holds every group,
  `m1m3_thermal_r2` and `optical_state` for all 4 variants through 20261114, with no
  `fetch_log` errors from 20261026 on.
- The 2026-11-11 run failed after its telemetry step on two bugs, fixed in `f314109`
  (thermal builder took no comma list; `open_loop.cwfs_fwhm` lacked `aos/code` on its
  path) and `71f5848` (thermal manifest written while the build held the database). The
  first snapshot copy, on 2026-11-17, hit `OSError: Remote I/O error` reading `live`
  during a WEKA fault on `/sdf/data`; the copy of 2026-11-18 succeeded.
- EFD queries off Nublado need `EFDAUTH=$HOME/.lsst/efdauth.json`; Segwarides credentials
  give "authorization failed". `update_nightly.sh` sets it.
- Left: an empty `snapshots/20261117/` with a 0-byte `aos_efd.duckdb` (remove, with
  Aaron's OK).

Next: run the update once ConsDB has nights after 20261114 (none through 20261119 on
2026-11-21) with `update_nightly.sh --mode batch`, then propose
the `scrontab` entry.

After each snapshot, rerun the glass-minus-air table in `docs/schema.md` (section
`m1m3_thermal_r2`) and paste in its rows and end date. It reads the current build and ConsDB,
under a minute on an interactive node:

```bash
cd ~/notebooks/rubin-work && \
    python -m rubinwork.products.value_added.builders.glass_minus_air --from 20260101
```

`builders/update_nightly.py` brings `v1/live` up to the last finished night and cuts a
snapshot. `builders/update_nightly.sh --mode local|batch` runs it, logging to
`value_added/logs/update_<timestamp>.out`. The docstring lists the steps.

```bash
cd ~/notebooks/rubin-work/rubinwork/products/value_added/builders && \
    ./update_nightly.sh --mode batch
```

Decisions, 2026-11-11:

- **Scheduling:** run by hand (or one sbatch) for now; a `scrontab` entry once a few runs
  are clean. Batch nodes reach the EFD, so the whole update runs under Slurm.
- **New nights** are ConsDB nights after the last night with `trim` recorded `ok`, or from
  `--from`. More than `--max-new` (7) is refused.
- **Redo:** the 3 nights before the first new one get `psf_shape` refetched and
  `optical_state` rebuilt, for ConsDB PSF metrics and corner-WFS quicklook that land late.
  EFD groups and `m1m3_thermal_r2` are not redone; EFD data does not arrive late.
- **Snapshot:** after every fully successful run, `snapshots/<run date YYYYMMDD>`
  (`b`, `c` ... for a second run that day), manifest, `current` moved. A failed step means
  no snapshot and `current` unchanged. Snapshots outside retention (last 7 plus the last of
  each month) are printed, never deleted.
- **Scope:** `visit_telemetry` (all groups), `m1m3_thermal_r2`, `optical_state` for every
  registered variant. `fam_dz` is not nightly; it follows a new `fam_tables` build.

Tried and rejected:

- **`--resume` on the telemetry step.** `tweak` and `hexhist` need `trim` fetched in the
  same pass, so a resumed night whose `trim` is done fails both. New nights have nothing
  to skip anyway.
- **A sharded catch-up.** The apparent gap after 20260714 is a shutdown: ConsDB has only 9
  nights with exposures between 20260715 and 20261103 (20261026 onward). One
  `--from 20261026 --max-new 16` run covers it.
- **Trusting builder exit codes alone.** A group that fails is logged `error` in
  `fetch_log` and the builder still exits 0; the update lists those rows at the end.

## Rebuilding

Shards are written per night-range and merged, because DuckDB's file lock is process-wide
and excludes readers as well as writers — several processes cannot write one database file.

```bash
cd ~/notebooks/rubin-work/rubinwork/products/value_added/builders
./run_build.sh --what telemetry --groups sonic --day-obs 20250415-20261103 --chunk 24 \
    --mode batch \
    --shard-dir /sdf/group/rubin/u/roodman/LSST/rubin-work/products/value_added/v1/_work/shards
cd ~/notebooks/rubin-work/value_added
python -m rubinwork.products.value_added.builders.merge_db_shards \
    --db /sdf/group/rubin/u/roodman/LSST/rubin-work/products/value_added/v1/live/aos_efd.duckdb \
    --shards '/sdf/group/rubin/u/roodman/LSST/rubin-work/products/value_added/v1/_work/shards/telemetry_<timestamp>_*.duckdb'
```

`run_build.sh --what thermal` shards `m1m3_thermal_r2`, which the merge now carries.

**Always pass `--db` to the merge.** Without it the merge opens the catalog default,
`current`, which is a read-only snapshot, and fails with "Permission denied".

**Both builders run in batch.** The USDF EFD answers from milano batch nodes (tested
2026-11-04 on sdfmilan191, and by the 16-shard `sonic` build that day). There
`lsst.summit.utils.getSite` finds no site and `makeEfdClient` refuses, so
`telemetry_clients.make_efd_client` then sets `EXTERNAL_INSTANCE_URL` to the USDF RSP and
retries. Earlier docs said the EFD did not resolve from batch; the failure was this site
check, not the network.

Wall time per night is dominated by the `trim` group, and it is wildly uneven — most nights
finish in tens of seconds while the worst take close to an hour, scaling with the number of
`degreeOfFreedom` events rather than with the exposure count. Budget for the tail: a night
of about 1,800 exposures has taken roughly 3,200 s (53 min) for `trim` alone. Use `--resume`,
which skips any `(day_obs, group)` pair already recorded `ok` or `empty`, so an interrupted
build restarts without refetching. Do not wrap the build in an external `timeout` shorter
than the tail — killing it mid-transaction rolls the night back and leaves a write-ahead log
behind with no committed rows.

**Batch submission is a hard must-ask** — see the root `CLAUDE.md`.
