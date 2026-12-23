# Telemetry inventory — what exists, where it comes from, and what reaches the tables

> **Status:** current · **Last updated:** 2026-10-20 · **Kind:** reference (telemetry inventory)

Every per-visit telemetry quantity used in the AOS work: its name in the Consolidated
Database (ConsDB) transformed Engineering Facility Database (EFD) or in the raw EFD,
whether it is documented, its measured coverage on Full Array Mode (FAM) exposures, its
units, and which source a fetch should prefer.

All coverage figures were measured on 2026-09-08, the LUT / Trim / Tweak figures in §4 on
2026-09-09, and the hexapod-topic identity, compensation-mode and ConsDB-column
identification in §4 on 2026-09-10, against `param_set`
`fam_danish_1_2_0_wep17_6_1_refitWCS_bin2x` — 3385 FAM visits, `day_obs` 20250415 to
20260713 — using the USDF ConsDB at `https://usdf-rsp.slac.stanford.edu/consdb`. Samples
of 400–500 visits are the most recent ones unless stated.

**Read this first:** some telemetry simply did not exist early in commissioning and was
added gradually through 2025. A low coverage figure below is often that history, not a
bug. Filling those visits with NaN is the intended behaviour.

## The short version

| what | source to use | why |
|---|---|---|
| Environmental Sensor System (ESS) air temperatures | **ConsDB** | 88.6% on FAM exposures, one bulk query |
| Wind and airflow | **ConsDB** | 88.6%; was unused, now fetched by `run_attach_telemetry.py` |
| TMA truss temperatures | **ConsDB** | 88.6% |
| M1M3 elevation LUT, M2 gravity LUT | **ConsDB** | 400/400 sampled FAM visits |
| **Hexapod LUT (both hexapods)** | **EFD, as-of-time** | ConsDB covers 7.7% (camera) and 0.0% (M2) of FAM exposures |
| **Trim (all 50 DOF)** | **EFD, as-of-time** | **0% on FAM exposures in ConsDB** — no ConsDB path exists |
| **Compensation mode** | **EFD, as-of-time with a days-long lookback** | a state-change event, not per-exposure telemetry; says whether the LUT was actually applied |
| Tweak | **derived** | no topic or property exists; difference consecutive Trim (0.0 where no correction was applied) |
| M1M3 spatial gradients | **value-added database** (`visit_telemetry`) | not in the transform, and the build-time plane fits were wrong on reduced-thermocouple visits |
| Camera-body temperatures | **EFD** | not in ConsDB at all |
| Mirror stress | neither | 0% in ConsDB on FAM exposures |

## 1. What actually reaches `visits.parquet` today

The combined `output/fam_processing/<P>/visits.parquet` has **405 columns**, of which 228 are the mirror
LUT axial forces and 110 the commanded degrees of freedom. Measured finite fractions:

| group | columns | finite | notes |
|---|---|---|---|
| ESS air temps | `cam_air_temp`, `m2_air_temp`, `m1m3_air_temp`, `outside_temp` | 94.3% (`cam_air_temp`) | deg C |
| derived deltas | `m2_delta_t`, `dome_delta_t`, `cam_m1m3_delta_t` | as above | deg C, differences of the four |
| M1M3 gradients | `x_gradient`, `y_gradient`, `z_gradient`, `radial_gradient` | 3,006 of 3,385 visits (`danish_1_2@20261014`) | deg C per m; joined from the value-added database's `visit_telemetry`, not recomputed |
| TMA truss | `tma_truss_temp_pxpy`, `tma_truss_temp_mxmy` | **0% in the two oldest 2025 chunks** | deg C |
| camera body | 26 `cam_*Temp` columns | 98.6% | deg C; **combined table only** |
| pointing | `alt`, `az`, `ra`, `dec`, `rotTelPos` | — | **rad** |
| pointing | `rotator_angle`, `rotator_angle_source` | — | deg; source is `rotTelPos`, `consdb` or `missing` |
| identity | `visit`, `day_obs`, `seq_num`, `band`, `science_program`, `mjd` | — | |
| donut counts | `n_donuts`, `n_detectors`, `median_blur_arcsec`, `visit_quality_pass` | — | arcsec for the blur |
| hexapod LUT | 10 `lut_dof0..9` | 100.0% camera, 98.5% M2 | µm (z, x, y), **deg** (u, v); see §4 |
| mirror LUT | 156 `m1m3elev_*`, 72 `m2grav_*` | 400/400 sampled | N, axial force |
| Trim | 50 `dof0..49` | 100.0% | µm, deg (hexapod tilts); see §7 |
| Tweak | 50 `tweak_dof0..49`, `dof_event_id` | 99.7%, 77.1% | derived from Trim; see §4 |
| wind / airflow | 8 `wind_*`, `sonic_temperature` | 88.6% | m/s, deg, deg C |

### Camera-body temperatures are combined-table only, by design

`run_backfill_camera_telemetry.py` writes a per-chunk `camera_telemetry.parquet` sidecar
and `--merge` joins it into the **combined** `visits.parquet` only, deliberately leaving
the expensive per-chunk `mktable` outputs untouched. Measured: **28 `cam_*` columns in the
combined table, 2 per chunk.**

The consequence is a real trap: **re-running `combine_visits` drops all 28 columns**, and
they have to be restored with `--merge --skip-produce`. The unified attach script
(§6) removes this fragility.

One column is dead: **`cam_DomeXMinusTemp` is 0.0% finite** across all 3385 visits, while
its sibling `cam_DomeYMinusTemp` is 98.6%. Either the sensor does not exist or the field
name is wrong.

### Where camera temperatures come from

**ConsDB has no camera-interior temperatures.** Its two camera-related thermal sources are
ESS air and structure sensors:

- `mt_salindex111_temperature_0_mean` = `cam_air_temp` is the **camera inlet air** (ESS
  Camera-ESS01, "Camera inlet plane"), not the camera body.
- `mt_salindex1_temperature_0..7_mean` = `cam_hex_temp_0..7` are **camera hexapod struts
  7–12 and rotator motors 1–2** (MTCameraAssembly-ESS01): mount and rotator, not camera body.

The camera-body temperatures are **raw-EFD only**: measurement
`lsst.MTCamera.utiltrunk_body` (no `sal` in the name) in the InfluxDB database
`lsst.MTCamera`, not the main `efd` database, so they need a second client:
`EfdClient("usdf_efd", db_name="lsst.MTCamera")`. Querying `lsst.sal.MTCamera.*` returns 0
rows, and `EfdClient` then reports the misleading "Topic ... not in EFD schema" (it only
validates when the result is empty). About 25 temperature fields, each with a `_state`
flag, named in ts_xml `MTCamera/utiltrunk_body.avsc`: `CamBody{XPlus,YPlus,YMinus}Temp`,
`CamHous*`, `BackFlng*`, `ShrdRng*`, `L1*` and `L2*` lens, `Dome*`, `VPPlenumInTemp`,
shutter and charger return air, `AmbAirtemp`, and the aggregate `AverageTemp`, the most
useful single value. `rubinwork/common/visit_telemetry.py` fetches them (`CAM_TOPIC`,
`CAM_DB`).

The camera-body sensors are strongly collinear with `AverageTemp`, so machine-learning
permutation importance splits the credit and each one looks weak; per-sensor Spearman
correlations rank them more cleanly. The result against the agreement of the FAM coadds with the Measured Intrinsic Wavefront (MIW) is in
[`../miw_origin/coadd.md`](../miw_origin/coadd.md#camera-temperature-and-miw-agreement-2026-08-25).

## 2. ConsDB structure — pivoted versus unpivoted

Two shapes, and the difference matters for both querying and documentation.

**Pivoted** — `efd_lsstcam.exposure_efd`, one row per exposure, real named columns.
Documented in the [`efd_lsstcam` schema browser](https://sdm-schemas.lsst.io/efd_lsstcam.html)
with types and units.

**Unpivoted** — `efd_lsstcam.exposure_efd_unpivoted`, one row per
(exposure, property, field). The schema browser documents only its **7 generic columns**
(`day_obs`, `seq_num`, `exposure_id`, `property`, `field`, `value`, `created_at`) and gives
**no controlled vocabulary for `property`**. So the property names below are undocumented
and were found with `SELECT DISTINCT property`, which returns 13 values.

The six AOS array properties:

| property | quantity | fields per exposure |
|---|---|---|
| `mt_logevent_aggregated_dof` | Trim, `aggregatedDoF0..49` | 50 |
| `mt_m1m3_applied_elevation_forces_mean` | M1M3 elevation LUT, `zForces` | 156 |
| `mt_m1m3_applied_azimuth_forces_mean` | M1M3 azimuth LUT | 156 |
| `mt_m1m3_applied_thermal_forces_mean` | M1M3 thermal LUT | 156 |
| `mt_m2_axial_force_lut_gravity_mean` | M2 gravity LUT, `lutGravity` | 72 |
| `mt_m2_axial_force_lut_temperature_mean` | M2 thermal LUT | 72 |

### Two ConsDB query bugs to route around

- `WHERE science_program LIKE 'BLOCK-T539%'` returns **HTTP 500**. Use exact `=` and
  filter client-side after `SELECT DISTINCT science_program`.
- A cross-database `LEFT JOIN` between `cdb_lsstcam` and `efd_lsstcam` returns **HTTP
  500**. Same-database joins are fine. Split into two queries.

## 3. Environmental telemetry — ConsDB, and wind is free

Measured on the 500 most recent FAM visits, all in `efd_lsstcam.exposure_efd`:

| ConsDB column | our name | finite | range | unit |
|---|---|---|---|---|
| `mt_salindex111_temperature_0_mean` | `cam_air_temp` | 88.6% | 8.19–17.93 | deg C |
| `mt_salindex112_temperature_0_mean` | `m2_air_temp` | 88.6% | 7.34–17.05 | deg C |
| `mt_salindex113_temperature_0_mean` | `m1m3_air_temp` | 88.6% | 8.78–18.99 | deg C |
| `mt_salindex301_temperature_0_mean` | `outside_temp` | 88.6% | 7.12–18.25 | deg C |
| `mt_salindex122_temperature_6` | `tma_truss_temp_pxpy` | 88.6% | 8.07–17.26 | deg C |
| `mt_salindex110_sonic_temperature_mean` | `sonic_temperature` | 88.6% | 10.53–19.57 | deg C |
| `mt_salindex110_wind_speed_magnitude_mean` | `wind_speed_inside` | 88.6% | 0.30–16.95 | m/s |
| `mt_salindex301_airflow_speed_mean` | `wind_speed_outside` | 88.6% | 0.82–11.55 | m/s |
| `mt_salindex301_airflow_direction_mean` | `wind_dir_outside` | 88.6% | 3.38–354.15 | deg |
| `mt_salindex110_wind_speed_0_mean` | `wind_inside_x` | 88.6% | −2.55–4.67 | m/s |
| `m1m3_stress` | `m1m3_stress` | **0.0%** | — | |
| `m2_stress` | `m2_stress` | **0.0%** | — | |

**Wind and airflow are fully available and currently thrown away.**
`common/consdb_efd.py` already defines all seven wind columns plus
`sonic_temperature`, but nothing in the FAM pipeline calls that module, so none of them
reach `visits.parquet`. Adding them is a one-line change to the attach script's column
list — no new query.

The uniform 88.6% is the commissioning-history effect: these are present for recent
visits and absent for the earliest ones.

**ESS channel locations** are in `lsst-ts/ts_config_ocs`, `ESS/v8/_init.yaml` (`csc_name`
and location per `sal_index`). **The `sal_index` values were renumbered in about
February–March 2026:** old 1 → 121, 101 → 111, 102 → 112, 103 → 113, 205 → 110. The
`mt_salindexN_*` column holding a given sensor therefore changes across that boundary,
which matters for any query spanning it.

## 4. Commanded degrees of freedom

`visits.parquet` (405 columns) carries the Trim, the Tweak and the hexapod LUT, all
attached by the `attach_telemetry` rule. `fits.parquet` (456 columns) and the
measured-intrinsic refit `fits.parquet` (653) carry **none** of them — join on
`(day_obs, seq_num)` to get them.

### Which columns are LUT, which are Trim, which are Tweak

The three are different physical quantities and are not interchangeable. A physical
hexapod position is **LUT + Trim**; neither term alone is the position.

| quantity | columns in `visits.parquet` | source | units | coverage |
|---|---|---|---|---|
| **LUT**, hexapods | `lut_dof0..lut_dof9` | EFD `lsst.sal.MTHexapod.logevent_compensationOffset` | µm (z, x, y), deg (u, v) | 100.0% camera, 98.5% M2 |
| **LUT**, mirrors | `m1m3elev_0..155`, `m2grav_0..71` | ConsDB `mt_m1m3_applied_elevation_forces_mean`, `mt_m2_axial_force_lut_gravity_mean` | N (axial force) | 400/400 sampled |
| **Trim**, all 50 DOF | `dof0..dof49` | EFD `lsst.sal.MTAOS.logevent_degreeOfFreedom`, `aggregatedDoF0..49` | µm (positions, bending), **deg** (hexapod u, v) | 100.0% |
| **Tweak**, all 50 DOF | `tweak_dof0..tweak_dof49` | derived, `Trim_i - Trim_(i-1)` | same as Trim | 99.7% |
| Trim source event | `dof_event_id` | the `visitId` of the source `degreeOfFreedom` event | — | 77.1% |

`lut_dof*` is ordered to match the first 10 entries of the 50-DOF OFC state — `lut_dof0..4`
are M2 hexapod (z, x, y, u, v) and `lut_dof5..9` the camera hexapod — so `lut_dof5` pairs
with Trim `dof5`, both camera-hexapod dz in µm.

**LUT and Trim share units, so they add directly.** The hexapod tilts, `lut_dof3,4,8,9`
and Trim `dof3,4,8,9`, are both in **deg**. This corrects an earlier version of this page,
which said the Trim tilts were arcsec. Section 7 gives the evidence.

The mirror LUT is in axial **force** (N), not bending amplitude — `dof_telemetry.fetch_mirror_lut_for_visits`
converts. It has never been changed from the mirror-lab values, so for v-mode work
dominated by hexapod motion it can be treated as constant.

LUT and Trim are substantially **anti-correlated** on the camera-hexapod dz axis, i.e. the
AOS Trim partly undoes the LUT. Over n = 3385 visits: LUT std 1362 µm, Trim std 1405 µm,
LUT+Trim std 997 µm. A quantity built from Trim alone therefore has the wrong variance,
not merely a missing offset.

### Terminology — the three are different quantities

Per `../../notes/claude-memory/aos-dof-terminology.md`:

- **optical_state** — DOF recovered from the measured wavefront deviation through the
  sensitivity-matrix SVD. Computed here, not telemetry.
- **Tweak** = `PID(optical_state)` — the per-iteration correction MTAOS emits.
- **Trim** — the accumulated offset, `Trim_(i+1) = Trim_i + Tweak`, reported by the EFD
  topic `lsst.sal.MTAOS.logevent_degreeOfFreedom` as `aggregatedDoF0..49`.

**Tweak has no EFD topic and no ConsDB property.** It is derived by differencing
consecutive Trim values, `Tweak_i = Trim_i - Trim_(i-1)`.

The `event_id` array returned by `dof_telemetry.fetch_aggregated_dof_for_visits` (the `visitId`
of the source `degreeOfFreedom` event) distinguishes the two cases that matter:

- consecutive visits sharing one event mean the AOS applied **no new correction**, so
  Tweak is **0.0** — a real measurement, not missing data;
- **NaN** is reserved for genuinely unknown values: the first visit of a chunk, or one
  whose Trim or event id could not be resolved.

Measured on `20260514_20260731` (54 visits): 53 known, 8 with a non-zero correction, 45
with none applied, 1 NaN (the first visit). The round-trip invariant
`Trim_i = Trim_0 + cumsum(Tweak)` holds to 1e-6 in DOF units, confirming Trim and Tweak
are mutually consistent.

### ConsDB carries Trim, but never on FAM exposures

Coverage of `mt_logevent_aggregated_dof` by `img_type`, joining
`exposure_efd_unpivoted` against `cdb_lsstcam.exposure`, all exposures since 2025-04:

| `img_type` | exposures with Trim |
|---|---|
| `science` | 46 562 |
| `acq` | 183 |
| `dark` | 10 |
| **`cwfs`** | **6** |
| `engtest` | 5 |
| `flat` | 1 |

FAM visits are `img_type='cwfs'`. An `exposure_id` join therefore recovers Trim for
**1 of 3385** visits. `visit1_efd_unpivoted` behaves identically (0 of 600 sampled).

The same gate applies to the *documented* pivoted hexapod columns. Measured on 3000
science, 156 cwfs and 777 acq exposures since 2026-06:

| ConsDB column | quantity, unit | science | cwfs | acq |
|---|---|---|---|---|
| `camera_hexapod_aos_corrections_{x,y,z}` | Trim, camera hexapod, µm | 32.7% | **0.0%** | **0.0%** |
| `camera_hexapod_aos_corrections_{u,v,w}` | Trim, camera hexapod, deg | 32.7% | **0.0%** | **0.0%** |
| `m2_hexapod_aos_corrections_*` | Trim, M2 hexapod, µm / deg | 32.7% | **0.0%** | **0.0%** |
| `camera_hexapod_compensation_offset_z` | hexapod **LUT**, µm | 5.0% | 7.7% | 3.6% |
| `m2_hexapod_compensation_offset_z` | hexapod LUT, µm | 1.4% | 0.0% | 0.6% |
| `mt_hexapod_uncompensated_position_z_mean` | raw hexapod position | **0.0%** | 0.0% | 0.0% |

Note the three distinct behaviours. `aos_corrections` and `aggregated_dof` are both
**Trim** and are science-gated, landing on *exactly the same* exposures.
`compensation_offset` is the **hexapod LUT** — the ConsDB name does not contain the word
LUT — is low everywhere, and is *not* img_type-gated. `mt_hexapod_uncompensated_position_*`
is unpopulated everywhere, and additionally carries no `salIndex` distinction, so it could
not separate the two hexapods even if it were filled.

That last row names a *different* column from the hexapod's `uncompensatedPosition` event.
`aos_corrections` **is** `uncompensatedPosition` — see
[what the ConsDB hexapod columns actually hold](#what-the-consdb-hexapod-columns-actually-hold)
below. There is **no ConsDB column for `compensatedPosition`** at all.

Because the ConsDB hexapod LUT reaches only 7.7% of `cwfs` exposures for the camera
hexapod and 0.0% for M2, the pipeline takes the **EFD** route instead
(`lsst.sal.MTHexapod.logevent_compensationOffset`, via
`dof_telemetry.fetch_hexapod_lut_for_visits`), which resolves 100.0% and 98.5% of FAM visits
respectively. These are the `lut_dof0..9` columns tabulated above.

The OFC DOF layout uses only 5 hexapod axes per hexapod (z, x, y, u, v); ConsDB also
carries `w`, which `consdb_efd.HEX_AXES` correctly drops.

### The hexapod position identity — three EFD topics, two routes to the LUT

`MTHexapod` publishes the hexapod position three ways. All are indexed SAL events:
**`salIndex = 1` is the camera hexapod, `salIndex = 2` is M2**.

| EFD topic | quantity | fields |
|---|---|---|
| `lsst.sal.MTHexapod.logevent_uncompensatedPosition` | the AOS Offset (**Trim**) alone | `x, y, z` µm; `u, v, w` deg |
| `lsst.sal.MTHexapod.logevent_compensationOffset` | the **LUT** alone | same |
| `lsst.sal.MTHexapod.logevent_compensatedPosition` | LUT + Trim, the physical position | same |

These satisfy `compensatedPosition = uncompensatedPosition + compensationOffset`
**exactly**. Measured on `day_obs = 20260513` by a two-stage nearest-time match (LUT onto
uncompensated, then compensated onto that sum) over 427 camera-hexapod and 261 M2 event
triples: max residual **0 µm on x, y, z and 0 deg on u, v, w** for both hexapods, at both
1 s and 5 s match tolerance, and unchanged when restricted to compensation-enabled events.

Two consequences:

- The hexapod LUT has **two independent EFD routes** — read `compensationOffset` directly,
  or difference `compensatedPosition − uncompensatedPosition`. The pipeline uses the
  former; the latter is a valid cross-check.
- The **match tolerance matters, and a single-stage match is not equivalent.** Matching
  `compensatedPosition` against `uncompensatedPosition` alone leaves a residual at 5 s that
  the two-stage form does not, because a straddled hexapod move breaks the pairing. Any
  reimplementation should reproduce the two-stage form before trusting a nonzero residual.

### Compensation mode gates whether the LUT was applied

`lsst.sal.MTHexapod.logevent_compensationMode` (field `enabled`) says whether the hexapod
was actually applying its LUT. When disabled, `compensationOffset` still publishes a
computed LUT that the hexapod **did not apply**, so LUT + Trim is not the physical position
for that exposure.

It is a **state-change event, not per-exposure telemetry** — 9 events for the camera
hexapod over a 7-day window around 20260513. It therefore needs an as-of lookup with a
days-long lookback; a per-exposure join returns nothing, and taking the first `True` in a
window gives the wrong switch time.

Measured on `20260513` (822 exposures): **737 enabled, 85 disabled** — but the 85 are
entirely `bias` (25) and `dark` (60) frames. All 510 `science`, 114 `acq`, 110 `cwfs` and 3
`flat` exposures had the LUT applied. The mode took effect at 2026-05-13 21:32:33 UTC,
before the first on-sky exposure.

Measured across the **whole FAM sample** — 3385 visits over 106 nights,
`day_obs` 20250415–20260713 — the mode resolved for 3385 of 3385 visits and **zero were
taken with compensation disabled**, on either hexapod. The window does contain plenty of
disable events (883 camera, 1127 M2 of 1711 and 2216 total), so the check is not vacuous:
the disables simply fall outside FAM exposures. The stored `lut_dof0..9` is therefore an
applied LUT for every FAM visit, and LUT + Trim is the physical position throughout.

### What the ConsDB hexapod columns actually hold

Identified by **measurement**, not from the names — each ConsDB column was compared
as-of `obs_start` against all three MTHexapod topics on 20260513, and the best match taken:

| ConsDB column family | is actually | margin over runner-up |
|---|---|---|
| `{camera,m2}_hexapod_aos_corrections_*` | `uncompensatedPosition` — the accumulated Offset (**Trim**) | 6/6 translation axes, runner-up wrong by 11× to 264× |
| `{camera,m2}_hexapod_compensation_offset_*` | `compensationOffset` — the **LUT** | 6/6 axes |
| `mt_hexapod_uncompensated_position_*_{mean,max,min}` | unidentifiable — 0.0% populated, no `salIndex` | — |

The name `aos_corrections` suggests a per-iteration correction; it is not. It is the
running total, and its magnitudes (thousands of µm on x and y) are a standing alignment,
not a nightly correction.

**Where ConsDB is populated, the values are correct.** The apparent LUT disagreement is a
*sampling* effect, not a different reduction: the as-of-`obs_start` difference on camera-x
is 9.903 µm median, but comparing against the best-matching event *inside* the exposure
window gives **1.22 µm** (camera x), 1.159 µm (y), 0.02978 µm (z), and **exactly 0** on all
M2 axes — against a nightly LUT range of 1959 µm (x), 1730 µm (y) and 4000 µm (z). It is
the same stream read at a slightly different instant.

The same rule shows up on Trim. Of 123 exposures on 20260513 carrying both a ConsDB and an
EFD `dof5`, 113 agree to 1e-6 µm and 10 disagree; on **all 10**, exactly one MTAOS
`degreeOfFreedom` event fell inside the exposure window and the ConsDB value equals that
event. So the transform takes an event from *inside* the exposure, not the most-recent
event before it.

**Coverage, not arithmetic, is the reason to prefer the EFD.**

### It is not about closed-loop operation, and not about time coverage

Both plausible explanations were tested and fail:

- **Closed loop.** `BLOCK-T539` (`infocus_initial_alignment`, `acq`/`cwfs`, MTAOS
  demonstrably running) has Trim on **3 of 900** exposures; `BLOCK-T539_hexapods` on **0
  of 632**. The 3 that do are metadata-identical to hundreds that do not — same
  `img_type`, `exp_time=30.0 s`, `target_name=Rubin_SV_225_-40`,
  `observation_reason=infocus_initial_alignment`.
- **Time coverage.** On `day_obs=20251214` a FAM block ran mid-night at `seq_num`
  745–1067. That night had 198 exposures carrying Trim, **187 of them interleaved inside
  that span**, and **zero** on any of the 8 FAM exposures. Two other mid-night FAM nights
  (`20260409`, `20260419`) show the same zero intersection. FAM does not always run first
  in the night, so time of night is not the discriminator — `img_type` is.

**The EFD data is present.** Querying `lsst.sal.MTAOS.logevent_degreeOfFreedom` directly
for 2026-07-11:

| window (UTC) | MTAOS events | dof5 range (µm) |
|---|---|---|
| FAM block, 23:00–24:00 | **52** | −1481.83 … 1518.17 |
| science, 00:13–01:13 | 31 | −342.19 … −119.72 |

More events during FAM than during science, over a far wider excursion — as expected,
since FAM deliberately offsets the optical state.

**Likely mechanism.** On a science night Trim lands on a strict subset of science
exposures (247 of 822 on 2026-07-11), spaced about every third `seq_num`, consistent with
"an MTAOS event fell inside this exposure's window". Combined with 0% on `cwfs`/`acq`
despite 52 events in that hour, the transform appears to (a) require the event to fall
within the exposure window rather than doing an as-of-most-recent lookup, and (b) apply a
science-visit selection that excludes AOS image types.

**Consequence for code:** the as-of-time EFD lookup in
`dof_telemetry.fetch_aggregated_dof_for_visits` — anchor on ConsDB `obs_start` (TAI), then
`getMostRecentRowWithDataBefore` on the topic — is **required**. It must not be
"simplified" into a ConsDB join. The same holds for the hexapod LUT via
`dof_telemetry.fetch_hexapod_lut_for_visits`.

**Trim and the hexapod LUT are EFD-only in the AOS pipeline.** ConsDB is used for these
two quantities in exactly one place: `consdb_efd.collect_consdb_telemetry` populates
`dof0..49` from `mt_logevent_aggregated_dof` and `lut_dof0..9` / `trim_hex_dof0..9` from
`HEX_LUT_COLS` / `HEX_TRIM_COLS`, and that is reachable only with `dof=True, hexapod=True`.
The FAM path never sets them: `run_attach_telemetry.py` takes both groups from the EFD, and
its `hexlut` and `trim` groups have no ConsDB branch. The ConsDB variant is kept as a
deliberate cross-check, not as a source for the tables.

ConsDB `obs_start` remains the *time anchor* for both EFD lookups. That is not a ConsDB
data path for Trim or the LUT — it supplies only the exposure timestamp.

### The mirror LUTs, by contrast, join perfectly

On the same FAM exposures where Trim fails:

| property | coverage | fields |
|---|---|---|
| `mt_m1m3_applied_elevation_forces_mean` | **400/400** sampled visits | 156 axial forces |
| `mt_m2_axial_force_lut_gravity_mean` | **400/400** sampled visits | 72 axial forces |

So the exposure rows themselves exist in the transform; the gap is specific to the AOS
Trim quantities. `dof_telemetry.fetch_mirror_lut_for_visits` converts these axial forces to
bending-mode amplitudes with ts_ofc `BendModeToForce.bending_mode`, mapping to DOF 10–29
(M1M3) and 30–49 (M2).

**Unverified assumption**, carried in that function's own docstring: that the EFD force
arrays share the actuator order of the ts_ofc influence matrix, and that `bending_mode`
returns at least 20 modes per mirror. Worth checking before the bending amplitudes are
trusted quantitatively.

## 5. EFD time windows — currently inconsistent

`summit_utils` provides `getEfdData`, which builds the query window for you (from a
`dayObs`, an explicit begin/end, a timespan, a TMA event, or a Butler exposure record)
with `prePadding` / `postPadding`. In this repo it is used in **one** file,
`guider/roi_quality/code/guider_utils.py`. Six files call the raw `select_time_series` and build their
own window; `expRecordToTimespan` is used nowhere.

The result is four unreconciled padding conventions for the same job:

| file | padding |
|---|---|
| `common/ess_telemetry.py` | `DEFAULT_TEMP_WINDOW = 0.2 s` |
| `olr/code/nightly_table.py` | `time_window` and `temp_time_window` both 0.2 s |
| `aos/code/run_backfill_camera_telemetry.py` | `--pad-sec`, default 120 s |
| `common/dof_telemetry.py` | `buffer_hours` plus a 60 s tail |

A 600× spread. Some variation is legitimate — a high-rate M2 `axialForce` stream needs a
different window than a slow ESS temperature — but at present it is accidental and
undocumented rather than reasoned.

Two reasons `getEfdData` is not a drop-in replacement:

- **It queries one window per call.** For 3385 visits that is 3385 round-trips.
  `dof_telemetry` and `common/ess_telemetry.py` deliberately query **once per night in
  bulk** and then do
  as-of lookups in memory; that is the fix for what previously ran the OLR night table out
  of batch wall time.
- **`expRecordToTimespan` needs a Butler `DimensionRecord`**, whereas everything here
  anchors on ConsDB `obs_start`/`obs_end`, often with no Butler client in hand. It is also
  **deprecated** in `efdUtils` (removal after `w_2026_01`) and now lives in
  `lsst.summit.utils.dateTime`.

`makeEfdClient` and `getMostRecentRowWithDataBefore` *are* used consistently and should
stay.

## 6. Where the code lives, and where it is going

Today, all of it is under `aos/code/` even though six topics query the EFD or ConsDB:
**29 tracked Python files across `aos`, `olr`, `blocks`, `optatmo`, `guider` and `common`
mention EFD or ConsDB, and 16 of them construct their own client.** Duplicated concretely:
12 hardcoded ConsDB URL literals in two forms
(`http://consdb-pq.consdb:8080/consdb` ×7, `https://usdf-rsp.slac.stanford.edu/consdb` ×5)
and token-file handling reimplemented in 5 files.

The in-pod URL has since been retired (October 2026): ConsDB is reachable only through
the Gafaelfawr ingress `https://usdf-rsp.slac.stanford.edu/consdb`, with an RSP token
carrying the `read:tap` scope, kept in `~/.lsst/consdb_token`. `make_consdb_client`
remaps any old in-pod URL to the ingress.

| module | role |
|---|---|
| `common/dof_telemetry.py` | Trim, hexapod LUT and mirror LUT fetchers; the force-to-bending-mode conversion; the Tweak derivation |
| `common/consdb_efd.py` | ConsDB transformed-EFD bulk path |
| `common/visit_telemetry.py` | per-visit wind and camera-body temperatures |
| `aos/code/aos_state.py` | per-visit state helpers, `DOF22` |
| `aos/code/fam_processing/run_attach_telemetry.py` | the unified attach: every group, per-chunk sidecar plus merge |

Client construction is shared: `common/telemetry_clients.py` holds the URLs, token handling
and `make_efd_client` / `make_consdb_client`. Re-export shims remain at
`aos/code/aos_trim.py` and `aos/code/aos_consdb_efd.py` for untracked notebooks.

`run_attach_telemetry.py` needs a node where the EFD and ConsDB resolve: the RSP terminal or
a slaciana/slacrd interactive node, **not** a batch node. That is why `attach_telemetry` is
excluded from the Snakemake batch mode.

The M1M3 spatial gradients are read from the value-added database on **every** build, not
only in batch (`visit_telemetry` group `gradients`,
[`../../value_added/docs/schema.md`](../../value_added/docs/schema.md)): recomputing them
per build fitted 30-second thermocouple bins that were badly constrained whenever a sensor
was missing, which corrupted 1,539 of 3,006 visits with gradients in the
`danish_1_2@20261013` build (Aaron, 2026-10-13). The camera-body temperatures are still
fetched from the EFD, and are read from the database only in batch jobs, where the EFD does
not resolve. That database supersedes the earlier plan
for a private per-visit cache of EFD-only AOS quantities. The M1M3 gradients are expected in
the official ConsDB transform eventually, but the stated plan as of 2026-08 was not to
backfill earlier visits, so the value-added copy remains the only source for those.

## 7. Units and time scales — the verified record

Checked 2026-10-19 against the EFD, ts_xml, ts_ofc and sdm_schemas, in study
[`value_added/compare_trim_consdb`](../../value_added/compare_trim_consdb/study.md).
**Trust the measurements here over any single document: the documents disagree.**

### Hexapod tilts (DOF 3, 4, 8, 9) are deg

| source | what it says about the Trim tilts |
|---|---|
| ts_xml `MTAOS.logevent_degreeOfFreedom.aggregatedDoF` | units `micron`; "angle-related elements is arcsec" |
| ts_xml `MTAOS.logevent_{camera,m2}HexapodCorrection.u/v` | `degree` |
| ts_xml `MTHexapod.logevent_{compensationOffset,uncompensatedPosition}.u/v` | `deg` |
| ts_ofc `doc/user-guide` (sensitivity-matrix section) | rx, ry in arcsec |
| ts_ofc `doc/version_history`, v4.0.0 | "convert to degrees instead of arcsec for hexapod motions"; sensitivity matrix "in degrees instead of arcseconds" |
| ConsDB `config_lsstcam.yaml`, `mt_logevent_aggregated_dof` | arcsec (copies the ts_xml text) |
| `lsst.ts.intrinsic.wavefront.ofc_svd.DOF_UNITS_50` | arcsec |

The ts_xml `aggregatedDoF` text, the ts_ofc user guide, the ConsDB description and
`DOF_UNITS_50` all predate the ts_ofc v4.0.0 change, or never caught up with it.

**The measurement settles it.** On each MTAOS event, `aggregatedDoF8/9` equals
`cameraHexapodCorrection.u/v`, and also equals the camera hexapod's own
`MTHexapod.uncompensatedPosition.u/v` (salIndex 1). Both of those are documented in deg.
The median ratio is 1 (dimensionless; aggregatedDoF over hexapod field) on all four nights
checked:

| night (UTC) | events matched, `cameraHexapodCorrection` (count) | events matched, `uncompensatedPosition` (count) |
|---|---|---|
| 2025-04-19 | 250 | 140 |
| 2025-11-20 | 173 | 71 |
| 2026-04-22 | 336 | 333 |
| 2026-07-11 | 115 | 91 |

`aggregatedDoF3/4` equals `m2HexapodCorrection.u/v` the same way (ratio 1; 250 events on
2025-04-19, 336 on 2026-04-22). Median camera-tilt Trim magnitudes are 0.0006 to 0.013 deg per night.
That is 2 to 45 arcsec, a sensible hexapod tilt. The same numbers read as arcsec would
be negligible.

So everything in rubin-work that reads the EFD stores hexapod tilts in **deg**: the
value-added DB `dof*`, `tweak_dof*`, `lut_dof*` and `optical_state.dof`. So does everything computed
with ts_ofc, such as the bounce-test results: `DOF_UNITS_50` labels those tilts arcsec, but
the numbers are deg, and no conversion is needed anywhere. The translations and bending
modes are µm everywhere.

### Time scales

| quantity | time scale | evidence |
|---|---|---|
| ConsDB `exposure.obs_start`, `obs_end` (and `visit1`) | **TAI** | sdm_schemas `cdb_lsstcam.yaml`: "TAI, accurate to 10ms" |
| EFD influx index (the `time` column) | **UTC** | equals `private_efdStamp` (unix UTC) and `private_sndStamp` (unix TAI) − 37 s, `MTAOS.logevent_degreeOfFreedom`, 2025-04-19 |
| EFD `private_sndStamp`, `private_rcvStamp` | TAI, unix seconds | SAL convention; converted with `Time(..., format='unix_tai')` |
| EFD `private_efdStamp` | UTC, unix seconds | as above |

The rule: convert `obs_start` TAI → UTC (`Time(obs_start, scale='tai').utc`) and compare it
with the **raw** EFD index.

**Do not pass `convert_influx_index=True`** to `select_time_series`. `lsst_efd_client`
documents it as a "Legacy flag to convert time index from TAI to UTC". On the current EFD
it shifts every timestamp 37 s early. With it, an as-of match on `obs_start` reproduced
only 143,767 of 213,680 value-added Trim rows; with the raw index it reproduced all of
them, and all 121,515 ConsDB Trim rows (counts).

What is correct today:

- **The value-added Trim (`dof*`) is correct.** It comes from
  `getMostRecentRowWithDataBefore` anchored on `obs_start` → UTC.
- **The ConsDB transformed EFD is correct.** It windows on `start_time.utc`.
### Audit of every value-added DB column read from the EFD (2026-10-20)

Method: rebuild each column from the raw EFD on 20250701, 20251120 and 20260421, under
the correct rule and under the suspected wrong one, and compare with
`value_added=v1@snapshots/20261016`. The "as built" column says which rule the DB matches
(exposure counts).

| DB column group | code | as built | correct | effect |
|---|---|---|---|---|
| `dof*` Trim, `tweak_dof*` | `getMostRecentRowWithDataBefore` on `obs_start` → UTC | last event ≤ `obs_start` | same | **correct** (213,680 of 213,680) |
| `lut_dof0..9` hexapod LUT | `dof_telemetry._asof_rows_by_night`, `convert_influx_index=True` | last `compensationOffset` ≤ `obs_start` + 37 s (729/729, 126/126, 845/845) | last ≤ `obs_start` | **wrong** on 52–89% of exposures |
| `hexhist` | derived from `lut` + `trim` | inherits the LUT error | — | **wrong** where the LUT is |
| `turb<idx>_*` (ESS.airTurbulence) | `build_efd_db.fetch_turbulence`: TAI `obs_start_mjd` used as UTC, plus `convert_influx_index=True` | ±15 s window centred `obs_start` + 74 s (845/845 on 20260421) | centred `obs_start` | **wrong**; median 0.10 m/s on speed0 |
| `cam_*` (MTCamera.utiltrunk_body) | `visit_telemetry.fetch_camera`: TAI `obs_start_mjd` used as UTC | ±120 s window centred `obs_start` + 37 s (729/729, 134/134) | centred `obs_start` | wrong but negligible: ≤ 0.011 °C |
| M1M3 gradients, `m1m3_thermal_r2` | `ThermocoupleAnalysis` (raw index), `obs_start` → UTC | — | — | correct by inspection |
| `twilight` | TAI `mjd` | — | — | 37 s left in by design; minutes |

The LUT error is not small. The extra 37 s reaches past `obs_end` (31 s after `obs_start`
for a 30 s exposure), so the stored LUT is the one published at or after the
end-of-exposure hexapod move or the slew to the next field. That is the case for **every**
science exposure on 20250701 (596) and 20260421 (727). Of the exposures where the stored
and correct LUT differ:

| night | camera dz, median / max (µm) | camera dx, median / max (µm) | camera dy, median / max (µm) |
|---|---|---|---|
| 20250701 | 14.5 / 102 | 18 / 858 | 214 / 1547 |
| 20260421 | 14.5 / 130 | 35 / 682 | 39 / 344 |

The camera hexapod also had LUT (`compensationOffset`) updates *during* the exposure on all
596 science exposures of 20250701, against 20 of 727 on 20260421. The LUT tracked the
pointing through the exposure in mid-2025, and mostly no longer does.

Consumers of the wrong LUT: `optical_state.v_modes_lut` (`build_optical_state`), the
`fam_tables` `visits.parquet` `lut_dof*` (`run_attach_telemetry`), `thermal_focus`, and
`blocks/t539_closedloop`. `common/ess_telemetry.py` also passed `convert_influx_index=True`
for the ESS temperatures, wind and truss temperatures it serves to `olr` and
`blocks/t539_closedloop`, so its 0.2 s windows read samples from 37 s later; fixed
2026-12-19 (`4c4ff59`). Old minus new on 60 science visits each of 20260420 and 20260513
(count): air temperatures at most 0.136 deg C, truss at most 0.014 deg C, wind speed a
median 0.08 to 0.35 m/s (max 1.71 m/s), outside wind direction a median 3.7 to 6.3 deg
(max 177 deg).
**Code fixed 2026-10-20; the database is not rebuilt.** `dof_telemetry._asof_rows_by_night`
reads the raw index. `visit_telemetry.fetch_camera` takes `mjd_scale='tai'` and converts to
UTC. `build_efd_db.fetch_turbulence` converts `obs_start_mjd` to UTC and reads the raw
index. `rubinwork/common/tests/test_time_anchors.py` covers all three; it fails on the old
code. A live rerun reproduces the correct-rule values on every exposure:

| fetcher | 20250701 | 20260421 |
|---|---|---|
| LUT, M2 and camera | 729 of 729 | 845 of 845 |
| turbulence, salIndex 123 | no telemetry | 845 of 845 |
| camera `AverageTemp` | 729 of 729 | no telemetry |

`snapshots/20261016` and the `fam_tables` `visits.parquet` still carry the old values until
they are rebuilt. `common/ess_telemetry.py` (used by `olr`) still passes
`convert_influx_index=True`; it is not fixed.

## See also

- [Processing](../README.md#processing) — the chunk build these quantities attach to
- [`status/dof_telemetry_availability.md`](status/dof_telemetry_availability.md) — the DOF survey in detail
- [`../../rubinwork/products/fam_tables/qa/fam_processing.md`](../../rubinwork/products/fam_tables/qa/fam_processing.md) — the chunk-status review tooling
- [`efd_lsstcam` schema](https://sdm-schemas.lsst.io/efd_lsstcam.html) · [`cdb_lsstcam` schema](https://sdm-schemas.lsst.io/cdb_lsstcam.html)
- `../../notes/claude-memory/aos-dof-terminology.md` — optical_state vs Tweak vs Trim
