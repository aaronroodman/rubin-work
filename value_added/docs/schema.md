# Value-added database schema

> **Status:** current · **Last updated:** 2026-12-17 · **Kind:** reference (schema)

The eight tables of the value-added database, what each holds, and where every column comes
from. Row counts were read from the live database on 2026-09-24 and are indicative of scale,
not fixed; for what is currently built and what is sparse, see
[`status/build_progress.md`](status/build_progress.md).

The database covers LSSTCam visits from `day_obs` 20250415 onward, all image types, and holds
exactly two kinds of quantity:

- **EFD-sourced quantities.** Engineering Facility Database (EFD) access is slow, so each
  quantity is fetched once and the database becomes the single place that access happens.
- **Value-added derived quantities** — those expensive or intricate to *compute* rather than
  merely to fetch: the M1M3 spatial thermal gradients, the hexapod motion history, the
  into-the-wind angle, and the degree-of-freedom (DOF) and v-mode decompositions of the
  measured optical state.

**It is not a Consolidated Database (ConsDB) mirror.** ConsDB and its transformed-EFD tables
are fast, so those columns are queried live at analysis time by `efd_db.join_consdb()`, which
merges them onto a database read and computes `truss_temp_mean_c` [°C] in one place. Copying
them in would only create a second, staler copy of something already cheap to read.

## Contents

- [The eight tables](#the-eight-tables)
- [Two schema idioms](#two-schema-idioms)
- [Both intrinsic routes, side by side](#both-intrinsic-routes-side-by-side)
- [`fam_dz` — the Full Array Mode Double Zernike fits](#fam_dz--the-full-array-mode-double-zernike-fits)
- [`m1m3_thermal_r2` — the quadratic radial thermal terms](#m1m3_thermal_r2--the-quadratic-radial-thermal-terms)
- [`guider_streak` and `guider_streak_pairs` — guide-star readout streaks](#guider_streak-and-guider_streak_pairs--guide-star-readout-streaks)
- [The registries](#the-registries)
- [`column_coverage` and `fetch_log`](#column_coverage-and-fetch_log)
- [Units](#units)

## The ten tables

| table | rows | columns | shape |
|---|---|---|---|
| `visit_telemetry` | 239,088 | 344 | wide — one row per exposure |
| `m1m3_thermal_r2` | 237,306 | 28 | wide — one row per exposure |
| `optical_state` | 406,220 | 15 | long — keyed `(visit_id, variant_id)` |
| `fam_dz` | 2,528 | 16 | long — keyed `(visit_id, fam_variant_id)` |
| `guider_streak` | 13,664 | 100 | long — one row per guide-star streak, keyed `(visit_id, detector)` |
| `guider_streak_pairs` | 1,250 | 43 | long — keyed `(visit_id, detector_a, detector_b)` |
| `state_variant` | 4 | 11 | registry for `optical_state` |
| `fam_variant` | 1 | 14 | registry for `fam_dz` |
| `column_coverage` | 196 | 8 | units and provenance registry |
| `fetch_log` | 3,293 | 6 | build bookkeeping |

`visit_telemetry` covers `day_obs` 20250415 to 20261212, 401 nights; `m1m3_thermal_r2` the same
span over 400 of those nights (both as of the 20261214 snapshot); `optical_state` 20250724 to 20260714, 231 nights; `fam_dz`
20250415 to 20260713, 98 nights. A join of `fam_dz` to `visit_telemetry` on `visit_id` keeps
every FAM visit, but the recovered optical state starts only on 20250724 — before that
ConsDB has the exposures and no corner-WFS quicklook — so a join through `optical_state`
drops the earlier FAM visits.

Of the 211,922 `m1m3_thermal_r2` rows, 192,079 carry a fit. The 19,843 NaN rows fall on 34
nights, 32 of them the contiguous block 20250415 to 20250518 where the M1M3 thermocouple
telemetry does not exist at all, plus 20250610 (9 exposures) and 20250713 (839 exposures).

## Two schema idioms

**`visit_telemetry` is wide** — one row per exposure, keyed `visit_id`, 330 columns. The EFD
groups genuinely are fixed: each is one value per visit per quantity, they arrive together
from the same per-night fetch, and none has variants.

| group | columns | kind | source |
|---|---|---|---|
| `trim` | 50 | EFD | `MTAOS.logevent_degreeOfFreedom`, as of `obs_start` [µm, deg] |
| `lut` | 10 | EFD | compensation offset in each hexapod's demand, 0 while compensation is off [µm, deg] |
| `camera` | 25 | EFD | camera body, housing and lens temperatures [°C] |
| `turbulence` | 44 | EFD | sonic anemometers 123–126, ±15 s mean about `obs_start` [m/s, °C]; superseded by `sonic` |
| `sonic` | 45 | EFD | sonic anemometers 110 and 123–126 over the exposure: per-axis mean and RMS wind velocity [m/s], speed, temperature |
| `gradients` | 4 | value-added | M1M3 spatial thermal gradients [°C/m] |
| `tweak` | 50 | value-added | per-iteration DOF correction, differenced from `trim` |
| `wind_derived` | 4 | value-added | `into_wind_deg` [deg] and its inputs, kept for provenance |
| `hexhist` | 3 | value-added | camera-hexapod motion history over on-sky (science, acq, cwfs) exposures, NULL on calibrations [µm, count] |
| `twilight` | 3 | value-added | time after evening twilight [min] and solar altitude [deg] |
| `psf_shape` | 28 | value-added | PSF ellipticity over CCDs from ConsDB, Az/El frame: \|e\|, e1, e2 mean and percentiles, raw two-point functions [dimensionless] |
| `psf_field` | 119 | value-added | low-order field fits in Az/El over 181 CCDs of PSF ellipticity, anisotropy, size, coma, trefoil, e4 and kurtosis; FWHM percentiles; the Times Square nightly report's Z1–Z6 fits of \|e\| and FWHM [dimensionless, arcsec²] |
| `louvers` | 4 | EFD | dome louver opening over the exposure, `MTDome.louvers`: count > 50 % open, equivalent fully open, open names, samples [dimensionless] |
| `m1m3_support` | 56 | EFD | M1M3 support over the exposure: mean and RMS of the IMS mirror position [µm, arcsec], balance and hardpoint forces and moments [N, N m]; largest hardpoint force; `detailedState`; the raise the visit is in |
| `dlut` | 14 | EFD + value-added | hexapod LUT minus the nominal LUT, `dlut_dof0..9` [µm, deg], with the compensation inputs and the filter it was evaluated at |
| `pointing` | 6 | RubinTV + value-added | pointing-model error: RubinTV's `delta Ra`, `delta Dec`, `delta Rot` and the offset as an angle on the sky east/north and cross-elevation/elevation [arcsec] |
| `colloffset` | 7 | EFD | MTAOS collimation offset in force at `obs_start` (`MTPtg.command_collOffset`) [arcsec], and the timing of collOffset commands, hexapod Trim changes and hexapod moves [s, count] |

### `sonic`: wind during the exposure

`sonic<idx>_*` for salIndex 110 (deployable platform) and 123–126 (TMA top ring), from the
raw 5 s `ESS.airTurbulence` samples whose time stamps fall between `obs_start` and
`obs_end`. When a short exposure holds no sample, the nearest within 5 s of its centre is
used. Axes 0, 1 and 2 are the sensor's own axes.

- `mean_<a>_ms` [m/s]: mean of the 5 s means. Equal to ConsDB
  `mt_salindex<idx>_wind_speed_<a>_mean` (median difference 0.0000 m/s on 2 test nights).
- `rms_<a>_ms` [m/s]: RMS about that mean, `sqrt(mean(speedStdDev^2) + var(speed))`. It
  adds the spread of the 5 s means to the within-sample spread. ConsDB
  `wind_speed_stddev_<a>_mean` is the within-sample part only.
- `mag_mean_ms` [m/s], `sonic_temp_c` [°C], `n_samp` (5 s samples used).

### `m1m3_support`: M1M3 mirror position and support forces

Mean and standard deviation (`_rms`) of every sample whose time stamp lies inside the
exposure, ConsDB `obs_start` to `obs_end` (TAI converted to UTC). InfluxDB computes them on
the raw samples, about 50 Hz, so a 30 s exposure has about 1520. Topics and units are in
`reader.M1M3_SUPPORT_FIELDS`.

- `m1m3_ims_{x,y,z}_um`, `m1m3_ims_{rx,ry,rz}_arcsec`: the Independent Measurement System
  (IMS, `MTM1M3.imsData`) mirror position relative to the cell, M1M3 frame. The EFD stores
  m and deg; these are µm and arcsec.
- `m1m3_bal_{fx,fy,fz}` [N], `m1m3_bal_{mx,my,mz}` [N m]
  (`MTM1M3.appliedBalanceForces`): the net force, and the torque about the mirror centre
  of gravity (CG), that the balance loop adds to bring the hardpoint forces to zero. The
  actuators sit 0.393 m below the CG, so lateral forces enter mx and my, and mz is from
  lateral forces only.
- `m1m3_hp{1..6}_force` [N] (`measuredForce0..5`), `m1m3_hp_{fx,fy,fz}` [N],
  `m1m3_hp_{mx,my,mz}` [N m] (`MTM1M3.hardpointActuatorData`): hardpoint forces and their
  net force and moment about the CG.
- `m1m3_hp_absmax_force` [N]: the largest |measured force| on any hardpoint during the
  exposure.
- `m1m3_{ims,bal,hp}_n_samp`: samples used per topic.
- `m1m3_detailed_state`: `MTM1M3.logevent_detailedState` at `obs_start`; 7 ACTIVE and
  11 ACTIVEENGINEERING are the raised states.
- `m1m3_raise_utc`, `m1m3_min_since_raise` [min], `m1m3_raise_el_deg` [deg]: the raise
  (RAISING to ACTIVE, 6 to 7, or 10 to 11) that opened the session the visit is in,
  carried through 7 and 11 changes, with the TMA elevation at it (mean over ±10 s). NULL
  when the mirror is not raised at `obs_start`, or when the raise was more than 14 days
  before the night. Visits sharing `m1m3_raise_utc` share a raise.

Balance moments sit in discrete states that hold through a raise session and often
for runs of nights (`scratch/m1m3_cell/README.md`). At elevations below about 20 deg the
balance is far from its on-sky values (fy about -3800 N at the horizon) for every session.

### `lut`: the hexapod LUT applied

`lut_dof0..9` is the compensation offset in each hexapod's demand at `obs_start`:
`MTHexapod.logevent_compensatedPosition` minus `logevent_uncompensatedPosition`. The
hexapod drops compensation whenever it leaves ENABLED (a fault or a restart), often with
no `compensationMode` event, and publishes nothing when the offset stops, so the last
`compensationOffset` event is not always the LUT in force. Where the position events are
missing from the EFD, compensation counts as off from a `compensationMode` False or any
exit from ENABLED until the next `compensationMode` True, and the LUT is then 0;
otherwise it is the last `compensationOffset` event.

### `dlut`: hexapod LUT against the nominal LUT

`dlut_dof0..9` = `lut_dof0..9` − the nominal LUT, same DOF order (M2 then camera hexapod;
z, x, y, u, v; µm and deg). The nominal LUT is `MTHexapod/v7/_init.yaml` of
ts_config_mttcs at tag `v0.24.2`: elevation–rotation LUT v23 and the filter z offsets
in use since 2026-01-28. `rubinwork.common.hexapod_lut` evaluates it with the hexapod
CSC formula at the inputs of each hexapod's own `compensationOffset` event (the event
whose offset is `lut_dof0..9`), and with `lut_physical_filter` from ConsDB. Where a
hexapod applied no LUT (compensation off), its `dlut_dof` and inputs are NaN. One input set is
stored, `lut_elevation_deg`, `lut_azimuth_deg` and `lut_rotation_deg`, from the camera
hexapod event (the M2 event where the camera has none). The M2 event's inputs differ
from it only by the compensation update step; the temperature input is not stored,
because the temperature term is disabled and the CSC records 0.

- Only the hexapod LUT. The mirror LUT is published as forces, not modes, and has not
  changed since LSSTCam observing began.
- `dlut` is 0 wherever the nominal configuration ran, so Trim + `dlut` is the hexapod
  position against the nominal LUT, comparable across LUT epochs.
- On the 1–3 visits after a filter change the last event can still carry the old
  filter offset. That is what the hexapod applied, so `dlut` camera dz shows it.
- A filter missing from the nominal `filter_offsets` gives NaN camera and M2 dz.

### `pointing`: pointing-model error per exposure

From the `rubintv_metadata` product, a copy of RubinTV's per-night sidecar metadata
(`rubinwork/products/rubintv_metadata`). RubinTV compares the raw WCS, built from the
header's encoder-derived boresight and rotation, with the plate-solved visit-image WCS,
at the raw WCS's reference pixel. Every column is **encoder-derived minus plate-solved**:
where the pointing model says the telescope points, less where it does.

| column | units | meaning |
|---|---|---|
| `rtv_delta_ra_arcsec` | arcsec of RA | RubinTV `delta Ra`; no cos Dec |
| `rtv_delta_dec_arcsec` | arcsec | RubinTV `delta Dec` |
| `rtv_delta_rot_arcsec` | arcsec | RubinTV `delta Rot`: the size of the relative rotation, unsigned |
| `pointing_dra_cosdec_arcsec` | arcsec | `rtv_delta_ra_arcsec` × cos Dec: east on the sky |
| `pointing_dxel_arcsec` | arcsec | cross-elevation on the sky, toward increasing azimuth (ΔA·cos E) |
| `pointing_del_arcsec` | arcsec | elevation, up positive |

- The cross-elevation and elevation columns come from transforming the encoder-derived and
  plate-solved positions to altitude-azimuth with astropy at the exposure start (no
  refraction) and differencing; the offset's size is kept to 0.01 arcsec.
- NULL where the plate solve failed or did not run, about 45 % of exposures since
  2026-06-01, and for a night not yet pushed from the Summit. After a push, rerun
  `build_efd_db --groups pointing --refetch` for those nights.
- The pointing in these columns includes the MTAOS collimation offset (`collOffset`), which
  MTPtg applies on top of the pointing model.

### `colloffset`: collimation offset and hexapod timing

MTPtg applies the MTAOS collimation offset (collOffset) on top of the pointing model, so the
`pointing` columns include it. collOffset = 20 arcsec/mm × Mᵀ·Trim over the hexapod DOF, with
M the `pointing_correction_matrix` of the MTAOS config; ca acts as +CA and ce as +IE.

| column | units | meaning |
|---|---|---|
| `colloff_ca_arcsec`, `colloff_ce_arcsec` | arcsec | the last `MTPtg.command_collOffset` at or before `obs_start`, within 2 days; NULL if none (none was sent before 2026-05-21) |
| `colloff_age_s` | s | `obs_start` minus that command's time |
| `colloff_n_cmd` | count | collOffset commands during the exposure |
| `trim_hex_age_s` | s | `obs_start` minus the last change of the hexapod Trim (aggregated DOF 0–9, `MTAOS.logevent_degreeOfFreedom`); an event repeating the previous values is not a change |
| `trim_hex_n_change` | count | hexapod Trim changes during the exposure |
| `hex_n_move` | count | `MTHexapod.logevent_uncompensatedPosition` events, either hexapod, during the exposure |

- MTAOS logs a new DOF about 20 s before it sends the collOffset and moves the hexapods
  (20261110: medians 20.4 s and 21.1 s over 213 changes). A Trim change logged during an
  exposure, as in about 20 % of science exposures, is applied after it: the `trim` group,
  as of `obs_start`, is the Trim the hexapods hold during the exposure. `hex_n_move` > 0
  (1 of 1,541 exposures on 20260501 and 20261110) marks a move during the exposure.
- The collOffset in force matches the deployed matrix applied to the `trim` group to
  0.00 arcsec nMAD in 2026-06 to 2026-11; about 0.3 % of exposures differ by more than
  1 arcsec.
- `obs_start` and `obs_end` (TAI) are converted to UTC before the comparison.

### `louvers`: dome louver opening

From `MTDome.louvers` `positionActual0..33` [percent open], about 1.3 s cadence, samples
between `obs_start` and `obs_end`; with none inside, the last sample within 60 s before.

- `louvers_n_open`: mean count of louvers more than 50 % open (fractional while one moves).
- `louvers_open_sum`: sum of positions / 100, the equivalent number of fully open louvers.
- `louvers_open_names`: louvers more than 50 % open at the window centre, comma list.
- `louvers_n_samp`: samples used.

There are 34 louvers in telemetry order A1, A2, B1, B2, B3, ... M3, N1, N2 (ts_xml
`MTDome.Louvers`; `reader.LOUVER_NAMES`). The letter is the column around the dome: seen
from inside, A is on the right of the slit and the letters run clockwise to N (no J or K).
The digit is the ring: 1 lowest, 3 highest; A and N have no ring 3. Only 12 louvers had
working actuators as of 2026-11. Layout:
<https://github.com/lsst-ts/ts_mtdomecom/blob/develop/doc/images/louvers.png>.

**Pneumatic louvers are not in the EFD.** A separate set has pneumatic control and no
telemetry, so `louvers_n_open` misses them. Six were open from day_obs 20260423 up to, not
including, 20260615, giving 12 open louvers in all with the usual motorized six. The
periods are kept by hand in `rubinwork/products/value_added/dome_interventions.yaml`;
`reader.pneumatic_louvers_open(day_obs)` returns the count [count] per night, 0 outside
them. It is not yet a database column.

### `psf_shape`: ellipticity in the RubinTV Az/El frame

From ConsDB `ccdvisit1_quicklook.psf_ixx/iyy/ixy`, one tensor per science CCD, rotated by
`rubinwork.psf_shape.azel_rotation(physical_rotator_angle)`. +x is increasing azimuth, +y
increasing elevation, as on the RubinTV `psf_shape_azel` plots. Each CCD counts once,
whatever its star count. Checked against four RubinTV plots in
[`psf_shape_frame`](../psf_shape_frame/study.md).

**Not the AOS OCS.** In the OCS of SITCOMTN-003, +x_OCS = +Az but +y_OCS = −El, so
`e1_ocs = e1_azel` and `e2_ocs = −e2_azel`.

- `psf_{e,e1,e2}_azel_{mean,p10,p25,p50,p75,p90}`: distribution over CCDs; `e` is
  `sqrt(e1² + e2²)` per CCD.
- `psf_xi_{e1e1,e1e2,e2e2}_r{2,6}`: **raw** mean of `e_i(a) e_j(b)` over CCD pairs whose
  centre separation is 2 or 6 CCD pitches ±0.5 pitch (pitch 0.2345 deg; bins
  0.352–0.586 deg and 1.290–1.524 deg). Not mean-subtracted, so a field-coherent
  ellipticity gives a large value at both scales. `e1e2` is symmetrized over pair order.
- `psf_xi_npair_r{2,6}`: pairs in the bin, about 908 and 1918 with all 189 CCDs.
- `psf_n_ccd`, `psf_rot_deg` [deg].

### `psf_field`: field fits of the PSF quantities, Az/El frame

Definitions, frames, fit method and the link to the nightly report notebook's fits:
[`psf_field.md`](psf_field.md). From ConsDB `ccdvisit1_quicklook`; code `rubinwork.psf_field`.

- `pf_<field>_a<mn>_re`, `_im`: complex coefficient of w^m w̄^n, w = (ΔAz + i ΔEl) / 1.75 deg,
  for `eps` (ε, dimensionless), `teps` (Tε, arcsec²), `coma`, `tref`, `e4` (dimensionless).
- `pf_t_*`, `pf_kurt_*`: scalar fields, `a00`, `a11` real and `a10`, `a20` complex
  (T in arcsec², kurtosis dimensionless).
- `pf_<field>_rms`, `_n`, `_n_rej`, `_frac`: remaining RMS, CCDs fit, CCDs rejected,
  fraction of the signal the model carries.
- `pf_fwhm_p05`, `_p50`, `_p95`, `_95_05` [arcsec]; `pf_nb_emag_z1..6`, `pf_nb_fwhm_z1..6`:
  the notebook's own fits; `pf_rot_deg`, `pf_psi_deg` [deg]; `pf_n_ccd`.
- Coma, trefoil, e4 and kurtosis are NULL before 202603, where ConsDB has no higher moments.
- **RubinTV draws coma and trefoil in the pixel frame**; these columns are in Az/El.

### `twilight`: time referenced to sunset, not to the first exposure

`min_after_twilight` [min] is minutes after the evening 0 deg solar-altitude crossing —
geometric sunset, the "0 degree twilight" an observer times the start of the night against.
`min_after_twilight_18deg` [min] is the same against astronomical twilight at -18 deg, and
`sun_alt_deg` [deg] is the Sun's apparent altitude at the exposure start. All three come from
astropy's built-in solar ephemeris through `common.utils.evening_twilight_mjd` and
`common.utils.sun_altitude_deg`; no network and no JPL kernel.

Stored rather than left to each consumer for two reasons. Sunset moves by about 1.9 h over a
season at Cerro Pachon, so a time-of-night axis referenced to the night's **first exposure**
smears any real time-of-night effect by that much — the `thermal_focus` intra-night result is
a step in the first 3 h, which is the same size as the smear. And the evening crossing has to
be bracketed before it can be solved: a window opening at 18:00 local sits below sunset in
June and July and silently returns its own edge, which is the bug `evening_twilight_mjd`'s
window is sized to avoid.

The columns carry the 37 s TAI-minus-UTC offset, since the spine's `mjd` is TAI and the
ephemeris is evaluated against UTC. That is 0.6 per cent of a minute and these are minutes,
so it is left uncorrected — but do not read sub-minute meaning into them.

`sun_alt_deg` is positive for daytime calibration exposures, which the table contains; it
reaches +80.6 deg. Filtering to on-sky exposures is the consumer's job, as it already is for
`img_type`.

Coverage is 211,922 of 213,704 rows over 365 of 366 nights. The gap is `day_obs` 20260620,
whose 1,782 rows are blocked by a corrupt `vt_day_obs` index — see
`docs/status/build_progress.md`. That night is **all calibration** (1,766 cbp, 10 dark, 3 bias,
3 flat, no science, acq or cwfs), so the missing columns are of no consequence: time after
twilight is meaningless for a Collimated Beam Projector sequence. Treat the twilight coverage as
complete.

**`optical_state` is long** — keyed `(visit_id, variant_id)`, with DuckDB `DOUBLE[]` list
columns for `v_modes` and `dof`. The recovered optical state is not one column set but a
family of variants along three independent axes, each of which will gain members: the DOF
scheme (`22_12`, `50_34`, `50_34_rbr`), the intrinsic-wavefront route (`batoid`, `miw`), and
the optical
path difference (OPD) version. A new variant is therefore **rows, not schema**, and comparing
two variants is a self-join on `visit_id`. `state_variant` is the registry saying what each
variant is; a reprocessing of the measured Zernikes arrives as a new `opd_version` rather
than overwriting existing numbers.

### The open-loop columns and the two sign conventions

Each row carries both arms of the per-visit state, and **they differ by an overall sign**:

| columns | quantity | meaning |
|---|---|---|
| `v_modes`, `dof` | deviation-recovered | inverted from this visit's measured deviation alone |
| `v_modes_olr`, `dof_olr` | **open loop**, `Deviation − Trim` | what would have been present with the loop open |
| `v_modes_lut`, `v_modes_trim` | commanded | hexapod look-up table and Trim, projected in this variant's scheme |

The visit's **optical state is `Trim − Deviation`**, which is the *negative* of the stored
`_olr` columns — the convention `thermal_focus` uses for v-mode 1 (`v1_trim + MEASURED_SIGN *
v1`, `MEASURED_SIGN = -1.0`). Read `dof_olr` when you want the open-loop reconstruction;
negate it when you want the optical state. `aos/code/open_loop.py` owns both.

> **Warning (2026-12-08):** the relative sign of Trim and Deviation in both forms is under
> review: the stored sensitivity matrix is −(true S), so the DOF the telescope needed is
> `Trim + R(Dev)`. See `smatrix/docs/smatrix_ofc_sign.md`. These columns are not yet changed.

### DOF units: the four hexapod tilts are deg, not arcsec

`dof` and `dof_olr` are both **µm and deg**: µm for the six hexapod translations and the 40
mirror bending amplitudes, **deg** for the four hexapod tilts, DOF 3, 4 (M2 rx, ry) and 8, 9
(camera rx, ry). That is the unit the v-mode basis expects — one unit of DOF 3 moves the
v-modes by 22.74 (dimensionless v-mode norm per unit DOF 3) against an allowed range of 0.12,
so the unit is a degree.

**`lsst.ts.intrinsic.wavefront.ofc_svd.DOF_UNITS_50` labels those same four arcsec**, and the
AOS bounce-test results follow that convention. Comparing stored DOF against a bounce-test
number therefore needs 3600 arcsec/deg applied to those four entries and nothing to the other
46 — a mismatch that is silent, since it leaves the dominant decentre and bending terms right
and only corrupts the tilts.

### Pointing: `elevation_deg` and `rotator_angle_deg`

Both come from ConsDB — `exposure.altitude` and `visit1_quicklook.physical_rotator_angle` —
and are properties of the **visit**, so a given `visit_id` carries the same pair in every
variant's row. They are stored here rather than in `visit_telemetry` because they arrive with
the wavefront rather than from the EFD.

All 406,220 rows carry an elevation; 394,236 carry a rotator angle (counts
dimensionless). The 11,984-row shortfall is 3,684 visits × 4 variants whose
`visit1_quicklook` row is absent, and **every one of them also has no recovered optical
state**, so a screen on `fwhm_cwfs_arcsec IS NOT NULL` already excludes them. The sample
spans elevation 17.11 to 83.19 deg and camera rotator angle −79.87 to +79.51 deg
(both OCS).

#### This is ConsDB's angle, not the FAM tables' `rotTelPos` — say which you use

`rotator_angle_deg` is ConsDB `physical_rotator_angle` and **stays** that way (Aaron,
2026-10-11): science visits have no donut table, so ConsDB is the only per-visit source
across the whole sample.

The FAM tables' own `rotator_angle` column is a **different measurement of the same
quantity**. After the phase 3b fix it is the donut metadata `rotTelPos` — the angle the
CCD → OCS rotation actually used — with ConsDB only as a fallback. For a FAM visit the two
can therefore disagree:

| case | difference, camera rotator angle [deg] |
|---|---|
| blitz donut path | up to about **0.30** |
| visits where ConsDB supplies both | about **1e-5** |
| ConsDB `physical_rotator_angle` NULL | the FAM value exists, this column is **NULL** |

So a study joining `optical_state` to a FAM table **must say which angle it uses**, and
must not treat the two columns as interchangeable: only a visit near a rotator-bin edge
changes bin at 0.30 deg, but which column decides that bin is a choice, not a detail. See
[`../../aos/docs/frame_conventions.md`](../../aos/docs/frame_conventions.md) for the OCS
and CCS conventions and why `boresightRotAngle` is never the right column.

#### The FAM tables' `tweak_dof*` is a different quantity from this database's Tweak

The same warning applies to Tweak, and here the two definitions never coincide. This
database differences Trim over **every exposure of the night** — 535 rows for `day_obs`
20251116 — which is the true per-iteration correction the controller emitted. The
`fam_tables` `visits.parquet` `tweak_dof0..49` columns difference Trim over only the
**FAM-paired visits** of that night, 5 of those 535, so each value is the change since
the previous FAM visit, not the per-exposure Tweak.

Measured on the `danish_1_2` reference chunk `20251116_20251130`, 53 visits: no FAM visit
has another FAM visit as its immediate database predecessor, so there is not even a subset
of visits where the two agree. **A study must not join them as one column**, and must say
which definition it means. Units are per-DOF, the row's own `dof_unit` (µm of hexapod
motion or deg of hexapod tilt for the ten rigid-body DOF, µm of bending-mode amplitude
for the forty others; see `aos/docs/telemetry.md` §7).

### `fwhm_cwfs_arcsec` is a corner median, not a focal-plane median

The PSF FWHM contribution [arcsec] of the residual wavefront this scheme's correction leaves,
**medianed over the four corner wavefront sensors**. It describes the deviation-recovered arm.

This is **not** comparable with any image-quality number produced through
`rubinwork/aos_fwhm.py` (`fp_fwhm`), which evaluates a Double Zernike field on a focal-plane
grid out to 1.75 deg and medians over *that grid*. The ts_wep `convertZernikesToPsfWidth`
conversion is shared; the evaluation domain is not. The corner domain is used here because
this work is corner-sensor-only with no Full Array Mode, and four field points do not
uniquely determine a DZ field — extrapolating to the science sensors would fold the
poorly-known optical state there into the number.

### `resid_rms_um` means different things per variant

The truncated schemes store the **subspace** residual `z_dev − zk_constrained`. The
range-bounded scheme stores the **achieved** residual `dW − S (d / w)`, because the subspace
residual is independent of the recovered amplitudes and so cannot see a regularizer trading
wavefront for amplitude. `state_variant.notes` records which, per variant — check it before
comparing the column across variants.

### `50_34_rbr` is a pseudo-scheme

Range-Bounded Recovery rides in the `scheme` field rather than as a fourth name axis, so
`scheme` **no longer determines `n_dof` and `n_modes` uniquely**: `50_34` and `50_34_rbr`
share `all_50` and 34 modes and differ only in the solver. The penalty parameters
(`kappa = 4`, `power = 3`, both dimensionless) live only in `state_variant.notes`.

The one failure mode this introduces is a forgotten variant filter, which would silently
multiply the sample by the variant count. So `efd_db.optical_state(variant, ...)` requires
`variant` with no default and raises `KeyError` if it is not registered.

## Both intrinsic routes, side by side

The intrinsic wavefront is what defines the optical state, since the corner sensors measure
total OPD and the recovery consumes the deviation. Two routes are therefore kept
simultaneously, as two variants over the same visits rather than two columns or two files:

| variant | intrinsic | `intrinsic_ref` |
|---|---|---|
| `v50_34__batoid__consdb_v1` | batoid ray-trace prediction from `lsst.ts.ofc` | `ofc_v13` |
| `v50_34__miw__consdb_v1` | Measured Intrinsic Wavefront from FAM data | `pathA_50_34_i_5rot` |
| `v22_12__miw__d14s_rso1224` | MIW `d14s-A_50_34_i_fsm_with22_5rot@20261203`, built from Danish 1.4 sparse (d14s) FAM fits | `miw:d14s-A_50_34_i_fsm_with22_5rot@20261203` |

Neither overwrites the other, `state_variant.intrinsic_ref` records which intrinsic produced
each, and comparing them is a self-join on `visit_id`:

```sql
SELECT a.visit_id, a.v_modes[1] AS v1_batoid, b.v_modes[1] AS v1_miw
FROM optical_state a JOIN optical_state b USING (visit_id)
WHERE a.variant_id = 'v50_34__batoid__consdb_v1'
  AND b.variant_id = 'v50_34__miw__consdb_v1' AND a.ok AND b.ok
```

`v22_12__miw__d14s_rso1224` also differs in its corner wavefront and its sensitivity matrix. Its total OPD is the `cwfs_science` product `d14-sparse_rso1224@20261202` (Danish 1.4 sparse fits, 15 Zernike terms: Noll 4-11, 14, 15, 20, 21, 22, 27, 28), not the ConsDB quicklook, and its state is solved on the fitted S-matrix `sparse_with22@20261114`, recorded in `state_variant.opd_source` and `ofc_config_version`. Its v-modes are in that matrix's basis, not the `ts_ofc` one, so compare it with the ConsDB variants through the DOF, not the v-modes.

or `efd_db.compare_variants(a, b)`. A further MIW build is a new `intrinsic_ref` and so a new
variant, which is why the build name is registered rather than assumed.

Both routes use the same 21-Zernike basis (`aos_state.ZK_NOLL`, Noll 4 to 26 excluding 20 and
21) and the same `ts_ofc` corner sample points, so the only thing that differs between them is
the intrinsic itself. Two asymmetries are properties of the intrinsics, not of the code: the
batoid prediction is band-dependent and identical across the four corners, while the MIW is
field-dependent per corner, varies with camera rotator angle, and carries no band dependence
because it is measured in one band.

The MIW is stored as a telescope-fixed component in the Observatory Coordinate System (OCS)
plus a camera-fixed component in the Camera Coordinate System (CCS), combined at each rotator
angle by `intrinsic_split.reconstruct_at`. The detector heights are camera-fixed and so live
in the CCS component, which means evaluating the combination at the corner field points
already accounts for the corner sensors' heights — no separate height term is added, and
adding one would double-count them.

## `fam_dz` — the Full Array Mode Double Zernike fits

**`fam_dz` is long** on the same pattern, keyed `(visit_id, fam_variant_id)` with
`fam_variant` as its registry. One row per Full Array Mode (FAM) extra/intra-focal pair holds
the Double Zernike (DZ) coefficients of that pair's wavefront fit in `dz_coeff` [µm of
wavefront], their formal errors in `dz_coeff_err`, and the `v_modes` and `dof` projected from
them — so a follow-up never re-projects and risks a different basis. The variant family runs
along four axes: the `param_set` (Butler collection plus processing variant), the
`intrinsic_route` (`batoid` or `miw`), the column `prefix` (`z1toz6` for focal orders k=1..6,
`z1toz3` for k=1..3), and the `scheme` (`50_34` or `22_12`).

`dz_coeff` is stored in the `kj_grid` order of `ofc_svd.build_ofc_svd` — `(k, j)` with pupil
Noll index `j` fastest within each focal order `k` — and that grid is recoverable from
`fam_variant`'s `k_min`, `k_max` and `pupil_j`, so `efd_db.fam_dz(variant, wide=True)` expands
the array to named `dz_k1_j4`-style scalars and nothing indexes it by hand. The pupil Noll set
is read from the `param_set`'s `visits.parquet` `nollIndices` column, never hardcoded: the
canonical set is the 21 indices 4–19 and 22–26, so a contiguous `range(4, 23)` would silently
carry Noll 20 and 21 as all-NaN and drop 23–26.

The FAM triplet is **intra-focal cwfs, extra-focal cwfs, in-focus acq** in ascending
`seq_num`. The DZ fit belongs to the extra-focal member, which is what `fits.parquet` is keyed
on, so each row also stores `intra_seq_num = seq_num - 1`, `acq_seq_num = seq_num + 1` and the
matching `acq_visit_id`. That makes the join to the in-focus visit's corner-sensor
`optical_state` a key lookup rather than a search — the comparison
[`../../thermal_focus/thermal_focus/thermal_focus.md`](../../thermal_focus/thermal_focus/thermal_focus.md) draws.

```bash
python common/scripts/build_fam_dz.py \
    --param-set fam_danish_1_2_0_wep17_6_1_refitWCS_bin2x
python common/scripts/build_fam_dz.py --list
```

```python
fam = efd_db.fam_dz('fam__fam_danish_1_2_0_wep17_6_1_refitWCS_bin2x__batoid__z1toz6__50_34',
                    wide=True)           # dz_k1_j4 .. dz_k6_j26, v1..v34, dof0..dof49
```

`build_fam_dz.py` needs `lsst.ts.ofc` and `$TS_CONFIG_MTTCS_DIR` for the sensitivity-matrix
singular value decomposition, the same constraint `build_optical_state.py` has, but no Butler
and no ConsDB: `fits.parquet` and `visits.parquet` are local. `good_only=True` on the reader
drops rows flagged `bad_fit` while keeping rows whose flag is NULL.

Two bookkeeping tables: **`column_coverage`** gives each column's first and last `day_obs`
and non-null count, so a reader can tell "never deployed at that epoch" from "fetch failed"
from "genuinely NaN"; **`fetch_log`** records one row per `(day_obs, group)`, which makes an
interrupted backfill resumable.

## `m1m3_thermal_r2` — the quadratic radial thermal terms

One row per exposure, keyed `visit_id`, holding the **quadratic-in-radius** component of the
M1M3 temperature field. `visit_telemetry`'s `gradients` group already carries the four bulk
gradients `lsst.ts.m1m3.utils.ThermocoupleAnalysis` reduces the 146 thermocouples to — along the
x, y and z axes and linearly in radius. A temperature field going as radius squared bends the
mirror into a shape much closer to pure defocus than a linear radial ramp does, and so is the
term most likely to move focus, but no linear gradient can express it.

Three coefficients are fitted, over three thermocouple populations:

| prefix | population | thermocouples | radial span |
|---|---|---|---|
| `m1m3` | the whole mirror | 146 | 0.555 to 4.197 m |
| `m1` | the M1 annulus alone | 80 | 2.997 to 4.197 m |
| `m3` | the M3 inner disc alone | 66 | 0.555 to 2.533 m |

M1 and M3 are one monolithic blank but two optical surfaces at different radii and curvatures,
so a thermal expansion confined to one is a different optical perturbation than the same
expansion over both. The split radius is 2.75 m, placed in the empty 0.464 m gap between the
outermost M3 thermocouple ring at 2.533 m and the innermost M1 ring at 2.997 m, so the
assignment does not depend on where in the gap the boundary sits. The boundary is *not* the
optical edge radius: batoid's `LSST_r.yaml` puts M3's polished surface out to 2.508 m, and 26
thermocouples sit just beyond it at 2.510 to 2.533 m, because a thermocouple is drilled into the
blank rather than into the optical surface.

Per prefix the table holds eight columns:

| column | units | meaning |
|---|---|---|
| `<p>_r2_coeff_c` | °C per unit normalized r² amplitude | the quadratic coefficient |
| `<p>_r2_coeff_c_err` | same | its formal error from the temperature residual |
| `<p>_r_coeff_c_per_m` | °C/m | the linear ramp fitted beside the quadratic |
| `<p>_rms_c` | °C | residual scatter of the fit |
| `<p>_n_sensors` | dimensionless | thermocouples that reported |
| `<p>_mean_temp_c` | °C | bulk glass temperature, the mean over the population |
| `<p>_std_temp_c` | °C | sensor-to-sensor standard deviation about a flat field |
| `<p>_range_temp_c` | °C | max minus min over the population |

**The mean is the M1M3 glass temperature**, and it is the only column here that sees a
uniformly warm or cold mirror. The fit carries a constant term, so adding the same
temperature to every thermocouple leaves every gradient and the quadratic coefficient exactly
unchanged — a bulk offset is invisible in the shape terms by construction. For the
glass-minus-air difference that drives how fast the mirror exchanges heat with the dome air,
subtract an air temperature from ConsDB `efd_lsstcam.exposure_efd`; this database does not copy
either one. From 20260101 to 20261208 (180 nights), printed by
`builders/glass_minus_air.py`:

| air sensor | ConsDB column | location | glass minus air [°C], median / nMAD | n exposures |
|---|---|---|---|---|
| M1M3TS TS1-A | `mt_m1m3_glycol_loop_temperature_above_mirror_temp` | above mirror level | +0.58 / 0.55 | 105,363 |
| ESS 113 | `mt_salindex113_temperature_0_mean` | TMA central section, not close to M1M3 | −0.86 / 0.59 | 104,974 |

TS1-A is EFD `MTM1M3TS.glycolLoopTemperature.aboveMirrorTemperature`; ts_xml describes it as
air temperature above mirror level. It is the nearer probe to the glass. ESS 113 reads about
1.4 °C warmer.

The three bulk columns are **not** gated by the fit's minimum sensor count: a mean over a
handful of thermocouples is still a mean, whereas a 4-parameter fit over the same handful is
not, so a row can carry a finite `<p>_mean_temp_c` next to a NULL `<p>_r2_coeff_c`. Do not read
`<p>_std_temp_c` as a fit quality — it is the scatter about a *flat* field, so any real gradient
inflates it; `<p>_rms_c` is the scatter about the fitted shape. Definitions match the stack's
`ThermocoupleAnalysis.compute_temp_stats_and_rate`; the standard deviation uses `ddof=1`.

**The coefficient is not a °C/m² curvature.** The model is
`T = a0 + a1·r + a3·z + a2·q(r)`, where `q(r)` is `r²` Gram-Schmidt orthogonalized against
`[1, r, z]` over the population's own sensor positions and then scaled to unit root-mean-square.
Fitting raw `r²` beside the linear terms is not viable: over the M1 annulus, spanning only
2.997 to 4.197 m, `r²` is 99.875% explained by `[1, r, z]`, a variance inflation factor of 801.8
(dimensionless), so its coefficient would be nearly pure noise amplification. Orthogonalizing
drops the design-matrix condition number from 2070.7 to 36.2 (dimensionless) on M1, and leaves
`a2` carrying exactly the radial curvature the linear terms cannot express.
`m1m3_thermal_r2.R2_SHAPE_RMS_M2` records the m² scale divided out per population, so a
coefficient converts back to °C/m² by multiplying by it.

`<p>_r_coeff_c_per_m` is **not** the same quantity as `visit_telemetry.m1m3_radial_gradient_c_per_m`:
the latter comes from a fit with no quadratic term, so it carries whatever curvature exists,
while this one is the ramp with the curvature removed. Both are kept so an analysis can show how
much of the linear term the quadratic absorbs.

Two properties worth knowing before joining:

- **Coverage is higher than the bulk gradients'.** The upstream reduction returns NaN for a whole
  time sample if any thermocouple dropped out; this fit groups samples by their finite pattern
  and reuses one pseudo-inverse per pattern, so on a test night it produced 720 finite samples of
  720 against the upstream 518. On the thermal-focus science sample the quadratic terms resolve
  100.0% of visits against 99.9% for the bulk gradients.
- **The interpolation is TAI-to-UTC corrected.** `visit_telemetry.obs_start` is International
  Atomic Time while the thermocouple index is UTC, a 37 s offset at present, which exceeds the
  30 s binning.

Built by `code/build_m1m3_thermal_r2.py`, one night per Engineering Facility Database query, the
same hard constraint the bulk gradients carry. Read it with `efd_db.m1m3_thermal_r2()` and join
to `visits` on `visit_id`.

## `guider_streak` and `guider_streak_pairs` — guide-star readout streaks

Image motion from 10 to 600 Hz, measured from the readout streaks of bright guide stars,
from the `guider_streaks` product (nights from 20260222, the start of 200 x 200 px / 50 ms
guiding). Built by `build_guider_streak.py`; the nightly update runs it with `--missing`.
Read with `reader.guider_streak()` and `reader.guider_streak_pairs()`; method and results
in the [`streak_oscillation`](../../guider/streak_oscillation/study.md) study.

`guider_streak` holds one row per selected streak: identifiers, geometry (`ser_axis` and
`ser_sign`, the DVCS axis and sign of the serial direction; `fp_x_mm`, `fp_y_mm`; `side`),
the star (`flux_rate_adu_s`, `peak_adu`, `peak_frac_sat`), the visit `psf_sigma_arcsec`
(ConsDB) and the band statistics. Band columns are `<q>_rms_<lo>_<hi>_<unit>` (band RMS)
and `<q>_excess_<lo>_<hi>_<unit>` (band RMS above the white floor, the median ASD over
250-400 Hz), for bands 10-20, 20-40, 40-60, 60-100, 100-250, 400-600 and 20-150 Hz, and
quantities `xc` (serial-direction centroid), `xw` (its RMS width), `pxc` (the same
estimator on star-free columns: the control) in mas and `flux` (fractional flux) in
percent; `<q>_floor_<unit>_rthz`, `<q>_peak_hz` and `<q>_peak_asd_<unit>_rthz` (largest
ASD in 20-100 Hz). `xc_e_equiv` = `xc_excess_20_150_mas`^2 / (2 `psf_sigma`^2)
[dimensionless]. `r40_bitflip_night` marks R40 guiders on 20261126-20261201.

`guider_streak_pairs` holds, for two streaks of one visit whose slow windows share >= 30
rows of time, the band magnitude-squared coherence `xc_coh_<lo>_<hi>` (dimensionless) and
phase `xc_phase_<lo>_<hi>_deg` (a minus b), with the control `pxc_*`, `n_seg`, `seg_len`,
`overlap_rows`, `axes_parallel` and `sep_mm`.

## The registries

Each long table has a registry describing what its variants mean.

`state_variant` (3 rows) — `variant_id`, `scheme` (e.g. `50_34`), `n_dof`, `n_modes`,
`intrinsic_route` (`batoid` or `miw`), `intrinsic_ref` (for the MIW route, the MIW build name,
e.g. `pathA_50_34_i_5rot`), `opd_source`, `opd_version`, `ofc_config_version`, `notes`.

`notes` is **load-bearing, not commentary**: it is the only record of which solver a variant
used, which residual its `resid_rms_um` holds, and the range penalty's parameters. Nothing
else in the schema distinguishes `v50_34__batoid__consdb_v1` from
`v50_34_rbr__batoid__consdb_v1`, whose `scheme`, `n_dof` and `n_modes` differ only in the
first field.

`fam_variant` (1 row) — `fam_variant_id`, `param_set`, `intrinsic_route`, `intrinsic_ref`,
`prefix`, `k_min`, `k_max`, `pupil_j`, `scheme`, `n_dof`, `n_modes`, `fits_path`.

**These registries embed path and `param_set` names as data**, which matters when renaming:
`fam_variant.fam_variant_id`, `fam_variant.param_set`, `fam_variant.fits_path` (an absolute
path) and `state_variant.intrinsic_ref` all contain names that also appear in the filesystem.
The single registered `fam_variant_id` is
`fam__fam_danish_1_2_0_wep17_6_1_refitWCS_bin2x__batoid__z1toz6__50_34` — the `param_set` name
in full. Renaming a `param_set` or a MIW build without an `UPDATE` pass over these rows
silently breaks the join between the database and the files.

## `column_coverage` and `fetch_log`

**`column_coverage`** holds 196 rows, one per column of `visit_telemetry`, and is the single
source of truth for units. Columns: `column_name`, `group_name`, `source`, `units`,
`first_day_obs`, `last_day_obs`, `n_non_null`, `updated_at`. It lets a reader tell "never
deployed at that epoch" from "fetch failed" from "genuinely NaN".

It is generated from the column inventory in `code/efd_db.py`, which is also what builds the
`CREATE TABLE`, so the schema and its documentation cannot drift apart. `units` is free text
but is **never empty**: a bare number in this database is a bug.

```sql
SELECT column_name, units, source, n_non_null
FROM column_coverage WHERE group_name = 'gradients';
```

**`fetch_log`** holds 2,928 rows, one per `(day_obs, group)` outcome, which makes an
interrupted backfill resumable.

Nights are independent and every `(day_obs, group)` outcome is logged, so `--resume` skips
what already succeeded and the backfill restarts at any point. A group that fails or returns
nothing is logged and leaves NULLs rather than aborting the night.

Two constraints in the fetchers, both learned from earlier work: the M1M3 gradients are
fetched **one night at a time**, because a multi-night thermocouple query times out; and the
camera-body EFD client is constructed **inside** the coroutine, because aiohttp binds its
session to the running event loop.

## Units

Every column carries its units in `column_coverage`, and the convention is the repo-wide one:
a value is either given a physical unit or explicitly marked dimensionless with the ratio
named. The cases worth knowing:

- **DOF columns** (`trim`, `tweak`) are mixed-unit by nature: µm for the z/x/y displacements
  and bending modes, **deg** for the u/v rotations (measured; `aos/docs/telemetry.md` §7).
  One column, one unit; the group is mixed.
- **Temperatures** are °C throughout; the M1M3 spatial gradients are °C/m.
- **`day_obs`** is dimensionless, formatted YYYYMMDD; `seq_num` is a dimensionless sequence
  number; `obs_start` is a TAI ISO-8601 timestamp, not a float.
- **DZ coefficients** are µm of wavefront.
- **Wind direction** exists both as recorded and as `into_wind_deg` [deg] derived relative to
  azimuth — check which one an analysis wants.
