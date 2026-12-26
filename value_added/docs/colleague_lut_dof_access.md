# Reading per-visit hexapod LUT and AOS DOF (Trim) from the value-added DuckDB on s3df

> **Status:** current, examples run against the live file 2026-10-19 · **Last updated:** 2026-12-26 · **Kind:** how-to

For colleagues on s3df / the USDF RSP. No `rubin-work` code needed — just the LSST stack
and `duckdb`.

## 1. Setup

```bash
# on rubin-devl or an RSP terminal, with the LSST stack set up
pip install --user duckdb
```

Database file (read-only for you):

```
/sdf/group/rubin/u/roodman/LSST/rubin-work/products/value_added/v1/current/aos_efd.duckdb
```

`current` is a link to the newest dated snapshot, `v1/snapshots/YYYYMMDD/`. It moves
after each nightly update; a snapshot itself never changes.

**Always open it `read_only=True`.** DuckDB's file lock is process-wide: a read-write
handle blocks every other reader and any running build.

## 2. What's in it

Table `visit_telemetry`, one row per LSSTCam exposure, `day_obs` 20250415 → 20260714
(all image types). Keys: `visit_id` (= exposure id, `day_obs*100000 + seq_num`), `day_obs`,
`seq_num`, `obs_start` (TAI ISO-8601).

| quantity | columns | EFD source | units |
|---|---|---|---|
| **Hexapod LUT** | `lut_dof0..lut_dof9` | `MTHexapod.logevent_compensationOffset`, as of `obs_start` | µm (z, x, y); deg (u, v) |
| **Trim** (accumulated AOS DOF) | `dof0..dof49` | `MTAOS.logevent_degreeOfFreedom.aggregatedDoF0..49`, as of `obs_start` | µm (hexapod z/x/y, bending modes); deg (hexapod u, v) |
| **Tweak** (per-iteration correction) | `tweak_dof0..tweak_dof49` | derived, `Trim_i − Trim_(i−1)` over every exposure of the night | same as Trim |

DOF ordering is the standard 50-DOF OFC state: 0–4 M2 hexapod (z, x, y, u, v), 5–9 camera
hexapod (z, x, y, u, v), 10–29 M1M3 bending, 30–49 M2 bending. `lut_dof0..9` uses the same
order as `dof0..9`, so `lut_dof5` pairs with `dof5` (camera dz).

Things to get right:

- **Physical hexapod position = LUT + Trim.** Neither alone is the position, and they are
  strongly anti-correlated on camera dz (Trim partly undoes the LUT).
- **Both are stored in µm and deg**, so they add directly. The OFC / bounce-test
  convention quotes hexapod tilts in arcsec — multiply by 3600 arcsec/deg before comparing.
- Coverage: Trim on 213,701 of 213,704 exposures, hexapod LUT on 205,771 (exposure counts).
- **Compensation mode:** the hexapod applies the LUT only while
  `MTHexapod.logevent_compensationMode.enabled` is True. It was enabled for every Full Array
  Mode visit checked (3385 of 3385, 20250415–20260713); the disables fall on bias and dark
  frames. For a calibration exposure, check the mode before treating LUT + Trim as the
  position. The DB does not store this flag.
- Units for every column are in the `column_coverage` table — treat that as authoritative.
- Mirror (M1M3 / M2) force LUTs are **not** here; they're in ConsDB
  (`mt_m1m3_applied_elevation_forces_mean`, `mt_m2_axial_force_lut_gravity_mean`).

## 3. Examples

```python
import duckdb

DB = '/sdf/group/rubin/u/roodman/LSST/rubin-work/products/value_added/v1/current/aos_efd.duckdb'
con = duckdb.connect(DB, read_only=True)

lut  = ', '.join(f'lut_dof{i}' for i in range(10))
trim = ', '.join(f'dof{i}' for i in range(50))

# one visit
df = con.execute(
    f'SELECT visit_id, day_obs, seq_num, obs_start, {lut}, {trim} '
    'FROM visit_telemetry WHERE visit_id = ?', [2025111600123]).df()

# by day_obs / seq_num, or a list of visits
df = con.execute(
    f'SELECT visit_id, {lut}, {trim} FROM visit_telemetry '
    'WHERE day_obs = ? AND seq_num BETWEEN ? AND ?', [20251116, 100, 200]).df()
visits = [2025111600123, 2025111600124]
df = con.execute(
    f'SELECT visit_id, {lut}, {trim} FROM visit_telemetry '
    'WHERE list_contains(?, visit_id)', [visits]).df()

# physical camera-hexapod position (z/x/y µm, u/v deg)
cam = df[['visit_id']].copy()
for k, ax in enumerate('zxyuv'):
    cam[f'cam_{ax}'] = df[f'lut_dof{5 + k}'] + df[f'dof{5 + k}']

# units / coverage
con.execute("SELECT * FROM column_coverage "
            "WHERE column_name LIKE 'lut_dof%' OR column_name LIKE 'dof%'").df()

con.close()
```

To add band, image type, pointing etc., join to ConsDB `cdb_lsstcam.exposure` on
`exposure_id = visit_id`.

Questions → Aaron Roodman.
