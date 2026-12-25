# rubinwork.common

Shared utility code used across the topic directories, plus the repository's value-added
telemetry database. Import these modules as `from rubinwork.common import utils`, with
the `rubinwork` package installed editable from the repository root
(`pip install --user -e .`).

A shim package remains at the old `common/` path, so existing
`from common.X import Y` imports still work, as long as the repository root is on
`sys.path`. The shim is removed in phase 5 of the reorganization
(`notes/status/organization_plan.md`).

## Modules

| module | content |
|---|---|
| `utils.py` | `nmad` (normalized median absolute deviation), `alt_to_deg`, `repo_root`, `setup_plotting` |
| `telemetry_clients.py` | Engineering Facility Database (EFD) and Consolidated Database (ConsDB) client construction, with the per-topic time-window padding each quantity needs |
| `ess_telemetry.py` | Per-visit Environmental Sensor System (ESS) telemetry from the EFD: air temperatures and their differences, Telescope Mount Assembly (TMA) truss temperatures, the four M1M3 bulk thermal gradients in degrees Celsius per metre, and inside- and outside-dome wind |
| `dof_telemetry.py` | The three per-visit degree-of-freedom (DOF) quantities in the 50-DOF Optical Feedback Control (OFC) ordering: the look-up-table (LUT) baseline, the accumulated Trim from `MTAOS.logevent_degreeOfFreedom`, and the per-iteration Tweak differenced from it. Hexapod translations in µm and rotations in deg; mirror bending amplitudes in µm. The forty mirror-LUT DOF have no published value and are derived here from the M1M3 and M2 axial forces in newtons |
| `consdb_efd.py` | Bulk per-visit read of the ConsDB transformed EFD: scalar temperatures, mirror stresses and wind pivoted per exposure, and the M1M3 and M2 axial-force arrays unpivoted and converted to bending amplitudes |
| `visit_telemetry.py` | Per-visit environmental scalars: inside- and outside-dome wind speed in m/s and direction in deg from ConsDB, and the twenty-four camera-body temperatures in degrees Celsius, which live in the camera's own InfluxDB database rather than the main EFD |
| `FocalPlaneInterpolator.py` | focal-plane interpolation of a quantity sampled per detector |
| `psf_moments_consdb.py` | Point Spread Function (PSF) moments read from ConsDB |
| `psf_render.py` | PSF rendering helpers |
| `notebook_template.ipynb` | the starting point for a new notebook |
| `package_locks/` | lockfiles of the non-DM-stack package versions in use, from `scripts/package_versions.py` (`docs/package_versions.md`) |
| `scripts/` | repository maintenance shell utilities — output archiving and relinking, package updates, undefined-name checks |


## The value-added telemetry database

The database and its builders live in the **`value_added/`** topic, not here. Read it through
`value_added/code/efd_db.py`:

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / 'value_added' / 'code'))
import efd_db

df = efd_db.visits(day_obs_range=(20260419, 20260713))
df = efd_db.join_consdb(df)
```

- `value_added/README.md` — scope, how to read it, how to build it
- `value_added/docs/schema.md` — the seven tables, every column group, its source and units
- `value_added/docs/status/build_progress.md` — what is built, what is sparse, what failed
