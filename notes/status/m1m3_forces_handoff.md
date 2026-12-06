# M1M3 forces: handoff for the new study

> **Status:** superseded by `aos/m1m3_forces/study.md` · **Last updated:** 2026-12-06 · **Kind:** handoff

State of the M1M3 cell work done in `scratch/m1m3_cell/`, for the session that starts the
M1M3 forces study. Findings and figures: `scratch/m1m3_cell/README.md`. The per-visit data:
the `m1m3_support` group in `value_added/docs/schema.md`.

## Done and committed (none pushed)

- `7865816`, `b1365c4`, `549324d`, `f7c3c48`: `scratch/m1m3_cell/` exploration scripts,
  README and figures.
- `ee77721`: `m1m3_support` value_added group (56 columns: IMS position, balance and
  hardpoint forces and moments, mean and RMS over the samples inside each exposure;
  `detailedState`; raise time, minutes since and elevation at the raise).
- `3128392`: built for 386 nights, 20250415-20261114; `current` is `snapshots/20261204`.
  Build record in `value_added/docs/status/build_progress.md`.

## In progress

Nothing uncommitted from this work.

## Next concrete action

Start the study (`/start-study`), then redo the coadd-minus-MIW and open-loop DOF tests
from `m1m3_support` open-shutter means instead of the scratch 1-minute and session medians:
group visits by `m1m3_raise_utc`, drop elevation < 20 deg, and pair high-moment sessions
with neighbouring normal ones at matched M1M3 vertical gradient. Also open: the four
questions for Doug in the scratch README.

## Tried and rejected, and why

- **"68 of 365 sessions high" was wrong.** 18 of them are horizon sessions (median
  elevation 0 deg), where the balance is always fy about -3800 N, mz about +2500 N m. The
  anomaly is 50 sessions, in 12 runs of nights. Cut elevation < 20 deg before calling a
  visit high.
- **Session medians are not per-visit values.** They include slews, parked time and the
  horizon, and within a high night my and mz vary by over 1000 N m from visit to visit.
- **The d14s in-sample correlation (Pearson r = +0.45 of coadd residual RMS with balance
  mx, n = 133 blocks) is a two-group difference on 6 nights.** April 2025 high nights are
  no worse than the normal nights right after; the worst high night, 20250912, is also the
  most extreme M1M3 vertical gradient (-0.54 C/m). With a quadratic gradient term the high
  nights rank 4, 13 and 2 of 31. Leave-night-out CV does not improve with mx alone. Do not
  present the state as the cause of the MIW changes over time.
- **The hardpoint pose in the EFD is about 0 whenever raised** (encoders minus a fixed
  reference); use the IMS for position and the forces, not the hardpoint pose.
- **ConsDB transformed EFD has none of these quantities** (only M1M3 accelerometers,
  glycol and cell temperatures, gradients and the AOS `m1m3_stress`).
- **Batch rate is EFD bound:** 17 parallel shards gave about 4 min per night against
  10-35 s for one process; about 220 nights per hour overall. Use 2 h shard limits.
