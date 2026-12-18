# Handoff: M1M3 support telemetry against the wavefront (`aos/m1m3_forces`)

> **Status:** current · **Last updated:** 2026-12-18 · **Kind:** working state (handoff)

Results and run directories are in `aos/m1m3_forces/study.md` (Log, newest first). This
file holds only the state and the dead ends.

**Done and committed** (all pushed; tree clean for this study).
- `2adfd07`: study created. `753fd08`: per-visit sessions table, coadd paired test.
  `d692d04`: open-loop DOF test (`optical_state` `_olr`). `076194a`: telemetry scan
  against FAM DZ and CWFS. `3cc80d1`: open loop (deviation - Trim) table, scan,
  robustness. `6550b52`: between-raise IMS test, IMS as a thermometer.
- The answer in `study.md` is current through `6550b52`.

**In progress.** Nothing uncommitted.

**Next concrete action** (not requested yet; offer it, do not start).
- Test whether balance fx and IMS rz cause the open-loop coma or both follow
  something else, such as the lateral actuators or wind: compare the measured Z7 slope
  with the S-matrix coma expected for the measured IMS tilt.
- Open, outside this study: the four questions for Doug in `scratch/m1m3_cell/README.md`.

**Tried and rejected, and why.**
- Coadd test reads `coadds`, not `miw`, for the per-block residual.
- Coadd pairing at 7 d found no pairs (April 2025 has no gradient); 10 d with a
  gradient-match flag instead.
- OLR pairing that required every neighbour to match the gradient left 1 of 21
  sessions. Neighbours are filtered one by one (16 of 21).
- Visit-shuffle null is too weak (visits in a session are correlated). The null rotates
  each session's telemetry in time by n/4 to 3n/4 visits.
- t with fewer than 20 sessions in 10 groups gives NaN; FAM uses one group per session.
- Jackknife t has 9 dof; the Gaussian chance rate (0.0027) undercounts.
- Closed-loop CWFS Z vs IMS correlations are mostly blur confounded; the ctrl set
  removes it. Closed-loop sizes understate the effect, hence the open-loop rebuild.
- Balance fz against focus appears only after the air-temperature controls; the truss
  temperature halves it. Not real. `ctrl` in `scan.py` and `key_pairs.py` now includes
  `truss_temp_mean_c`; the earlier closed-loop `ctrl` runs did not.
- Between raises, IMS x, y, z follow focus only because they track temperature; IMS adds
  nothing to a temperature focus model. ConsDB inside wind ends 20260713, so it cannot
  be a control past then.
- LUT nights: the `thermal_focus` list plus 20251214 and 20251216, and the night-median
  check also drops 20251209 (camera dx, dy +702, -1192 um off the reference), which
  `elevation_pairs` kept.
- Corner Zernike Trim term is S x Trim with S rebuilt from `corner_recovery_basis`; no
  new SVD (StateEstimator only).
