# Handoff: elevation pairs with the hexapod ΔLUT

> **Status:** current · **Last updated:** 2026-12-08 · **Kind:** working state (handoff)

**Settled 2026-12-08: the sign.** The stored sensitivity matrix is −(true S); the OFC law
carries the compensating minus sign (Aaron, after talking with Guillem). The full record is in
`smatrix/docs/smatrix_ofc_sign.md` (`1977600`) and the derivation in
`aos/elevation_pairs/elevation_pairs_equations.md`. The pair quantity is the DOF needed beyond
the nominal LUT, `R(Dev) + Trim + dLUT` (`raw`) or `R(Dev) + Π(Trim + dLUT)` (`proj`).

**Done and committed.**
- value_added group `dlut` (`d53a4d1`, `cddaa38`, `fc2fce7`; snapshot `20261206`).
- `aos/elevation_pairs/code/elevation_pairs_bins.py` (`aa43fad`) is the notebook as a script,
  with `--epoch old|v23|all` and `--lut-term raw|proj`. `run_pairs_cases.sh` runs all six;
  `bounce_compare.py` (`de9ab4c`) chains them against the bounce. `pairs_lib.project_dofs` is Π.
- Runs `20261208_bins_d14s_22_12_dt5min_del2p5_need_{epoch}_{term}` and
  `20261208_bounce_compare_need` (`summary.md`, `chain_hexapods.png`).

**Results (chain 70 → 30 deg against the bounce 30 deg leg).**
- v23: raw and proj agree with each other. Of 38 bounce secants above 3σ, 35 have the pair
  sign; the median pair/bounce slope ratio is 0.18 (dimensionless). M2 dy +79 ± 7 against
  +80 ± 9 µm; Cam dy +171 ± 28 against +268 ± 50 µm; Cam dx −515 ± 27 against −379 ± 41 µm;
  Cam rx −0.0027 ± 0.0002 against −0.0020 ± 0.0002 deg; Cam ry 65% of the bounce.
- old raw is far off where dLUT is large: M2 dy −1,420 ± 61 µm, Cam dy +1,560 ± 74 µm.
  old proj lands on v23: M2 dy +88 ± 12 µm, Cam dy +135 ± 55 µm, Cam dx −581 ± 56 µm.
- v1 disagrees in every case (pairs about −0.001 to −0.007, bounce +0.021 ± 0.002,
  dimensionless), as in earlier runs.

- **v23 split at the 2026-04-19 normalization switch** (20260419 dropped): v23pre 29,829
  pairs on 59 nights, v23post 43,025 on 60. Raw and proj agree within each half to about
  1σ. Pre against post (proj): Cam dy +301 ± 39 against +58 ± 26 µm, M2 dz +75 ± 10
  against +36 ± 7 µm, Cam dz −65 ± 9 against −39 ± 6 µm, M2 ry +0.00039 against +0.00080
  deg. The bounce 30 deg leg is one night, 20260713 (post), Cam dy +268 µm. The 40 deg legs
  show no such step: 20260418 +277, 20260513 +251 µm. The pre/post change in the pairs is
  open.

**In progress, not committed.** `notebooks/elevation_pairs_bins_v2.ipynb` has the new source
but still holds the outputs of the superseded 20261206 `dlut_all` run; the script replaces it.


**Next concrete action.** Aaron decides `raw` against `proj` (equations md 2.3) on the
argument, not the result; then `/wrap aos/elevation_pairs` and update the 20261122 note.
Open, other topics: `rubinwork/open_loop.py`, value_added `_olr`, thermal_focus
`MEASURED_SIGN` carry the reversed Trim sign (sign doc section 7); not changed.

**Tried and rejected.**
- `R(Dev) − Trim` (all earlier pair runs): Trim sign reversed.
- `Trim + dLUT − R(Dev)` (20261206 `dlut_all`): R(Dev) sign reversed.
- `Trim − Π dLUT − R(Dev)`: picked to match the data, no derivation.
- The jump test (deviation jump per ΔLUT jump): rejected by Aaron; the LUT is imperfect, the
  optical state changes with elevation, and the PID corrects only part of the deviation.
- Zero-Trim visits: per-visit scatter too large to decide anything.
