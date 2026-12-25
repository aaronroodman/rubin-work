# Handoff: joint optical-state and pointing fit (astro_state step 3c)

> **Status:** current · **Last updated:** 2026-12-25 · **Kind:** working state (handoff)

Paused 2026-12-25 by Aaron to review the sag-check and rotator-term outputs before deciding
how to proceed. The study is `aos/astro_state` (`study.md` Log has the numbers). The model
and notation are in `aos/astro_state/plan_3c_equations.md`; the decisions are in
`aos/astro_state/plan_3c.md`.

## Done and committed (all pushed)

| commit | what |
|---|---|
| `40580fc` | `plan_3c_equations.md` draft 2, Aaron's notation |
| `285d0b8` | `joint_state.py`: corrected datum, OGK weights, σ_B = 0.1 arcsec, 22/14 + pointing; run `20261225_joint_state` |
| `881273e5`, `9804b6f5` | `test_blocks.py`: S-matrix test blocks; run `20261225_test_blocks` |
| `0214a24b` | `sag_check.py` (run `20261225_sag_check`) and `rotator_term.py` (run `20261225_rotator_term`) |
| `9c197e7e` | Log entry "step 3c: sag check finds a camera-fixed rotator term" |

Also: `aos/joint_recovery_sim` (`433b5df`, `1d01181`, answered); `wfs/cwfs_wcs_offsets`
(answered); `cwfs_science d14-sparse_ext20261219` and `visit_dof d14sx-*` builds 20261223,
current.

PDFs sent to the laptop: `rotator_term.pdf`, `sag_check.pdf`, `joint_state.pdf` (the
20261225 run). Earlier sends are in the outbox if Aaron's SSH tokens had expired.

## In progress

Nothing uncommitted from this work. `aos/astro_state/study.md` carries the run-name fix
inside commit `9c197e7e`.

## What Aaron is reviewing

The 22/14 + pointing state follows the rotator, M2 included, which is unphysical. Cause: a
camera-fixed term turning with the rotator.

- **Summit Trim:** turns with the rotator (camera dx +1016 sin r µm). The collimation offset
  is exactly Q·Trim, and the RubinTV pointing after that offset is nearly flat.
- **Our wavefront-only state:** turns the opposite way (camera dx −765 sin r µm).
- **Frozen-Trim pairs** (n = 402): the wavefront sees a turning camera decenter of about
  1.3 mm. RubinTV moves by only −4.7 sin r (XEl) and −12.5 cos r (El) arcsec, against
  about 30 arcsec predicted. So it is not a rigid camera move. It is a camera-fixed
  wavefront pattern that is absent from the MIW (the MIW build projects out the kept
  v-modes) and that the model reads as hexapod motion.

## Next concrete action (pending Aaron's decision)

Proposed, not yet agreed:

1. Add a camera-fixed term to the joint fit in `joint_state.py`: a per-epoch CCS-fixed
   wavefront constant, plus a CCS-fixed pointing offset rotated by r. Then rerun
   `sag_check.py`.
2. Identify the pattern: the CCS-fixed double-Zernike content of the frozen-Trim pair Δx'
   (from `rotator_term.py`), against Batoid L1/L2/L3 and detector perturbations.

Later: decide how Z^other enters the fit; build the visit-pair LUT step for 22/14; then the
joint LUT and TPOINT adjustment.

## Tried and rejected, and why

- **Subtracting Q·Trim from the pointing datum:** wrong. The wavefront measures the total
  x' = Trim + u, so the datum is Δp = Δp^RTV + Δp^coll − Δp^epoch.
- **A 5σ cut on the joint residual:** it removed most 22/12 visits. Replaced by a 5 nMAD
  (≈ 25 arcsec) cut on Δp itself.
- **22/12 + v20/v21 ("+2"):** only 3% of those modes lies in the 8 hexapod decenter and
  tilt DOF. The right pair is v13/v14 (22/14).
- **σ_pt = 23.8 µm (σ_B = 2 arcsec):** that was a total residual, not a measurement error.
  Now σ_B = 0.1 arcsec.
- **White noise in the simulation's unweighted scheme:** replaced by the true OGK
  covariance for all schemes.
- **Reading the sag terms in the 22/14 state at face value:** invalid until the rotator
  term is modelled. The rotator harmonics carry 0.7–0.8 of the power of M2 dx, dy and ry,
  and the TPOINT residual El trend lands in M2 dx.
- **Rotator dependence as a sky-position (azimuth or hour-angle) effect:** ruled out. The
  slopes are the same in all 8 azimuth octants.
- **A wrong collOffset sign in the datum:** ruled out. (CA, −CE) equals Q·Trim, with slope
  1.002 and Pearson r = 1.000. The S-matrix test blocks predate the collOffset, so they did
  not test this.
- **Not a TPOINT refit before the state fit** (Aaron): the LUT and the pointing model are
  adjusted together at the end.

## Open items

- `wcs_localtest` collection in /repo/main: removal needs Aaron's OK.
- In the test blocks, the recovered M2 dx/dy steps are short (gain 0.71 and 0.83).
- A common −2.1 arcsec inward radial term in the CWFS WCS offsets is unexplained.
- `notes/todos/todo-ideas.md` items 17–20.
- 20261220/21 need a rerun once their raws are ingested (a new batch ask).
