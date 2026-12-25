# Handoff: joint optical-state and pointing fit (astro_state step 3c)

> **Status:** current · **Last updated:** 2026-12-25 (evening) · **Kind:** working state (handoff)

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

## Step 3d: the revised LUT (done 2026-12-25)

Aaron's correction: judge physical sag on the revised LUT (v23 + ΔLUT), not on the
per-visit state x' beyond the LUT. Done the v24 way:

- `rubinwork.joint_state` (library) holds the 22/14 + pointing estimator; the
  `visit_pairs_lut` builder takes a `pointing:` block. Variant `v23post-cells-22_14pt@20261225`
  (current) is v24's recipe with every pair in 22/14 + pointing, 20260420-20261219 in the
  pointing epochs A2/B/C. Commit `2d23ee21`.
- `aos/astro_state/code/lut_22_14.py` redraws the deck's ΔLUT/LUT figures (deck
  `make_figures.py`, via `LUT_DECK_VPL_VARIANT` / `LUT_DECK_OUT`) for the new variant and for
  v24, in `20261225_lut_22_14/lut_22_14.pdf`. Log entry `857f07e6`.
- Result: on deck slide 36 the M2 rotator bands split more than in v24 (M2 dx at El 40
  deg +260 vs −585 µm across bands; v24 about +15 vs −150). The camera keeps v23's rotator
  shape, where v24 reverses it.

- Camera fit fixed (2026-12-25, `58ce9245`, Log `06280cd6`): the cross-elevation pointing
  depends on azimuth (a pointing-model error), which made elevation and rotator cells
  inconsistent for Cam dx (mismatch at El 70 deg 269 µm; more polynomial terms did not
  help; 10/10 + pointing had it too). Variant `v23post-cells-22_14pt-az` fits and subtracts
  the azimuth terms (`joint_state.azimuth_terms`): mismatch 33 µm, as v24. Plots:
  `20261225_lut_22_14_az/lut_22_14_az.pdf`. Still open: Cam dz (rotator pairs trade focus
  between M2 dz and Cam dz, ±175 µm to RotAng ±70 deg) and the M2 rotator split.

## Next concrete action (pending Aaron's review of lut_22_14.pdf)

1. Variant B: M2 with rotator terms (Aaron agreed to try it second).
2. Decide whether the wavefront or the pointing reading of the camera rotator term is right
   before using either LUT. The frozen-Trim pair test (`rotator_term.py`) is the evidence so
   far.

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
