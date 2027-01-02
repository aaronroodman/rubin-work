# Handoff: joint optical-state and pointing fit (astro_state step 3c)

> **Status:** current · **Last updated:** 2027-01-02 · **Kind:** working state (handoff)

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

## The rotator corner pattern and the MIW (2026-12-26)

Commits `6c36e34c`, `d5600d53`, `a7afc504`, `da1fe377`; Log entries `d15f4942`, `e6526d1f`,
`868498c6`.

- `pattern_frame.py`: the corner deviation (total − Batoid) depends on camera rotator angle
  by 0.138 µm rms (curves to ±1 µm in Z5). A hexapod state explains 0.35 of its chi2. A
  per-corner camera-fixed constant explains 0.76; that constant matches the median CCS
  corner deviation in Z5, Z7 and Z8. The M2 dz / Cam dz trade comes from this.
- `miw_corner_rot.py`: the MIW (free 9-bin split or Z4-only 5-bin split, read at the true
  corner position) explains at most 0.19 of it, and none of the steady 0.2–0.4 µm corner
  offset. In elevation pairs the rotator-driven MIW change is 0.004–0.008 µm rms, which is
  negligible.
- `pattern_epochs.py`: the pattern is stable (B vs C cosine +0.91), except May 2026
  (cosine +0.33 to +0.57 with the other months). So it is not the MIW's temporal
  instability.
- **Bug fixed in `rubinwork.miw_corner`** (`a7afc504`): `MiwCornerLookup` read the OCS
  field at the rotator-zero corner points for every rotator angle. For the 22/12 states
  this put M2 dz / Cam dz of ±30–104 µm and Cam dx/dy up to 119 µm into the MIW route at
  ±30–60 deg.

### Remake status (2026-12-26)

- Rebuilt and merged into `v1/live`: `v22_12__miw__d14s_rso1224`, all 191,294 rows;
  `v50_34__miw__consdb_v1` for 20250728–20260713, now 129,232 rows (ConsDB has gained
  quicklook exposures since the October build; the batoid 50/34 variants have 102,448 in
  that span). Shards are in `/sdf/group/rubin/u/roodman/LSST/va_shards/miwfix_20261226`.
  The first submission died with `No space left on device` on /sdf/scratch, which may
  also explain December's unexplained failures. Snapshot `v1/snapshots/20261226` is
  current.
- The 21,969 `v50_34__miw__consdb_v1` rows for 20261027–20261221, added by nightly
  updates, were rebuilt (2 shards, `miwfix_20261226b`) and merged. No row from the old
  readout is left in either MIW variant. Snapshot `20261226b` is current.
- Remade: `nightlyiq/psf_field_drivers` run `20261226_drivers` (and `cache/inputs.parquet`);
  `thermal_focus/thermal_vmodes` run `20261226_mode_tables` (pinned to 20250724–20260714);
  `aos/cwfs_lut/output/cwfs_lut.pdf` and its parquets (pinned, overwritten in place; the
  October PDF is in `output/.ipynb_checkpoints/cwfs_lut-checkpoint.pdf`);
  `value_added_db_validation.ipynb` (`c741a0a2`). Set `bounce_tables
  d12-A_50_34_i_5rot_july` current to `old-tree-20261001`, its only build, so `cwfs_lut`
  finds its bounce pages again.
- `aos/elevation_pairs/notebooks/elevation_pairs_v1.ipynb` re-executed (run
  `20261226_pairs_dt2min`). It reads every night, so it now has 132 pairs, not 85; its
  2026-10-29 Log numbers are superseded by both the fix and the larger sample.
- All five remakes are done. Nightly updates now use the fixed `miw_corner`.

### Outputs made with the bug, to remake

The rebuild needs Aaron's OK for both batch submissions and for the merge into the live
database.

1. value_added `optical_state` rows, both `--intrinsic miw` variants. The merge upserts on
   (visit_id, variant_id), so the rows are replaced in place.
   - `v22_12__miw__d14s_rso1224` (191,294 rows, 386 nights, 17 shards):
     `bash rubinwork/products/value_added/builders/run_build.sh --what state --variant v22_12__miw__d14s_rso1224 --miw-build d14s-A_50_34_i_fsm_with22_5rot@20261203 --day-obs 20250415-20261114 --chunk 24 --shard-dir /sdf/scratch/users/r/roodman/va_shards_miwfix --mode batch`
     Its 2026-12-19/20 batch runs died, with home-file-system writes the suspect; the
     shard databases now go to /sdf/scratch, but the logs still go to `value_added/logs`.
   - `v50_34__miw__consdb_v1` (98,831 rows, 265 nights, 12 shards):
     `bash rubinwork/products/value_added/builders/run_build.sh --what state --variant v50_34__miw__consdb_v1 --miw-build d12-A_50_34_i_5rot@20261014 --day-obs 20250728-20260713 --chunk 24 --shard-dir /sdf/scratch/users/r/roodman/va_shards_miwfix --mode batch`
   - then `python -m rubinwork.products.value_added.builders.merge_db_shards --shards '/sdf/scratch/users/r/roodman/va_shards_miwfix/state_*.duckdb'`
2. Studies to rerun after the merge:
   - `nightlyiq/psf_field_drivers`: `20261220_drivers/psf_field_drivers.pdf` and its CSVs;
     `cache/inputs.parquet` (rerun `fetch_inputs.py`, which calls `MiwCornerLookup`
     directly); possibly `figures/best_wavefront_features.png`.
     `20261220_pointing/psf_pointing.pdf` uses no d14 column.
   - `thermal_focus/thermal_vmodes`: `20261007_mode_tables/thermal_vmodes.pdf`
     (intrinsic-comparison page) and `intrinsic_comparison.parquet`.
   - `aos/cwfs_lut`: `cwfs_lut.pdf` (intrinsic-spread pages) and
     `intrinsic_spread_*.parquet`.
   - `aos/elevation_pairs/notebooks/elevation_pairs_v1.ipynb`, whose embedded outputs and
     2026-10-29 Log numbers come from `v50_34__miw__consdb_v1`.
   - `value_added/db_validation/notebooks/value_added_db_validation.ipynb`, which plots the
     most-populated variant, `v22_12__miw__d14s_rso1224`.
3. Not affected: the visit pairs and every `visit_pairs_lut` LUT; the FAM and CWFS MIW
   sidecars (`run_make_intrinsic_sidecar.py` reads the true donut position), and hence
   `wfs_dof_compare`, the `cwfs` comparisons, the MIW `fits.parquet` and `bounce_aba` miw;
   optatmo's `MIWCombined` (it is given the donut OCS position); `miw_hull/azimuth_probe`
   (it samples OCS points directly).

## Plan 3e (2026-12-27/28; `aos/astro_state/plan_3e.md`, approved)

- 2a (`28d98ce2`, Log `295c5ad0`): the rotator corner pattern does not scale with
  elevation (scale 0.97–1.02 while sin z runs 0.27–0.70; b = −0.008 ± 0.043), so it is
  camera-fixed. 2b (the batoid gravity model) and the `camera_gravity` library move were
  skipped, because 2a removed their premise.
- Plan 1 (`b8f845b5`, Log `ae5124ab`): `-ccs-med` (c = median CCS corner offset) cuts the
  dz trade to −8 / +9 µm in rotator pairs (from −194 / +185 µm) and −43 / +32 µm in
  elevation pairs. The fitted c is degenerate (coma 1.0–1.3 µm); do not use it. The M2
  split is unchanged (spread about 910 µm against v24's 167 µm); the 10/10 wavefront-only
  diagnostic has 717 µm.
- **Next concrete action:** the M2 split. Test (a) a rotator-dependent pointing elevation
  term, removed like the azimuth terms (the pointing's El slope runs +0.09 to +0.33
  arcsec/deg with rotator band); (b) 22/12 and 22/14 with `corner_ccs: median`, to see
  whether the bending modes are what keep v24's split small.

## Plan 3h: extra-focal Z11 (2027-01-02; `aos/astro_state/plan_3h.md`, approved)

Done and pushed; numbers in the study Log of 2027-01-02. The intra-focal Z11 offset depends on
seeing (`aos/intra_extra`, not on thermal telemetry); taking Z11 from the extra-focal donut
(`fam_tables d14-sparse-z11x`, `miw d14sx-*`, `visit_pairs_lut` `corner_z11`) brings the
corner Z11 deviation to +0.005 µm and cuts the FAM states' mode 8 from +465 to +185 µm, but
leaves the LUT's dz fight as it was; mode 8 in the pairs follows no Z11 change. Decision:
drop mode 8; `v23post-cells-10_10pt-az-z11x-no8` is the current best 10/10 LUT variant.

Next: which DOF set (10/10 or 22/14 + pointing, no dz-pair mode, extra-focal Z11), then the
M2 dx elevation split (918 µm across rotator bands, unchanged) and the pointing model.

## Plan 3g: the dz-pair mode (2027-01-01; `aos/astro_state/plan_3g.md`, approved)

Done and pushed; numbers in the study Log of 2027-01-01. The M2 dz / Cam dz fight is one weak
corner mode (10-DOF mode 8, 22-DOF mode 12; singular value about 0.37 against 34.9 for
focus). It carries 0.042 arcsec of FWHM per 100 µm, nearly uniform over the field, and the
delivered FWHM shows no cost from it. Dropping it (`joint_state` `modes=`, variants
`v23post-cells-10_10pt-az-no8` and `v23post-cells-22_14pt-az-no12`, current @20270101)
removes the fight (even rotator term −194/+185 → +1/+1 µm) and cuts the dz pair scatter
from about 46 to 4 µm nMAD, leaving everything else unchanged. Aaron: with the mode zeroed
the LUT simply carries the dz split the kept modes give.

Next (Aaron to choose): which DOF set to take forward (10/10 or 22/14 + pointing, no dz-pair
mode), then the M2 dx elevation split (906 µm across rotator bands, unchanged by this) and
the revised pointing model.

## Corner offset c: what it is (2026-12-31)

Study Log entries of 2026-12-31 have the numbers. Commits `f16e8780`, `95919eff`,
`20d7cb02`, `0c6a1f8b` (plan 3f), `2fc97d2c`; runs `20261231_chip_donuts`, `_chip_maps`,
`_fam_frame`, `_fam_pointing`.

- **Inside the wavefront chips** (per-donut, 439,651 donuts): each half-chip carries a
  constant offset (change across the chip 0.005–0.15 µm); astigmatism equal in SW0 (extra)
  and SW1 (intra). Butler `donutBlitzCornerResults` positions are radians.
- **Full field, 25 FAM rotator blocks, no state fitted** (`fam_frame.py`): field-constant
  astigmatism is telescope-fixed (camera-fixed part (−0.011, −0.034) ± 0.034 µm against the
  corners' 0.236 µm), so the astigmatism part of c is local to the corners. Field-constant
  coma is camera-fixed, C = (0.24, 0.04) ± 0.03 µm, matching the corners' (0.156, −0.025)
  µm; plus a small camera-fixed linear astigmatism (0.04–0.07 µm per component).
- **Plan 3f Stage A failed**: a free per-visit state absorbs the camera-fixed coma with or
  without pointing (errors 0.5–0.7 µm). Stage B (pointing in `ts_intrinsic_wavefront`) not
  started.

## Next concrete action (Aaron to choose, 2026-12-31)

1. **Corrected 2026-12-31 (Aaron):** there is no missing camera-fixed intrinsic term. The
   FAM 50/34 states carry the rotating coma as decenters that turn with the rotator (sin
   terms Cam dx +693 ± 270, Cam dy −691 ± 311, M2 dy +823 ± 266 µm over 24 blocks), and the
   MIW is right without it. Option (a) (a CCS coma term in the MIW) is withdrawn.
   **Checked** (`fam_corner_astig.py`): the full 50/34 FAM state reproduces the corner
   deviation (gain 0.90–1.01 in Z5/Z6, median residual ≤ 0.066 µm); its hexapod part alone
   leaves −0.24 to −0.72 µm of astigmatism. The corner astigmatism offset is bending, not a
   camera term. It is the *net* bending (FAM state B1_1..4, B2_1..2 medians −0.112 to
   +0.102, small against the commanded Trim +0.234, −0.418, +0.235, +0.558, −0.442: the Trim
   cancels a larger static bending error), not the commanded Trim. Next step being explained
   to Aaron 2026-12-31: how the 10/10 LUT should carry the net bending (a telescope-fixed
   corner offset, or a recovery with bending DOF whose hexapod part feeds the LUT), then
   rotator terms for the decenters.
2. 22/12 sparse MIW (batch; needs the ask) — note Stage A found 22/12 does not fit the FAM
   DZ (chi2/dof 2.51 against 1.16 for 50/34).
3. Then the earlier queue: M2 split, variant B, revised pointing model.

## Next concrete action, earlier (pending Aaron's review of lut_22_14.pdf)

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
- **The MIW as the source of the rotator corner pattern:** ruled out (2026-12-26). It
  explains at most 0.19 of the chi2, and the pattern is stable across epochs.
- **Rebuilding the MIW with 22/14 + pointing:** not useful. The build removes the reachable
  wavefront, and pointing only re-splits that among DOF.
- **Rotator dependence as a sky-position (azimuth or hour-angle) effect:** ruled out. The
  slopes are the same in all 8 azimuth octants.
- **A wrong collOffset sign in the datum:** ruled out. (CA, −CE) equals Q·Trim, with slope
  1.002 and Pearson r = 1.000. The S-matrix test blocks predate the collOffset, so they did
  not test this.
- **Pointing in the per-visit MIW state fit (plan 3f, 2026-12-31):** does not pin the
  camera-fixed coma. The hexapods make field-constant coma with no image shift (decenter
  plus tilt), and a camera-fixed coma plus image shift is a rotating decenter. This
  confirms the 22/14 + pointing item above with numbers (`fam_pointing.py`).
- **One state shared across rotator angles in the MIW:** not available; each angle is a
  separate block at a separate time and the state drifts (Aaron, 2026-12-31).
- **Subtracting the commanded bending Trim's corner wavefront before the 10/10 recovery:**
  a no-op. need = Π(Trim) + dev already does the same thing, because Π is linear; and the
  corner offset comes from the net bending, which no telemetry gives (2026-12-31).
- **Tying the MIW bending modes to the Trim:** not needed; no full-field camera-fixed
  astigmatism.
- **Not a TPOINT refit before the state fit** (Aaron): the LUT and the pointing model are
  adjusted together at the end.

## Open items

- `wcs_localtest` collection in /repo/main: removal needs Aaron's OK.
- In the test blocks, the recovered M2 dx/dy steps are short (gain 0.71 and 0.83).
- A common −2.1 arcsec inward radial term in the CWFS WCS offsets is unexplained.
- `notes/todos/todo-ideas.md` items 17–20.
- 20261220/21 need a rerun once their raws are ingested (a new batch ask).
