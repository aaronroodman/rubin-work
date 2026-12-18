# Handoff: hexapod LUT v24 from science-visit pairs, bounces and slew IQ

> **Status:** current · **Last updated:** 2026-12-18 · **Kind:** working state (handoff)

Paused 2026-12-18 by Aaron; to be resumed in a new session. Supersedes
`elevation_pairs_dlut_handoff.md` and `rotator_pairs_handoff.md` (their "Tried and rejected"
lists still hold).

Terms: DOF correction required = R(Dev) + Π(Trim + ΔLUT used), the DOF needed beyond the
nominal v23 LUT (stored S = −(true S); `smatrix/docs/smatrix_ofc_sign.md`). ΔLUT = the
correction to the v23 hexapod LUT, in the MTHexapod elevation × rotator polynomial basis.

## Done and committed

Studies, all wrapped 2026-12-18 (Current answer and Log in each `study.md`):

| study | status | what it holds |
|---|---|---|
| `aos/bounce` | answered | elevation (T720) and four-angle rotator (T724) A–B–A bounces, FAM and CWFS source |
| `aos/elevation_pairs` | answered | elevation pairs, sign settled, by epoch; `elevation_pairs_equations.md` |
| `aos/rotator_pairs` | answered | rotator pairs, corner-sensor bounce, cross-term (`cross_term.md`) |
| `aos/dlut_fit_method` | answered | which ΔLUT fit; `cell_fit_method.md`; adopted `v23post-cells-extrap140` |
| `aos/dlut_direct` | answered | per-visit DOF binned directly against the cell fit |
| `aos/slew_iq` | answered | ΔAOS FWHM of the LUT error per slew; decomposition; fudge factors |
| `aos/hexapod_lut_check` | answered | our v23 LUT evaluation reproduces the applied LUT |

Products, builds current:
- `visit_pairs_lut v23post-cells-extrap140@20261217` is **LUT v24** (`ef40e56`, `bde4316`,
  `e039df6`, `1edf193`). Files in its build directory
  (`/sdf/group/rubin/u/roodman/LSST/rubin-work/products/visit_pairs_lut/v23post-cells-extrap140/20261217/`):
  - `laser_rotation_elevation_plus_visit_pairs_v24.yaml`: the start-up override for
    ts_config_mttcs `MTHexapod/v7/`, only `elevation_rotation_coeffs` (camera, M2). This is the
    file to hand over in place of `laser_rotation_elevation_v23.yaml`.
  - `MTHexapod_v7_init_LUTv24.yaml`: full `_init.yaml` with v24 coefficients. Not safe as an
    override: it carries `host: localhost`.
  - `delta_lut.yaml`: ΔLUT alone, with errors; base + Δ = candidate checked.
- Other variants (same product): `v23post-wf10_8` (pairs on 10/8, used by slew_iq),
  `v23post-cells5_5-extrap140` (Camera-only test), and the earlier fit methods.
- `visit_dof d14s-{22_12,cam5_5}@20261217`, `dlut_maps {old,v23pre,v23post}-{22_12,cam5_5}@20261217`
  (`194cdc7`).
- `bounce_aba`: `d14sr-*-T724multi-*@20261209`, `d14s-cwfs-*`, `d14sr-cwfs-*@20261213`.
- `lut_astrometry v24-cells-extrap140` (astrometry topic) reads the v24 file by name.

Libraries: `rubinwork/visit_pairs.py` (`find_pairs`, `project_dofs`, `need_visits`,
`copy_wide_cells`, `fill_cells`), `rubinwork/dof_fwhm.py` (`DofFwhm`, AOS FWHM of hexapod DOF).

Deck: `notes/20261213-aos-lut-deck/aos_lut_deck.pptx`, 48 slides, last `5cc2ffc` (slide 48 =
slew_iq summary). Built per slide tag by `build_deck.py <tag>`; figures by
`make_figures.py <fig_function>`. **Never run `build_deck.py all`**: it redrafts slides Aaron
edited by hand.

## In progress

Nothing uncommitted from this work. `aos/elevation_pairs/elevation_pairs_equations.jpg` is
untracked and is Aaron's.

## Next concrete actions

1. Hand `laser_rotation_elevation_plus_visit_pairs_v24.yaml` to Tiago for ts_config_mttcs; after
   it is live, define a `v24` epoch in `visit_dof` / `visit_pairs_lut` and rerun
   `aos/dlut_fit_method/code/score.py` on v24 visits.
2. Open questions, in order of how much they matter to the LUT:
   - v23pre against v23post Cam dy (+270 ± 31 against +68 ± 21 µm, 70 → 30 deg), unexplained.
   - Bounce from FAM against from corner sensors: rotator bounce CWFS/FAM 1.24–1.53 in Cam dx,
     dy (dimensionless). The pairs and LUT v24 follow the corner sensors.
   - slew_iq: the fudge factor (0.0056 arcsec/deg × |ΔEl|) and the growth of the change with
     time between visits; Aaron's hypothesis is air currents in the TMA tube.
3. Optional, offered: deck captions say "need", switch to "DOF correction required"; switch
   the deck and `dlut_direct` to `rubinwork.dof_fwhm` (equal to 2e-16 arcsec).

## Tried and rejected

- **Camera-only ΔLUT** (elevation pairs on Camera 5/5, M2 fixed, `v23post-cells5_5-extrap140`):
  median AOS FWHM left on elevation pairs 0.0765 against 0.0408 arcsec. M2 stays in the fit.
- **Unfilled cells** (`v23post-cells`): Cam dy reached 4,130 µm at (El 25, Rot 80 deg).
  Filling cells of ≤ 100 pairs left the 140-pair corner cell driving it; the cut is ≤ 140.
  Filled cells: linear extrapolation or interpolation from the two nearest full cells, wide
  El < 35 deg rotator bins copied with error × sqrt(copies).
- **Night offsets in dlut_direct**: not reasonable; focus (dz) is corrected with the thermal LUT
  instead, and visits without truss temperature are flagged and not used for dz.
- **Using full `_init.yaml` as the override**: replaces the site hosts with localhost.
- **ΔLUT covariance draws in the native basis**: ill-conditioned (14–251 arcsec errors). Draw in
  the scaled basis (El/90)^i (Rot/90)^j.
- **Mean squares for the slew decomposition**: dominated by outliers; use medians and noise
  injection.
- **Noise matched in elevation only**: large-angle pairs are farther apart in time (3.7–3.9
  against 2.1 min) and the change grows with time; match elevation and time.
- **Elevation-linear fudge factor**: binned rms 0.019 arcsec against 0.007 for the angle
  fudge. At fixed lower elevation the extra still grows with |ΔEl|.
- **Causes of the slew extra ruled out**: mirror bending aliasing into 10/8, a consistent
  El-band ΔLUT error, slew-direction hysteresis.
- From the earlier handoffs: R(Dev) − Trim and other sign variants; `raw` R(Dev) + Trim + ΔLUT;
  the |ΔAz| < 5 deg cut; cos(El) scaling of the rotator slope; step-size non-linearity.
