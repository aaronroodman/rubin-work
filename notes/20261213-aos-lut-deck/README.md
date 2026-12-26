# AOS LUT slide deck

> **Status:** draft, round 10 (47 slides, ending at `direct_cam_vs_cells`) · **Last updated:** 2026-12-17

The deck proposing a new Camera hexapod look-up table (LUT) from the bounce tests and the
science-visit pairs. `aos_lut_deck.pptx` is on Aaron's Rubin template; his slide briefs
are kept in each slide's speaker notes ("Brief: ..."), followed by the sources and
numbers behind the slide.

## Files

- `aos_lut_deck.pptx` — the deck, passed between s3df and the laptop through git.
- `build_deck.py` — drafts slides in place by tag: `python notes/20261213-aos-lut-deck/build_deck.py bounce_cam pairs_chain`
  (`all` redrafts every slide: do not use it once Aaron has edited slides by hand; it
  overwrote his slide 2 and 3 wording on 2026-12-15, restored the same day). Each slide carries `[slide: <tag>]` in its notes; the
  script adds slides missing from `ORDER`, deletes `OBSOLETE` ones and orders the rest,
  keeping untagged (hand-added) slides after the slide they follow. Only the slides named
  are redrafted, so Aaron's edits elsewhere survive.
- `make_figures.py` — the figures, `python notes/20261213-aos-lut-deck/make_figures.py fig06 fig09`.
  The ΔLUT and LUT figures are in `rubinwork.products.visit_pairs_lut.figures`;
  the same command names them.
  PNGs go to `figures/` in the deck folder under the data root, not git.
- The ΔLUT method numbers come from the study `aos/dlut_fit_method` (its `code/mode_iq.py`,
  `score.py`, `evaluate.py`; outputs in its dated run directories). `build_deck.py` reads
  the newest `mode_iq` run for slides `bounce_modes_iq` and `pairs_10_vs_22`. Files from
  before the move (`mode_iq_*.csv`, `wf_score.csv`, `*_evaluation.pdf`, `logs/`) are still
  in `figures/` and `logs/` under the data root; superseded, not read.
- `render_deck.py` — renders slides to `/tmp/claude_lo2/slideNN.png` for a fit check, with
  LibreOffice in `/sdf/group/rubin/u/roodman/envs/libreoffice_sif/libreoffice.sif`
  (conda-forge has no linux-64 LibreOffice). LibreOffice substitutes a wider font.

## Workflow

One editor at a time; git cannot merge two edits to a `.pptx`. Claude pulls, drafts,
renders, commits and pushes; Aaron runs his gitpull script, edits, commits and pushes.

## Slide map and sources

Order and tags: `ORDER` in `build_deck.py`.

| tags | content | data |
|---|---|---|
| intro, bounce_samples | introduction; bounce nights table | `bounce_aba` leg counts |
| bounce_z7, bounce_dz_sequence | one T720 step (20260419 seq 347/350), donuts to DZ; DZ sequence | `fam_tables d14-sparse` |
| bounce_aba, bounce_dz17 | A–B–A on DZ(2,5); DZ(1,7) repeatability | `bounce_aba d14s-batoid-22_12` |
| bounce_state | DZ to DOF, singular values | 22/12 on `fitted_smatrix sparse_with22` |
| bounce_cam, _m2hex, _dz, _m1m3, _m2modes | bounce DOF, FAM and in-focus CWFS | `bounce_aba` FAM and cwfs variants |
| bounce_modes_iq | largest change of each bending mode, its DZ terms and AOS FWHM | `mode_iq.py` on `bounce_aba d14s-batoid-22_12` |
| bounce_fwhm | AOS FWHM of the change | `aos/code/aos_fwhm.py` |
| pairs_schemes | which recovery (22/12, 10/10, 10/8; Camera 5/5) for which pairs, counts in the study runs and the product | `rubinwork.visit_pairs.need_pairs`, `visit_pairs_lut` |
| pairs_scheme_fwhm | elevation pairs: 22/12 ΔDOF as AOS FWHM and what each hexapod-only correction leaves | elevation_pairs run v23post, `make_figures.py fig_pairs_scheme_fwhm` |
| lut_decisions | "ΔLUT Method": Aaron's five points (2026-12-16); redraft only with his text | — |
| dlut_fit_method | the cell fit, bullets and equations typeset as one image (`fig_cell_method`) | `visit_pairs_lut v23post-cells`, `aos/dlut_fit_method/cell_fit_method.md` |
| pairs_grid | the cells of the ΔLUT fit, pairs per cell | table `cells`, `fig_fit_cells` |
| pairs_method … pairs_m2modes_epochs | pairs method, need, per-bin fits, chaining, epochs | elevation_pairs and rotator_pairs runs of 20261209 |
| cmp_cam, _m2hex, _m1m3, _m2modes | v23 post pairs against the FAM bounce, all 22 DOF | as above, plus `bounce_aba` |
| cells_cam_el, cells_m2_el, cells_cam_rot | step 1 (cell slopes chained head to tail per band) with step 2 (the ΔLUT at the band mean) on top; five DOF per slide, dz dx dy over rx ry | `cells_figure` |
| cells_cam_el_abs | as cells_cam_el, but 0 only at (70, 0) deg: each band's points shifted by its value at 70 deg from the 65-75 deg rotator cells, lines ΔLUT(El, band mean) − ΔLUT(70, 0) (Aaron, 2026-12-17) | `cells_figure(absolute=True)` |
| dlut_cam_maps, dlut_m2 | the ΔLUT: five Camera maps; five M2 lines | `fig_dlut_cam_maps`, `fig_dlut_m2` |
| lut_cam_dz … lut_cam_ry, lut_m2 | proposed LUT: v23 and v23 + ΔLUT maps per Camera DOF (one colour scale); M2 lines overlaid | `fig_lut_cam_maps`, `fig_lut_m2` |
| direct_cam_epochs, direct_cam_vs_cells | Aaron's two slides (2026-12-17): `aos/dlut_direct` PDF pages 15 and 3, Camera direct ΔLUT by epoch and against the cell fit; title only | `fig_dlut_direct_pages`, `aos/dlut_direct` run 20261216_compare |

## Decisions

- ΔDZ is B − A, with A interpolated in time to each B (`bounce_aba`); Aaron's caption
  wording, sign reversed to match.
- Slide 6 shows DZ(2,5) (good), slide 7 DZ(1,7) (poor). DZ(2,5) is also not consistent
  across nights (chi2/dof about 8/2), only in relative size (rms/mean 0.09 against 0.31).
- Slide 5 uses the `bounce_aba` visit cuts: seq 276 and 294 are cut, 9 triplets.
- Cam dz is left out of slides 17–20: in 22/12 it is degenerate with M2 dz, and the joint
  model's Cam dz disagrees with the Camera-only rotator pairs.
- Round 2 (2026-12-15): Aaron's 16-item review; slides 17-20 of round 1 deleted.
- Colours (Aaron, round 4: red and orange too close): epochs old LUT blue #2A6FDB, v23 pre
  green #1B9E77, v23 post red #D62728; elevation bins blue, green, red, purple, gold
  (`BIN_COLORS`), validated for colour-vision deficiency over all pairs. A redrawn figure
  reaches the deck only when its slide is redrafted.
- Notation (Aaron): DOF₂ − DOF₁ on slides, not Δneed. A single worked pair was dropped
  as not useful; the binned-vs-simultaneous slide replaces it.
- Binned vs simultaneous, along elevation at 30 deg: Cam dx −518 ± 6 binned against −491
  µm fit, Cam dy 68 ± 5 against 95 µm (formal errors); Cam dz, rx, ry agree. Cause: the
  2D polynomial's rotator and cross terms; an elevation-pair fit with El terms only
  matches (Cam dy 71, Cam dx −522 µm). Not tension with the rotator pairs (an
  elevation-pairs-only 2D fit gives the same gap). Worth 0.007 arcsec AOS FWHM. Binned
  OLS against Huber differs by 20 µm for Cam dy at 30-40 deg (heavy tails).
- Wavefront-space ΔLUT fit (2026-12-16, `visit_pairs_lut v23post-wf10_8`, builder
  `fit_space: wavefront`): both pair sets in 10/8, all hexapod coefficients in one Huber
  fit weighted by the 8-mode wavefront (M = GᵀG), ridge in normalized DOF on the dropped
  directions. Scored by `wf_score.py` (AOS FWHM left after each ΔLUT, binned and chained
  like the data, measurement = 10/8 needs of every pair). Median left over all rows:
  0.064 (22/12 + 5/5), 0.065 (10/8 + 5/5), 0.059 arcsec (wavefront fit). Per rotator band
  at 30-40 deg: 0.05-0.10 left for all three. Floor with an El-only M2 LUT and a free
  Camera: 0.005-0.045 arcsec (elevation pairs), 0.03-0.14 (rotator pairs at ±60 deg), so
  M2 elevation-only is not the limit; the Camera polynomial or the fit weighting is. In
  10/8 the rotator pairs carry 1.5-3 arcsec of M2 motion that the Camera cancels.
  Next: fit the polynomial to binned cell values in wavefront space (each cell weighted
  equally); try more Camera cross terms with night-wise cross-validation; check the
  35-45 deg band (0.33-0.45 arcsec left at ±60 deg rotator, few pairs).
- M2 vs rotator (round 7): in 22/12 the M2 hexapod DOF from the elevation pairs depend on
  rotator band (M2 dx at 30 deg −150 to −30 µm), though the M2 ΔLUT is elevation-only.
  Possible M2/Camera decenter-tilt aliasing; not tested.
- Scheme choice (round 6, the DOF version): from the elevation pairs, the hexapod part
  of 22/12, the best 10/10 and the best 10/8 fit leave the same wavefront, within 0.0008
  arcsec AOS FWHM at every elevation; 22/12 leaves zero by construction there. A
  corner-wavefront version (real 22/12 residual, FWHM at the 4 corners) is offered, not
  built.
- Slide 15: hexapod-only residuals (10/10, 10/8) are the projection residual
  (I − U Uᵀ) ΔDZ, which reproduces the stored 22/12 residual exactly.
- Rotator curves by elevation (`pairs_rot_by_el`, `_el2`, `model_2d_proj`) use the
  product's own Camera 5/5 rotator pairs (from `v23post-cells` on, all 49,947 of them; round 5; before, the 22/12 cross_term pair
  set). The 14,615 pairs passing both cuts are stored as elevation pairs, recovered in
  22/12, so they are left out of these plots (the Camera fit uses them). Cells 10 deg (20
  deg for 35-45 deg elevation), at least 50 pairs, chained only over cells contiguous with
  rotator 0: a gap would count as zero slope. 25-35 deg has 9 to 15 pairs per cell next
  to 0 and is not shown. The 35-45 deg band departs from the others (Cam dy −400 µm at
  rotator +20 to +60 deg where the others rise to +300 to +900 µm); the fit follows the
  higher bands.
- Rotator coverage: pair visits reach |rotator| 79.5 deg (pair means ±78 deg; 70-80 deg
  cells 25 to 246 pairs per band). MTHexapod evaluates elevation × rotation as plain
  polyval2d (only temperature is a RangedPolynomial), so the fit's turn-over beyond 80 deg
  (Cam rx, Cam dy) is applied as-is but never reached by a science visit. Map colour
  scales use |rotator| ≤ 79.5 deg; beyond is shaded.

## Next

- ΔLUT now `visit_pairs_lut v23post-cells-extrap140@20261217` (Aaron, 2026-12-17): cells of
  140 pairs or fewer filled before the fit (slide 33 marks them; open points on 34-37). The ts_config_mttcs
  file is the build's `laser_rotation_elevation_plus_visit_pairs_v24.yaml` (the override in place of
  `laser_rotation_elevation_v23.yaml`); `MTHexapod_v7_init_LUTv24.yaml` is the full `_init.yaml`.
- Aaron dropped slides 45–56 (2026-12-16): `pairs_10_8`, `pairs_10_vs_22`,
  `installation` and the superseded ΔLUT slides; all are in OBSOLETE. His title and caption
  edits to slides 33–36 and 39–41 are in `build_deck.py`.
- Slide 33 `fits_compared` dropped (Aaron, 2026-12-16; OBSOLETE). Transfer of M2's
  leftover to the Camera (`v23post-cells-m2cam`) tested and not adopted.
- Cell-slope ΔLUT adopted (Aaron, 2026-12-16): `visit_pairs_lut v23post-cells@20261216`,
  method in `aos/dlut_fit_method/cell_fit_method.md`. The deck's ΔLUT slides
  (`make_figures.VPL_VARIANT`) now use it; the rotator-curve plots include the 14,615
  pairs passing both cuts, so 25–35 deg shows from −60 to 0 deg rotator. Median AOS FWHM
  left: 0.044 arcsec (elevation pairs) and 0.125 (rotator pairs), against 0.050 and 0.134
  for the per-pair fit. The 50–60 deg loss over all rotator angles (0.042 against 0.010
  arcsec) Aaron reads as the bounce-test non-repeatability (thermal or TMA hysteresis).
- ΔLUT anchored at (70 deg, 0 deg) (Aaron, 2026-12-15); rotator pairs in Camera 5/5, the
  elevation pairs in 22/12; Cam dz elevation terms only (5/5 rotator pairs: < 25 µm).
  `visit_pairs_lut v23post-el22_12-rot5_5@20261216`. The earlier variant name
  `v23post-22_12` (builds 20261215: both sets in 22/12, no constant; 20261216: as now) is
  retired.
- M2 hexapod and mirror modes: the bounce vs. pairs slides (cmp_*) are enough (Aaron).
- Aaron to choose the elevation-pair scheme for the proposed ΔLUT; the slides still use
  22/12. Over elevation 30–80 deg, |rotator| ≤ 60 deg (AOS FWHM, arcsec, median / max):
  10/10 − 22/12 0.058 / 0.23, about the 10/10 statistical error 0.078 / 0.18; 10/8 −
  22/12 0.004 / 0.012; errors 22/12 0.030 / 0.084, 10/8 0.036 / 0.089. 10/10 keeps
  v-modes 9 and 10 (singular value 0.050, M2 and Camera sideways together with M2 tilt),
  which noise drives: elevation-pair nMAD M2 dx 860 µm against 40 µm (10/8 and 22/12).
  Builds: `visit_pairs_lut v23post-el10_10-rot5_5@20261216`, `v23post-el10_8-rot5_5@20261216`.
- `visit_pairs_lut/v23post-22_12` (retired name) still on disk: the delete was blocked by
  the permission system; Aaron to remove it.

The v23 evaluation is validated in `aos/hexapod_lut_check` (answered 2026-12-15).

## Open, for Aaron

- Mirror modes (slide 14): Aaron named M2 B4 (0.067 µm, DZ(1,9) 0.083 µm, 0.033
  arcsec) as the largest; by amplitude and FWHM M2 B2 is larger on one night (20260711,
  0.120 µm, DZ(1,5) 0.170 µm, 0.047 arcsec).

- Check the LUT history line on slide 2 and slide 21 as a whole: the MTHexapod
  compensation form (whether a cos e × rotator cross term can be represented) and the
  release steps are not checked.
- Slide 19 sign: new LUT = v23 LUT + Δ follows ideal DOF = LUT + Trim + R(Dev) in ts_ofc
  DOF terms; check against the MTHexapod coordinate convention before any install.
- Slide 10 is a FWHM of the wavefront change, not a measured image-quality change.

## Tried and rejected

- Rendering with conda LibreOffice: not on conda-forge linux-64. Writing the PDF from the
  container straight to `/sdf/data` fails (I/O error 16); render in a bound `/tmp` directory.
- A ΔDZ/error heat map on slide 7: many high-order terms with tiny errors light up and
  hide the point; replaced by the night-to-night panels.
- Donut stamps on slide 4: the d14 sparse processing stores no stamps
  (`donutBlitzFamResults` tables only).
- Drawing the ΔLUT statistical error with `multivariate_normal` on the native-unit
  covariance (diagonal spans ~12 decades) gave absurd FWHM; `mode_iq.py` samples in
  correlation form.
- Redrafting used to leave orphan images (deck grew to 2.3 MB) and duplicate table titles;
  `prune_images` and named shapes fix both.
- Deleting then adding slides with python-pptx gives duplicate part names (a corrupt
  file); `main` renumbers the slide parts before saving.
