# AOS LUT slide deck

> **Status:** draft, round 2 (32 slides); only `installation` is left to revamp · **Last updated:** 2026-12-15

The deck proposing a new Camera hexapod look-up table (LUT) from the bounce tests and the
science-visit pairs. `aos_lut_deck.pptx` is on Aaron's Rubin template; his slide briefs
are kept in each slide's speaker notes ("Brief: ..."), followed by the sources and
numbers behind the slide.

## Files

- `aos_lut_deck.pptx` — the deck, passed between s3df and the laptop through git.
- `build_deck.py` — drafts slides in place by tag: `python notes/20261213-aos-lut-deck/build_deck.py bounce_cam pairs_chain`
  (`all` redrafts every slide). Each slide carries `[slide: <tag>]` in its notes; the
  script adds slides missing from `ORDER`, deletes `OBSOLETE` ones and orders the rest,
  keeping untagged (hand-added) slides after the slide they follow. Only the slides named
  are redrafted, so Aaron's edits elsewhere survive.
- `make_figures.py` — the figures, `python notes/20261213-aos-lut-deck/make_figures.py fig06 fig09`.
  PNGs go to `figures/` in the deck folder under the data root, not git.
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
| bounce_fwhm | AOS FWHM of the change | `aos/code/aos_fwhm.py` |
| pairs_method … pairs_m2modes_epochs | pairs method, need, per-bin fits, chaining, epochs | elevation_pairs and rotator_pairs runs of 20261209 |
| cmp_cam, _m2hex, _m1m3, _m2modes | v23 post pairs against the FAM bounce, all 22 DOF | as above, plus `bounce_aba` |
| pairs_rot_by_el | Cam dx, Cam rx vs. rotator by elevation band | cross_term run 20261213 pair set |
| model_2d, model_2d_proj, lut_v24 | polynomial ΔLUT maps, rotator projections by elevation band, v23 against v23 + ΔLUT | `visit_pairs_lut v23post-22_12` |

## Decisions

- ΔDZ is B − A, with A interpolated in time to each B (`bounce_aba`); Aaron's caption
  wording, sign reversed to match.
- Slide 6 shows DZ(2,5) (good), slide 7 DZ(1,7) (poor). DZ(2,5) is also not consistent
  across nights (chi2/dof about 8/2), only in relative size (rms/mean 0.09 against 0.31).
- Slide 5 uses the `bounce_aba` visit cuts: seq 276 and 294 are cut, 9 triplets.
- Cam dz is left out of slides 17–20: in 22/12 it is degenerate with M2 dz, and the joint
  model's Cam dz disagrees with the Camera-only rotator pairs.
- Round 2 (2026-12-15): Aaron's 16-item review; slides 17-20 of round 1 deleted.
- Rotator curves by elevation (`pairs_rot_by_el`) use per-cell Huber fits with formal
  errors, because the cross_term cells exist only for Cam dx and Cam ry.

## Next

- Revamp slide `installation` (Aaron's item 16).
- Decide the ΔLUT constant (pairs fix only differences): anchor at (70 deg, 0 deg), or set
  it from the mean need. `lut_candidate.yaml` in `visit_pairs_lut v23post-22_12@20261215`
  currently adds Δ with zero constant (Δ = 0 at elevation 0, rotator 0).
- Cam dz: the 22/12 rotator dependence (+300 µm at ±70 deg) is the M2 dz degeneracy;
  Camera 5/5 rotator pairs give about −5 µm. A variant with the rotator pairs in Camera
  5/5, or no rotation terms for Cam dz, is the likely fix.
- M2 1D ΔLUT is in the product but on no slide yet.
- Aaron may switch the elevation pairs to 10/10 (a new `visit_pairs_lut` variant).

The v23 evaluation is validated in `aos/hexapod_lut_check` (answered 2026-12-15).

## Open, for Aaron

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
- Redrafting used to leave orphan images (deck grew to 2.3 MB) and duplicate table titles;
  `prune_images` and named shapes fix both.
- Deleting then adding slides with python-pptx gives duplicate part names (a corrupt
  file); `main` renumbers the slide parts before saving.
