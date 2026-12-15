# AOS LUT slide deck

> **Status:** draft, all 21 slides drafted, awaiting Aaron's review · **Last updated:** 2026-12-15

The deck proposing a new Camera hexapod look-up table (LUT) from the bounce tests and the
science-visit pairs. `aos_lut_deck.pptx` is on Aaron's Rubin template; his slide briefs
are kept in each slide's speaker notes ("Brief: ..."), followed by the sources and
numbers behind the slide.

## Files

- `aos_lut_deck.pptx` — the deck, passed between s3df and the laptop through git.
- `build_deck.py` — drafts named slides in place: `python notes/20261213-aos-lut-deck/build_deck.py 6 7`.
  Only the slides named are touched, so Aaron's edits elsewhere survive. `--insert-after N
  --brief "..."` inserts a slide (then renumber `DRAFTED`).
- `make_figures.py` — the figures, `python notes/20261213-aos-lut-deck/make_figures.py fig06 fig09`.
  PNGs go to `figures/` in the deck folder under the data root, not git.
- `render_deck.py` — renders slides to `/tmp/claude_lo2/slideNN.png` for a fit check, with
  LibreOffice in `/sdf/group/rubin/u/roodman/envs/libreoffice_sif/libreoffice.sif`
  (conda-forge has no linux-64 LibreOffice). LibreOffice substitutes a wider font.

## Workflow

One editor at a time; git cannot merge two edits to a `.pptx`. Claude pulls, drafts,
renders, commits and pushes; Aaron runs his gitpull script, edits, commits and pushes.

## Slide map and sources

| slides | content | data |
|---|---|---|
| 2–3 | introduction; bounce nights table | `bounce_aba` leg counts |
| 4–5 | one T720 step (20260419 seq 347/350), donuts to DZ; DZ sequence | `fam_tables d14-sparse` |
| 6–7 | A–B–A on DZ(2,5); DZ(1,7) repeatability, three 40 deg nights | `bounce_aba d14s-batoid-22_12` |
| 8 | DZ to DOF, singular values | 22/12 recovery on `fitted_smatrix sparse_with22` |
| 9–10 | bounce Camera hexapod DOF, FAM and CWFS; AOS FWHM of the change | `bounce_aba` FAM and cwfs variants; `aos/code/aos_fwhm.py` |
| 11–16 | pairs method, need definition, per-bin fits, epochs, joint El × Rot model | elevation_pairs and rotator_pairs runs of 20261209, cross_term run 20261213 |
| 17–18 | pairs against the bounces | as above, plus `bounce_aba` |
| 19–21 | proposed LUT, coefficients, installation | cross_term `coefficients.csv` (v23 post, joint) |

## Decisions

- ΔDZ is B − A, with A interpolated in time to each B (`bounce_aba`); Aaron's caption
  wording, sign reversed to match.
- Slide 6 shows DZ(2,5) (good), slide 7 DZ(1,7) (poor). DZ(2,5) is also not consistent
  across nights (chi2/dof about 8/2), only in relative size (rms/mean 0.09 against 0.31).
- Slide 5 uses the `bounce_aba` visit cuts: seq 276 and 294 are cut, 9 triplets.
- Cam dz is left out of slides 17–20: in 22/12 it is degenerate with M2 dz, and the joint
  model's Cam dz disagrees with the Camera-only rotator pairs.
- Titles Claude changed from the briefs: 4, 5, 6, 7, 9, 15, 16, 17, 18, 19, 20.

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
