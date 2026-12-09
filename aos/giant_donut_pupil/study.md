---
study: giant_donut_pupil
topic: aos
status: active
question: "With a Danish model that includes the spider, what wavefront (coma, astigmatism) do giant donuts give across the full focal plane including the corner WFS, and does the v4.02 CAD-matched pupil fit better than v1000?"
answer: 'v4_speed (Josh Meyers'' Batoid model and danish mask, pairs review 2026-11-22) fits the giant donuts as well as v4.02s and no better (fit c chi2/dof median ratio 0.9997-1.0008, dimensionless). Every pupil-edge result of the v4.02 pairs review holds, to 0.3 pixels on M1Baffle1, M3 outer and M1 inner and 0.6 pixels on M2 inner and CameraBody: the donut is thinner than the model at both edges on every pair; the CameraBody inner-edge miss follows the camera dy decenter; the spider translation (dy −0.6 to −2.0 pixels) and the wide vane shadows (61-120 mm) are unchanged; the outer-band chi2/dof excess (5.9 at 1.68-1.725 deg against 3.0 below 0.8 deg) remains. v4.02 also fits better than v1000 (median residual RMS ratio 0.94, dimensionless).'
uses:  # also raws, the_monster refcat and rubin-optical-model directly
  batoid_intrinsic: v4_speed@20261122
started: 2026-10-18
---

# `giant_donut_pupil`: giant-donut wavefront over the full focal plane, v1000 against v4.02

> **Code:** `code/isr_cache.py` (binned ISR cache), `code/fp_mosaic.py` (focal-plane
> mosaic), `code/candidates.py` and `code/select_candidates.py` (candidate selection).
> Imports `rubinwork.giant_donuts` (the giant-donut library).

## Question

With a Danish model that includes the spider, what wavefront do giant donuts give across
the full focal plane, including the corner wavefront sensors (WFS)? What do coma (Z7,
Z8) and astigmatism (Z5, Z6) look like? Does the v4.02 CAD-matched pupil (spider at the
CAD location) fit better than v1000?

Data: day_obs 20251023, BLOCK-T626, r band, 60 s; exposure 2025102300337 (extra-focal)
and 2025102300340 (intra-focal). Both sit at ±4000 µm on the camera hexapod and ±4000 µm
on M2, a 4 + 4 mm split, about 7.6 mm effective defocus. Rotator angle 0.012 deg and
0.149 deg. Background: `aos/intra_extra/item7_giant_donuts_handoff.md`,
`aos/intra_extra/giant_donuts_pupil_findings.md`.

Optical models: `~/notebooks/rubin-optical-model` at commit `e2a1e54` (read only).

## Current answer

Final on the v4.02 masks (pairs review, 2026-11-20): `conclusions.pdf` in run
`20261120_pairs_review` gives each conclusion with its supporting pages; the rows are in
`findings.md`. Parked: Aaron will revisit the study once Josh's v4_speed Batoid model
and pupil (danish mask) are tested.

Settled:
- v4.02 fits better than v1000: residual RMS lower on 16 of 16 clean sides, median ratio
  0.94 (dimensionless). Most of the gain is the spider, 50 mm off in v1000.
- Inside 1.725 deg the fitted Z5–Z8 stay within ±3 µm of wavefront with no field trend; the
  1–3.9 µm outer-band Z5–Z7 is pupil bias, not wavefront.
- The +3.3 pixel edge-centre shift looks like coma (Z7 +0.7–0.8 µm) but the whole-donut fits
  find +0.02 to +0.24 µm: it is not wavefront coma.
- The donut is thinner than the model at both edges, on every pair and in both field bands:
  outer edges 0.2–0.96 pixels inside, and at 0.25–0.5 deg the inner edge +0.35 to +0.77
  outside. Diffraction gives about half.
- The v4.02s camera silhouette matches Batoid (0.0 pixels median).
- The spider offset is a translation, not a rotation; not danish, the TEA, the detector, ISR
  or the rotator.
- The vane shadows are wider than opaque 50 mm vanes: about 107 mm extra-focal and 61–67 mm
  intra-focal on every pair, flat in rotator angle.
- Where M1 inner sets the edge, the data show the M1 roll-off's signs; where M3 outer sets
  it, an intra-focal rim (`aos/mirror_edge_rolloff` fits both).

Open:
- The spider translation: dy −1.64 / −2.05 pixels (extra / intra) on night 1, −0.59 to −1.61
  on night 3; neither telescope-fixed nor camera-fixed, and two pairs with the same Trim
  differ by 0.69 pixels.
- The camera-silhouette miss with v4.02s follows the camera dy decenter the masks lack
  (extra −0.65 pixels at 0 mm, +1.25 to +2.43 at −2.1 to −2.8 mm), oppositely on the two
  sides of focus.
- The night 1 sign flips with focus at M1 inner and M2 inner shrink on night 3; M2 inner
  stays +0.6 to +1.9 pixels intra-focal.
- The TMASection and M1Baffle1 edges the mask lacks (chi2/dof 2.1–2.8 at 1.69–1.70 deg).
- The residual spider rotation, −0.026 / +0.087 deg on night 1.

## Log

### 2026-11-22 — pairs review with the v4_speed model and mask

The pairs-review donuts refit with Josh Meyers' v4_speed Batoid model: its danish
obscuration file as the mask, and the `batoid_intrinsic` v4_speed@20261122 intrinsicTA
(giant config, +4 mm camera and M2) as the reference wavefront. Science sides only, out to
1.725 deg; no corners and no v4.02 pages (Aaron's choice). Code: `code/v4speed_fits.py`,
`code/v4speed_review_batch.sh`, `code/pairs_review.py --mask-set v4speed` (`521bc9e`,
`5dd6183` and this commit). Fits in `<run>/v4speed/` of `20261023_pupil6` (night 1) and
`20261118_night2_<day_obs>`; review run `20261122_pairs_review_v4speed`
(`conclusions.pdf`, draft for Aaron's review; `summary.pdf`, its first page the donut
sample in CCS; per pair `focal_plane.pdf`, `fit_gallery.pdf`, `edges.pdf`).

Choices:
- The night 3 pairs are i band, so the v4_speed variant gained i (build 20261122, job
  46545912; its r rows equal 20261121b to 0.0). The obscuration file is r band only and is
  used for i, as v4.02 was.
- danish annulus R_outer 4.18 m, eps 0.612 (the batoid pupilObscuration, as in the closure
  study), not M1 inner 2.5833 m, which would give eps 0.618 against the TA's 0.612.
- Element labels (`psi_labels.py`) use the v4_speed elements and the fit's own reference
  (`v4speed/reference.json`, band i for night 3; the v4.02 night 3 labels used r).
- Night 1 vane widths now refit the blur free, as night 3 does, rather than using the
  pass 5 blur.
- The CameraBody miss page keeps the v4.02 psi ranges (intra 330-30, extra 160-200 deg).

Jobs: fits 46546524 (night 1, 173 sides, 27 min), 46546525 (20261107, 143 sides,
15 min), 46546526 (20261108). The last hung at 453 of 462 sides: 120 workers at about
3.3 GB filled the 503 GB node, a worker most likely died, and the pool waited for it.
Resubmitted with 64 workers and 6 GB per CPU (46575063, 31 min, resumed from the saved
sides); review 46575064 (19 min). 0 fit errors; one side, 036_K1042 extra, fails as it did
with v4.02.

Fit c chi2/dof on matched science sides (dof about 7.3e5 per side):

| source | sides | v4_speed median | v4.02s median | v4_speed / v4.02s median | v4_speed / v4.02g median |
|---|---|---|---|---|---|
| night 1 (r) | 173 | 4.074 | 4.069 | 0.9997 | 0.9990 |
| 20261107 (i) | 143 | 3.362 | 3.398 | 1.0004 | 0.9960 |
| 20261108 (i) | 461 | 2.885 | 2.870 | 1.0008 | 0.9992 |

By field radius, all sources (v4_speed / v4.02s chi2/dof, dimensionless): 1.000 below
0.8 deg (306 sides, median chi2/dof 2.97), 1.000 at 1.4-1.6 (266, 2.98), 1.002 at
1.6-1.68 (127, 3.36), 1.003 at 1.68-1.725 (49, 5.90).

Median data − model edge per visit (pixels), science sides, v4_speed; night 1 first, then
the night 3 range:

| band (deg) | edge, element | intra | extra |
|---|---|---|---|
| 1.6-1.725 | outer, M1Baffle1 | −0.61; −0.84 to −0.44 | −0.56; −0.66 to −0.40 |
| 1.6-1.725 | outer, M3 outer | −0.35; −0.62 to −0.40 | −0.35; −0.39 to +0.08 |
| 1.6-1.725 | inner, M1 inner | −0.25; +0.32 to +0.52 | +1.30; +0.16 to +0.46 |
| 1.6-1.725 | inner, M2 inner | +1.68; +0.71 to +1.04 | −0.59; +0.04 to +0.43 |
| 1.6-1.725 | inner, CameraBody | +1.52; −0.56 to 0.00 | −0.36; +1.33 to +2.72 |
| 0.25-0.5 | outer, M1Baffle1 | −0.43; −0.81 to −0.55 | −0.55; −0.66 to −0.42 |
| 0.25-0.5 | inner, M1 inner | +0.59; +0.31 to +0.53 | +0.66; +0.51 to +0.81 |

Against v4.02s per visit (Log 2026-11-20): M1Baffle1, M1 inner and M3 outer within
0.3 pixels, M2 inner within 0.46. The CameraBody miss is 0.39-0.56 pixels lower than the
v4.02s silhouette miss intra-focal and 0.08-0.33 higher extra-focal; it still follows
camera dy extra-focal. M2 outer sets 7 bins
and no v4_speed telescope element (LowerMidLevel, LowerTopEnd, UpperTopEnd, M1Baffle2)
sets any.

Spider, science sides, per visit: dy −1.76 / −1.95 pixels OCS image (extra / intra) on
night 1, −0.58 to −1.67 on night 3, within 0.12 pixels of v4.02. Huber fit [dx, dy]_OCS =
a + R(rtp) b, median |residual| telescope-fixed 0.33 / 0.36, camera-fixed 0.39 / 0.27,
both 0.33 / 0.23 pixels (intra / extra), against per-visit errors 0.03-0.07: neither fits.
Free vane width extra 103.1, 107.2-107.5 mm and two at the 120 mm grid edge; intra 61.2,
63.5-67.6 mm; within 0.4 mm of v4.02.

v4_speed changes nothing this review measures. `findings.md` K1-K8.

Figures: `figures/v4speed_sample_ccs.png` (the donut sample in CCS), `v4speed_edges_1p6_1p725.png`
(data − model edge per element, 1.6-1.725 deg), `v4speed_spider.png` (spider offsets and
vane widths against rotator angle).

![v4_speed donut sample, CCS](figures/v4speed_sample_ccs.png)

Next: Aaron reviews the eight draft conclusions (K1-K8) in
`output/20261122_pairs_review_v4speed/conclusions.pdf`; then drop the draft line
(`pairs_review.conclusions_pdf`) and set `findings.md` K1-K8 final. All work is committed;
no jobs running. Rejected: 120 fit workers on one node (a worker killed for memory hangs
`imap_unordered`); use 64 workers at 6000M per CPU.

### 2026-11-20 — wrap on v4.02; parked for Josh's v4_speed model

Wrap of the study on the v4.02 masks (v4.02g, v4.02s). The final pass is the pairs review
(run `20261120_pairs_review`: `conclusions.pdf`, `summary.pdf`, and per pair
`focal_plane.pdf`, `fit_gallery.pdf`, `edges.pdf`); its results are in `findings.md` (E1–E4,
R1–R8) and the Current answer.

Output cleanup (Aaron's OK; `d69f95c`, `3bb0c84`, `7415dc0`, `3e63640`): superseded label-run
PDFs and night 3 candidate PDFs removed, pass 1–4 `images/` arrays and unread ISR caches
removed, and the four ISR caches kept converted to Rice-compressed FITS. `output/` went from
45 to 18 GB. Passes 1–5 can no longer redraw their image pages without a refit; their PDFs
and tables stay.

Parked. Aaron will revisit the study once Josh's v4_speed Batoid model and pupil (danish
mask) are tested. Next, then:
- refit the five pairs (night 1 337/340, 20261107 366/388, 20261108 14/36, 152/147,
  168/190) with the v4_speed mask and rerun `pairs_review.py` against it;
- check the open items against the new model: the spider translation (dy −0.6 to −2.1
  pixels), the silhouette miss that follows the camera dy decenter, the TMASection and
  M1Baffle1 edges, and the vane phase strip danish cannot model (pass 6 Huygens sims,
  `20261023_pupil6/huygens*`).

### 2026-11-20 — pairs review on the v4.02 masks

The final review of this study on v4.02g and v4.02s, before the move to Josh's CAD-based
Batoid model and danish mask. Plan: `pairs_review_plan.md`; code: `code/pairs_review.py`
(`a10381a` and this commit). Run `20261120_pairs_review`: `conclusions.pdf` (each study
conclusion and its supporting pages), `summary.pdf`, and per pair `focal_plane.pdf`,
`fit_gallery.pdf`, `edges.pdf`.

Pairs: night 1 (20251023 340 / 337) as pair 0, and four night 3 pairs (20261107 366 / 388;
20261108 14 / 36, 152 / 147, 168 / 190). Within each pair the absolute Trim differs only in
dof0 and dof5 (−8000 µm intra − extra; no other DOF over 0.5 µm). Rotator angles 0.0–55.5
deg; camera dy Trim 0, −2.06, −2.23 and −2.82 mm. No new fits: 1.6-1.725 deg with both
masks and 0.25-0.5 deg with v4.02g, which v4.02s equals below 1.4 deg. New element labels
at 0.25-0.5 deg (`psi_labels.py --band`), and 577 rendered models, in Slurm job 46023018.

Element labels: near the field centre, removing M1Baffle1 also loses the inner-edge
crossing, so it ties M1 inner at the 50 pixel cap and won 4868 of 14760 inner-edge bins at
0.25-0.5 deg. `psi_labels.consistent_kind` takes the runner-up where an inner edge has a
clear-aperture label or an outer edge an obscuration label. It also moves 2-3 % of the
inner-edge bins of the outer-band runs (509 of 26100 on 20261108 v402g), which the element
tables of 2026-11-17 and 11-18 included. No outer-edge labels change.

Median data − model edge per visit (pixels), science sides; night 1 first, then the night 3
range:

| band (deg) | edge, element | intra | extra |
|---|---|---|---|
| 1.6-1.725 | outer, M1Baffle1 | −0.7; −0.95 to −0.55 | −0.5; −0.55 to −0.3 |
| 1.6-1.725 | outer, M3 outer | −0.25; −0.55 to −0.35 | −0.5; −0.75 to −0.2 |
| 1.6-1.725 | inner, M1 inner | −0.53 to −0.32; 0.0 to +0.48 | +1.18 to +1.34; 0.0 to +0.54 |
| 1.6-1.725 | inner, M2 inner | +1.85 to +1.93; +0.62 to +1.50 | −0.93 to −0.76; −0.20 to +0.40 |
| 1.6-1.725 | inner, silhouette v4.02s | +2.02; −0.02 to +0.40 | −0.65; +1.25 to +2.43 |
| 0.25-0.5 | outer, M1Baffle1 | −0.43; −0.83 to −0.56 | −0.56; −0.67 to −0.41 |
| 0.25-0.5 | inner, M1 inner | +0.58; +0.35 to +0.57 | +0.65; +0.51 to +0.77 |

- At 0.25-0.5 deg both data edges sit inside the model on both sides of focus: the
  r_inner / r_outer excess holds near the field centre too.
- The night 1 sign flips with focus (M1 inner, M2 inner, silhouette) shrink or swap on
  night 3: the silhouette miss moves from intra to extra.
- Spider shadows, science sides, per visit: dy −1.65 / −2.05 pixels (extra / intra) on
  night 1, −0.6 to −1.6 on night 3. Neither a telescope-fixed nor a camera-fixed offset fits
  (Huber fit, median residual 0.3-0.4 pixels against per-visit errors about 0.05), and
  pairs 3 and 4, with the same Trim, differ by 0.7 pixels intra. Free vane width 102-120 mm
  extra, 61-67 mm intra on every pair, flat in rotator angle.

Aaron reviewed the run; `findings.md` (E1–E4, R1–R8) and the answer are updated from it.
Superseded output removed (Aaron's OK): `psi_edges.pdf`, `gallery.pdf`, `psi_elements.csv`
and `parts/` in the pass 6 and night 3 label runs (their `labels.parquet` and `sides.csv`
stay, as pairs-review inputs), and the night 3 `candidates_<visit>_<side>.pdf`, replaced by
`focal_plane.pdf`. A second pass (Aaron's OK, 10.4 GB; `output/` 45 → 35 GB) removed
the pass 1–4 `images/` arrays, the ISR caches nothing reads (`20261020_isr_bin4`, and
`isr_bin4/` in the 20251027, 20250920 and night 2 review runs; their stamps stay), the
test runs `20261020_test_v2`, `20261020_test_v2_score`, `20261117_night3_check` and
`20261023_pupil6/huygens_test`. Passes 1–5 can no longer redraw their image pages
without a refit (`method.md`).

The four ISR caches left (20251023 337/340, 20260127, 20261107, 20261108) were converted from
float32 `.npy` to Rice-compressed FITS, quantize level 16 (`compress_isr_cache.py`, job
46217395, 2 min; Aaron's OK): 5665 files, 22.69 → 5.22 GB, `output/` 35 → 18 GB. Max
|FITS − npy| per row is 0.04–0.10 of the row's pixel noise and rms 0.018–0.022 of the
image noise (dimensionless). The pair 1 `focal_plane.pdf` redrawn from the FITS matches the
original to 2 of 255 in pixel value.

### 2026-11-18 — rim analysis: edge rule R0, the M1 roll-off and an M3 outer rim

Edge rules compared (`code/edge_rules.py`, `9dcc10c`; runs `20261118_edge_rules_<run>_<fit>`
for night 1 pass 6 `isr_phys_v402s`, 20261107 and 20261108 `v402s`, 235 sides; per-rule
pages for one star, `edge_rules_compare.py`, `7df7cae`): R0 50 % of the flat top, R1 50 %
of the local plateau, R2 steepest slope, R3 a blurred step fitted to the dark flank. R2 is
the noisiest (per-side nMAD 1.1-1.6 pixels against 0.8-1.3) and sits 1-2 pixels off the
others; R1 tracks R0 to 0.15 pixels. **Aaron chose R0**, with the per-edge spider cut (fit c
shadow within 6 pixels of that edge, no azimuth padding): about 155 bins per edge per side
measured, against about 123 with the old cut.

Batoid v4.02 against v4.03 (the M1 inner-edge roll-off of rubin-optical-model
`studies/mirror_figure_errors/SUMMARY.md`; `code/edge_rules_batoid.py`, run
`20261118_edge_rules_batoid`, 8 sides, 30 M rays each, about 75 min per side): R0 edge shift
v4.03 − v4.02 +0.81 pixels extra inner, −0.41 pixels intra inner (nMAD over bins 0.09
pixels), 0.00 on the outer edges.

Rim analysis (`code/rim_analysis.py`, `ac1b9f0`): R0 data − fit c model and the rim
contrast (peak within 10 pixels on the bright side over the 12-25 pixel plateau,
dimensionless), bins grouped by the element that sets each edge; science sides at
1.6-1.725 deg, nights 1 / 20261107 / 20261108:

| edge set by | side | data − model (pixels) | v4.03 − v4.02 (pixels) | rim data | rim v4.03 | rim danish, v4.02 |
|---|---|---|---|---|---|---|
| M1 inner | extra | +1.40 / +1.20 / +0.89 | +0.83 | 1.48 / 1.37 / 1.36 | 1.10 | 1.00 |
| M1 inner | intra | −0.38 / −0.43 / −0.29 | −0.44 | 0.90 / 0.95 / 0.94 | 0.95 | 0.98-1.00 |
| M3 outer | intra | −0.33 / −1.02 / −1.07 | 0.00 | 1.33 / 1.38 / 1.35 | 0.97 | 0.97-1.00 |
| M3 outer | extra | −0.25 / +0.41 / +0.16 | 0.00 | 1.00 / 0.98 / 1.00 | 0.98 | 0.97 |
| M2 inner | extra | −0.61 / +0.52 / +0.16 | +0.01 | 1.13 / 1.16 / 1.16 | 0.99 | 0.99 |
| M2 inner | intra | +1.99 / +1.38 / +1.05 | 0.00 | 1.10 / 1.07 / 1.09 | 0.98 | 0.98-0.99 |
| M1Baffle1 outer | both | −1.31 to +0.13 | 0.00 | 1.07-1.14 | 0.98-0.99 | 0.97-1.01 |

- Where M1 inner sets the inner edge, the roll-off gives the observed sign on both sides
  (the sign convention of SUMMARY.md, item 4, holds) and all of the intra-focal offset;
  extra-focal it gives +0.83 of +0.9 to +1.4 pixels, and a weaker rim (1.10 against
  1.36-1.48). The roll-off in the data is deeper or narrower than the azimuthal-mean fit,
  or the blur differs; fitting A and w to these profiles is the next step.
- Where M3 outer sets the outer edge, a strong intra-focal rim (1.33-1.38) and none
  extra-focal: the opposite sign to M1 inner, as a turned-up edge gives; SUMMARY.md has the
  M3 outer edge turned up about +80 nm over its last 50 mm. Not in any model yet.
- M2 inner intra +1 to +2 pixels and the silhouette are not the roll-off (shift 0.00).

Output: run `20261118_rim_analysis` (`rim_analysis.pdf`, `rim_elements.csv`). Writes to
`/sdf/data` hung from about 11:45 to 12:35 PT (a second WEKA fault, on more than one
node); the run was redone once they worked, with the same table.

### 2026-11-18 — night 3 submitted

The `live` database reads cleanly after the WEKA fix; snapshot `20261118` is current.

Night 3 is four intra/extra pairs (20261107 seq 366/388; 20261108 seq 14/36, 147/152,
168/190), each ±4.000 mm in both M2 z and camera z Trim about the pair midpoint. The
3.72–4.28 mm steps first quoted were from the previous sweep exposure, not the in-focus
state; so the ±4 mm masks are used (Aaron). Only z differs within a pair, but the Trim
decenters are large against night 1 (zero): camera dx −0.54 to +1.01 mm, dy −2.06 to
−2.82 mm; M2 dx, dy up to 0.30 mm. The masks assume a centred camera.

`night2_pipeline.py` has the two nights (`c68e483`); `code/night3_batch.sh` (`768a8d4`)
runs the pipeline, the psi labels and page for v402g and v402s, and the v402s gallery.
Jobs 45630858 (20261107) and 45630859 (20261108), runs `20261118_night2_<day_obs>`.

Those first two failed in 1 s (Slurm runs a spooled copy, so `dirname $0` was `/var`;
fixed, `0b3d2d9`). Reruns: 45631292 (20261107, 39 min) done; 45631295 (20261108) hit
4 h in the fit, 430 GB resident of 456 GB at 110 workers, so only about 17 fits ran at
once; resumed as 45697315 at 60 workers (19 min). `sbatch --export` splits on commas, so
that job ran `fit` only: `vanes` and `report` are still to run on 20261108 (`653d070`
makes the steps an argument).

Median data − model per element range (pixels), science sides at 1.6–1.725 deg, psi
pages `20261118_psi_labels_20261118_night2_<day_obs>_<fit>`; 20261107: 16 intra, 17
extra; 20261108: 56 intra, 53 extra:

| edge | element | 20261107 intra / extra | 20261108 intra / extra | night 1 intra / extra |
|---|---|---|---|---|
| outer | M1Baffle1 | −0.65 / −0.60 | −0.72 / −0.51 | −0.66 / −0.52 |
| outer | M3 outer | −0.32 / −0.20 | −0.39 / −0.61 | −0.24 / −0.51 |
| inner | M1 inner | +0.18 / +0.54 | +0.36 / +0.31 | −0.32 / +1.34 |
| inner | M2 inner | +1.16, +1.87 / about 0 | +1.01, +1.27 / −0.09, +0.30 | +2.07, +1.78 / −0.59, −0.94 |
| inner | silhouette v4.02s | +0.40 / +1.25 | +0.03 / +2.18 | +2.02 / −0.65 |
| inner | silhouette v4.02g | +4.55 / +4.47 | +3.76 / +6.14 | +5.62 / +2.77 |

Outer edges repeat night 1 to 0.3 pixels; M2 inner intra stays +1 to +2 pixels. The
extra-side silhouette with v4.02s grows with the camera dy decenter (night 1 0 mm,
−0.65; 20261107 −2.06 mm, +1.25; 20261108 −2.23 to −2.82 mm, +2.18 pixels): a hint,
three points, not tested. On 20261107 the extra inner label alternates between M2 inner
and M1Baffle1 at psi 120–160 and 208–238 deg (about half the donuts agree); not on
20261108.

Edge finder review (`code/edge_review.py`, `4e7c56f`; run `20261118_edge_review`, side
388_S4848323907389759872 extra). The dots are on 50 % of the bin's flat top (median at
0.70–0.90 r_out), but the data has bright rims inside both edges (up to 1.3 of the flat
top) and a skirt outside the outer edge at some azimuths (about 0.25 of the flat top for
5–15 pixels), which the model lacks; a local-level 50 % moves crossings by up to about
1 pixel. The gallery renders the stamp at 90 dpi, nearest neighbour, about 3 stamp pixels
per output pixel, so dots look off the rim there. The spider cut takes 55 of 180 bins:
shadow anywhere in the ring at the reference wavefront, widened ±1 bin twice; the vane
shadows are 2–3 deg stripes. A per-edge cut (fit c shadow within 6 pixels of that edge)
takes 20 inner and 15 outer bins. Open, for Aaron: the spider cut and the edge definition
(50 % of the flat top, 50 % of the local level, or an erf step fit per bin). The results
above use the current finder.

### 2026-11-17 — night 3 found; mask element per edge on the psi page

**Night 3.** `find_giant_nights.py --db` on value_added `live` (Trim through 20261110):
BLOCK-T746 `infocus_sweep_cam_m2_dz`, i band, 30 s, both hexapods stepped together.
20261107 seq 366 (intra), 388 (extra); 20261108 seq 14, 152, 168 (intra), 36, 147, 190
(extra). Steps from the in-focus reference: extra +3754 µm on both, intra −3724 to −4278 µm.
physical_rotator_angle 0.8–55.5 deg, with intra and extra pairs at about 3–6 and 36–39
deg: the first night since 20251023 with both sides. Not yet fitted. The catalog `current`
value_added build (20261105) lacks these nights; the nightly update failed on 2026-11-11
and on EFD credentials (now `EFDAUTH`), rerun as Slurm job 45567184.

**Mask element per edge** (`code/psi_labels.py`, `code/psi_edges_report.py`, commits
`0aa82d9`, `69ac659`). Aaron prefers the pass 4 psi page (data dots, model lines) to the
pass 5 one, and doubted pass 5's aperture labels. Pass 5 took them from one Batoid v4.02
trace at 1.7 deg / 45 deg, rotator 0, by a vote of the first clipper among rays near the
edge, and plotted Batoid edges about the ray centroid against data about the fit-a center.
Now, per donut at its own field, rotator angle and mask: the fit c danish model is rendered
with each active mask circle removed; the circle whose removal moves the edge most sets it,
and the move is the margin to the next one. Per-bin 50 % crossings (`pupil_edges.edges`),
not the robust finder, whose global harmonic fit moves the edge everywhere when M1 inner is
removed. The pupil clip is widened (`pupil_R_outer` 1.15, `pupil_R_inner` 0.5 of the
annulus), which otherwise coincides with M1Baffle1 and M1 inner; it moves the fit's edges
by 0.000 pixels.

First page, run `20261117_psi_labels_20261021_pupil4_science_intra` (pass 4, v4.02g, 16
science intra sides, 1.6–1.725 deg); every donut agrees on the element in every bin but
three one-bin ties. Median data − model per range (pixels):

| edge | element | psi (deg) | data − model | margin |
|---|---|---|---|---|
| inner | CameraSilhouette | −18 to 18 | +5.39 | 1.18 |
| inner | M2 inner | 18–58, 302–340 | +2.32, +1.55 | 3.5, 3.7 |
| inner | M1 inner | 58–302 | −0.48 | ≥ 40 |
| outer | M1Baffle1 | −132 to 130 | −0.66 | ≥ 40 |
| outer | M3 outer | 132–226 | −0.40 | 12.6 |

The inner-edge miss sits where elements that move with the ±4 mm camera and M2 steps set
the edge, not on M1.

All five sets, Slurm job 45567183 (284 sides, 11 min on 32 CPUs): runs
`20261117_psi_labels_<source>`, each with `psi_edges.pdf` and `psi_elements.csv`. Pass 6
`isr_phys_v402s` (full ISR, physical rotator angle, v4.02s), science sides 1.6–1.725 deg,
17 intra and 17 extra; median data − model inner or outer edge over the element's psi
range (pixels), every donut agreeing on the element:

| edge | element | intra | extra | 20251027 extra (50 sides) |
|---|---|---|---|---|
| outer | M1Baffle1 (clear) | −0.66 | −0.52 | −0.63 |
| outer | M3 outer (clear) | −0.24 | −0.51 | −0.23 |
| inner | M1 inner (obsc.) | −0.32 | +1.34 | +0.78 |
| inner | M2 inner (obsc.), both flanks | +2.07, +1.78 | −0.59, −0.94 | −0.37, −0.06 |
| inner | CameraSilhouette, v4.02s | +2.02 | −0.65 | +0.23 |
| inner | CameraSilhouette, v4.02g (pass 6 `isr_phys`) | +5.62 | +2.77 | +4.28 |

- The v4.02s silhouette removes the extra-side miss and cuts the intra one from +5.62 to
  +2.02 pixels (pass 6's +1.93 ± 0.39); its margin grows from 1.2 to 4.9 pixels and its
  psi range from 34–36 to 54–56 deg.
- The outer edge sits 0.2–0.7 pixels inside the model on both sides and both nights, on
  both clear apertures; diffraction gives −0.37 / −0.28 of it (V13).
- On the inner edge, M1 inner and M2 inner change sign between intra and extra: −0.3 and
  +1.8 to +2.1 intra, +1.3 and −0.6 to −0.9 extra. A static pupil error would not.
- 20251027 extra repeats night 1 extra within 0.6 pixels on every element.

`figures/psi_elements_pass6_v402s_science_intra.png`, `..._extra.png`.

Gallery (`code/psi_gallery.py`, commit `769d65e`): data, fit c model and (data − model) /
noise per side, model edges coloured by mask element; `gallery.pdf` in run
`20261117_psi_labels_20261023_pupil6_isr_phys_v402s` (34 science sides, 23 min on one CPU).


### 2026-11-14 — early ΔZ4 tables filed

Filed `figures/early_dz4_tables_20260917.pdf`, from an ad-hoc session of 2026-09-17 that
predates this study. Tables of Danish giant-donut fits for exposures 2025102300337
(extra-focal) and 2025102300340 (intra-focal), 8 mm defocus: ΔZ4 = Z4(extra) − Z4(intra)
and both sides of Z4, Z11 and Z22 (nm of wavefront), for three pupil models (Default /
`wep_17_10`, v3_14, v1000). The same session found that the per-donut CCD heights in the
`batoid_rubin_data` height map cannot explain the spread in ΔZ4; a field-dependent
Double Zernike k = 4 term in Z4 remained the open alternative.

### 2026-10-23 — parked

Aaron, 2026-10-23: a good stopping place. Waiting on two things: the CAD review with Josh
and Hannah (week of 2026-10-26, questions in `cad_review_summary.md`) and a rebuild of the
Batoid model from CAD and Zemax. Further passes on v4.02 would fit a model about to change.

Written: `summary.md` (the readable summary: 11 settled findings, 6 open, the ruled-out
list), `findings.md` rows M1 (camera body, `camera_body_review.md`), M2 (the two viewers,
commit `9b554e0`), N1 and N2 (night 2); `figure_index.csv` rerun. The Current answer is now
the short form of `summary.md`; the per-pass blocks are in the entries below.

Left running: Slurm job 41759352, the 20260127 fits of run `20261023_night2_20260127`.
Its output is preliminary (old masks) and need not be reported.

Next, in order:
1. The CAD review; record its answers against the five questions in
   `cad_review_summary.md`.
2. Rebuild the Batoid model and refit the danish masks from it (camera envelope at
   z 4.0–4.5 m, vane cross-section, TMA, mid-level and top-end baffles, r-band filter
   frame, M1 clear aperture). Check the new silhouette against Batoid at 1.1–1.4 deg,
   where v4.02s still uses v4.02g's circle.
3. Rerun pass 6 on night 1 with the rebuilt masks.
4. Night 2 Part B on the rebuilt model: 20260127 T680 seq 393–408 and 220–222, 20250920
   seq 274 (`night2_pipeline.py`, `night2_report.py`).
5. A separate thermal vane study (vane and air temperature against the shadow width), and
   a request for a giant pair at rtp ±90 deg.

### 2026-10-23 — night 2 review: which other nights have usable giant donuts

Run `output/20261023_night2_review` (`code/night2_review.py`, `submit_night2.sh`; commits
`d7e29d9`, `216d6b4`, `71bfa2d`, `1edd82c`, `df50f0a`), report `night2_review.pdf`
(8 pages), tables `sets`, `exposures`, `choice.json`. One check exposure per set: minimal
4×4-binned ISR on R22_S11, R12_S11, R03_S11 and R00_SW0, the donut radii, the star density
and the final selection rule; per exposure the Trim of all 50 DOF against its in-focus
reference.

Sets classified, 38 on 15 nights other than 20251023 (`night2_review.classify`):

| class | sets |
|---|---|
| extra-only (giant, unperturbed, no intra set that night) | 22 |
| perturbed (another DOF stepped beyond the focus) | 8 |
| other defocus (science outer radius more than 8 pixels from 338) | 3 |
| not giant | 3 |
| 8 mm (one perturbed) | 2 |

No night has a usable intra-focal set; the one intra set (20260705 T746) has outer radius
316 pixels against 338 on 20251023. The rule (both sides, r or i, 60 s, |galactic
latitude| > 40 deg) found no night and fell back to 20251212 T663 i band (5 exposures).
Its ranking counts donuts on three detectors only (0–3 each), too few to order the sets.

**Chosen (Aaron, 2026-10-23):** 20260127, T680 r band at RA 185 deg (seq 393–408, 16
exposures, galactic latitude +61.8 deg, physical_rotator_angle −47.9 to +59.0 deg in three
groups), plus its 8 mm seq 220–222 (RA 146 deg) and 20250920 T621 z 8 mm seq 274. Why: r
band as night 1, the highest latitude, and a rotator spread that tests whether the
translation is fixed to the image or the telescope.

Part B (`night2_pipeline.py`, `night2_report.py`) started the same day on the old v4.02
masks: runs `20261023_night2_20250920` (7 sides), `20261023_night2_20251027` (301 sides; an
i-band M2 dx ladder added to the list) and `20261023_night2_20260127` (1436 sides, fit
still running at parking, Slurm job 41759352). On 20251027, extra-focal, M2 dx 0 and
±1000 µm groups (59–79 sides each): spider dy −1.69 to −1.80 pixels and inner-edge dy +1.81
to +2.05 pixels OCS image, against night 1's −1.65 and +2.10; free vane width 76–92 mm
against 103 mm. Preliminary; not reported further.

Next: rerun Part B on the rebuilt model (see the "parked" entry), not before.

### 2026-10-22/23 — pupil pass 6: ISR, physical rotator angle, simulations, silhouette, vane width

Run `output/20261023_pupil6`, report `pupil_pass6.pdf` (44 pages). Setup as pass 5: v4.02,
intrinsicTA reference, fit c, guided spider tracer, robust edges, 188 sides. Heavy steps ran
as Slurm jobs (`code/submit_pass6.sh`) after a login-node reboot on 2026-10-22.

Recorded from Aaron (2026-10-22):
- **TEA study** (rubin-optical-model `studies/tea_decenter`, commits ba1a4c1, eb2bf79). A TEA
  decenter or tilt moves the spider shadows with a sign that flips between intra and extra
  (Batoid: 0.88 pixels per 10 mm on axis). In the pupil-frame vane id the data's m = 1 term
  has opposite signs (+0.4 deg extra, −0.4 deg intra at id 0); in OCS image azimuth it has
  the same sign. The flipping part of the translation is −0.13 ± 0.03 pixels (y), so the TEA
  is centered to about 1.5–2 mm, and the common −1.9 pixel translation is not a TEA effect.
- **Not coma.** Coma shifts the inner edge and the spiders the same way relative to the
  outer edge (center shift ∝ 6(ρ² − 1) for Z7); the data shift them in opposite directions.
  It would also need about 0.7 µm of Z7, against 0.14–0.24 µm in the whole-donut fits.
- **ConsDB** works with the RSP token. physical_rotator_angle is in
  `cdb_lsstcam.visit1_quicklook` (not `exposure`): 337 +0.0120, 340 +0.1495, 336 −0.0300,
  324 −0.0429 deg. That matches the EFD and sits +0.211 / +0.189 deg from the visitInfo rtp.
- **Future study:** the vane shadows (width, depth, their intra/extra difference) may depend
  on thermal effects.

Checked assumption, the rotator during the exposure: the parallactic angle changes +0.019 deg
(337) and +0.025 deg (340) over the 60 s. That is about 0.1 pixels of arc at r_half against a
10–12 pixel shadow, and at most 0.01 deg of δ bias. Negligible.

**Step 1, ISR.** `IsrTaskLSST` with the obs_lsst `isrLSST` overrides (`isr_config.py`):
bias, dark, flat, defects, linearity, crosstalk, CTI (`deferredChargeCalib` ← cti), PTC
gains. Off: brighter-fatter, gain correction (no `gain_correction` calibration). One sky
constant per stamp, as before. Calibrations (`isr_calibs.csv`), all under `LSSTCam/calib`:
bias and dark DM-53620/3s_v1_dp2_v2 (biasGen.20251215c, darkGen.20251215a), flat
DM-53668/3s_v1_oct_2025/flatAnaglyphGen-r.20251218a, defects defectGen.20251215a,
linearizer linearizerGen.20251215c, crosstalk DM-51599/cbp_crosstalk/crosstalkGen.20251121a,
cti ctiGen.20251215c, ptc ptcGen.20251215c. The ISR changes nothing beyond the errors
(fit-a center, OCS image, median ± error on the median, visitInfo rtp as pass 5):

| quantity | pass 5 extra | ISR extra | pass 5 intra | ISR intra |
|---|---|---|---|---|
| translation dx (pixels) | +0.137 ± 0.049 | +0.124 ± 0.049 | +0.115 ± 0.056 | +0.102 ± 0.056 |
| translation dy (pixels) | −1.694 ± 0.056 | −1.684 ± 0.047 | −2.118 ± 0.089 | −2.150 ± 0.079 |
| m = 1 amplitude (deg) | 0.355 | 0.355 | 0.431 | 0.425 |
| inner-edge circle dy, data − model (pixels) | +2.132 | +2.150 | +1.710 | +1.741 |

fit_ok rises from 183 to 188 of 188 sides; the ring flux is 5–9 % higher (PTC gains, flat).

**Step 2, rtp = physical_rotator_angle** (`rotator.parquet`; visitInfo kept as a column).
δ (danish spider_angle = rtp + δ): −0.020 deg extra (nMAD 0.050, error on the median 0.007,
n 91), +0.075 deg intra (nMAD 0.066, error 0.008, n 97). The rot20 check (step 3e) shows δ
recovers 0.76 (extra) and 0.86 (intra) of a real rotation (dimensionless; fitted over
drawn), so the corrected δ is −0.026 deg extra and +0.087 deg intra. The expected −0.08 /
+0.04 deg is missed by about +0.05 deg on both sides; intra − extra is 0.11 deg. The
translation and m = 1 do not change: dy −1.653 ± 0.045 / −2.071 ± 0.081 pixels, m = 1 0.353 /
0.415 deg.

**Step 3, simulations** (`sims/`; `pass6_sims.py`). 12 science donuts on both sides (per OCS
quadrant one near 0.5 deg and two near 1.50 and 1.68 deg, r < 14, all 8 shadows found in
pass 5) and 2 corner sides (SW1 extra, SW0 intra): 26 sides. Batoid v4.02 (reduced model,
30 million rays, 620 nm), design state, the side's field, giant offsets and physical rtp;
danish Kolmogorov blur 1.00 / 1.60 arcsec; data flux, data sky, Poisson; the data pipeline at
the sim blur. The sims have the design wavefront only.
- **danish has no spider or edge bias on the design pupil.** Sims (v4.02g fit): m = 1 0.001 /
  0.006 deg, translation dy −0.007 / −0.052 pixels, inner-edge circle dy −0.028 / −0.004
  pixels, ratio excess −0.0004 / −0.0005 (dimensionless). Per vane id the sims are within
  0.021 deg of zero. Subtracting them leaves the data whole: data − sim m = 1 0.345 / 0.385
  deg, dy −1.59 / −2.00 pixels, inner dy +2.11 / +1.78 pixels (the 13 sim donuts).
- **Rotation check** (drawn at rtp + 0.20 deg, fitted at rtp): δ 0.152 / 0.173 deg (error
  0.002 / 0.003). The sim shadows moved −0.202 / −0.204 deg, but fit c, run with the spider
  at rtp, moves its own model shadows −0.051 / −0.029 deg toward them, so δ sees the rest.
- **TEA +10 mm in y check:** the shadows move −0.825 / +0.829 pixels in the image (expected
  ∓0.88), opposite signs as expected. About the fit-a center only −0.56 / +0.65 pixels: the
  TEA central shade moves the fit-a center by −0.25 / +0.17 pixels too.
- **Sim fits at large field.** Danish fitted to its own Batoid sim: chi2/dof 0.87 median at
  field ≤ 1.4 deg (8 sides) with either mask; above 1.4 deg (18 sides) 1.30 with v4.02g (worst
  11.85, P1693 extra) and 0.90 with v4.02s (worst 2.80). The leftover at 1.69–1.70 deg (P1693,
  CR00SW0_0) sits on rays first clipped by TMASection (model has light the sim lacks) and
  M1Baffle1 (the reverse); the mask has no TMASection circle.

**Step 4, silhouette (v4.02s).** CameraSilhouette refitted to Batoid's inner edge where the
silhouette sets it (`pass6_silhouette.py`), split at 1.4 deg (the cubic extrapolated below
cuts up to 4.2 pixels into other bins at 1.30 deg with a 1.3 deg split). danish − Batoid in
silhouette-set bins at 1.45–1.75 deg: v4.02g −1.76 to −5.26 pixels (median per field and
config), v4.02s 0.0 median, worst −0.52. Data (science, 1.6–1.725 deg, 17 sides each):

| inner-edge miss, data − model (pixels) | v4.02g | v4.02s |
|---|---|---|
| extra, ψ 160–200 deg | +3.05 ± 0.67 | −0.28 ± 0.57 |
| intra, ψ 330–30 deg | +5.51 ± 0.44 | +1.93 ± 0.39 |

The intra miss that remains fits a silhouette radius change of +14.3 ± 4.4 mm and a center
change of −10.7 ± 4.6 mm (stop plane; RMS 1.92 → 0.45 pixels); extra +8.7 ± 7.4 mm and
+14.5 ± 7.8 mm (RMS 0.74 → 0.62 pixels), consistent with zero.

**Step 5, vane width** (`pass6_vanes.py`; one width for all vanes, blur fixed at the pass 5
free-fit value, 53 central-band science sides). Data: 102.8 mm extra (nMAD 3.6, n 26), 61.3 mm
intra (nMAD 2.0, n 27), against CAD 50 mm. Shadow depth data / model: 0.87 / 0.64 at CAD and
0.87 / 0.89 at the best width (extra), 0.53 / 0.44 and 0.53 / 0.51 (intra). chi2/dof (dof
about 7.4e5) 3.28 → 2.91 extra, 1.93 → 1.92 intra. Sims return 49.7 / 49.9 mm (nMAD 0.4 / 0.3).

**Shadow profiles and two candidate causes** (not in danish or the Batoid sims):
- Median central-band profile, ring level 1: extra depth 0.14 at the center with side lobes
  1.22 at ±10 pixels; intra 0.49, no lobes. Equivalent width (depth × FWHM) 10.0 pixels extra,
  5.4 intra, model 4.1 on both. An opaque vane gives the same on both sides of focus.
- **Fresnel diffraction:** the giant defocus puts the detector at an equivalent 12.7 km from
  the pupil; the Fresnel scale is 89 mm, 7.2 pixels. In 1D (560–690 nm, Kolmogorov blur) an
  edge's half level moves +1.23 pixels (1.0 arcsec) and +0.89 pixels (1.6 arcsec) into the
  lit ring. Away from the silhouette the data − v4.02s model is +0.8 / +0.45 pixels inner and
  −0.5 / −0.5 pixels outer (extra / intra), flat in field, and the predicted ratio excess
  (+0.003) is close to the measured +0.0036 / +0.0017. Diffraction alone fits the intra
  shadow (profile RMS 0.028 of the ring level) but not the extra one (0.18).
- **A phase strip along the vanes** (warm air): in 1D a 70 mm vane plus −1 rad at 620 nm
  (0.1 µm of optical path, Gaussian sigma 60 mm) fits both sides at once (RMS 0.060 extra,
  0.035 intra). That is about 0.1 K over 1 m of path, and is the static phase strip of
  `aos/intra_extra/intra_extra_phase_strip.md`. Camera telemetry at seq 335 and 341: body
  +0.6 to +0.8 K, L1 +0.7 to +1.6 K, shutter electronics return air +7.2 K above the ambient
  8.6 °C. Pointing: altitude 67.4 / 65.7 deg, azimuth 268.5 / 267.7 deg.
- Ruled out: CCD readout or CTI (translation dy −1.70 / −1.64 E2V and −1.75 / −1.57 ITL,
  bottom / top amplifier halves, extra); brighter-fatter (it would fill the shadows).

**Huygens validation** (job 41678068, `huygens_validate/`; 620 nm only, 1 side each, so
single-side numbers). Shadow equivalent width (depth × FWHM, pixels) and fit c chi2/dof
(v4.02s, dof 7.4e5 S51162258 extra at 0.569 deg; 3.8e5 CR00SW0_0 intra at 1.705 deg):

| variant | EW extra | EW intra | chi2/dof extra | chi2/dof intra |
|---|---|---|---|---|
| geometric | 4.2 | 5.0 | 0.91 | 2.60 |
| diffraction | 6.0 | 6.0 | 0.98 | 5.20 |
| phase strip −0.1 µm | 4.2 | 7.4 | 0.96 | 12.0 |
| phase strip +0.1 µm | 8.0 | 4.7 | 1.08 | 4.42 |
| data (central band, all sides) | 10.0 | 5.4 | | |

- Diffraction widens the shadows equally on both sides (EW 4.2 → 6.0 pixels) and moves the
  edges the way the data do (edge median +0.31 inner, −0.36 outer extra).
- The phase strip makes the two sides differ, and only the **positive** sign (+0.1 µm of
  extra optical path along the vane, i.e. colder or denser air) gives the data's
  extra > intra (8.0 / 4.7 against 10.0 / 5.4). The 1D fit had picked the other sign.
- A strip offset 40 mm along stop-plane y translates the shadow pattern by about ±0.2 pixels,
  the **same sign on both sides** (+0.23 / +0.17 for +40 mm), as the data's translation is.

**Huygens results** (jobs 41678069, 41681217, 3.5–3.9 h each; `huygens/`, `huygens_plume2/`,
`huygens_summary_all.csv`, `pupil_pass6.pdf` section 6). 26 sim sides, 5 wavelengths
570–670 nm, danish v4.02s fit at the sim blur; medians over 13 sides per side of focus.
Data on the same sides: shadow equivalent width 10.0 / 5.7 pixels (pass 5 shadows), edge
median data − model +0.75 / +0.42 pixels inner and −0.51 / −0.46 outer, ratio excess
+0.004 / +0.002 (dimensionless), translation dy −1.65 / −2.07 pixels.

| variant | EW extra / intra (pixels) | inner edge (pixels) | outer edge (pixels) | dy (pixels) | sim fit chi2/dof |
|---|---|---|---|---|---|
| geometric | 5.1 / 4.9 | −0.01 / −0.02 | +0.00 / +0.02 | −0.01 / −0.01 | 0.88 / 0.89 |
| diffraction | 6.8 / 6.0 | +0.31 / +0.26 | −0.37 / −0.28 | −0.03 / −0.00 | 1.45 / 1.01 |
| strip +0.10 µm | 8.8 / 4.5 | +0.30 / +0.28 | −0.38 / −0.28 | +0.01 / −0.02 | 2.34 / 0.96 |
| strip +0.15 µm | 9.6 / 3.6 | +0.30 / +0.27 | −0.37 / −0.27 | −0.06 / −0.01 | 3.03 / 1.08 |
| strip −0.10 µm | 4.9 / 7.7 | +0.33 / +0.26 | −0.36 / −0.29 | −0.03 / −0.01 | 1.33 / 1.39 |
| strip +0.10 µm, −120 mm in y | 7.2 / 5.5 | +0.32 / +0.27 | −0.39 / −0.28 | +0.21 / +0.14 | 1.62 / 1.06 |

- **Diffraction gives part of the edge miss and the ratio excess:** +0.31 / +0.26 pixels
  inner and −0.37 / −0.28 outer, about half of the data's, with the right signs, the
  extra > intra order, and ratio excess +0.002 / +0.001 (half the data's). It widens the
  shadows equally on both sides of focus.
- **A phase strip along the vanes of +0.10 to +0.15 µm of optical path (positive: extra
  path, so colder or denser air than ambient) reproduces the extra/intra shadow
  difference:** EW 8.8–9.6 extra and 3.6–4.5 intra, against 10.0 / 5.7. No single strip
  matches both; intra is 1.2–2.1 pixels short. The negative sign gives the reverse.
- **No strip gives the translation.** Strips offset 40–120 mm along stop-plane y move the
  pattern by 0.13–0.27 pixels, the same sign on both sides of focus, against the data's
  1.65–2.07 pixels. The translation and the inner-edge shift (+2.1 / +1.8 pixels) stay
  unexplained.
- The danish fit to the strip sims rises to chi2/dof 2.3–3.0 extra: danish cannot model the
  strip, as with the data.

![Huygens sims against data](figures/pass6_huygens.png)
![Sim page, CR00SW0_0 intra, v4.02g and v4.02s](figures/pass6_sim_CR00SW0_intra.png)

Next:
- the translation (dy −1.65 / −2.07 pixels) and inner-edge shift are still unexplained;
- a giant pair at rtp ±90 deg, to tell gravity-fixed from camera-fixed;
- the vane shadows against vane − air temperature (the thermal study Aaron flagged);
- a TMASection edge in the danish mask for 1.69–1.75 deg.

Step 7 done: `findings.md` (40 rows: 29 settled, 5 open, 6 superseded), `figure_index.csv`
(1 272 pages in 19 PDFs: 321 relevant, 2 superseded, 949 context), `method.md` "Conventions
in force", "Code map" and the run-directory check (passes 2–5 need their `images/` arrays,
pass 5 also the pass 4 run; pass 1's `20261018_fits` image pages need a refit), and the two
CLAUDE.md rules.

### 2026-10-21 — pupil pass 5: edge and spider validation, vignetting surfaces, rotator test, free blur

Code: `pass5_common.py` (side list, fit c re-rendering, guided spider tracer),
`pass5_edges_gallery.py`, `pass5_vignetting.py`, `pass5_spiders.py`, `pass5_blur.py`,
`pass5_analysis.py` and `pass5_report.py`; fix in `pupil_pass4_report.py` (`0fdb84b`). Run
`20261022_pupil5`: `pupil_pass5.pdf` (58 pages), `gallery_edges.pdf` (16 pages),
`gallery_spiders.pdf` (64 pages), and tables as parquet and csv. Setup as pass 4. The
188 sides are the 180 pass 4 band sides plus 8 pass 3 sample sides at 0.87–1.19 deg. Fit c
is re-rendered from the fit table; it reproduces the stored model images to 0.002
electrons per pixel at most.

**1. Edge gallery.** 188 sides, 12 per page, science then corner sensors, ordered by
field radius.
- About 54 of the 180 bins per side are excluded before any edge is measured: 39 spider
  bins plus their neighbours. The kept fraction is therefore counted over the eligible
  bins. Its median is 0.99 (inner) and 0.98 (outer), with a minimum of 0.87 and 0.84
  (dimensionless).
- Kept-bin RMS about each edge's own harmonic fit: median 0.72 pixels (inner) and 0.86
  pixels (outer).
- One side is flagged: S5117463914120775040 intra, at 1.451 deg. It has RMS 2.20 pixels on
  both edges, kept fraction 0.96. It is a 15.3 mag donut that fit c already marks as
  failed (`fit_ok` false). The edge finder holds up by eye on every other side.

**2. Vignetting surface, v4.02 full model.**
- Setup: field 1.7 deg at azimuth 45 deg, rotator 0. Full Batoid traceFull of 1.26 million
  stop-plane rays per side.
- Per 1 deg ψ bin, the edge's surface is the commonest first clipper of the blocked rays
  within 3 pixels outside the edge, with a 7 deg running mode.
- Spider bins are marked. At this field, vanes sit at ψ about 0 and 180 deg, so 20 of
  the 60 bins in each of Aaron's ranges are spider bins.

| side, ψ range | inner edge | outer edge | danish − Batoid, inner (pixels) | pass 4 data − fit c, inner (pixels) |
|---|---|---|---|---|
| intra, 330–30 deg | CameraSilhouette 30 deg, M2 10 deg (25–30, 330–335) | M1Baffle1 34 deg, TMASection 6 deg (357–3) | −3.3 median, −5.2 at most | +5.1 |
| extra, 160–200 deg | CameraSilhouette 20 deg | M1Baffle1 14 deg, TMASection 6 deg (177–183) | −3.9, −5.1 | +3.2 |

- The outer-edge mask matches Batoid there (0.0 pixels). The pass 4 outer-edge data − fit c
  is −1.0 pixels.
- So in exactly the ranges where data − model is positive, the inner edge is the camera
  silhouette shadow, and the danish v4.02g silhouette circle sits 3–5 pixels inside the
  Batoid edge. That is the same sign and size as the data − fit c miss.
- Elsewhere the inner edge is M1 (most of the ring) and M2 (25–56 and 304–335 deg intra;
  123–154 and 206–237 deg extra). The outer edge is M1Baffle1, plus M3 at 134–226 deg
  intra and 315–45 deg extra. Full table: `vignetting_ranges`.

![vignetting, intra](figures/pass5_vignetting_intra.png)

**3. The empty step 3 pages.** 15 of the 31 pages had panels collapsed to zero width:
6 SW0, 4 SW1 and 5 science.
- Of the listed causes: no stamp was missing, all were finite, no exception was dropped
  and no colour scale collapsed. Corner orientation was not the cause either; science
  pages were hit too.
- The fit text sat as axes text under panel (0, 0), about 970 pixels wide, wider than the
  axes. `tight_layout` then shrank every panel to zero. Which pages tipped over depends on
  that text width to within a few pixels.
- Fix: the text goes in reserved figure space. The 15 pages are regenerated in
  `pupil_pass5.pdf`.
- New rule: an empty panel prints `EMPTY: <reason>` (`report_utils.empty_panel`). It is
  used in the step 3, 6c and gallery pages.

**4. The missing spider profiles.** Pass 4 sample set, 392 shadows on 49 sides. 117
panels were missing, on 21 of 30 6c pages:
- "no data shadow within 5 deg": 94 shadows, 20 pages, model profile only. A tracing bug,
  not missing data. The blind tracer takes the eight deepest dips at 0.68 r_out as the
  shadows. Where that radius cuts the vignetted inner edge (G0664 intra: dips at 8, 15,
  336–359 deg), it locks onto dark-ring dips, and the real shadows never match.
- "model shadow not traced": 21 shadows, 12 pages. Blank and untitled, because psi_num
  was −1, so the panel was not drawn.
- "data chord rms over 2 pixels": 2 shadows, drawn.
- The profiles were saved correctly; the 6c plotting code was right.

Fix: a guided tracer (`pass5_common.guided_shadows`).
- The fit c vane deficit (with / without vanes) locates each model shadow.
- The data shadow is then the dip within 4 deg of the model shadow, per radius.
- Dark bins (running median under 0.3 of the profile median) are dropped.

Result: 390 of 392 sample shadows found, 1500 of 1504 over all 188 sides (pass 4: 1189
of 1440 band shadows). Where both tracers found a shadow, the data azimuth agrees to 0.02
deg nMAD. The 4 left are 2 shadows on CR04SW0_0 intra (model vane lit at only 1–2 of 7
radii) and 2 on S5068629139532819456 extra (data chord rms over 2 pixels).

**5. Spider gallery.** 64 pages: the 58 donuts with a missing shadow in pass 4 or 5, plus 6
with all 8 found in both. The 6 are central at 0.17 deg and at the band median, outer at
the band's minimum, median and maximum, and one SW0; no SW1 side qualifies. Each page
draws the data and fit c stamps with both chords, the traced centres at 7 radii and the
r_half circle, and labels ψ number and vane id.

**6. Rotator hypothesis.** 183 sides with 5 or more shadows.

*(a) Rotation only.* The fit c model is re-rendered at rtp + δ, for δ from −1.0 to +1.0 deg
in 0.05 deg steps (model azimuth response −1.00 deg per deg).
- δ median +0.132 deg (extra, nMAD 0.060, n 90) and +0.230 deg (intra, nMAD 0.069,
  n 93). Both are +0.180 deg (nMAD 0.077).
- The per-side curvature error is 0.10–0.12 deg; the error on the median is 0.008 deg.
- δ is significant against the pass 4 floor (0.2–0.4 deg rotation bias in the method, which
  cancels in data − model). It is not one value: the sides of focus differ by 0.10 deg,
  about 13 times the error of the median.
- Field dependence of δ is weak: against field radius, Pearson r −0.18 and Spearman rho
  −0.15 (extra); r −0.26, rho −0.26 (intra). Against sin(field azimuth), intra has r −0.43
  and rho −0.44 (n 93).
- It removes only the common term. The m = 1 amplitude is 0.355 deg before and 0.354 deg
  after (extra), and 0.431 and 0.430 deg (intra). The m = 1 phase is 184 deg OCS image
  azimuth.
- Per-vane residual after the best δ: −0.40 to +0.43 deg, still the m = 1 pattern. After
  rotation plus translation: 0.11 deg at most (`vane_residuals`).

*(b) Rotation plus translation, per side (Huber).*
- dx +0.14 pixels (nMAD 0.37), dy −1.69 pixels (nMAD 0.42), rotation −0.140 deg (extra).
- dx +0.12 pixels (nMAD 0.43), dy −2.12 pixels (nMAD 0.68), rotation −0.231 deg (intra).
- Translations are OCS image pixels. The residual RMS is 0.09 deg on both sides.
- The translation is what makes the m = 1 term: after it the amplitude is 0.001 deg
  (extra) and 0.003 deg (intra), with scatter nMAD 0.09 deg.

*(c) Centre test.* Data and model are each traced about their own edge-circle centre.

| centre | m = 1, extra (deg) | m = 1, intra (deg) | translation dy, extra / intra (pixels) | inner-edge circle dy, data − model, extra / intra (pixels) |
|---|---|---|---|---|
| fit a | 0.355 | 0.431 | −1.69 / −2.12 | +2.13 / +1.71 |
| outer-edge circle | 0.279 | 0.363 | −1.40 / −1.83 | +2.45 / +2.10 |
| inner-edge circle | 0.785 | 0.823 | −3.86 / −3.83 | 0 by construction |

The outer-edge centre takes up about 0.3 pixels of the translation. The inner edge's +y
shift and the spiders' −y shift both stay. So the centre choice does not explain the
translation. About the inner-edge centre, the spiders' offset doubles: their shift is
measured against the outer ring, and the inner shadow moves the other way.

*(d) rtp convention.*
- Every fit takes rtp = boresightParAngle − boresightRotAngle − 90 deg, wrapped, from the
  raw visitInfo (`fit_donuts.rtp_rad`), as blitz and ts_wep do.
- That gives −0.1989 deg (337, extra) and −0.0392 deg (340, intra). boresightRotAngle is
  ROTPA, 11.280 deg on both; the parallactic angle is 101.081 and 101.241 deg.
- How rtp is applied: danish `spider_angle = rtp` (degrees, added to each vane angle).
  Batoid rotates everything but the camera by −rtp. Zernikes OCS = R(−rtp) CCS, and edge
  azimuth OCS = CCS + rtp.
- obs_lsst and ts_wep define no CCS-to-rotator offset constant. The only constant is the
  −90 deg in the formula; obs_lsst's ROTPA patches apply only before 20250422.
- The EFD MTRotator.rotation actualPosition during the exposures is +0.012 deg (337) and
  +0.149 deg (340): +0.211 and +0.189 deg from the visitInfo rtp.
- That gap matches the fitted δ in sign and size (+0.13, +0.23 deg), but not the
  0.10 deg difference between the sides of focus.
- ConsDB returned HTTP 500 errors, so `physical_rotator_angle` was not checked.

**Verdict.** δ = +0.18 deg (nMAD 0.08 deg) is significant. It is about the EFD-minus-rtp
gap of +0.19 to +0.21 deg, so the visitInfo rtp may sit about 0.2 deg off the true
rotator angle. But a rotation removes none of the m = 1 term: 0.355 / 0.431 deg before,
0.354 / 0.430 deg after. The m = 1 term is a translation of the shadow pattern of about
−1.7 (extra) and −2.1 (intra) pixels in OCS image y, relative to the donut centre, and the
centre choice does not explain it.

![spider m = 1](figures/pass5_spider_m1.png)

**7. Free blur.** Fit c refit on the 53 central-band science sides, blur FWHM free
(0.5–2.5 arcsec), starting from fit c.
- FWHM 1.000 arcsec (nMAD 0.014, extra, 26 sides): chi2/dof 4.29 → 4.29 (dof about 745 000).
- FWHM 1.604 arcsec (nMAD 0.038, intra, 27 sides): chi2/dof 3.83 → 3.70 (dof about 728 000).
- A chi2 scan on one side of each confirms both minima. They are separate exposures, so
  the seeing can differ.

Shadow width (FWHM, pixels) and depth (dimensionless), medians:

| side | model | data width | model width | data/model width | data depth | model depth |
|---|---|---|---|---|---|---|
| extra | blur 1.0 | 11.5 | 6.5 | 1.76 | 0.87 | 0.63 |
| extra | blur free (1.00) | 11.5 | 6.6 | 1.74 | 0.87 | 0.63 |
| intra | blur 1.0 | 10.0 | 6.4 | 1.56 | 0.53 | 0.62 |
| intra | blur free (1.60) | 10.0 | 9.0 | 1.12 | 0.53 | 0.44 |

- The extra width excess does not go away with blur. On intra the fitted blur widens the
  model shadows close to the data's, but makes them shallower than the data (0.44 against
  0.53).
- The intra/extra depth difference in the data (0.87 extra against 0.53 intra) stays; the
  model does not make it at any blur.
- So the data vanes cast wider shadows than the v4.02 vanes at both foci. The depth
  difference between foci is not a blur effect.

Next:
- The camera silhouette: fit its circle to the data inner edge at ψ 330–30 deg (intra) and
  160–200 deg (extra), in place of the v4.02g fit that sits 3–5 pixels inside Batoid.
- The −y shadow translation and the +y inner-edge shift: test an image-frame shift of the
  whole pupil pattern against the donut centre in Batoid, e.g. a lateral detector or L3
  offset, which moves the obscurations relative to the ring.
- The rotator: check ConsDB `physical_rotator_angle` for 337 and 340 when the service is
  back, against the EFD +0.19 to +0.21 deg.
- The shadow widths: free the vane width in the danish Spider_3D, as blur cannot do it.

### 2026-10-21 — pupil pass 4: flip test, relative azimuth, central-Zernike fit, spiders

Code: `pupil_pass4.py` (fits), `pupil_pass4_report.py`, `spider_pass4.py` and
`spider_pass4_report.py` (step 6). Run `20261021_pupil4`: `sample`, `fits`,
`edges_bins`, `central_medians`, `central_stack`, `counts`, `flip_correlation`,
`psi_check`, `psi_scatter`, `psi_miss`, `c0_vs_c`, `c0_vs_c_sides`, `spiders`,
`spider_found`, `spider_by_vane`, `spider_vane_fits` (parquet and csv);
`pupil_pass4.pdf` (80 pages) and `pupil_pass4_spiders.pdf` (38 pages). Setup as pass 3
(`method.md`, "Pupil fit setup"), fit c only, plus fit c0.

Aaron's read of pass 3:
- Even with fit c, the data's inner/outer ratio is well off the model inside 0.8 deg.
- Fit c's aberrations vary widely beyond 1.5 deg but are stable below it. That points to
  pupil-model bias, not wavefront. The robust edges show clear pupil mismatches.

**0. Sample.** Every selected, not-bad side on 337 and 340, 180 sides, all fitted, none
failed to run. Five sides (three donuts) are left out of the summaries for a fitted flux
1.8–5.4 times the stamp sum (dimensionless).

| band | sensor | extra sides | intra sides |
|---|---|---|---|
| central, 0–0.8 deg | science | 26 | 27 |
| outer, 1.4–1.75 deg | science | 57 | 55 |
| outer | SW0 | 1 | 10 |
| outer | SW1 | 3 | 1 |

**1. Central band: the edge mismatch does not flip with focus.** Median over 27 donuts
per 2 deg bin, edges as fractions of each donut's median r_outer. Data − fit c is the
same in the OCS image frame on both sides of focus, and opposite in the pupil frame
(extra-focal turned 180 deg). Pearson r between extra and intra data − model (n 133–135
bins):

| quantity | image frame | pupil frame |
|---|---|---|
| inner edge | +0.76 | −0.95 |
| outer edge | +0.39 | −0.55 |
| ratio | +0.77 | −0.91 |

The pattern is an m = 1 term at OCS azimuth 88–94 deg on both sides: the inner edge sits
outside the model toward +y, amplitude 0.0050 (intra) and 0.0060 (extra) of r_out, about
1.7–2.0 pixels. A feature fixed in the pupil, such as an M1 aperture offset, would line
up in the pupil frame; this one lines up in the image. It is the pass 2 inner-shadow
shift (+3.3 pixels inner minus outer along +y CCS), seen again with free coma. The
constant part, the ratio excess, is +0.0036 (extra) and +0.0016 (intra), dimensionless.
With c0 (step 4) the correlations are +0.81 / −0.96 (inner) and +0.79 / −0.94 (ratio).

![central band, image frame](figures/pass4_central_image.png)

**2. Relative azimuth ψ lines up the outer band.** ψ = (OCS image azimuth − (φ + 180
deg)) mod 360. Check: the outer edge's vignetted minimum (m = 1, 2 Huber fit) sits at ψ
0–3 deg on 9 of 10 SW0 intra sides, whose φ spans 48–317 deg; in OCS those minima spread
over 44–229 deg. On extra-focal sides the minimum is at ψ 176–186 deg: the image of the
pupil turns over through focus. Scatter between donuts per bin (nMAD across donuts, each
donut's median edge removed, median over bins, pixels):

| group | inner, ψ | inner, OCS | outer, ψ | outer, OCS |
|---|---|---|---|---|
| science intra, 1.6–1.725 deg, 16 sides | 2.90 | 5.16 | 1.43 | 7.12 |
| science extra, 1.6–1.725 deg, 16 sides | 2.27 | 2.82 | 1.21 | 7.48 |
| SW0 intra, 9 sides | 1.71 | 1.69 | 1.33 | 3.15 |
| SW1 extra, 3 sides | 1.46 | 2.18 | 0.75 | 3.76 |

Where fit c misses most, median data − model in ψ (20 deg running median): the **inner
edge on the vignetted side**, where the field-dependent inner edge cuts into the ring. It
is +5.5 pixels at ψ 359 deg on science intra, +4.7 at ψ 9 deg on SW0 intra, and +3.8 at ψ
179 deg on science extra (+3.5 on SW1 extra). That is one place in the pupil on both
sides. The data's inner edge there sits outside the v4.02g model. The outer edge misses
by −1.3 pixels at most, at ψ 130–170 deg.

![psi stacking, science intra](figures/pass4_psi_science_intra.png)

**3. Central-Zernike model, fit c0.** Median fit c deviations over the 53 central-band
science sides (OCS, µm of wavefront; median with nMAD in brackets):

| term | both sides | extra | intra |
|---|---|---|---|
| Z5 | −0.22 (0.17) | −0.28 (0.11) | −0.17 (0.17) |
| Z6 | −0.13 (0.22) | −0.26 (0.06) | +0.03 (0.07) |
| Z7 | +0.22 (0.11) | +0.14 (0.05) | +0.27 (0.10) |
| Z8 | +0.02 (0.07) | +0.00 (0.06) | +0.07 (0.08) |
| Z9 | −0.30 (0.10) | −0.36 (0.08) | −0.26 (0.06) |
| Z10 | −0.07 (0.04) | −0.08 (0.04) | −0.07 (0.06) |
| Z11 | +0.08 (0.13) | −0.18 (0.01) | +0.14 (0.01) |
| Z14 | +0.04 (0.04) | +0.06 (0.04) | +0.04 (0.04) |
| Z15 | −0.06 (0.28) | +0.18 (0.06) | −0.20 (0.06) |
| Z20 | +0.02 (0.04) | +0.03 (0.02) | −0.01 (0.02) |
| Z21 | −0.01 (0.05) | −0.05 (0.02) | +0.03 (0.02) |
| Z22 | +0.03 (0.03) | +0.06 (0.01) | +0.02 (0.01) |

Z11 and Z15 flip sign with focus, which wavefront cannot do: they are the pupil-size
mismatch again. Fit c0 fixes the both-sides medians and frees Z4, flux and centre.

Outer band, 122 sides, c0 against c (medians):
- chi2/dof c0 over c: 1.08 (all), 1.12 (science extra), 1.06 (science intra), dimensionless;
- inner edge RMS: 2.29 pixels (c), 3.43 pixels (c0); outer: 1.21 and 1.86 pixels;
- c0 within 0.3 pixels of c on both edges: 12 % of sides (0 % science extra, 19 % science
  intra, 44 % SW0 intra).

Fit c's Z5, Z6 or Z7 pass 1 µm on 18 sides, all intra-focal (40 % of intra sides beyond
1.5 deg), up to Z5 −3.9 µm on SW1 intra. On those 18, c0 costs 6 % in chi2/dof, 0.44
pixels inner and 0.21 pixels outer edge RMS (medians), and matches both edges on 33 %.
On extra-focal sides c0's loss is the Z11 and Z15 that c fits per side: c0's inner edge
sits +2.9 pixels out on science extra.

![c0 against c](figures/pass4_c0_vs_c.png)

**6. Spider shadows, data against fit c.** Method: `spider_trajectory` (`wfs/code/giant_donuts`).
- Shadow centres are found at 7 radii, 0.68–0.92 of r_out, and fitted with a straight
  chord, φ(r) = φ_0 + arcsin(b / r).
- The flux profile is taken across each chord, and `vane_depth` gives the depth and FWHM.
- Data and model are traced about the same centre (fit a, as the edges) and at the
  same radii.
- The azimuth is read at r_half = (r_inner + r_outer) / 2 from the data's robust
  harmonic edges.
- The floor is 1.6 pixels in b, plus a common rotation bias of 0.2–0.4 deg that cancels
  in data − model.
- A chord with rms over 2 pixels drops its worst point, down to 4 points.

Numbering:
- **ψ number** 0–7: by ψ at r_half, counted anticlockwise from the shadow nearest ψ = 0.
- **vane id** 0–7, pupil frame: OCS azimuth (intra) or OCS azimuth + 180 deg (extra),
  counted anticlockwise from 0 deg. Shadows sit at pupil azimuth 39, 51, 129, 141, 219,
  231, 309 and 321 deg, ids 0–7, on both sides.
- Check against the v4.02 Spider_3D on G0005: the six pieces of the +x+y vane alone
  shadow OCS azimuth 50.9 deg intra (rtp −0.039 deg) and 230.9 deg extra (rtp −0.199
  deg). That is pupil azimuth 50.9 deg on both sides, vane id 1.

Found: 1189 of 1440 shadows on the 180 band sides; 275 of 392 on the 49 pass 3 sample
sides. Missing, by reason (band sides): no data shadow within 5 deg of the model, 210;
model shadow not traced, 36; data chord rms over 2 pixels, 5. Most are on the corner
sensors: SW0 intra 31 of 80 found, SW1 extra 7 of 24.

Data − model azimuth at r_half, per vane id (deg; median with nMAD in brackets; n 83–101
shadows each, all distinct sides):

| vane id | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| extra | +0.18 (0.14) | +0.07 (0.13) | −0.31 (0.12) | −0.47 (0.15) | −0.54 (0.09) | −0.24 (0.10) | +0.01 (0.10) | +0.19 (0.07) |
| intra | −0.58 (0.20) | −0.46 (0.21) | −0.06 (0.16) | +0.09 (0.19) | +0.16 (0.16) | −0.02 (0.15) | −0.50 (0.17) | −0.65 (0.13) |

Fitted as a common term plus m = 1 in OCS image azimuth (Huber):
- common: −0.14 deg (extra), −0.24 deg (intra);
- m = 1 amplitude: 0.36 deg (extra) and 0.41 deg (intra), at phase 184 and 183 deg OCS
  image azimuth on both sides;
- residual per vane: 0.11 deg at most; scatter nMAD 0.14 (extra) and 0.18 deg (intra).

So the data shadows sit shifted along −y OCS relative to the donut centre, in the image
frame on both sides: about 1.7 (extra) and 1.9 (intra) pixels at r_half (Huber fit of the
arc displacement), 2.3–2.6 pixels at 0.70 r_out and 1.2 pixels at 0.92 r_out. In the pupil
frame that is the opposite direction on the two sides, so it is not a spider misplaced
in the telescope.

Other differences, data − model (medians over vanes and sides):
- b: alternates ±2 to ±8 pixels between the two shadows of each vane pair, as a
  translation gives (nMAD 1.6–5.1 pixels per vane).
- Depth: +0.16 to +0.19 (extra), −0.12 to −0.16 (intra), dimensionless. The data are
  0.86–0.89 deep (extra) and 0.54–0.57 deep (intra), the model 0.67–0.73 on both.
- Width (FWHM): +4.0 to +5.4 pixels (extra), +3.1 to +3.6 pixels (intra). The data are
  10.8–12.3 and 9.9–10.5 pixels wide, the model 6.7–7.2 pixels.
- Field dependence: none. Slope 0.03 ± 0.02 (extra) and 0.04 ± 0.03 (intra) deg per deg
  of field radius. Against field radius, each side's median residual has Pearson r +0.19
  and +0.17, Spearman rho +0.15 and +0.27 (n 108 and 121 sides).

Pass 3 sample sides alone give the same: common −0.11 / −0.22 deg, per-vane spread
0.75 / 0.90 deg (extra / intra).

![spider data − model per donut](figures/pass4_spider_dmm_per_donut.png)
![spider profiles, G0005](figures/pass4_spider_profiles_G0005.png)

**Answers.**
- *(i) Does the central-band edge mismatch flip with focus?* No. It agrees in the OCS
  image frame: Pearson r +0.76 (inner edge) and +0.77 (ratio), extra against intra.
  In the pupil frame it is −0.95 and −0.91. It is an m = 1 inner-edge shift toward +y
  of 1.7–2.0 pixels on both sides, plus the 0.002–0.004 ratio excess. A pupil-fixed
  M1 aperture effect would flip; this does not.
- *(ii) Does ψ stacking line up the outer band, and where does the model miss?* Yes. The
  outer-edge scatter between donuts drops from 7.1–7.5 pixels in OCS to 1.2–1.4 pixels
  in ψ on science sides. The model misses most on the inner edge on the vignetted side
  (ψ ≈ 0 deg intra, ψ ≈ 180 deg extra), by +3.5 to +5.5 pixels, where the
  field-dependent inner edge enters the ring.
- *(iii) Are the outer-band aberrations pupil bias?* The large ones are. They are
  intra-only, beyond 1.5 deg. There the central wavefront costs 6 % in chi2/dof and
  0.2–0.4 pixels of edge RMS, against c's 1–3.9 µm of Z5–Z7. But c0 matches c's
  edges on only 12 % of outer sides. Most of c's edge gain is Z11 and Z15 fitted per
  side, and those flip sign with focus: pupil size again, not wavefront.
- *Spider placement:* a translation, plus a small common rotation. It is not per vane
  (residual ≤ 0.11 deg) and not field dependent.
  - The translation is about 1.8 pixels along −y OCS image, in the same image direction
    on both sides of focus.
  - The common rotation is −0.14 / −0.24 deg, below the 0.4 deg band.
  - The earlier check put the v4.02 danish vanes 0.0 mm off the batoid CAD shadow, so
    danish follows v4.02; the data differ from both.
  - The data shadows are 1.5–1.8 times wider than the model, and deeper extra and
    shallower intra.
  - An image-frame shift of the spiders and of the inner shadow, of opposite sign (+y
    inner edge, −y spiders), on both sides of focus is not a pupil element out of place.

Next:
- The common image-frame offsets (inner edge +y, spiders −y, relative to the donut
  centre): test whether the centre is what moves, by fitting the outer-edge centre
  separately from the fit-a centre.
- The shadow widths: fit the vane width and blur together on the bright central donuts.
- The field-dependent inner edge at ψ ≈ 0 / 180 deg in v4.02g: which element sets it.

### 2026-10-21 — pupil pass 3: four fits and robust edges, v4.02g, intrinsicTA

Code `a4530c0`: `pupil_sample.py`, `pupil_pass3.py` (fit and edge driver),
`pupil_pass3_report.py`. Run `20261020_pupil3`: `sample.parquet`, `fits.parquet` and
`.csv`, `edges_bins.parquet`, `summary_by_fit.csv`, `summary_ratio_correlation.csv`,
`timing.json`, and `pupil_pass3.pdf` (113 pages: map, 2 pages per side ordered by field
radius, then summaries 8a–8e). Setup: `method.md`, "Pupil fit setup". Pass 2 is not
built on; `robust_edges.py` is reused as it was.

**Sample** (4): 30 donuts, 49 sides, all within 1.75 deg. The 17 science donuts have
both sides; the 13 corner donuts have the sides that pass (SW0 extra-focal donuts are
404 pixels in radius, so mostly blended). Of the 12 earlier science donuts, 6 still pass
(G0005, G0160, G0329, G0491, G0515, G0664). G0249 was labelled bad on 337 and is
replaced by P1064. G0681, G0684, G0714, G0732 and G0737 lie beyond 1.75 deg and are
replaced by the nearest-radius passing donuts inside it. Five donuts were added, four
at 0–0.8 deg. Each band has donuts in all four OCS azimuth quadrants: 0–0.8 deg, 1/1/2/1;
0.8–1.3 deg, 1/1/1/1; 1.3–1.75 deg, 4/5/8/4 (donuts in quadrants 0/1/2/3).

| id | detector | sides | mag (AB) | field radius (deg) | OCS azimuth (deg) |
|---|---|---|---|---|---|
| G0005 | R22_S10 | extra+intra | 12.74 | 0.170 | 241.1 |
| P0255 | R22_S12 | extra+intra | 12.22 | 0.256 | 80.5 |
| P0361 | R22_S20 | extra+intra | 13.24 | 0.361 | 297.3 |
| P0482 | R12_S20 | extra+intra | 11.11 | 0.483 | 217.3 |
| P0659 | R13_S20 | extra+intra | 8.72 | 0.660 | 131.6 |
| G0160 | R33_S01 | extra+intra | 12.54 | 0.873 | 50.1 |
| P1064 | R13_S00 | extra+intra | 10.58 | 1.066 | 148.9 |
| P1149 | R31_S22 | extra+intra | 10.99 | 1.150 | 330.8 |
| G0329 | R20_S02 | extra+intra | 9.82 | 1.190 | 261.9 |
| G0491 | R42_S10 | extra+intra | 10.26 | 1.497 | 350.0 |
| G0515 | R01_S11 | extra+intra | 8.90 | 1.534 | 207.5 |
| CR00SW0_2 | R00_SW0 | intra | 13.14 | 1.589 | 223.6 |
| CR40SW0_2 | R40_SW0 | intra | 14.61 | 1.604 | 316.3 |
| CR00SW0_4 | R00_SW0 | intra | 15.04 | 1.617 | 226.1 |
| CR04SW0_1 | R04_SW0 | intra | 14.30 | 1.653 | 137.0 |
| CR00SW0_3 | R00_SW0 | intra | 12.27 | 1.653 | 227.1 |
| P1656 | R43_S20 | extra+intra | 12.19 | 1.658 | 19.2 |
| CR04SW0_0 | R04_SW0 | intra | 13.29 | 1.668 | 138.3 |
| P1676 | R30_S00 | extra+intra | 11.97 | 1.678 | 284.8 |
| CR40SW0_0 | R40_SW0 | extra+intra | 12.74 | 1.680 | 316.9 |
| P1693 | R34_S02 | extra+intra | 9.24 | 1.695 | 73.9 |
| CR44SW0_0 | R44_SW0 | intra | 13.55 | 1.698 | 48.3 |
| CR00SW0_1 | R00_SW0 | intra | 12.28 | 1.704 | 228.9 |
| CR00SW0_0 | R00_SW0 | intra | 10.00 | 1.705 | 226.9 |
| P1727 | R14_S22 | extra+intra | 11.24 | 1.729 | 102.6 |
| CR44SW1_0 | R44_SW1 | extra+intra | 12.24 | 1.737 | 43.8 |
| G0664 | R02_S02 | extra+intra | 12.43 | 1.738 | 173.0 |
| P1742 | R10_S10 | extra+intra | 11.32 | 1.744 | 243.6 |
| CR04SW1_0 | R04_SW1 | extra | 14.61 | 1.749 | 134.5 |
| CR00SW1_0 | R00_SW1 | extra | 12.10 | 1.750 | 222.4 |

![sample map, OCS](figures/pass3_sample_map.png)

**Reference** (5). ts_wep `Instrument.getOffAxisCoeff(..., nollIndicesModel=0–66,
nollIndicesIntr=4–66)` plus `Instrument.getIntrinsicZernikes(..., defocalType=None)`,
on v4.02 with `batoidOffsetOptic = [Detector, LSSTCamera, M2]`. This is the batoid
zernikeTA at the defocused configuration (equal to 3e-17 µm). At G0515 extra-focal
(CCS field (−1.356, −0.711) deg), Z4–Z11 in µm of wavefront:
- intrinsicTA: +121.75, +0.53, +0.49, −0.82, −1.56, −0.12, −0.01, +0.14;
- in-focus intrinsic: 0.00, +0.02, +0.14, −0.01, −0.01, −0.11, −0.01, −0.03.

The difference is the defocus plus the coma and astigmatism of the ±4 mm
configuration, as expected. At CR40SW0_0 intra-focal (detector +1.5 mm), Z4 is −98.64
µm against −0.01 µm.

**Fits** (6). All 49 sides fitted, none failed to run. Four fits are left out of the
summaries because their fitted flux is about 5 times the stamp sum (dimensionless):
CR00SW0_4 intra, fits a–c (15.04 AB mag, the faintest), and CR04SW0_1 intra, fit d.

Medians over sides (extra / intra; chi2/dof on the whole donut; edges data − model,
pixels; ratio r_inner / r_outer, dimensionless):

| fit | chi2/dof | inner edge RMS | outer edge RMS | inner offset | outer offset | ratio excess |
|---|---|---|---|---|---|---|
| a: Z4 | 7.35 / 4.79 | 3.57 / 3.31 | 1.60 / 1.64 | +2.28 / +1.72 | −1.29 / −1.06 | +0.0101 / +0.0072 |
| b: Z4, Z11, Z22 | 6.88 / 4.49 | 2.31 / 2.24 | 1.29 / 1.31 | +0.68 / +0.22 | −0.56 / −0.43 | +0.0032 / +0.0019 |
| c: sparse set | 6.56 / 4.25 | 2.09 / 2.33 | 1.15 / 1.09 | +0.77 / +0.25 | −0.50 / −0.51 | +0.0032 / +0.0017 |
| d: annulus | 9.31 / 6.28 | 1.08 / 1.61 | 1.15 / 1.22 | +0.07 / +1.16 | +0.37 / −0.80 | −0.0038 / +0.0051 |

Fit d's chi2/dof on its fitted pixels is 18.2 / 11.4. Per side, chi2/dof over fit a's is
0.943 (b), 0.915 (c) and 1.358 (d, whole donut), median, dimensionless, n 48.

**8a. Ratio against field radius.** On science donuts with fit a, the data ratio is
0.0104 above the model (median, nMAD 0.0048, dimensionless). It has no trend with field
radius: Pearson r −0.15, Spearman rho −0.21 between excess and field radius (deg), n 34.
- The excess is 0.008 at 0–0.8 deg and 0.013 at 0.8–1.3 deg.
- At 1.3–1.75 deg it is 0.0035 extra-focal and 0.0112 intra-focal on science donuts,
  and about 0 on the corner sensors (−0.0014, n 14).
- The data ratio rises from 0.623 at the centre to 0.64–0.66 beyond 1.5 deg, from
  vignetting; every model follows it.

A constant excess at all field radii on the science sensors supports a pupil-geometry
cause: the M1 central obscuration about 1 % larger in radius than v4.02 has it (inner
edge +2.1 pixels, 0.6 % of r_out), and the outer clear edge about 0.4 % smaller (−1.25
pixels). A field-dependent cause would grow with field, and it does not. It cannot be
told from the edge positions alone whether it is a true radius or a slope effect at the
mirror edges (thermally driven refraction, M1's turned-down edge). Both scale with
defocus, so the fractional ratio is the same at every defocus. Three measurements would
tell them apart:
- the M1 clear-aperture inner and outer radii, as built: the inner baffle and the
  M1Baffle1 lip;
- the edge profile itself. A slope error spreads or piles light within a few pixels of
  the edge, and a radius error only moves a sharp edge;
- the same fit on another giant-donut night (20251027 BLOCK-T621). A thermal effect
  would change with the dome and mirror temperatures.

The corners show no excess, but at 1.6–1.75 deg the edges there are set by vignetting,
not M1, so they do not test it.

![ratio against field radius](figures/pass3_ratio_vs_field.png)

**8b. Zernikes against field radius.**
- Fit a gives Z4 +0.33 µm extra-focal and +0.85 µm intra-focal (median). Intra-focal Z4
  is above 1 µm on 37 % of intra sides, and +1.2 to +1.35 µm inside 0.8 deg. With Z11
  and Z22 free (fit b), both sides give +0.26 µm. So fit a's intra-focal Z4 is pulled by
  the pupil size.
- Z11 in fit b is −0.15 µm extra and +0.15 µm intra. Wavefront Z11 would have one sign
  on both sides of focus; a sign that flips with focus is the ratio excess being
  absorbed.
- Fit c: Z7 +0.14 / +0.24 µm and Z8 +0.02 / +0.08 µm (extra / intra). Every term except
  Z5, Z6 and Z10 stays within ±1 µm on every side. Z5 is past 1 µm on 37 % of
  intra-focal sides, at most 3.87 µm, all beyond 1.5 deg.
- Fit d: Z7 +0.76 µm on both sides, +0.66 to +0.85 µm in every band and sensor class;
  Z8 within ±0.1 µm. Z4 is −1.2 µm on extra-focal sides inside 1.3 deg.
- The 1–3 µm deviations of the earlier passes do not appear inside 1.5 deg. Beyond it
  they are in Z5 and Z6 on intra-focal sides, a pupil bias (8e).

**8c. chi2/dof** grows with brightness, not field radius. Stars of 12–13 AB mag give
1.3–5; stars of 8.7–9.8 AB mag give 40–240, in all four fits. The shot-noise-limited
residual of a bright donut is set by the pupil model.

**8d. Edge RMS.**
- Inner edge: fit a 2.3–4.4 pixels at every field radius; b and c 1.3–3.3; d 0.9–1.6
  inside 1.3 deg and 1.0–2.9 beyond.
- Outer edge: 1.0–2.0 pixels for every fit inside 1.6 deg. Beyond 1.65 deg it is 3–7
  pixels on intra-focal sides (G0664, P1742, P1727, CR44SW1_0, CR04SW0_1), where the
  filter and M3 set the edge (pass 2), whatever the Zernikes.

![edge RMS](figures/pass3_edge_rms.png)

**8e. Against OCS azimuth, 1.3–1.75 deg.**
- On intra-focal sides fit c's astigmatism follows the focal-plane azimuth φ:
  - Z5 against sin 2φ: Pearson r −0.82, Spearman rho −0.87, amplitude −1.5 µm, n 18;
  - Z6 against cos 2φ: −0.73 and −0.85, amplitude −1.1 µm.
- On extra-focal sides there is no such pattern: |r| ≤ 0.50, amplitude ≤ 0.21 µm, n 12.
- A wavefront pattern would be there on both sides of focus. An intra-focal-only one
  points to the vignetting edges at the intra configuration, which the v4.02g masks
  miss.
- The ratio excess does not follow azimuth: Pearson r −0.19, Spearman rho −0.18,
  n 48.

**Answers.**
- *Do more Zernikes improve the edges, or only chi2/dof?* Both, and the edges more.
  - From a to b, the inner-edge RMS falls by a third: 3.3–3.6 to 2.2–2.3 pixels. The
    outer falls from 1.6 to 1.3 pixels, and the inner offset from +2 to +0.2–0.7 pixels.
    chi2/dof falls by 6 %.
  - From b to c adds little: inner 2.1–2.3, outer 1.1–1.2 pixels, chi2/dof −3 % more.
  - The edge gain comes from Z11 and Z22 absorbing the pupil-size mismatch, with
    signs that flip with focus. It is the pupil, not better wavefront.
- *Does the annulus fit match the edges better with plausible coma?* It matches them
  best: inner 1.1 / 1.6 pixels, outer 1.15 / 1.2 pixels. It needs Z7 +0.76 µm on every
  donut and both sides. That size is plausible, but the coma is not real wavefront:
  - the whole-donut fits find +0.14 to +0.24 µm;
  - the seq 324 state gives +0.02 µm (pass 2);
  - fit d's coma raises the whole-donut chi2/dof by 36 %.
  It is the pass 2 inner-shadow shift (+0.71 to +0.81 µm equivalent) seen again: the
  pupil has an offset, not the wavefront.
- *What in the pupil model most needs measuring:* the M1 central-obscuration radius
  and centre (inner edge +2.1 pixels out, shifted along +y CCS), and the M1 outer clear
  aperture (−1.25 pixels). Next, the filter and M3 vignetting at 1.65–1.75 deg
  intra-focal.

**Scaling** (10). `pupil_pass3.py --candidates all --pages none|sample|all` fits every
selected, not-bad donut side on 337 and 340 within 1.75 deg. That is 335 sides on 223
detectors: science 160 + 160, SW0 1 + 10, SW1 3 + 1.
- Measured on this run: 49 sides in 400 s wall at 48 workers.
- Per side, 204 s median at 48 in parallel (257 s at most), and 55 s with 3 in
  parallel. The ISR is 5 s per detector. The four fits are 3–5 s (a), 7 s (b), 21 s (c)
  and 10–14 s (d), unloaded; the edges take the rest.
- For the full set at 48 workers: about 335 × 8.2 s, 46 min wall, plus the report.

Next:
- Fit a central-obscuration radius scale and centre, and an outer-edge radius, in the
  danish mask against the science-donut edges, both sides of focus.
- Measure the edge profile width (10–90 %) against the model, to tell a slope effect
  from a radius error.
- Run `--candidates all --pages none` (about 46 min, in the background) when Aaron
  wants the full set.

### 2026-10-21 — selection v2 scored and final

Aaron's labels (`hand_labels_v2.csv`, 12 pages done) confirm his counts. Science
rafts: 83 good, 4 bad, 3 missed. Corner rafts: 2 good, 1 bad, 6 missed. All 4 bad
science donuts carry only a ^; every v and both-marker donut is good. Code:
`peak_refine.py` (run `20261020_peak_refine`), `score_selection.py` rewritten for the v2
labels (run `20261020_selection_score`), `final_candidates.py` rewritten (run
`20261020_candidates_v2`). The rule is in `method.md` section 9.

Scores (purity: kept good over kept labelled; completeness: kept good over good plus
missed; both dimensionless):

| rule | science kept good / bad / missed | science purity | science completeness | corner kept good / bad / missed | corner purity | corner completeness |
|---|---|---|---|---|---|---|
| baseline | 83 / 4 / 3 | 0.954 | 0.965 | 2 / 1 / 6 | 0.667 | 0.250 |
| fix a | 83 / 2 / 3 | 0.976 | 0.965 | 2 / 1 / 6 | 0.667 | 0.250 |
| fix b | 83 / 4 / 3 | 0.954 | 0.965 | 7 / 0 / 1 | 1.000 | 0.875 |
| final (a + b) | 83 / 2 / 3 | 0.976 | 0.965 | 7 / 0 / 1 | 1.000 | 0.875 |

By marker, science, final: ^ only 28 good / 2 bad (purity 0.933), v only 15 / 0, both
40 / 0. The final rule marks 2 corner donuts that carry no label; no new science ones.

**(a) The bad donuts.** Two kinds:
- R31_S10, refcat 5116758886649137664 (12.75 AB mag), bad on both visits. Its
  neighbour at 1.29 r_out has no ComCam r (`mag_best` 14.94), so cut 6 ignored it.
  `overlap_frac_best` (neighbours by `mag_best`) is 0.27–0.28 against 0.00. Fix a
  (`overlap_frac_best < 0.02`) removes both and no good donut: only 4 of 319 isolated
  stars on 337 and 340 change.
- R13_S11 9.23 mag (bad on 337, good on 340) and R10_S02 11.49 mag (bad on 340, good on
  337). The same star got opposite labels on the two visits, and its metrics barely
  differ between them. The flux-weighted overlap is 0.010–0.013 against a good median
  near 0.002. No cut tested removes them without losing good donuts:
  - flux-weighted overlap (`overlap_w_sep`, neighbour ring inside the target's ring,
    times the flux ratio): < 0.01 gives purity 1.000 and completeness 0.779; < 0.015
    gives 0.974 and 0.860; < 0.02 gives 0.976 and 0.942;
  - `overlap_frac_d4` < 0.1, 0.2, 0.3: completeness 0.686–0.779;
  - no brighter neighbour within 2 r_out: no change.
  None keeps completeness at or above 0.95, so none is used. Many good donuts have
  a fainter neighbour's ring on them at this level.

**(b) The corners.** Per missed donut, reason code and metrics (ann: annulus_ratio;
ovl: overlap_frac; sky ann: sky-corrected annulus ratio; w: flux-weighted overlap;
S/N: ring level over pixel noise; all dimensionless):

| visit | sensor | mag (AB) | reason | ann | ovl | sky ann | w | S/N | final |
|---|---|---|---|---|---|---|---|---|---|
| 337 | R40_SW1 | 12.92 | annulus | 0.050 | 0.00 | 0.023 | 0.000 | 55 | kept |
| 340 | R40_SW1 | 12.92 | annulus | 0.084 | 0.00 | 0.026 | 0.001 | 23 | kept |
| 340 | R04_SW0 | 14.30 | annulus | 0.073 | 0.21 | −0.015 | 0.011 | 14 | kept |
| 337 | R04_SW1 | 14.61 | blended peak | 0.156 | 0.73 | 0.044 | 0.025 | 12 | kept |
| 340 | R40_SW0 | 14.61 | blended peak | 0.121 | 0.67 | 0.003 | 0.029 | 11 | kept |
| 337 | R40_SW0 | 14.61 | blended peak | 0.265 | 0.82 | 0.057 | 0.059 | 4.6 | missed |

- **The cause is the background, not the edge, the radius or the threshold.** All six
  are detected peaks, all whole on silicon, at the right radius (SW0 404 pixels extra
  and 272 intra; SW1 268 and 400, the swap is right). The 10th-percentile background
  map sits 14–24 e per binned pixel below the sky (median 19 e). On a corner ring of
  80–800 e that offset alone gives an annulus ratio of 0.03–0.25.
- The second cause is the binary overlap: neighbours 3.0–3.4 mag fainter count as
  full overlaps (0.21–0.82). Weighted by flux, they are 0.01–0.03.
- The one corner bad donut (340 R40_SW0, ring-level magnitude 17.3 AB mag) is a noise
  peak, ring S/N 0.26. The S/N > 3 cut removes it.
- The last miss (337 R40_SW0) has a ring S/N of 4.6 and a flux-weighted overlap of
  0.059, so it fails too. It is the same star as the 340 donut that is kept.
- Fix b applies only to the corner sensors. On the science sensors the same rule
  adds 11 unlabelled donuts and gains 1 good one, so they keep `good_peak`.

**Final candidates** (run `20261020_candidates_v2`; donut counts, selected / within
1.75 deg):

| exposure | side | science | SW0 | SW1 |
|---|---|---|---|---|
| 2025102300337 | extra | 178 / 161 | 1 / 1 | 6 / 3 |
| 2025102300338 | extra | 177 / 161 | 1 / 1 | 5 / 3 |
| 2025102300340 | intra | 176 / 161 | 10 / 10 | 2 / 1 |
| 2025102300341 | intra | 178 / 164 | 10 / 10 | 2 / 1 |

The extra-focal SW0 donuts are 404 pixels in radius, so most overlap; hence 1 against
10. Outputs: `candidates_v2.parquet` and `.csv`, `tally.csv` and `.pdf`,
`score_summary.csv` and `.pdf`, and `candidates_<visit>_<side>.pdf` ×4 (mosaic, tally,
scores, one page per raft, ^ and v coloured by hand label).

### 2026-10-20 — selection plan v2

**Decision (Aaron, 2026-10-20).** The pupil analysis is paused. Pass 2 (run
`20261019_pupil2`) became too convoluted to follow or to draw conclusions from. Its
results stand as recorded, but nothing new builds on them. The next goal is a larger,
higher-fidelity sample of giant donuts. The pupil analysis will then be redesigned on
that sample.

**Plan.** This is not built yet. It waits for Aaron's review. There are three new runs:
`<date>_selection_diag` (A to C, plus `hand_labels.csv`), `<date>_isr_bin4_v2` (the
338 and 341 cache) and `<date>_candidates_v2` (D to F). Run `20261018_candidates` is
not touched.

Code changes, used by every step:
- `candidates.py`:
  - `load_refcat` keeps stars with no r flux and returns every the_monster band.
  - `blind_detect` returns the score map and takes a threshold mode, `rel` (0.3) or
    `sigma` (5 × nMAD of the score map).
  - New: `blitz_neighbours`, which reimplements blitz's rule so the rejecting
    neighbour's id and distance are known. It is checked against blitz's
    `selected`, and must give 0 mismatches.
  - New: `relevant_neighbour`, `annulus_model_residual` and `saturation_bleed`.
- `select_candidates.py`:
  - Takes several caches and up to four visits.
  - Loads the refcat to 18.5 mag.
  - Keeps one row per catalog star at 7–14.5 mag, every star on silicon, with a
    `reason` code.
  - Writes a peaks table.
- New: `selection_pages.py` (PDF pages and tally pages), `score_selection.py` (step D)
  and `find_giant_nights.py` (step E).
- New notebook: `notebooks/hand_label_giant_donuts.ipynb`, from the template.

**A. Diagnostics.**
- On the mosaic, raft and CCD pages, CCD edges drawn:
  - every the_monster star at 7–14.5 mag, one marker per bin (7–9, 9–11, 11–13,
    13–14.5) with the count per bin in the legend;
  - every peak that passed the cuts, with peaks that have no star within 0.5 r_out
    after the affine drawn differently;
  - the quality circles, as now.
- Per catalog star:
  - a `reason` code, taken as the first cut that fails, in this order: edge,
    no_r_flux, out_of_mag, blitz_neighbour (with `blitz_nbr_id` and
    `blitz_nbr_dist_rout`), annulus, overlap. A star that passes every cut is `kept`,
    with its `iso_class`.
  - the nearest relevant neighbour: a catalog star with mag_nbr < mag + 4, refcat to
    18.5 mag. Columns `nbr_dist_rout` (dimensionless), `nbr_mag` (AB mag) and
    `nbr_dmag` (mag).
- A tally page per visit and sensor class (science, SW0, SW1):
  - catalog at 7–14.5 mag → on silicon → with an r mag → matched to a peak;
  - isolated / marginal / blended / saturated;
  - unmatched peaks.
- Outputs: `diag_<visit>_<side>.pdf` (mosaic, tally, rafts, CCDs), `stars.parquet`
  and `peaks.parquet`.
- Run time: about 15 min for two visits. Run in the background.

**B. Checks on the current methods.** Written as a page in the diag PDF and as
`checks.json`, from the A tables:
- Peak threshold: counts at threshold_rel 0.3 against 5 sigma, per sensor class, and
  the peaks only one of them finds, with their magnitude and position.
- Blitz separation (818 pixels, about 2.4 r_out): the count of stars it rejects that
  have no relevant neighbour within 2.0 r_out.
- no_r_flux: how many have a flux in another the_monster band. The band order is
  chosen after looking at which bands exist.
- R31 intra (2025102300340): a zoom page per CCD with every visible good donut that
  has no circle, and its reason code.

**C. Hand scan (the truth set).**
- Rafts: R22 (centre), R31 (mid-field, required), R13 (mid-field, opposite side),
  R10 (field edge), R40 and R04 (corner WFS). Both visits: 12 pages, about 400 donuts.
- The notebook (ipympl) shows one raft from the 4×4 cache, background subtracted,
  with an asinh stretch tuned so the rings show, and the star and peak markers.
- Clicking near a marker cycles its label: good / marginal / blended / not a donut.
  Clicking elsewhere adds a missed donut (`added=True`).
- Each click writes to `hand_labels.csv` in the diag run. The columns are visit,
  detector, x_pix, y_pix, refcat_id, peak_id, label and added.
- Aaron's time: about 1–2 hours.
- Run time to build: none.
- **STOP** here for the labelling.

**D. Improve and score.**
- `score_selection.py` matches the labels to the table rows by refcat_id or peak_id,
  or by position for added donuts.
- It reports completeness, purity and the 4×4 confusion matrix per sensor class.
- Six changes, each tested alone against the baseline:
  - the Δmag 4 neighbour rule;
  - the 5-sigma peak threshold;
  - a separation cut in r_out;
  - other-band magnitudes;
  - the annulus-model residual (residual RMS over ring level, dimensionless);
  - the saturation and bleed check, which looks for column streaks in the binned
    image.
- The changes that raise completeness without losing purity are kept, and combined.
- Most variants only reclassify. The 5-sigma variant reruns detection.
- Outputs: `score_summary.csv` and `score_summary.pdf`, with the before and after
  numbers.
- Run time: about 10 min, in the foreground.

**E. Larger sample.**
- `isr_cache.py` on 2025102300338 (extra) and 2025102300341 (intra): done, run
  `20261020_isr_bin4`. Stars are paired across the four visits by refcat_id.
- Giant donuts are made by a Trim change, not the LUT. On 20251023 the Trim moves
  exactly ±4000.0 µm on both hexapods from the in-focus Trim at seq 336 (M2 z
  −1288.6 µm, camera z −1168.9 µm). The LUT drifts by 17–18 µm over seq 336–341.
  Seq 335 is a FAM image (camera Trim +1500 µm from 336).
- **Seq 336 is the in-focus reference for the optical state** (Aaron, 2026-10-20),
  not seq 324, which pass 2 used.
- `find_giant_nights.py` reads the DuckDB `visit_telemetry` Trim (`dof0`, `dof5`),
  finds exposures with both hexapod z Trims ±4000 µm from the bracketing in-focus
  Trim, and joins ConsDB for band, exposure time and block. Output
  `giant_nights.csv`, under 1 min. A list only: the sample stays on 20251023, and
  20250520 (BLOCK-T389, 8 exposures) is left for later.
- The field (RA 34.03 deg, Dec −28.37 deg, b = −71.3 deg) is already near the south
  galactic pole. A lower-density field won't gain much, because most of the crowding
  comes from the 68 arcsec donut radius.

**F. Output.** In `<date>_candidates_v2`:
- `candidates_v2.parquet` and `candidates_v2.csv` for all four exposures, with the
  reason codes, isolation metrics, fit quality and hand labels;
- `candidates_<visit>_<side>.pdf` ×4;
- `tally.pdf`;
- `score_summary.pdf`.
- Run time: about 25 min, in the background.

### 2026-10-20 — hand review v2: confirm and add; waiting on labels

Aaron's review of the v1 labeller: labelling every donut is too much work. The tool now
shows only what the algorithm calls good, and Aaron clicks the bad and the missed ones.
- `code/peak_quality.py` (run `20261020_peak_metrics`, about 15 min): ring metrics at
  every peak, against every other peak and every Δmag 4 catalog star. Good peaks per
  visit: 103–112 on the science CCDs, 0–4 per CWFS class.
- `code/hand_label.py` rewritten; notebook `notebooks/hand_label_giant_donuts_v2.ipynb`.
  ^ marks a star classed isolated, v a good peak. 90 marked donuts over the 12 pages.
- Labels go to `hand_labels_v2.csv` and `hand_labels_v2_pages.json` in
  `20261020_selection_diag`. The v1 `hand_labels.csv` is kept as it is.
- `code/test_hand_label.py`: headless test of drawing, toggle, add, page button,
  legend placement and the CSV round trip; it passes.
- 2026-10-21 fix: changing page lost the legend and every later click. `ax.clear()`
  had already removed the overlay, and removing it again raised. The test now changes page.
- `method.md`: how the selection works, step by step.

**Next:** Aaron reviews the 12 pages and says go. Then step D against
`hand_labels_v2.csv`.

### 2026-10-20 — selection v2: diagnostics (A, B), night search (E); waiting on hand labels

Aaron approved the plan, with three answers: the six rafts as proposed; label every
donut on a page, not only the marked ones; for stars with no r flux, use another band,
including Gaia G.

Code: `candidates.py` (new functions), `selection_v2.py`, `selection_pages.py`,
`hand_label.py`, `score_selection.py`, `final_candidates.py`, `find_giant_nights.py`.

**A. Run `20261020_selection_diag`**, all four exposures, about 12 min.
- Outputs: `stars.parquet`, `peaks.parquet`, `tally.csv`, `checks.json`, and
  `diag_2025102300337_extra.pdf` and `diag_2025102300340_intra.pdf` (mosaic, tally,
  checks, 21 raft pages, 197 CCD pages).
- The baseline matches `20261018_candidates`: the same radii, and the same affine
  (273 matches, 0.076 mm scatter on 337).
- Every 20261018 class is reproduced except about 10 stars per visit, which move from
  marginal to blended or from isolated to marginal. Those stars are now overlap-tested
  against neighbours on adjacent detectors as well.
- Tally for 337 science CCDs, in star counts:
  - catalog stars at 7–14.5 mag (best r): 1402;
  - centre on a CCD: 1224;
  - whole donut on the CCD: 797;
  - with ComCam r: 733;
  - matched to a peak: 580;
  - classes: isolated 158, marginal 81, blended 493, saturated 1.
- The corners are thin. Each SW sensor has 5–13 whole donuts and 1–5 isolated ones
  per visit.
- No r flux: 255 star rows over the four visits (about 64 per visit), 8.1–14.4 mag.
  DES r covers 116 of them and Gaia G with a colour term covers 127.
  - The colour term: r − G = 0.298 c² − 0.493 c + 0.045, with c = BP − RP. It is fitted
    on 6518 stars, residual nMAD 0.011 mag. The 12 stars without BP/RP get the median,
    r − G = −0.130 mag.

**B. Checks** (`checks.json`; a page in each diag PDF).
- **Peak threshold.** On a science CCD, 5 sigma of the score map keeps only 237–261
  peaks per visit, against 1701–1731 at threshold_rel 0.3. On the corner sensors it
  keeps 0–1, against 14–27.
  - Every 5-sigma peak also passes 0.3. The peaks found only at 0.3 number 6029 over
    the four visits; 629 of them have no star within 0.5 r_out.
  - The score map after histogram equalisation is not Gaussian: crowded donuts raise
    its nMAD. As defined, 5 sigma is not a usable threshold. Step D still tests it, as
    the overlap neighbour list.
- **Blitz separation** (818 pixels, 2.4 r_out, on science CCDs).
  - It rejects 1910 star rows over the four visits.
  - 90 of them have no relevant neighbour (Δmag < 4) within 2.0 r_out. 336 have no
    neighbour within Δmag 2 inside 2.0 r_out.
  - 47 rejected rows are image-clean (annulus_ratio < 0.05, overlap_frac < 0.02). 24 of
    those also have no relevant neighbour within 2.0 r_out. Those are the clearest
    losses.
  - My neighbour reimplementation matches blitz on all 3006 eligible star rows. One
    star differs at the edge cut, 0.1 pixel inside blitz's eroded box.
- **R31 intra (2025102300340).** 59 star rows: 21 blitz_neighbour, 19 edge, 7 kept,
  4 no_r_flux, 4 annulus, 2 overlap.
  - One image-clean donut is dropped: R31_S00, refcat 5116686181442752256, 12.55 mag.
    Blitz's rejecting neighbour sits at 2.23 r_out. The nearest relevant neighbour is
    3.3 mag fainter, at 1.05 r_out.
  - The other visibly good donuts with no circle are mostly edge cuts and no_r_flux
    stars. The hand labels in step C will count them.

**C. Hand scan, ready for Aaron.**
- Notebook: `notebooks/hand_label_giant_donuts_v1.ipynb` (since removed; v2 replaces it). The code is in
  `code/hand_label.py`.
- The labels go to `output/20261020_selection_diag/hand_labels.csv`, and the done
  pages to `hand_labels_pages.json`.
- Tested headless: drawing, cycling a marker's label, adding a missed donut.

**E. Night search** (`find_giant_nights.py`, DuckDB Trim; run `20261020_giant_nights`).
- It finds 20251023 seq 337–341 and a second set, seq 349–352. That set was taken
  after M1M3 bending mode 4 was stepped by +1.0 at seq 344, so it is not a clean
  repeat.
- Other nights with both hexapod z Trims stepped by ±4000 µm, in r or i, 60 s:
  - BLOCK-T621: 20250920 (z band), 20250921, 20251027 and 20251119; 7–8 exposures
    each;
  - BLOCK-T666: 20251216–20260119, 2–8 exposures per band per night, at Dec 0 or
    −25 deg;
  - BLOCK-T680 (20260127, r band, 11 exposures) and BLOCK-T708 (20260327).
  - The full list is in `giant_nights.csv`.
- BLOCK-T389 (20250520, seq 384–391) is not a giant-donut set. It moves the camera
  hexapod alone, by ±6000 µm, and M2 not at all: a CWFS sequence. It is left for
  later anyway.
- Nothing is processed: the sample stays on 20251023.

**Next:** Aaron labels the 12 pages, then says go. Then `score_selection.py --diag
20261020_selection_diag` (D), then `final_candidates.py --diag
20261020_selection_diag` (F, about 15 min in the background).

### 2026-10-20 — pupil pass 2

Run `20261019_pupil2`. Already there at the start of the day (code committed with this
line): `state336` (json, `_dof`, `_zk`), `trim_check`, `hexapod_actual`,
`hexapod_demand` (`giant_state.py`); `masks/` (6 v4.02g files), `v402g_validation`,
`v402g_edge_shift`, `v402g_silhouette`, `camaperture_cuts` (`obscuration_v402g.py`);
`batoid_images_v1000` and its G0515 extra test (`batoid_images.py --model v1000`);
`fits_v402g`, Z4 and Z4 + Z7 + Z8, 76 fits (`fits_pass2.py`); `coma_sensitivity`, 8
sides (`coma_sensitivity.py`); `element_tolerance` and `geom_coma_check.json`
(`geom_edges.py`); `images/` (38 each of `v4.02g_z4`, `v4.02g_z478`, `batoid_v1000`).
`robust_edges.py` is written but not yet run.

Found before today, against seq 336: Trim at 337 and 340 minus Trim at 336 is exactly
±4000 µm in M2 z and camera z and 0 elsewhere. EFD actual minus demand during 337 and
340 is at most 1.40 µm and 0.12 arcsec.

**Step 1, the state: seq 324.** value_added `optical_state`, variant
`v22_12__batoid__consdb_v1`, snapshot 20261016, has seq 324 (resid RMS 0.148 µm of
wavefront), so 324 replaces 336. `giant_state.py --seq 324` writes `state324*`,
`trim_check_324`, `hexapod_*_324`.
- Corner deviation from the batoid intrinsic (µm of wavefront, OCS):

  | corner | Z5 | Z6 | Z7 | Z8 |
  |---|---|---|---|---|
  | R00_SW0 | −0.57 | +0.24 | −0.09 | −0.10 |
  | R04_SW0 | +0.49 | +0.19 | +0.27 | −0.26 |
  | R40_SW0 | +0.24 | −0.07 | −0.26 | −0.12 |
  | R44_SW0 | −0.25 | −0.04 | +0.17 | −0.15 |
- DOF (optical_state; µm, arcsec): M2 dz +175.7, dx −22.7, dy −7.8, rx −0.05, ry
  −1.56; camera dz −172.4, dx +578.0, dy −160.7, rx 0.00, ry −3.63; bending modes
  within ±0.03 µm.
- Trim at 324 (µm, arcsec): M2 z −1230.19, rx +10.45, ry −86.58; camera z −1250.63,
  rx −27.44, ry +4.89; x, y within 0.07 µm. **The Trim at 324 does not equal that at
  337 and 340**: 337 and 340 carry the Trim of seq 328 (M2 rx +10.10, ry −84.97;
  camera rx −26.55, ry +6.89 arcsec), after a Tweak at 326 and one at 328 (M2 dz −53.5
  µm, camera dz +74.5 µm). Trim(337) − Trim(324): M2 z +3941.57 µm, rx −0.34, ry
  +1.61 arcsec; camera z +4081.76 µm, rx +0.89, ry +2.00 arcsec; x, y within 0.002
  µm. 340 is the same with z −4058.43 and −3918.24 µm. The EFD demand change from 324,
  less the elevation LUT change, matches these to 0.4 µm and 0.01 arcsec.
- EFD actual minus demand at 324: at most 1.73 µm and 0.05 arcsec.
- Batoid DOF for step 3b: the 324 optical_state plus the 337/340 Trim tilts (M2 rx
  +10.10, ry −84.97; camera rx −26.55, ry +6.89 arcsec), applied with batoid_rubin in
  the sensitivity-matrix convention (`giant_state.apply_dof`). In Batoid v4.02 the
  Trim tilts alone give Z8 −1.71 µm and Z7 −0.23 µm of wavefront on axis, nearly all
  from M2 ry; the 324 optical_state alone gives under 0.15 µm. The v4.02 file already
  holds an as-built alignment, so adding the Trim may count it twice; 3b runs both
  (`v4.02s` with the Trim tilts, `v4.02s0` without).

**Step 2, coma.** `pass2_report.py --steps coma` writes `coma_conversion` (per side) and
`coma_summary.csv`. Sensitivity (`coma_sensitivity`, 8 sides): +1 µm Z7 gives +4.45
pixels of inner-minus-outer centre shift along +y CCS, +1 µm Z8 gives +4.45 pixels
along +x CCS, the same sign intra and extra. Each side's pass-1 data − Batoid edges
are fitted with a circle per edge; the inner-minus-outer centre shift is solved for
Z7, Z8 with that side's sensitivity (or the 8-side median). Clean sides, median (nMAD),
µm of wavefront:

| side | n | Z7 from edges | Z8 from edges | Z7, danish Z4+Z7+Z8 fit | Z8, fit | Z7, 324 state | Z8, 324 state | Z7, 324 state + Trim tilts | Z8, same |
|---|---|---|---|---|---|---|---|---|---|
| extra | 7 | +0.71 (0.12) | −0.01 (0.07) | +0.02 (0.20) | +0.14 (0.22) | +0.02 (0.03) | −0.15 (0.03) | −0.21 (0.02) | −1.84 (0.03) |
| intra | 9 | +0.81 (0.17) | +0.05 (0.26) | +0.19 (0.08) | +0.07 (0.28) | +0.02 (0.03) | −0.15 (0.04) | −0.20 (0.03) | −1.83 (0.03) |

- The edges give one common coma, Z7 +0.7 to +0.8 µm, Z8 ≈ 0, on both sides of focus
  and at all field radii 0.17–1.70 deg (side range +0.63 to +1.03 µm; one exception,
  G0618 extra, −0.20 µm). That is what coma does and what a decentred obscuration does
  not, so the geometry supports the coma hypothesis.
- But the danish fits with Z7 and Z8 free do not find it: median Z7 +0.02 µm extra
  and +0.19 µm intra. Per side, edge-Z7 against fit-Z7: Pearson r +0.71 extra and
  −0.43 intra, Spearman rho +0.32 and −0.50 (n 7 and 9). The fit is driven by the
  whole flat-top pattern, not the edges, so a real 0.75 µm Z7 would show up there.
- The 324 state has no such coma: its Batoid Z7 at the donut fields is +0.02 µm. With
  the Trim tilts added it is −0.21 µm of Z7 and −1.84 µm of Z8, which the edges rule
  out (they give Z8 ≈ 0).
- So the inner-edge shift has the signature of coma but is not wavefront coma that
  danish or the state can see. Step 5's element tolerance and step 3b test what else
  could do it.

**Element tolerance** (`geom_edges.py`, `element_tolerance`). Geometric edges (no blur)
from a dense Batoid trace of v4.02 at both giant configurations and 4 fields (0, 0),
(0, 1.5), (1.2, 1.2), (1.5, 0) deg. Each non-optical group is moved 10 mm in x, y and
z (editing its yaml coordinates, optics untouched); the M2 and camera hexapods 100 µm.
Recorded: the edge change and the inner-minus-outer centre shift (pixels), and for the
hexapods the Batoid coma. To give the measured +3.3 pixels of shift along +y CCS, the
same sign on both sides of focus:
- the M1 inner hole, M1Baffle1, M2 and M3 apertures and the camera silhouette give
  0.3–0.9 pixels per 10 mm, but **their sign flips between intra and extra**, as any
  pupil-plane obscuration's does, so none of them can give the measured shift;
- the filter gives −0.35 pixels and L3 −5.7 to −6.3 pixels per 10 mm of dy, the same
  sign on both sides. L3 would need about 5 mm in −y, and that would move the outer
  edge by about 15 pixels RMS, which is not seen. The filter would need about 100 mm;
- the hexapods' 100 µm decentres give under 0.2 pixels and under 0.07 µm of coma;
- the M2 baffle, M2 cell and mid-level baffle never set an edge (0.00 pixels at 10
  mm): their lips sit inside the M1 hole on the incoming beam.

So no single plausible element shift produces the inner-edge offset. Of everything
tested, only something in the converging beam near focus (L3, the filter) has a
same-sign signature, and they would need implausible moves.

**Step 3b, the state applied** (`state_pass.py`: `z4_fits_state`, `batoid_images_state`;
edges in `edges_bins_pass2`, `sector_offsets`). Z4-only danish fits (v4.02g mask,
intrinsic from the perturbed optic) and Batoid images for both variants, 76 of 76.
- Z4-only fit residual RMS, variant over nominal v4.02g (dimensionless, median):
  `v4.02s` (state + Trim tilts) 1.19 all, 1.24 clean, worse on 38 of 38 sides;
  `v4.02s0` (state only) 1.001 all, 0.990 clean, lower on 18 of 38. Batoid residual
  RMS, state over nominal: 1.21 (`v4.02s`), 1.004 (`v4.02s0`).
- Median inner-edge data − model per 45 deg OCS sector, clean sides, robust edges
  (pixels), sectors 0, 45, ..., 315 deg:

  | model | side | 0 | 45 | 90 | 135 | 180 | 225 | 270 | 315 |
  |---|---|---|---|---|---|---|---|---|---|
  | Batoid v4.02 (before) | extra | +3.2 | +5.8 | +5.8 | +3.1 | +1.8 | +0.5 | +0.2 | +1.4 |
  | | intra | +2.9 | +4.2 | +4.3 | +2.7 | +1.4 | −0.8 | −0.8 | +1.6 |
  | state + Trim tilts | extra | +5.9 | +6.6 | +5.4 | +0.9 | −0.6 | −0.1 | +0.4 | +3.7 |
  | | intra | +5.6 | +4.1 | +2.8 | −2.0 | −3.5 | −2.8 | −0.4 | +4.7 |
  | state, no Trim | extra | +3.9 | +6.5 | +6.4 | +3.4 | +2.0 | +1.0 | +0.7 | +2.1 |
  | | intra | +2.8 | +3.7 | +3.6 | +1.9 | +0.6 | −1.3 | −1.1 | +1.3 |

- With the Trim tilts the outer edge goes from −0.1 to −1.8 pixels to −8.1 to +3.2
  pixels: the M2 ry of −85 arcsec decentres the beam on M1Baffle1 and M3. With them
  the inner offset rotates rather than shrinks. So the Trim is already in v4.02's
  as-built alignment, and adding it counts it twice. Without the Trim, the state
  changes the sector offsets by under 1 pixel. **The seq 324 state does not explain
  the inner-edge offset.**

**Step 4, radius ratio** (`radius_ratio`): r_inner / r_outer (dimensionless) per bin
from the robust edges, bins usable on both edges. Per side: the median and the spread
over azimuth (nMAD, and 95th minus 5th percentile). Medians over the clean sides:

| image | extra: median | nMAD | p95 − p5 | intra: median | nMAD | p95 − p5 |
|---|---|---|---|---|---|---|
| data | 0.6279 | 0.0175 | 0.043 | 0.6306 | 0.0296 | 0.088 |
| Batoid v4.02 | 0.6159 | 0.0135 | 0.053 | 0.6173 | 0.0164 | 0.077 |
| danish v4.02 | 0.6158 | 0.0124 | 0.050 | 0.6156 | 0.0153 | 0.071 |
| danish v4.02g | 0.6160 | 0.0126 | 0.051 | 0.6163 | 0.0162 | 0.070 |
| danish v1000 | 0.6156 | 0.0128 | 0.050 | 0.6168 | 0.0163 | 0.079 |
| Batoid v1000 | 0.6158 | 0.0139 | 0.051 | 0.6176 | 0.0165 | 0.078 |

All five models agree to 0.002. The data ratio is 0.012–0.013 higher (2 %), on both
sides of focus: the inner shadow is larger relative to the outer edge than any model
has it. At r_outer ≈ 340 pixels, 0.012 is 4 pixels of inner radius. So the inner
shadow is both larger and shifted. Coma barely changes the radii (Z7 changes r_inner
by under 0.1 pixel per µm in `coma_sensitivity`), so coma cannot give the ratio
excess; a central obscuration about 1 % larger in radius than v4.02's could. The outer-edge
offset of pass 1 (−0.4 to −1.7 pixels) is a fraction −0.0033 extra and −0.0017 intra
of r_outer (median, clean sides). The spread over azimuth is set by field vignetting
and is the same in data and models.

**Step 5, Batoid against danish** (`pass2_report.py --steps cases`: `cases`,
`pattern_bins`, `pattern_table`). G0429 and G0492 are not among the 38 fitted sides:
both are `blended` candidates, never fitted. The table uses G0249 and G0592, the
fitted sides with the same digits; Aaron should confirm that is what he meant. Per case,
the surface is the Batoid v4.02 first blocker of the traced rays within 3 pixels
outside the Batoid edge; the offsets are medians over the range of raw 50 % crossings,
model minus Batoid v4.02 (pixels):

| case | surface | danish v4.02 | danish v4.02g | danish v1000 | Batoid v1000 | verdict |
|---|---|---|---|---|---|---|
| G0429→G0249 extra, outer 80–200 | M1Baffle1 | +0.25 | +0.22 | +0.24 | +0.22 | agree within 0.3 |
| G0249 intra | M1Baffle1 | +1.06 | +1.06 | +1.17 | +0.28 | danish +1 pixel: the outer circle is a polynomial fit; v4.02g no change |
| G0492→G0592 extra, inner 330–350 | M1 hole | +2.01 | +1.89 | +1.34 | +0.24 | danish 2 pixels off at 1.65 deg; v4.02g no fix |
| G0592 intra | M2 inner | −3.07 | −3.42 | −2.31 | −0.26 | as above |
| G0491 extra, inner 150–280 | M1 hole | +0.32 | +0.22 | +0.23 | +0.42 | agree; the "cut" is the M2 baffle CAD lip and spider |
| G0491 intra | M2 inner (0.51), M1 | +0.05 | +0.09 | +0.20 | +0.14 | agree |
| G0515 extra, inner 30–50 | M1 hole | +0.31 | +0.17 | +0.58 | — | agree |
| G0515 intra | M2 inner | −1.83 | −2.07 | +0.57 | — | danish v4.02 2 pixels inside; v4.02g no fix |
| G0618 extra, inner 125–145 | TopEndCentre plane | −0.42 | −0.64 | +0.24 | — | a top-end plane danish lacks; small |
| G0618 intra | inclined spider top | −3.48 | −3.88 | +0.70 | — | spider vane near the inner edge; danish's vane projection differs |
| G0663 extra, outer 220–240 | M3 outer | −0.14 | +0.18 | −10.43 | +0.65 | v1000 lacks the v4.02 M3; v4.02 and v4.02g fine |
| G0663 intra, outer 35–50 | Filter entrance | +24.4 | +3.8 | +5.3 | — | **v4.02g fixes it**: the filter circle's thetaMin moved |
| G0664 intra, outer 170–190 | Filter entrance | +8.0 | −8.4 | −7.2 | −14.4 | v4.02g overshoots |
| G0676 extra, outer 40–60 | M3 outer | −8.3 | −0.5 | −20.2 | +2.3 | **v4.02g fixes it**: M3 outer circle refitted at +4 mm |
| G0678 intra, outer 310–330 | Filter entrance | +17.4 | −2.5 | −1.9 | −18.9 | **v4.02g fixes it** |

- **Hypothesis (i), the mask fitted at nominal, holds** for the outer edges at
  1.73–1.75 deg set by M3 and the filter: v4.02g moves danish onto Batoid. But Batoid
  itself then misses the data there by 7–21 pixels: the data edge lies outside the
  filter cut Batoid applies (G0663, G0664, G0678 intra), as pass 1 found.
- **Hypothesis (ii), the dropped in-camera openings, is ruled out**: over the full
  field and all azimuths at the giant configurations, `CamAperture` is the unique
  blocker of no ray (fraction 0.000), so dropping it costs nothing. The camera
  silhouette uniquely blocks 0.2–2.5 % of rays at 1.5–1.95 deg and the filter 2–6 % at
  1.75–1.85 deg.
- The remaining danish v4.02 differences of 2–4 pixels (G0592, G0515 intra, G0618
  intra) are inner edges near 1.5–1.7 deg where the M2 inner circle, the spider and
  the top-end planes meet. That is the limit of a one-circle-per-edge fit, and v4.02g
  does not change it.

**Pattern over all bins** (8373 usable bins with all three models): Batoid v4.02 is
closest to the data in 37 % of bins, danish v1000 in 34 %, danish v4.02g in 29 %.
Median |model − data|: Batoid v4.02 1.63, danish v1000 1.70, danish v4.02g 1.75 pixels.
Batoid v4.02 wins on outer edges (50 % of bins), on intra-focal sides (47 %), and where
the camera silhouette (61 %), the filter (77 %) or M1Baffle1 (51 %) sets the edge.
danish v1000 and v4.02g win on inner edges set by the M1 hole (41–43 % each against
16 %). The inner edge is offset the same way in all three (median −2.3 pixels,
model − data, clean sides), so on inner edges the choice of model hardly matters.
No dependence on field radius or on azimuth from the radial direction stands out
(Batoid v4.02 closest in 31–44 % of bins in every band).

**Step 6, robust edges** (`robust_edges.py` through `pass2_report.py --steps edges`:
`edges_bins_pass2`, `robust_kept`, `edge_stats_robust`, `unmodelled_surfaces_robust`).
Every image type gets both the pass 1 50 % crossing and the robust edge; model images
use the data's noise for the thresholds.
- Kept fraction of usable bins (not spider, vignetted or masked), data, median over
  sides (dimensionless): clean 0.90 inner, 0.89 outer; flagged 0.89 inner, 0.85
  outer. Range 0.84–0.91 on clean sides. Lowest: G0592 extra outer 0.60, G0606 extra
  outer 0.60, G0635 extra outer 0.65 (neighbour-crowded corner sides). Model images:
  0.81–0.85 inner, 0.83–0.86 outer, lower than the data because their flat top has
  structure near the spider.
- The pass 1 crossing exists in 100 % of usable bins on most sides, so robust edges
  do not add bins; they remove wrong ones. The gain is in the RMS against Batoid v4.02
  (pixels, pass 1 → robust): G0592 extra inner 82.1 → 2.8 and outer 29.4 → 3.7;
  G0592 intra inner 26.1 → 1.5; G0606 extra inner 24.1 → 2.9; G0732 extra outer
  6.3 → 3.4; G0737 intra outer 4.1 → 2.6. Clean sides change by under 0.2.
- Unmodelled surfaces with robust edges: 188 runs (71 on clean sides), against 234
  (79) in pass 1. By surface: M1 hole, inner, 84 runs, 841 bins, median +3.9 pixels;
  M2 inner, 33 runs, 503 bins, +4.2; M1Baffle1, outer, 41 runs, 269 bins, −4.2;
  Filter entrance, outer, 9 runs, 82 bins, +11.0; M3, outer, 8 runs, 58 bins, −4.3.
  Same ranking as pass 1. The M1 and M2 inner runs are the inner-edge offset, now
  free of the bad crossings.

Code `f41ca31`, `21c7cc8`, `e41f1b2`, `a0340c4`, `842a5a2`, `d177ce5`, `294fa36`,
`4d904e5` (`giant_state.py --seq`, `state_pass.py`, `pass2_report.py`). The PDF is
`20261019_pupil2/giant_donut_pupil_pass2.pdf`, 53 pages: summary, sections 1–6, then
one robust-edge page per side; the summary text is `summary.txt`.

![coma from the edges against the fits and the state](figures/pass2_coma.png)
![robust edges, G0592 extra](figures/pass2_edges_G0592_extra.png)

Next:
- Aaron to confirm G0249 and G0592 for the listed G0429 and G0492.
- Fit a central-obscuration scale and decentre in Batoid against the clean inner edges:
  the ratio excess and the +y shift together, both sides of focus.
- Check the filter clear aperture at 1.74–1.86 deg against the CAD: the data edge lies
  7–21 pixels outside Batoid's there.

### 2026-10-19 — pupil model: Z4-only fits, Batoid images and edges

Code `93994b8`: `code/z4_fits.py`, `code/batoid_images.py`, `code/pupil_edges.py`.
Run `20261018_pupil`: tables `z4_fits`, `batoid_images`, `edges_bins`, `edge_stats`,
`unmodelled_surfaces` (parquet and csv). The PDF is `giant_donut_pupil_model.pdf`, 119
pages: three per donut side (step 1, 2, 3), then 5 summary pages.

**Aaron's read of the fits PDF.** v4.02 places the spider correctly; v1000's vanes are
one vane width (50 mm) off. On the intra-focal side, v4.02's vane widths fit the data.
The free fits push the blur FWHM to the 1.5 arcsec bound on 20 of 38 donut sides,
because the model has no thermal effects. Beyond 1.9 deg the fitted wavefront (20–44 µm)
is unphysical and is very likely pupil-model mismatch. The goal now is the pupil model.

Same 38 donut sides, flags, neighbour masks and full-resolution ISR stamps as
`20261018_fits` (read from its `images/`).

**Step 1, Z4-only danish fits.** Z4, flux and centre float. Noll 5–28 are fixed at each
pupil's own batoid intrinsic, at the donut field with the side's offsets. Blur is fixed
at 1.0 arcsec FWHM, with no background term. 76 of 76 fits converged.
- v4.02 has the lower residual RMS (inside 1.1 r_out, unmasked pixels) on 35 of 38 sides
  and 15 of 16 clean. Median v4.02/v1000 residual RMS (dimensionless): 0.944 all, 0.942
  clean.
- Z4 − intrinsic, v4.02 (µm of wavefront): +0.17 to +1.26 clean, −1.48 to +1.39 all.
  v1000: +0.19 to +1.23 clean.
- chi2/dof spans 1.16–199 (v4.02). It scales with brightness, as before.

**Step 2, Batoid images, v4.02.**
- Reduced model per side: the optical surfaces plus the 24–231 obscurations that
  vignette first at least one ray of a 500 × 500 traceFull grid. Agreement with the full
  model (dimensionless fraction of rays): 0.99996–1.00000. The reduced model passed on
  all 38 sides; the full model was not needed.
- Spider: the telescope (not the camera) is rotated by −rtp. Checked against the danish
  mask at a 10 deg test angle: agreement 0.99997 with that sign, 0.972 with the other.
- Camera piston that matches Batoid Z4 to the step 1 fit: −3 to +75 µm extra-focal
  (median +25 µm), −95 to +89 µm intra-focal (median +58 µm).
- 25–30 million rays per side at 620 nm; 103–116 rays per illuminated pixel (median per
  side). Kolmogorov blur, 1.0 arcsec FWHM, drawn as danish does.
- Cross-correlation shift after centring on the step 1 model (pixels): magnitude
  0.0–2.4 on clean sides, up to 18 on flagged sides (G0732 extra, G0714 extra).
- Batoid/danish residual RMS (dimensionless): median 0.977 all, 0.982 clean. Batoid is
  lower on 30 of 38 sides.

**Step 3, edges against azimuth.** 50 % of the flat top, 2 deg bins. Spider bins,
Batoid-vignetted bins and neighbour-masked crossings are marked and excluded.
Per-side RMS of the edge differences (pixels):

| field radius (deg) | subset | data − Batoid, outer | data − Batoid, inner | v4.02 model − Batoid, outer | v4.02 model − Batoid, inner |
|---|---|---|---|---|---|
| 0–1.0 | clean (4) | 1.2–1.5 | 2.6–4.8 | 0.19–0.65 | 0.17–0.29 |
| 1.0–1.6 | clean (8) | 1.2–2.2 | 2.8–4.3 | 0.19–0.81 | 0.22–1.09 |
| 1.6–1.725 | clean (4) | 1.3–2.1 | 2.6–12.4 | 0.66–0.79 | 0.83–1.57 |
| 1.6–1.725 | flagged (5) | 3.2–29 | 2.8–82 | 0.41–2.3 | 0.89–3.0 |
| 1.725–1.9 | flagged (13) | 1.2–8.8 | 2.1–41 | 0.47–7.2 | 1.2–4.1 |
| 1.9–2.0 | flagged (4) | 1.4–6.3 | 2.2–3.5 | 1.3–12.1 | 2.7–5.8 |

The danish v4.02 model tracks the full Batoid model to about 1 pixel inside 1.725 deg.
It departs beyond that, up to 12 pixels RMS at 1.9–2.0 deg. The data depart from both.
On clean sides, the median data − Batoid inner-edge offset per 45 deg OCS sector is
+3.5 to +5.7 pixels over 0–135 deg and −0.9 to +1.3 pixels over 225–315 deg (extra and
intra alike). The outer-edge offset is −0.4 to −1.7 pixels. Read plainly, the inner
shadow is decentred by about 2.5 pixels (25 µm in the focal plane) relative to the
model, the same way on both sides of focus. The cause is not established.

Unmodelled surfaces: 234 runs of 3 or more bins with |data − Batoid| > 3 pixels, 79 of
them on clean sides. By the first clipping surface just outside the Batoid edge:

| surface | edge | runs | bins | median offset (pixels) |
|---|---|---|---|---|
| M1 (inner hole) | inner | 101 | 964 | +3.7 |
| M2 | inner | 39 | 505 | +4.0 |
| M1Baffle1 | outer | 53 | 300 | −3.9 |
| M3 | outer | 13 | 109 | −3.5 |
| Filter entrance | outer | 11 | 108 | +12.5 |
| CameraSilhouette | inner | 8 | 53 | +3.7 |

The largest single runs are inner-edge runs at OCS 54–126 deg on clean donuts (G0005
extra, G0329, G0491, G0515 extra, G0160), each 30–37 bins at +4 to +6 pixels. Those are
the decentre above, not a missing surface. The Filter-entrance runs are all on corner or
edge-of-field sides at 1.74–1.86 deg (G0663, G0664, G0678, G0681, G0684 intra). There
the data edge lies 7–19 pixels outside Batoid's, so v4.02 clips at the filter where the
sky does not.

![Batoid comparison, G0515 extra](figures/batoid_G0515_extra.png)
![edges against azimuth, G0515 extra](figures/edges_G0515_extra.png)

Next:
- Fit the inner-obscuration decentre (M2 or M1 inner-hole shift) in Batoid against the
  clean inner edges.
- Check the filter aperture at 1.74–1.86 deg against the CAD.

### 2026-10-18 — spider check and fits: v4.02 against v1000

Code `1f09446`: `code/spider_validation.py`, `code/fit_donuts.py`, `code/plot_results.py`.
Runs: `20261018_spider_validation`, `20261018_fits`. The results PDF is
`output/20261018_fits/giant_donut_pupil_results.pdf`, 46 pages.

**Spider check** (`20261018_spider_validation`). Each file's `Spider_3D` shadow on the stop
plane is compared with the batoid-traced v4.02 CAD spider planes, rotator 0 deg, offsets
(0, 0), (+4, +4) and (−4, −4) mm. The plan called for each file against its own model,
but `Rubin_v1000_r.yaml` has no spider, so v1000 is checked against the CAD too. The
offset is the vane-shadow position, danish minus batoid, perpendicular to the arm. Strip
agreement is the fraction of rays within one vane width of the batoid shadow on which
the two agree (dimensionless).

| field radius (deg) | v4.02 max offset (mm) | v4.02 strip agreement | v1000 max offset (mm; vane widths) | v1000 strip agreement |
|---|---|---|---|---|
| 0 | 0.0 | 1.0000 | 50.0; 1.00 | 0.25 |
| 1.0 | 0.0 | 1.0000 | 55.6; 1.11 | 0.30 |
| 1.75 | 0.0 | 0.9995 | 59.9; 1.20 | 0.34 |

The defocus offsets change no number. v1000 places its vanes 0.40 m from the axis, the
CAD places them at 0.35 m, so every v1000 shadow sits about one vane width (50 mm) off.
The v4.02 stop rule (offset > 0.050 m) did not trip.

**Fits** (`20261018_fits`, table `fits.parquet`/`fits.csv`):
- 20 donuts on 38 donut sides: 18 on both visits, G0643 intra only, G0676 extra only.
- 4 fits per side, 152 fits in all. 152 of 152 converged, with no failures.
- Settings: full-resolution ISR on the 18 picked detectors; binning 1; spider on, with
  `spider_angle` = rtp (−0.199 deg and −0.046 deg); blur FWHM bounded to 0.1–1.5 arcsec;
  tolerance 1e-3.
- Coefficients are stored in CCS and in OCS (rotated by rtp).
- The neighbour mask (variance 1e20 electrons² within 1.05 r_out of a neighbour) was
  applied on 9 donut sides. It masked part of the target's ring on 4 of them. Fraction
  of the target's ring masked (dimensionless): G0592 extra 0.230, G0606 extra 0.487,
  G0606 intra 0.119, G0635 extra 0.344.
- Blur FWHM at the 1.5 arcsec bound on 20 of 38 donut sides in the blitz set, for both
  pupils, mostly intra-focal.

**Residuals.** Residual RMS is taken inside 1.1 r_out, over unmasked pixels, in
electrons per pixel. "v4.02 better" means lower residual RMS.

| Zernike set | v4.02 better, all | v4.02 better, clean | median v4.02/v1000 residual RMS, all | clean |
|---|---|---|---|---|
| Z4 + Z11 + Z22 | 35 of 38 | 16 of 16 | 0.939 | 0.938 |
| blitz (Noll 4–19, 22–26) | 28 of 38 | 12 of 16 | 0.948 | 0.948 |

The ratios are dimensionless. The per-donut residual images show the v1000 vane shadows
offset from the data, and the v4.02 shadows on it.

Residual RMS scales with brightness. The r = 8.9–10.3 mag donuts reach 540–2900
electrons per pixel, but as a fraction of the ring level (residual RMS over mean ring
level, dimensionless) they sit at 0.10–0.17, like the rest. The one fit that failed in
substance is G0592 intra (marginal, flagged): 1.92 of the ring level.

**Z5–Z8.** For the clean subset with the blitz set:
- The fitted deviations from the batoid reference are within ±3 µm of wavefront.
- No trend with field radius: |Pearson r| ≤ 0.29 and |Spearman rho| ≤ 0.35, against
  field radius (deg), n = 16 per pupil and term.
- Median |v4.02 − v1000| (µm of wavefront): Z5 0.61, Z6 0.19, Z7 0.20, Z8 0.10.
- Median |intra − extra| on the 7 clean donuts seen on both visits (µm of wavefront):
  0.30–0.70 for v1000 and 0.33–1.38 for v4.02.

Beyond 1.9 deg (G0732, G0737) the deviations reach 20–44 µm, with opposite signs intra
and extra. The model does not describe those donuts.

![residual RMS, v1000 against v4.02](figures/resid_rms_v1000_v402.png)
![spider overlay](figures/spider_overlay.png)

Next:
- A fixed-blur pass. The intra-focal blur sits at the 1.5 arcsec bound on most donuts.
- The TMA sections and the silhouette-circle error at > 1.75 deg are the known gaps of
  the v4.02 file.

### 2026-10-18 — plan

**Step 2, selection and display (done, below).**

**Step 3, Danish fits on the donuts Aaron picks.**
- Single-sided, one fit per donut, spider on (`spider_angle` from the rotator angle),
  through `wfs/code/giant_donuts/fit_giant_donut.py` (`fit_stamp`, `pupil_override`),
  with offsets (detector, camera, M2) = (0, ±4, ±4) mm. Corner sensors add their
  ±1.5 mm detector offset. Full-resolution ISR on the chosen detectors only.
- Two Zernike sets: Z4 + Z11 + Z22 only; the full blitz set (Noll 4–19, 22–26).
- Two pupils, so 4 fits per donut:
  - v1000: danish `RubinObsc_v1000_r_rtpp0_azp45_pp0d0.yaml` and the v1000 batoid model.
  - v4.02: a RubinObsc-format obscuration file built from `LSST_r_v4.02.yaml`, with the
    batoid model swapped to match.
- Building the v4.02 file. ts_wep `utils/maskUtils.fitMaskModel` / `_fitEdges` exists:
  it fits a circle (cubic in field angle, centre and radius) per batoid obscuration.
  danish 1.3 ships only the v1000 and v3.14 files and no generator. v4.02 carries
  106 `ClearPolygon` camera openings, 688 `ObscPolygon` and 440 baffle planes, so a
  per-item fit is not usable as is. Plan:
  1. Fit M1, M2, M3, L1, L2, filter and L3 edges with `_fitEdges`, as v1000 was
     (`wfs/code/giant_donuts/gen_mask_params.py` handles the per-element frame).
  2. Replace `CameraBody` with one circle fitted to the union of the
     `CameraSilhouette_z*` planes, and drop the in-camera openings: they clip no ray at
     any field (`LSST_r_v4.02_changes.md`, validation). Check that.
  3. `Spider_3D` from the CAD: vanes at 0.350 m from the axis, 0.050 m wide, 2.77 m
     long, at the CAD heights (`spider_z.py`).
  4. Validate against batoid as the archived `wfs_batoid_pupil_compare` notebook did:
     agreement fraction of the danish mask against traced vignetting at 0, 1.0, 1.5,
     1.75 deg, with the 4 + 4 mm offsets applied, in the stop-plane frame.
  - Caveat: v4.02's camera openings come from the z-band CAD; these visits are r band.
- Output: one table, one row per (donut, pupil, Zernike set): coefficients (µm of
  wavefront), blur FWHM (arcsec), chi2/dof, residual image.

**Step 4, results.**
- Coma (Z7, Z8) and astigmatism (Z5, Z6) against field position for both pupils:
  focal-plane maps (OCS, deg) and against field radius (deg).
- Intra against extra for the same stars.
- Fit residual maps per donut, and v1000 minus v4.02 residual comparison: residual RMS
  per donut (electrons per pixel) and its difference.

### 2026-10-18 — candidate selection

ISR: overscan, assembly and gains (`donut_images.minimal_isr_config`) on all 197 detectors
of both visits, no failures; cached 4×4 binned. Run `output/20261018_candidates/`.

Measured donut radii, outer / inner half-maximum, full-resolution pixels:

| visit | science | SW0 | SW1 |
|---|---|---|---|
| 337 extra | 340 / 212 | 404 / 248 | 268 / 176 |
| 340 intra | 336 / 208 | 272 / 172 | 400 / 248 |

The corner sensors add their ±1.5 mm detector offset, so SW0 and SW1 swap sizes between
the visits. Raw-WCS refcat positions sit about 4.6 mm (x) and 1.7 mm (y) off the donut
centres in focal-plane coordinates. An affine fit per visit corrects them, with 0.08 mm
scatter (nMAD of the residual radius) over 271–273 matched stars.

Selection: the_monster stars at r = 7.0–14.5 AB mag, whole donut on silicon.
- (a) blitz `DonutSourceSelectorTask`: `unblendedSeparation` and `minBlendedSeparation`
  scaled from the FAM radius (66.5 px) to the giant one; `isolatedMagDiff` 2 mag.
- (b) Image check: mean flux in 1.05–1.5 r_out over the ring's mean (annulus_ratio,
  dimensionless), and the fraction of the ring under another donut (overlap_frac,
  dimensionless).
- Classes: **isolated** = (a) and (b) clean (annulus_ratio < 0.05, overlap_frac < 0.02);
  **marginal** = one of them; **blended** = neither; **saturated** = binned ring
  99th percentile > 1.2e5 electrons per pixel.

Candidate counts:

| region | visit | isolated | marginal | blended | saturated |
|---|---|---|---|---|---|
| science | 337 extra | 148 | 89 | 470 | 1 |
| science | 340 intra | 145 | 92 | 476 | 1 |
| corner WFS | 337 extra | 3 | 1 | 11 | 0 |
| corner WFS | 340 intra | 5 | 4 | 7 | 0 |

738 stars, 715 of them on both visits. 20 proposed (`proposed` column):
- 12 science donuts, isolated on both visits, field radius 0.17–1.98 deg.
- 8 corner WFS donuts, 2 per raft. Only G0618 (R40_SW0) and G0663 (R44_SW1) are isolated
  on both visits. G0643 and G0676 are on silicon in one visit only. G0592, G0606 and
  G0678 are marginal, and G0635 is isolated on intra only. The corner fields are crowded.

### 2026-10-18 — Aaron's picks; the v4.02 obscuration file

**Picks.** Aaron took all 20 proposed donuts (12 science, 8 corner WFS). The selection is
good enough for a first pass and is not re-tuned. Each donut is fitted on every visit
where it is on silicon. Two flags go on every table and plot:
- `beyond_fov`: field radius > 1.725 deg.
- `corner_not_isolated`: a corner donut with iso_class != isolated, overlap_frac > 0.02 or
  annulus_ratio > 0.05 on that visit.

The clean subset is the rows with neither flag.

**v4.02 file** (`code/obscuration_v402.py`, run `output/20261018_obscuration_v402/`,
`RubinObsc_v4.02_r_rtpp0_pp0d0.yaml`; not committed to rubin-optical-model).
- Circles from ts_wep `fitMaskModel` on a copy of v4.02 cut to M1 and its baffles, M2,
  M3, the lenses, the filter and the detector. ts_wep's `_fitCircle` fails under numpy 2
  (a 1-element array goes to `np.arange`). The study carries a fixed copy; ts_wep is
  not edited.
- In-camera openings dropped. Rays they alone block, over transmitted rays
  (dimensionless): 0 at 1.5–1.98 deg for every offset tried.
- Camera silhouette: one circle per field angle on the stop plane, then a cubic. It is
  centred at 0 m with radius 2.078 m at 0 deg, and at −0.795 m with radius 2.130 m at
  1.75 deg. Outside the M1 inner edge the shadow departs from the circle by up to 0.062 m
  (1.75 deg) and 0.081 m (2.0 deg).
- Not represented: the TMA sections. Rays they alone block, over transmitted rays
  (dimensionless): 0.0010 at 1.75 deg and 0.0046 at 1.98 deg.
- `Spider_3D`: the 48 CAD member edges (rubin-optical-model `spider_tilted`) as 50 mm
  vanes, heights from the stop plane. Against the batoid spider planes, the rays they
  classify differently, over transmitted rays (dimensionless), are below 0.0001 at 0 and
  1.75 deg.

**Validation against batoid.** Rays are traced on the stop plane out to 4.3 m. Each
file is compared with its own batoid model (v1000 with `Rubin_v1000_r.yaml`, v4.02 with
`LSST_r_v4.02.yaml`), both without the spider. The table gives the agreement fraction
(dimensionless): rays where danish and batoid agree on transmission, over all rays.
Offsets are (camera, M2) in mm, detector 0. The corner configurations add ±1.5 mm on the
detector, which changes no number in the table. At 1.65 deg the agreement fraction is
0.9988 for v1000 and 0.9963 for v4.02, with any corner offset.

| field radius (deg) | offsets (mm) | v1000 | v4.02 | v4.02 with spider |
|---|---|---|---|---|
| 0 | 0, 0 | 1.0000 | 1.0000 | 1.0000 |
| 0 | ±4, ±4 | 1.0000 | 1.0000 | 1.0000 |
| 1.0 | 0, 0 | 1.0000 | 1.0000 | 1.0000 |
| 1.0 | ±4, ±4 | 0.9998 | 0.9998 | 0.9998 |
| 1.5 | 0, 0 | 0.9999 | 0.9990 | 0.9990 |
| 1.5 | +4, +4 | 0.9990 | 0.9981 | 0.9981 |
| 1.5 | −4, −4 | 0.9992 | 0.9984 | 0.9984 |
| 1.75 | 0, 0 | 0.9990 | 0.9966 | 0.9967 |
| 1.75 | +4, +4 | 0.9848 | 0.9909 | 0.9911 |
| 1.75 | −4, −4 | 0.9838 | 0.9835 | 0.9837 |

The plan's stop rule was "stop if v4.02 agrees with its batoid model worse than v1000
does with its own". That rule tripped. Aaron's call: **continue**. The rule was too
strict. v4.02 is within 0.0025 (agreement fraction, dimensionless) of v1000 everywhere,
and better at 1.75 deg with +4/+4 mm. Both lose about 1.6% at 1.75 deg with −4/−4 mm.
That is the limit of the circle model, and it is the same for both files.
