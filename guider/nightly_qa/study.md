---
study: nightly_qa
topic: guider
status: active
question: 'What does each night''s guider data look like: the per-day QA PDF, the movies and the RubinTV-style review plots?'
answer: ''
uses: {}
started: 2026-11-12
---

# `nightly_qa`

## Question

What does each night's guider data look like: the per-day QA PDF, the movies and the RubinTV-style review plots?

## Current answer

None yet.

## Log

### 2026-12-25 — two guider notebooks join the study

Moved here from the top of `guider/`:

- `notebooks/guider_centroid_check_v1.ipynb` (2026-08-20): on one exposure and detector
  (20260706 seq 44, R00_SG1) it puts the `summit_utils` tracker centroid, the RubinTV red
  dot, beside an independent flux center of mass on each stamp. Its stale
  `sys.path.insert(0, 'code')` is gone; `makeTrackerConfig` comes from
  `rubinwork.guider_edge_recovery`.
- `notebooks/guider_star_detection_demo_v1.ipynb` (2026-07-16): the `summit_utils` guider
  calls one step at a time on 20251120 seq 53, kept as a walkthrough (Aaron). It gained a
  header, and its PNGs and GIF now go to a `star_detection_demo` run.

Both reran with no errors on 2026-12-25. The centroid check tracked 133 stamps on
R00_SG1; median tracker - COM is dx -0.235 px, dy +0.050 px (rms 0.095 and 0.103 px).
The walkthrough wrote its four PNGs and the GIF to run `20261225_star_detection_demo`.

### 2026-11-12 — owner of the guider Snakefile's QA rules

Created to own the per-night QA that `guider/Snakefile` writes: `plots` (the per-day QA
PDF, from the `guider_moments` product), `movie`/`movies` and `rtvplot`/`rtvplots`
(RubinTV-style movies and review plots for every `movie_stride`-th visit). Those rules and
`run_snake.sh` now write to `output/night_<dayObs>/` here (`QA_ROOT`). The existing files
for nights 20260512–20260712 (47 files, 306 MB) were copied from the old
`guider/output/night_*` tree.
