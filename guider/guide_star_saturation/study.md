---
study: guide_star_saturation
topic: guider
status: active
question: "At what peak level do guide stars saturate, so the moments can flag them?"
answer: "Guide stars saturate at 50,800 ADU above bias on interior amplifiers (48,900-54,300 per CCD) and ~60,000 on the four end amplifiers, from the plateau of per-stamp peaks against catalog-predicted flux; 40000 ADU (RubinTV) is not the saturation level."
uses: {}  # none; raw guider stamps
started: 2026-09-01
---

# `guide_star_saturation`: guide-star peak levels and saturation

> **Code:** `code/run_guider_saturation.py` (writes `output/guider_saturation_<dayObs>.parquet`; run from this study directory)

## Question

At what peak level do guide stars saturate, so the moments can flag them?

## Current answer

Guide stars saturate at 50,800 ADU above bias on the interior amplifiers (48,900–54,300 per CCD) and about 60,000 on the four end amplifiers (C00, C07, C10, C17). The 40000 ADU working level from RubinTV is not the saturation level.

## Log

### 2026-09-01 — backfilled from docs and history

Backfilled 2026-10-18 from `guider/docs/pipeline_runbook.md` and commit `bfa8de4`. Parked in the phase 5 triage: the flag would be a `guider_moments` product change. The script writes one row per (expId, detector) with `peak_top3` and `peak_max` (ADU, after the stamp-0,1 column-median bias), ROI position and star row and column. Run for day_obs 20260705, 20260706 and 20260708 to 20260712 (old tree `guider/output/`). It moved here from `guider/code/`.

### 2026-12-13 — saturation from the TCS catalog match

- `rubinwork/guider_catalog.py` wraps the production ROI selection (`ts_observatory_control` `GuiderROIs`, commit `0a2f90b`) with the Monster guide catalog read from Shuang Liang's HEALPix CSVs and the vignetting curve from `~/notebooks/Guider/vignetting_vs_angle.npz`; the summit Butler copy is not on the USDF. A found star matches the TCS star if it is on the same amplifier within 20 px.
- `code/catalog_match.py` (run `20261213_catalog_match`): ConsDB visits 20260601–20261212 with FWHM < 1 arcsec and e > 0.1, 200 × 200 px / 50 ms only; per guider file the per-stamp 15 × 15 px flux, 9 × 9 px peak and flat-top count above the stamp-0/1 column bias. ROIs with no star (e.g. 20261127 seq 111 and 300) do not match.
- `code/saturation_levels.py` (run `20261213_saturation_levels`): flux rate against catalog magnitude + vignetting follows slope −0.4 in i and z (Huber zero points, scatter 0.10–0.22 mag); r and y scatter 0.2–2 mag. Per-stamp peak against predicted flux plateaus sharply at ~5 × 10^4 ADU above ~5 × 10^5 ADU predicted per stamp. The flux deficit itself is too noisy to locate the onset.
- Level per star (median peak of flat-topped stamps, ≥ 4 px within 1% of the peak and peak > 20000 ADU): interior amplifiers 50,800 ADU (nmad 4000), per CCD 48,900–54,300; end amplifiers 60,000 (nmad 5900): C00 52,900, C07 63,300, C10 58,000, C17 60,500. In electrons at ~1.45 e-/ADU, ~74,000 and ~87,000 e-.
- These levels are now the `guider_streaks` v1 selection (`variants.yaml` `saturation_adu`, interior and end per CCD).

![flux vs magnitude and peak plateau, R44_SG1](figures/saturation_R44_SG1.png)
