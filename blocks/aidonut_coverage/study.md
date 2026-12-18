---
study: aidonut_coverage
topic: blocks
status: active
question: Which in-focus FAM-triplet visits of the BLOCK-T614, S-matrix test and bounce blocks have no AIDonut wavefront in the u/brycek/aos_ai_test_main/20261008 collection?
answer: '365 BLOCK-T614_triplets, 508 S-matrix test (BLOCK-T377, T378*, T379_0-3, T380, T598) and 108 bounce (BLOCK-T720, T724) in-focus visits have no AIDonut zernikes; the collection covers only 20260315-20260428. Visit list: notebooks/aidonut_missing_visits_v1.ipynb.'
uses: {}
started: 2026-12-18
---

# `aidonut_coverage`

## Question

Which in-focus FAM-triplet visits of the BLOCK-T614, S-matrix test and bounce blocks have no AIDonut wavefront in the u/brycek/aos_ai_test_main/20261008 collection?

## Current answer

365 BLOCK-T614_triplets, 508 S-matrix test (BLOCK-T377, T378*, T379_0-3, T380, T598) and 108 bounce (BLOCK-T720, T724) in-focus visits have no AIDonut zernikes. The collection covers only 20260315-20260428. Visit list: notebooks/aidonut_missing_visits_v1.ipynb.

## Log

### 2026-12-18 — missing visits

`notebooks/aidonut_missing_visits_v1.ipynb`, run `20261218_missing_visits`. It needs only
`lsst.daf.butler` and pandas, so it can go to Bryce Kalmbach and Hurum Tohfa as is.

- The AIDonut RUN `u/brycek/aos_ai_test_main/20261008/20261008T181652Z` holds `zernikes`
  for 1091 visits, all on 20260315-20260428. The chained parent also holds Danish runs,
  so the notebook searches the RUN only.
- In-focus exposures are `observation_type = 'acq'` with `observation_reason` starting
  `infocus`; the intra and extra exposures are `'cwfs'`.
- Missing (in-focus visits, count): BLOCK-T614_triplets 365 of 635 on the listed nights
  (all of the 18 2025 nights, 20260619, and 21 on 20260315, 20260327, 20260409);
  S-matrix tests 508 of 511 (all of 2025, 20260521 and 20260522); bounces 108 of 108
  (20260513, 20260709, 20260711, 20260713).
- The Butler count exceeds the fam_tables count (441 S-matrix triplets) because it also
  takes in-focus exposures whose FAM triplet did not enter fam_tables.

### 2026-12-18 — started

Study created.
