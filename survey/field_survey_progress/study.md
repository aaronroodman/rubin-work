---
study: field_survey_progress
topic: survey
status: parked
question: How did field-survey and CWFS image counts accumulate night by night through commissioning, before and after the November 2025 AOS intrinsic fix?
answer: ''
uses: {}
started: 2026-12-23
---

# `field_survey_progress`

## Question

How did field-survey and CWFS image counts accumulate night by night through commissioning, before and after the November 2025 AOS intrinsic fix?

## Current answer

None yet.

## Log

### 2026-12-23 — migrated from `~/notebooks/Commissioning`

Three notebooks moved in unchanged; all query ConsDB through `lsst.summit.utils.ConsDbClient` and write no files. Not rerun.

- `field_survey_campaign` (2025-12-15): field-survey visits, nights with on-sky images and good images over all of commissioning.
- `field_survey_science_postNov14` (2026-02-04): the same after the AOS intrinsic fix, by science program.
- `survey_cwfs` (2025-11-04): corner wavefront sensor (CWFS) image counts by program and night.

The value-added database covers the per-visit telemetry; these notebooks remain the record of the campaign tallies.
