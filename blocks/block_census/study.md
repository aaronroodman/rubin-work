---
study: block_census
topic: blocks
status: active
question: Which observing blocks ran, and how many exposures by type, band and exposure time?
answer: ''
uses: {}
started: 2026-12-23
---

# `block_census`: Observing-block and exposure census

## Question

Which observing blocks ran, and how many exposures by type, band and exposure time?

## Current answer

None yet.

## Log

### 2026-12-23 — started from the blocks query tools

Three ConsDB and Butler query tools moved here from the top of `blocks/`:

- `notebooks/image_count_v1.ipynb` (was `ImageCount.ipynb`): LSSTCam exposures since
  day_obs 20250415, by observation type from the Butler registry and by image type and
  shutter state from ConsDB.
- `notebooks/locate_test_blocks_v1.ipynb`: ConsDB `visit1` over a day_obs range, BLOCK
  test-case names from the Zephyr Scale API, and band counts per night for chosen blocks.
  It writes `test_block_names.txt`, the BLOCK-to-name list (189 lines on 2026-10-28), and
  `visits_table.csv.gz`.
- `code/find_long_exposures.py`: ConsDB visits at or above an exposure time, across all
  science programs. `--csv` now writes into a `long_exposures` run; it no longer puts the
  repo root on `sys.path`. Checked on day_obs 20260401-20260415 at 120 s: the same 23
  visits of BLOCK-T637 on 20260409, and the same CSV byte for byte (run
  `20261223_long_exposures`).
