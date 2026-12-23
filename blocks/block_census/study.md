---
study: block_census
topic: blocks
status: active
question: Which observing blocks ran, and how many exposures by type, band and exposure time?
answer: ''
uses:
  block_names: v1@20261223b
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

### 2026-12-23 — BLOCK names become the `block_names` product

Aaron consults `test_block_names.txt` often, so it is now a product with a fixed path,
`products/block_names/v1/current/test_block_names.txt`. Its builder
(`rubinwork/products/block_names/builders/build.py`) does the Zephyr Scale lookups that
`locate_test_blocks` did, for every BLOCK `science_program` in ConsDB `visit1` over all
dates, and keeps every name of the build before it. Build `20261223` is the old
`blocks/output/test_block_names.txt` (189 names), made with `--offline` because the Zephyr
token in `~/.lsst/zephyr_token` is revoked (HTTP 401). ConsDB has 174 BLOCK
`science_program` values; four of their programs have no name yet: BLOCK-T447, T450, T767
and T770.

`locate_test_blocks_v1.ipynb` now reads the names from the product, shows them beside the
visit count of each program, and writes `visits_table.csv.gz` into its study run.

### 2026-12-23 — names filled in; `locate_test_blocks` rerun

With a renewed Zephyr token, build `20261223b` (now current) resolved all 125 test cases
behind the 174 BLOCK `science_program` values (125 of 125 resolved, 0 failed) and added the
4 missing names, 193 in all. Names are stripped of the trailing spaces Zephyr keeps.

`locate_test_blocks_v1.ipynb` reran on day_obs 20250415-20260731 (run
`20261223_locate_test_blocks`), with the FAM chunk check dropped (it read the gone
`aos/output` tree). Its `visits_table.csv.gz` has 144,702 visits against 147,330 in the
2026-10-28 export; the 144,702 common visits agree in all 21 columns. ConsDB `visit1` has
changed since then: it no longer holds the calibration frames (66,374 filtered then, 18
now) or the `cbp` (2,248), `indome` (59) and `test` (1) images, and 320 other visits are
gone (110 science, 196 acq, 7 cwfs, 7 engtest).
