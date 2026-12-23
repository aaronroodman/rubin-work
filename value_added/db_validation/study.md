---
study: db_validation
topic: value_added
status: answered
question: Is the value-added database complete and consistent, and how is it read?
answer: 'The 2026-12-23 build holds 246,871 exposures over 416 nights (day_obs 20250410-20261222). Its Trim recovers all 80 sensitivity-matrix ladders with a uniform step, covering 48 of 50 DOF; the 4 rigid-body ladders of 20250420 sit 5 DOF off the ts_ofc ordering.'
uses:
  value_added: v1@snapshots/20261223
started: 2026-12-23
---

# `db_validation`: Value-added database validation and examples

## Question

Is the value-added database complete and consistent, and how is it read?

## Current answer

The 2026-12-23 build holds 246,871 exposures over 416 nights (`day_obs` 20250410 to
20261222). Its Trim recovers all 80 sensitivity-matrix ladders (425 Full Array Mode (FAM)
triplets) with a uniform step, covering 48 of 50 degrees of freedom (DOF). The 4
rigid-body ladders of 20250420 sit 5 DOF off the `ts_ofc` ordering.

## Log

### 2026-12-23 — started from the 2026-09 validation notebook

`notebooks/value_added_db_validation.ipynb` moved here from `value_added/notebooks/`. It was
written 2026-09-22 against the old-tree database `value_added/output/aos_efd.duckdb`, which
no longer exists; it now opens the catalog's current build with
`rubinwork.products.value_added.connect`. Rerun on `v1@snapshots/20261223` (run
`20261223_validation`), with no errors.

| quantity | 2026-09-22 database | 2026-12-23 build |
|---|---|---|
| exposures | 213,704 | 246,871 |
| nights | 366 | 416 |
| `day_obs` range | 20250415-20260714 | 20250410-20261222 |

The sensitivity-matrix section (section 7) gives the same result on both: 425 FAM
triplets, 80 ladders, all 80 with a uniform step, 48 of 50 DOF stepped and 21 of them by
more than one ladder; 57 of 58 bending-mode ladders at modal index offset -1
(dimensionless); 17 of 21 rigid-body ladders on the `ts_ofc` DOF ordering, the other 4 on
day_obs 20250420, shifted 5 DOF (dimensionless).
