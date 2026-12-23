---
name: aos-reprocessing
description: Run Rubin/LSST Active Optics System wavefront reprocessing campaigns with BPS at SLAC S3DF — scoping data, building pipeline and submission YAMLs, launching glidein workers, monitoring, verifying outputs, and chaining collections. Use when asked to reprocess CWFS or FAM wavefront data, run donut blitz / Danish / AI Donut, submit bps jobs for an RSO ticket, or diagnose a stalled AOS run.
version: 1.0.0
---

# AOS wavefront reprocessing at S3DF

End-to-end guidance for reprocessing Rubin Observatory Active Optics System
(AOS) wavefront data with the LSST batch processing service (BPS). Written
from a campaign of ~760,000 quanta across six tickets with zero pipeline
errors — the hard-won parts are the operational ones, not the pipeline.

## The one-paragraph version

Pick the pipeline from the **detector purpose** (corner wavefront sensors vs the
189 science sensors), build a `dataQuery` that selects exactly the exposures you
mean, write a thin pipeline override plus a bps YAML, make sure glidein workers
exist **on the same host you submit from**, monitor with something that scales,
then verify the config from the butler-stored `*_config` dataset (not the output
table's metadata) and chain the run into a commit-pinned collection.

## Decision tree: which pipeline?

```
Are you fitting donuts on the 4 corner rafts (8 WAVEFRONT half-chips)
  or on the 189 SCIENCE sensors?

  WAVEFRONT  -> corner pipeline, e.g. lsstCamCwfsUSDF_UnpairedBlitz.yaml
               tasks: donutBlitzCornerTask + formatBlitzUnpairedTask
               1 quantum per visit (all 8 corners inside), 2 DAG nodes/visit

  SCIENCE    -> FAM pipeline, e.g. lsstCamFamUSDF_SparseUnpairedBlitz.yaml
               task: donutBlitzFamTask
               1 quantum per (group, physical_filter), all 189 detectors
               inside one quantum via forkPool -> 1 DAG node/group
```

**The single most important physical fact:** the corner wavefront sensors are
defocused **by construction** (split halves sit off the focal plane). So in an
*in-focus* (`observation_type='acq'`) frame the corners still see normal
donuts — it is the 189 science sensors that go useless. "Process the in-focus
images" therefore means an ordinary **corner** run, never a science-sensor one.
Conversely, during a FAM offset (`observation_type='cwfs'`) the corners sit at 0
and ∓3 mm, so half are in focus and half are too large: **exclude `cwfs` obstype
from corner runs.**

See `references/queries.md` for the obstype/purpose semantics in full.

## Workflow

1. **Scope the data** — count exposures, visits, groups and quanta *before*
   writing anything. `references/queries.md`.
2. **Choose and pin the config** — intrinsics, Noll set, mask, optics model.
   `references/config.md`.
3. **Write the pipeline override** — a thin YAML importing the production
   pipeline and setting a few fields. `references/config.md`.
4. **Write the bps YAML** — resources, clustering, chunking.
   `references/submission.md`.
5. **Pre-flight** — `check_dimension_records.py`, then `bps transform`.
   `references/submission.md`.
6. **Start workers on the submitting host**, then submit.
   `references/operations.md`.
7. **Monitor** — watchdog + `report_list.txt` + `cron_report.sh`.
   `references/operations.md`.
8. **Verify and chain.** `references/verification.md`.

## Non-negotiables

These each cost real time when skipped.

- **Pin the intrinsics.** `LSSTCam/defaults` silently resolves
  `intrinsicZernikes` to v2.1 (as-built). For a Danish reference wavefront you
  almost always want **v1** (Batoid design optics) prefixed ahead of defaults.
- **`requestCpus` alone leaves the task serial.** The count must also reach
  pipetask via `--cores-per-quantum` in an overridden `runQuantumCommand`.
- **Run `check_dimension_records.py` before every large submit.** A single
  visit missing `visit_detector_region` raises `KeyError` only at the *end* of
  the quantum-graph build — one bad visit cost a 924 s build; the pre-flight
  found it in 28 s.
- **The node service must run on the host you submitted from.**
  `allocateNodes.py --auto` sizes to the *local* schedd's demand only.
- **Verify config from `<task>_config` in the butler**, not the output table's
  metadata — the table has no spider-shadow key at all, so that assertion is
  simply uncheckable there.
- **Never chain a half-finished run** into a collection whose name implies
  completeness.

## Scale reference

Useful for sanity-checking your own estimates:

| run | selection | work units | DAG nodes |
|---|---|---|---|
| FAM, 149 nights | 7,232 `cwfs` exposures | 3,629 groups | 3,629 |
| corner, in-focus legs | 3,585 `acq` exposures | 3,585 visits | 7,170 |
| corner, all science + non-FAM acq | 139,519 exposures | 138,482 visits | 277,009 |
| classic ISR only, 69 nights | 343,096 quanta | clustered | 10,000/chunk |

Throughput observed: corner blitz ~200–240 quanta/min on ~140 nodes; FAM ~4/min
(189 detectors per quantum). Quantum-graph builds run ~28 min per chunk idle,
but **~5× slower under contention** — release new chunks into a quiet farm.

## Reference files

- `references/queries.md` — obstype/detector-purpose semantics, selecting FAM
  triplet legs, embargo vs main, consDB
- `references/config.md` — intrinsics, Noll sets (sparse/dense), mask and
  optics models, pipeline override anatomy, package branches
- `references/submission.md` — bps YAML anatomy, resources, clustering,
  chunking, schedd caps, pre-flight and transform
- `references/operations.md` — glidein workers, partitions, monitoring,
  the failure modes that actually happen
- `references/verification.md` — output verification and collection chaining
