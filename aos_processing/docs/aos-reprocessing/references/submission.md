# Building and submitting the bps job

## Anatomy

```yaml
computeSite: s3df
pipelineYaml: /abs/path/to/override.yaml          # optionally #subset1,subset2
payload:
  butlerConfig: "/repo/main"                      # or /repo/embargo
  payloadName: "LSSTCam/runs/aos/<fam|cwfs>/.../donutBlitz/<label>"
  inCollection: "<pinned intrinsics>,LSSTCam/defaults"
  dataQuery: "instrument='LSSTCam' and ..."
  extraQgraphOptions: "-c donutBlitzFamTask:hangTimeout=7200"
wmsConfig:
  DAGMAN_MAX_JOBS_IDLE: 1500
pipetask:
  donutBlitzFamTask:
    requestCpus: 8
    requestMemory: 24576
    runQuantumCommand: >-
      ${CTRL_MPEXEC_DIR}/bin/pipetask {runPreCmdOpts} run-qbb
      {butlerConfig}
      {fileDistributionEndPoint}{qgraphFile}
      --qgraph-node-id {qgraphNodeId}
      --cores-per-quantum 8
      {extraRunQuantumOptions}
```

bps prefixes `payloadName` with `u/scichris/`, so the actual RUN is
`u/scichris/<payloadName>/<timestamp>`.

## Resources

**`requestCpus` alone leaves the task serial on one core.** The count must also
reach pipetask itself, which is why `runQuantumCommand` is overridden to add
`--cores-per-quantum`. A `pipetask:` key naming a task label that does not
exist is **silently ignored** — confirm the label (`donutBlitzFamTask` vs
`donutBlitzCornerTask` vs `donutBlitzMonolithTask`).

| task | cpus | memory | notes |
|---|---|---|---|
| `donutBlitzFamTask` | 8 | 24576 | measured ~10 GB peak; 64 GB throttled packing |
| `donutBlitzCornerTask` | 8 | 8192 | completed 92k + 138k visits at this value |
| `formatBlitzUnpairedTask` | — | 4096 | |
| `isr` (classic) | 1 | 4096 | I/O and output volume bound, not CPU |

## hangTimeout — FAM only

FAM runs 189 detectors inside one quantum through `forkPool`, whose contract
(`forkPool.py`) requires
`ceil(n_units / n_workers) * unit_timeout <= hangTimeout`, i.e.
`ceil(189/8) * 300 = 7200`. The shipped **1800 cost a campaign two groups** to
watchdog kills. Corner mode has only 8 units and satisfies the contract at the
default — no override needed.

**It must go in `extraQgraphOptions`, not `runQuantumCommand`:** `run-qbb` has
no `-c`, so task config has to be baked into the graph at build time. Getting
this wrong kills the run within ~10 minutes.

## Clustering — essential for per-detector pipelines

A per-detector task over many visits produces enormous job counts (e.g. 343,096
ISR quanta = 3.4× the schedd cap). Cluster them:

```yaml
clusterAlgorithm: lsst.ctrl.bps.quantum_clustering_funcs.dimension_clustering
cluster:
  cluster1:
    pipetasks: isr
    dimensions: detector
    equalDimensions: exposure:visit
    partitionDimensions: exposure
    partitionMaxClusters: 10000
```

Blitz tasks are already monolithic (one quantum per visit or group), so they
need no clustering.

## Chunking and the schedd cap

`MAX_JOBS_PER_OWNER` is **100,000 per schedd**. Exceeding it produces real
`Job submit failed` / `ProcId -3` errors — not cosmetic noise.

- Keep **≈4 chunks / ~72k jobs in flight**, releasing more as they drain.
- `split_bps_yaml.py <bps_yaml> --chunks N` splits a single-DAG YAML into N
  balanced multi-day chunks and writes `submit_chunks.sh`.
- **It mis-balances SCIENCE-detector runs**: its visit count queries raws on a
  *WAVEFRONT* detector, so a `detector.purpose='SCIENCE'` run counts 0 for every
  day and the packing degenerates. Chunk FAM runs by hand or not at all.
- Its "quanta-rows" column is visits × detectors — right for classic
  per-detector pipelines, an overstatement for blitz (where the real node count
  is visits × tasks).
- Chunk YAMLs inherit `dataQuery` verbatim, including any large `not in` list.

## Pre-flight, in order

1. **`check_dimension_records.py <bps_yaml>`** — finds visits lacking
   `visit_detector_region`. That `KeyError` is raised only at the *very end* of
   the graph build (one bad visit cost 924 s; the check takes ~30 s for 71k
   rows, ~5 min for 1.1M). It prints the `and visit not in (...)` clause to
   append. **It does not detect missing visits** — only missing regions.
2. **`bps transform <bps_yaml>`** — builds the quantum graph and reports
   `Generated N quanta for task X`. Compare against your independent estimate.
   It stops at the generic-workflow stage and writes **no `.sub` files**; those
   come from `prepare`/`submit`.
3. After submitting, grep a real quantum `.sub` under `jobs/<task>/` for
   `request_cpus` and `--cores-per-quantum`. The top-level
   `*.dag.condor.sub` is the DAG's own and shows neither.

## Submitting

```bash
cd <workdir>
nohup bps submit bps_blitz_all.yaml > nohup_blitz_all.out 2>&1 &
```

- **Reuse a validated graph** with `bps submit -g <path>.qg` — it copies in
  ~0.3 s instead of rebuilding (~28 min, or hours under contention) and
  guarantees you submit exactly what passed validation.
- **Be consistent about `cwd`.** bps creates `submit/` relative to where you
  run it, so submitting from the workdir puts submit dirs *inside* the workdir
  while submitting from BASE_DIR puts them in BASE_DIR. Mixing the two breaks
  monitoring that assumes one location.
- Graph builds are **~5× slower under load**. Release new chunks into a quiet
  farm.

## Registering for the dashboard

`submit_cwfs.py` / `submit_fam.py` append to `RSO_report/report_list.txt`
automatically, but **hand-written YAMLs do not** — and `--blitz-only` is
hard-incompatible with `--custom-yaml`, so pre-written blitz YAMLs cannot be
driven through those scripts at all. Append manually:

```
<workdir-name>|<nohup-log-prefix>|<human title>
```
e.g. `RSO-1222_LSSTCam_FAM_sparse_unpaired|nohup_blitz|RSO-1222 FAM sparse unpaired Danish 1.4`

The log prefix must match your actual `nohup_*.out` names. `report_node_status.py`
parses `butlerConfig` out of each bps YAML, so embargo runs work automatically.
