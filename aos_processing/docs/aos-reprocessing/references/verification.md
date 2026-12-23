# Verifying outputs and chaining collections

## Verify the config from the butler, not the table

The output table's metadata records `optics_model`, `mask_model`,
`danish_version`, `noll_indices`, `rot_tel_pos` — but **no spider-shadow key at
all**, so that assertion is simply uncheckable there. The authoritative record
is the task config the butler stored for the run:

```python
cfg = butler.get('donutBlitzFamTask_config', collections=RUN)   # or Corner
wf  = cfg.wavefrontFit
assert wf.modelSpiderShadows is True
assert wf.maskModel == 'RubinObsc_v4_speed_..._pylon.yaml'
noll = list(wf.nollIndices); assert len(noll) == 15 and 22 in noll
assert cfg.opticsModel == 'LSST_{band}'
assert cfg.wfEstimationMode == 'unpaired'
```

`*_config` has **no dimensions** (one per run). Logs and metadata are keyed on
the *task's* dimensions — e.g. `donutBlitzFamTask_log` is
`{band, instrument, group, physical_filter}`, **not** `visit`; querying by visit
raises `DimensionNameError`.

Reading the config needs the AOS environment; with only the base stack the
formatter fails with `No module named 'lsst.ts.wep'`.

Also worth asserting from the table: `zk_deviation_*` width (29 for max
noll 28), and `danish_version`.

## Expected counts

Derive the expectation independently, then compare:

| pipeline | one output per | expected count |
|---|---|---|
| FAM (`donutBlitzFamResults`) | **pair**, keyed on the extra-focal visit | number of *complete pairs*, not groups and not DAG nodes |
| corner (`donutBlitzCornerResults`) | **visit** | number of visits |
| corner `zernikes` | corner raft | ≈ visits × 4 |

FAM's output connection is `multiple=True` over `visit`, so the graph predicts a
ref per visit of the pair but only the extra-focal one is written — an unfilled
predicted ref is **expected**, not a dropped output. Comparing DAG node counts
to catalog counts therefore overcounts.

Node counts include DAG bookkeeping: a "3,632 of 3,629" reading is 3,629 quanta
plus `pipetaskInit`, the final job and the DAG itself.

## When a count is short with zero errors

Chase it to the registry before suspecting the pipeline. A real case: a FAM run
produced 3,602 of 3,603 expected pairs with a clean DAG. Cause — one exposure
had 197 raws but **no visit record**, so only its partner attached to the group,
the group looked like a single exposure, and the task exited early with
*"holds 1 exposure(s) …, not an intra/extra pair"* at INFO level, exit 0.

```python
raws = list(butler.registry.queryDatasets('raw', collections='LSSTCam/raw/all',
            instrument='LSSTCam', where=f'exposure={vid}', findFirst=True))
vis  = list(butler.registry.queryDimensionRecords('visit', instrument='LSSTCam',
            where=f'visit={vid}'))
```
`raws > 0` with `vis == 0` is the signature. Note `check_dimension_records.py`
checks *regions*, not missing visits, so it will not catch this.

## Chaining

Convention: a bare `LSSTCam/runs/...` CHAINED collection holding the explicit
timestamped RUNs (not bps's auto-created per-chunk parents). This lets later
top-up runs be appended to the same chain.

```python
from lsst.daf.butler.registry import CollectionType
runs = sorted(c for c in b.registry.queryCollections(f'{payload_prefix}/*')
              if b.registry.getCollectionType(c).name == 'RUN')
b.registry.registerCollection(target, CollectionType.CHAINED)
b.registry.setCollectionChain(target, runs)
```

Then **verify through the chain**, not just the runs:

```python
len(list(b.registry.queryDatasets(dt, collections=target, findFirst=True)))
```

### Naming

Encode what actually produced the data, read from the run itself:

```
LSSTCam/runs/aos/<fam|cwfs>/<w_YYYY_WW>/danish_<ver>_<commit>/wep_blitz_<commit>/dv_blitz_<commit>/bin_x2/unpaired/<sparse|dense>/donutBlitz/<label>
```

- Get the stack weekly from `submit/**/*.env.info.yaml` (`SETUP_LSST_DISTRIB`),
  then `eups list lsst_distrib | grep <hash>` for the tag. The setup script
  sources `w_latest`, so this differs between tickets in one campaign.
- Get package commits with `git rev-parse --short=8 HEAD` in each checkout.
- For ISR-only runs, danish and ts_wep are **not** involved — name it for the
  stack weekly and the donut_viz commit that supplied `aosBaseIsr.yaml`.

### Appending to someone else's chain

Safe when you are adding a dataset type the chain does not already contain
(e.g. `post_isr_image` into a collection that has none) — a chain resolves by
searching children in order, so a new type cannot shadow an existing one.
**Prove it** with a before/after count of an existing type:

```python
before = list(b.registry.getCollectionChain(OLD))
zb = len(list(b.registry.queryDatasets('zernikes', collections=OLD, findFirst=True)))
b.registry.setCollectionChain(OLD, before + RUNS)     # append, preserve order
za = len(list(b.registry.queryDatasets('zernikes', collections=OLD, findFirst=True)))
assert zb == za                                        # nothing shadowed
```

Be aware the chain's *name* may then misstate provenance — a collection named
for `dv_4_9_0` holding pixels made with a newer stack. Pair it with a correctly
versioned chain over the same runs so the honest record exists.

### Do not chain a partially finished run

A chain named `/all` holding 8 of 15 chunks silently serves a subset to anyone
who queries it. Wait for completion, or name it for what it actually contains.
