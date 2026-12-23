# Selecting the right exposures

## Dimensions that matter

`detector.purpose` partitions LSSTCam into **189 SCIENCE**, **8 WAVEFRONT**
(4 corner rafts × 2 half-chips) and 8 GUIDER.

`exposure.observation_type` is the AOS-relevant label:

| obstype | what it is | corners | science sensors |
|---|---|---|---|
| `cwfs` | FAM offset — whole telescope defocused | at 0 and ∓3 mm: half in focus, half too large → **unusable** | donuts → **FAM pipeline** |
| `acq` | in-focus acquisition | nominal ±1.5 mm split → **normal donuts** | in focus → unusable |
| `science` | survey visit, nominal focus | **normal donuts** | science image |

Consequences:

- On WAVEFRONT, `acq` and `science` are **optically identical** — nominal
  focus, corner halves split. The obstype is only provenance. That's why corner
  runs select `observation_type in ('acq','science')`.
- **Exclude `cwfs` from corner runs.** During a FAM offset the corners are
  mis-defocused.
- FAM runs select `observation_type in ('cwfs')` + `detector.purpose in ('SCIENCE')`.

## Canonical queries

Corner (CWFS), nominal focus:
```
instrument='LSSTCam' and exposure.observation_type in ('acq', 'science')
  and detector.purpose in ('WAVEFRONT')
  and exposure.day_obs in (...) and band in ('u','g','r','i','z','y')
```

FAM science sensors:
```
instrument='LSSTCam' and exposure.observation_type in ('cwfs')
  and detector.purpose in ('SCIENCE')
  and exposure.day_obs in (...) and band in ('u','g','r','i','z','y')
```

## Selecting the in-focus third leg of a FAM triplet

A FAM triplet is intra + extra (`cwfs`) **plus** an in-focus `acq` frame. The
`acq` leg is hard to select because it **gets its own single-exposure group
id** — only ~132 of 3,629 FAM groups ever contain more than one obstype, so a
group join recovers ~3.6%.

Measured over 2025+2026 (3,629 FAM groups, 36,169 `acq` exposures):

| selector | acq exposures |
|---|---|
| on a FAM day_obs | 25,487 |
| in a FAM `science_program` | 21,316 |
| FAM day **and** program | 14,964 |
| `--use-fam-triplet-cwfs` 8-program whitelist | 1,638 — **41% coverage** |
| **per-group nearest `acq` in same program+day** | **~3,626 groups matched** |

**What works:** for each FAM group, take the single nearest `acq` exposure in
the same `science_program` and `day_obs`. That rule *plateaus* — 3,583 matched
at 30 s, 3,617 at 120 s, **3,626 at 300 s and flat to 600 s** — which is what
makes it defensible. Implemented in `gen_fam_infocus_legs.py`.

Do **not** use "any `acq` within N seconds of any `cwfs`": it has no plateau
(4,037 at 120 s, 11,418 at 1800 s) and can return more legs than groups.

Selection is then an explicit `pipetask qgraph --data-id-table <ecsv>` (via
bps `extraQgraphOptions`). The table must contain **dimension columns only**
(`instrument`, `exposure`) — provenance columns like `science_program` or
`dt_sec` will not join.

### Much easier when the block tags its legs

Some blocks set a descriptive `observation_reason` per leg, e.g. BLOCK-T724's
`intra_` / `extra_` / `infocus_alternating_rotator_stability`. When present,
that isolates the legs **exactly** and no matcher is needed:

```
and exposure.observation_reason in ('infocus_alternating_rotator_stability')
```

Always check `observation_reason` values for a new block before building a
matcher.

## Complement selections

To select "everything except a precomputed set" (e.g. all corner data *except*
the FAM in-focus legs), enumerate the ids:

```
and exposure.id not in (<ids>)
```

**Caveat:** `split_bps_yaml.py` copies `dataQuery` verbatim into each chunk, so
a 3,585-id exclusion propagates into every chunk even where only 0–727 ids are
in range (~94% dead weight, 54 KB queries). It works, but prune per chunk if
you care.

## Excluding known-bad visits

Visits lacking `visit_detector_region` must be excluded or the graph build dies:

```
and visit not in (2026060700131)
```

Get the list from `check_dimension_records.py`, which prints the clause.

## Repos: main vs embargo

Recent data (roughly the last ~48 h, sometimes longer) lives only in
`/repo/embargo`. Check both:

```python
for repo in ('/repo/main', '/repo/embargo'):
    b = Butler(repo)
    recs = list(b.registry.queryDimensionRecords(
        'exposure', where="instrument='LSSTCam' AND exposure.day_obs = 20261206"))
```

If you process in embargo, **the outputs stay in embargo** — they do not follow
the raws when those transfer to main. Verify the inputs you need exist there
first; `LSSTCam/defaults` and the intrinsics CALIBRATION collections do.

## Query-language gotchas

- **No `LIKE`.** `exposure.science_program LIKE 'BLOCK-T724%'` fails to parse.
  Query a day range and filter in Python.
- `queryDatasets(..., limit=N)` is not a valid kwarg in this stack — use
  `itertools.islice`.
- Collection **wildcards are rejected** with `findFirst=True`.
- `exposure.seq_num` works and can be combined per-day with `or` and parens,
  but prefer whole `day_obs` cuts: a remembered seqNum boundary can be silently
  wrong, a night cannot.

## consDB (which AOS pipeline processed a visit)

The AOS pipeline name (e.g. `AOS_AI_DONUT_BINNED2`, `AOS_TARTS_UNPAIRED`) is
**not in any exposure record field** — `observation_reason` reports the
observing intent regardless. It lives in consDB and in summit sidecar metadata
(`/project/rubintv/LSSTCamAos/sidecar_metadata/shards/`, summit-only).

consDB is reachable from USDF:

```python
from lsst.summit.utils import ConsDbClient
tok = open('~/.lsst/rsp_token').read().strip()
c = ConsDbClient(f'https://user:{tok}@usdf-rsp.slac.stanford.edu/consdb')
c.schema()            # instruments
c.schema('lsstcam')   # cdb_lsstcam.exposure, .exposure_quicklook, .visit1, ...
```

Without the token you get HTTP 401.
