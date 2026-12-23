# Running the campaign: workers, monitoring, failure modes

This is where campaigns actually go wrong. The pipeline ran ~760,000 quanta
with zero errors; every multi-hour loss came from the items below.

## Glidein workers

BPS jobs run on HTCondor glideins allocated from the SLURM farm. A service
script loops `allocateNodes.py --auto`:

```bash
MAXNODES=40
source /sdf/group/rubin/sw/loadLSST.bash
setup -v lsst_distrib
setup lsst_sitcom
while true; do
    allocateNodes.py --auto --account rubin:developers -n ${MAXNODES} \
        -m 4-00:00:00 -q milano -g 240 s3df
    sleep 600
done
```

### Rule 1: the service must run on the host you submitted from

`allocateNodes.py --auto` sizes glideins to the demand on the **local schedd
only**. Service on one login node + DAGs on another = *"No HTCondor Jobs
detected"* forever while thousands of jobs sit idle elsewhere. This cost 16 h
on one campaign.

Sessions migrate between login nodes, so check every time:

```bash
hostname
condor_q -totals | grep Schedd:        # must match
```

To find where a DAG actually lives: `condor_q -global`, or loop
`condor_q -name sdfiana0NN.sdf.slac.stanford.edu -totals`.

### Rule 2: one script, sequential partitions, sized to idle nodes

`--auto` counts demand globally, so **two parallel service scripts each try to
cover the whole backlog** and together over-request — one partition floods
PENDING while another sits empty. Use one script with sequential calls:

```bash
while true; do
    allocateNodes.py --auto ... -n ${N_TORINO} -q torino s3df ; sleep 120
    allocateNodes.py --auto ... -n ${N_MILANO} -q milano s3df ; sleep 120
    allocateNodes.py --auto ... -n ${N_ROMA}   -q roma   s3df ; sleep 360
done
```
Sequential calls are self-limiting: the later one sees the glideins the earlier
one created. Size `-n` per partition to what `sinfo` reports idle.

### Rule 3: use `while true`, not a bounded loop

A `for i in {1..500}` loop with ~600 s per iteration **silently expires after
~83 h** — mid-campaign, with no error anywhere. Kill services explicitly
instead.

### Rule 4: skip the GPU partitions

Danish and ISR are CPU-only. `ampere` / `ada` / `hopper` are scarce GPU nodes;
glideins there waste them. Stick to `milano` / `roma` / `torino`.

### Reading the service log

- `"No HTCondor Jobs detected"` — no demand on the local schedd. Either nothing
  is queued yet, or you are on the wrong host.
- `"Number for detected jobs is N … Reducing due to threshold"` — `--auto`
  judges the existing glideins sufficient. Adding partitions will not help;
  check whether slots are actually unclaimed before concluding you need more.
- Check `squeue -u $USER -h -o "%T"` — glideins **PENDING** mean SLURM has not
  granted them. `squeue -o "%r"` gives the reason; `AssocGrpMemLimit` means the
  group memory quota is binding, which more nodes cannot fix (lower
  `requestMemory` would).

## Monitoring

Three independent things, all of which have died in practice:

| what | purpose |
|---|---|
| `RSO_report/cron_report.sh --loop` | HTML dashboard → `~/public_html/BPS/`, every 5 min |
| `cleanup_condor_scratch.sh` | trims oldest condor scratch above 85%, down to 70% |
| a watchdog | per-run progress → log, flags problems |

Start detached and verify they are alive **every time you check progress**:

```bash
setsid nohup bash <script> > <script>.out 2>&1 < /dev/null & disown
```

### Writing a watchdog that scales

Do **not** discover DAGs with `find <payload_root> -name '*.node_status'`. That
works at 4 chunks and silently stops completing by 12 (~270k job subdirectories;
`find` exceeded a 300 s timeout), so the watchdog goes quiet while the run
looks fine. Read each chunk's submit dir from its `nohup_*.out` instead:

```bash
sd=$(grep -oP "Submit dir: \K\S+" "$nohup_log" | tail -1)
ns=$(ls "$sd"/*.node_status 2>/dev/null | head -1)
done=$(grep -c STATUS_DONE "$ns")
state=$(grep -oP 'DagStatus = \K\d+' "$ns" | tail -1)   # 3 = running, 5 = done
```
That is O(chunks), not O(jobs).

Two flags worth encoding, both learned from real incidents:

- **Glidein starvation, checked first:** `idle > 0 && running == 0 && nodes == 0`
  → *"check the node service, do NOT bps restart"*. The naive
  "queue empty but chunks incomplete → bps restart" flag blames the wrong thing.
- **Completion needs an expected chunk count.** Counting only *discovered*
  chunks declares BATCH-COMPLETE while a chunk is still building its graph (no
  `.node_status` yet). Pass the expected count and also check whether any
  `bps submit` is still running.

Note `grep -c` already prints 0 and exits 1, so `|| echo 0` emits a **second**
zero and corrupts the line.

## Failure modes and what they mean

| symptom | cause | fix |
|---|---|---|
| DAGMan running (universe 7, status 2), `pipetask` idle (universe 5, status 1), 0 nodes, dagman.out repeating *"N seconds since last log event / pipetaskInit STATUS_SUBMITTED"* | glidein starvation | restart the node service — **not** `bps restart` |
| `KeyError: 'visit_detector_region'` at the end of a graph build | a visit with partial region records | exclude the visit; run the pre-flight next time |
| completeness shortfall with a **clean DAG, 0 errors** | an exposure with raws but **no visit record** — its group degenerates and the task exits early at INFO level | `butler define-visits`; not a pipeline bug |
| `Job submit failed` / `ProcId -3` | 100k schedd cap | reduce chunks in flight, `bps restart` after workers are up |
| `No proxy ResourcePath available for eups://donut_viz/...` | `$DONUT_VIZ_DIR` empty | source a working AOS setup script |
| jobs fail on `_danish` import mid-run | setup script re-installed danish under live jobs | PYTHONPATH-pinned guard |
| scratch full | condor scratch accumulation | `cleanup_condor_scratch.sh` (fires **above** 85%, so it will not act at exactly 85%) |

## Shell traps that will bite you

- **`pgrep -f PATTERN` and `pkill -f PATTERN` match your own shell**, because
  the invoking command line contains the pattern. This kills your shell
  (exit 144), inflates counts, and — in a `pgrep … || start` guard — silently
  *prevents* the start. Read PIDs in one command, `kill` numeric PIDs in a
  **separate** one, or use
  `ps -eo pid,args | awk '/bash script\.sh/ && !/awk/'`.
- **`condor_q -totals | tail -1` returns blank** — condor emits a trailing empty
  line. Parse with `grep -oP '\d+(?= idle)'` or grep the `Total for <user>` line.
- **`ps` and `condor_q` only see the local host.** A process started on another
  login node looks dead from here. Use `ssh <host> 'ps ...'`.
- **Editing a running bash script can corrupt it** — the interpreter may read
  the next command from a stale byte offset. `bash -n` it, then restart.
- A watchdog logging every 10 min looks dead if you check 9 minutes in.
  Reconcile against its cadence before declaring a failure.
