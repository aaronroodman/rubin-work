#!/bin/bash
# Multi-chunk watchdog: aggregates DAG progress across every chunk of a staged
# BPS campaign. watchdog_bps.sh handles a single DAG; RSO-1224 is 15
# independent DAGs released in batches, so progress has to be summed.
#
# Detached nohup loop, NOT a Claude subagent (those die with the session).
# Observes and FLAGS only -- no automatic `bps restart`, no releasing held
# jobs. Grep the log for "ATTENTION".
#
# Usage:
#   setsid nohup bash watchdog_bps_multi.sh <label> <workdir> <total> \
#       <expect_chunks> [interval] > watchdog_<label>.out 2>&1 < /dev/null &
#
# Discovery: each chunk's submit dir is read from the "Submit dir:" line of its
# nohup_*.out in <workdir>. It does NOT walk the submit tree.
#
# That is the whole point. The first version globbed
# `find <payload_root> -name '*.node_status'`, which worked at 4 chunks and
# then quietly stopped working: by 12 chunks the tree held ~12 x 18,000 job
# subdirectories and the find failed to complete even at a 300 s timeout, so
# the watchdog blocked for minutes per iteration and eventually logged nothing
# at all. A monitor degrading silently as the run grows is worse than no
# monitor -- it is how ~30 min of glidein starvation went unnoticed on
# 2026-11-30. Reading ~15 small log files is O(chunks), not O(jobs).

LABEL=${1:?label required}
WORKDIR=${2:?workdir required}
TOTAL=${3:?total quanta required}
EXPECT_CHUNKS=${4:?expected chunk count required}
INTERVAL=${5:-600}

LOG=/sdf/group/rubin/shared/scichris/watchdog_${LABEL}.log
SCRATCH_PATH=/sdf/scratch/users/s/scichris/condor_scratch

echo "$(date -Iseconds) multi-watchdog start label=$LABEL total=$TOTAL expect=$EXPECT_CHUNKS workdir=$WORKDIR" >> "$LOG"

while true; do
    ts=$(date -Iseconds)

    idle=$(condor_q -totals 2>/dev/null | grep -oP '\d+(?= idle)' | head -1)
    run=$(condor_q -totals 2>/dev/null | grep -oP '\d+(?= running)' | head -1)
    held=$(condor_q -totals 2>/dev/null | grep -oP '\d+(?= held)' | head -1)
    : "${idle:=0}"; : "${run:=0}"; : "${held:=0}"

    tot_done=0; tot_err=0; n_chunks=0; n_complete=0; n_bld=0; detail=""
    for f in "$WORKDIR"/nohup_*.out; do
        [[ -e "$f" ]] || continue
        chunk=$(basename "$f"); chunk=${chunk#nohup_}; chunk=${chunk%.out}
        sd=$(grep -oP "Submit dir: \K\S+" "$f" 2>/dev/null | tail -1)
        if [[ -z "$sd" ]]; then
            n_bld=$((n_bld + 1)); detail+=" ${chunk}:bld"; continue
        fi
        # Direct ls in the submit dir -- one level, no recursion.
        ns=$(ls "$sd"/*.node_status 2>/dev/null | head -1)
        if [[ -z "$ns" ]]; then
            n_bld=$((n_bld + 1)); detail+=" ${chunk}:nostatus"; continue
        fi
        d=$(grep -c "STATUS_DONE" "$ns" 2>/dev/null); : "${d:=0}"
        e=$(grep -c "STATUS_ERROR" "$ns" 2>/dev/null); : "${e:=0}"
        st=$(grep -oP 'DagStatus = \K\d+' "$ns" 2>/dev/null | tail -1)
        tot_done=$((tot_done + d)); tot_err=$((tot_err + e)); n_chunks=$((n_chunks + 1))
        [[ "$st" == "5" ]] && n_complete=$((n_complete + 1))
        detail+=" ${chunk}:${d}/s${st:-?}"
    done

    nodes=$(squeue -u "$USER" -h 2>/dev/null | wc -l)
    # condor_scratch, not /sdf/scratch: the bare mount reports the shared 910T
    # filesystem; this path resolves to our own 100G quota.
    scratch=$(df "$SCRATCH_PATH" 2>/dev/null | awk 'NR==2 {print $5}')

    echo "$ts condor[idle=$idle run=$run held=$held] agg[done=$tot_done/$TOTAL err=$tot_err chunks=$n_chunks complete=$n_complete/$EXPECT_CHUNKS building=$n_bld] slurm=$nodes scratch=$scratch" >> "$LOG"
    echo "$ts   chunks:$detail" >> "$LOG"

    if [[ "$held" -gt 0 ]]; then
        echo "$ts ATTENTION: $held held job(s). Reasons:" >> "$LOG"
        condor_q -held -af HoldReason 2>/dev/null | sort | uniq -c | head -5 >> "$LOG"
    fi
    if [[ "$tot_err" -gt 0 ]]; then
        echo "$ts ATTENTION: $tot_err node(s) in STATUS_ERROR across $n_chunks chunk(s)" >> "$LOG"
    fi

    # Jobs queued, nothing running, no nodes = the node service died. Check
    # this BEFORE blaming a stalled DAG: on 2026-11-30 RSO-1224 batch 3 sat at
    # zero with healthy DAGMan jobs purely because service_rso1224_cpu.sh had
    # expired, and `bps restart` would have been the wrong fix.
    if [[ "$idle" -gt 0 && "$run" -eq 0 && "$nodes" -eq 0 ]]; then
        echo "$ts ATTENTION: $idle job(s) queued, 0 running, 0 slurm nodes -- glidein starvation, NOT a stalled DAG. Check the node service (ps -ef | grep service_) and restart it; do not bps restart." >> "$LOG"
        pgrep -f "service_.*\.sh" >/dev/null 2>&1 \
            || echo "$ts ATTENTION: no service_*.sh process found -- node service is dead" >> "$LOG"
    elif [[ "$idle" -eq 0 && "$run" -eq 0 && "$n_chunks" -gt 0 \
            && "$n_complete" -lt "$n_chunks" && "$n_bld" -eq 0 ]]; then
        echo "$ts ATTENTION: queue empty but only $n_complete/$n_chunks landed chunks at DagStatus=5 -- a chunk may need bps restart (DAGs live on sdfiana031)" >> "$LOG"
    fi

    # Done only when the EXPECTED chunk count is complete and nothing is still
    # building. Counting only discovered chunks produced a false BATCH-COMPLETE
    # on 2026-11-27 while a 5th chunk was mid quantum-graph build.
    if [[ "$n_complete" -ge "$EXPECT_CHUNKS" && "$n_bld" -eq 0 ]]; then
        echo "$ts BATCH-COMPLETE: $n_complete/$EXPECT_CHUNKS chunk(s) done, $tot_done quanta, $tot_err errors." >> "$LOG"
        exit 0
    fi

    sleep "$INTERVAL"
done
