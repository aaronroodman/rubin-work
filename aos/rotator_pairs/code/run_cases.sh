#!/bin/bash
# Run rotator_pairs_bins.py for each (scheme, epoch), one after another.
# CASES overrides the list, e.g. CASES="cam_5_5:v23". Logs go to output/logs_20261209/.
set -u
CODE=$(cd "$(dirname "$0")" && pwd)
LOG="$CODE/../output/logs_20261209"
mkdir -p "$LOG"
for c in ${CASES:-cam_5_5:v23 22_12:v23 cam_5_5:old cam_5_5:all}; do
  s=${c%%:*}; e=${c##*:}
  echo "$(date +%T) start $s $e"
  python "$CODE/rotator_pairs_bins.py" --scheme "$s" --epoch "$e" > "$LOG/${s}_${e}.log" 2>&1
  echo "$(date +%T) done $s $e exit $?"
done
