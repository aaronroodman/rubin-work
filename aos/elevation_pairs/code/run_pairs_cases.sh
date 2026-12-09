#!/bin/bash
# Run elevation_pairs_bins.py for every epoch and LUT term, one after another.
# CASES overrides the list, e.g. CASES="v23pre:raw v23pre:proj".
# Each case writes its own dated run directory; logs go to output/logs_20261208/.
set -u
CODE=$(cd "$(dirname "$0")" && pwd)
LOG="$CODE/../output/logs_20261208"
mkdir -p "$LOG"
for c in ${CASES:-v23:raw old:raw all:raw old:proj all:proj v23:proj}; do
  e=${c%%:*}; t=${c##*:}
  echo "$(date +%T) start $e $t"
  python "$CODE/elevation_pairs_bins.py" --epoch "$e" --lut-term "$t" > "$LOG/${e}_${t}.log" 2>&1
  echo "$(date +%T) done $e $t exit $?"
done
