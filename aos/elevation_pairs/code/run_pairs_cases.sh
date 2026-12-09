#!/bin/bash
# Run elevation_pairs_bins.py (proj) for every epoch, one after another, then bounce_compare.py.
# EPOCHS overrides the list, e.g. EPOCHS="v23pre v23post".
# Each epoch writes its own dated run directory; logs go to output/logs_20261209/.
set -u
CODE=$(cd "$(dirname "$0")" && pwd)
LOG="$CODE/../output/logs_20261209"
mkdir -p "$LOG"
for e in ${EPOCHS:-old v23 v23pre v23post all}; do
  echo "$(date +%T) start $e"
  python "$CODE/elevation_pairs_bins.py" --epoch "$e" --lut-term proj > "$LOG/${e}_proj.log" 2>&1
  echo "$(date +%T) done $e exit $?"
done
python "$CODE/bounce_compare.py" > "$LOG/bounce_compare.log" 2>&1
echo "$(date +%T) bounce_compare exit $?"
