#!/bin/bash
# Glidein service for the one-night validation: torino only, at most 6 nodes, 12 h each.
# Run on the host that runs `bps submit` (allocateNodes --auto sizes to the local
# schedd's demand). Stop it when the run is done. Full-campaign version, for many
# chunks: service_rso1224_cpu.sh (Chris Suberlak).
#
# Usage: bash service_validation.sh > service_validation.out 2>&1

source /sdf/group/rubin/sw/tag/w_2026_48/loadLSST.bash
setup -t w_2026_48 lsst_distrib
setup -t w_2026_48 lsst_sitcom

while true
do
    allocateNodes.py --auto --account rubin:developers -n 6 -m 0-12:00:00 -q torino -g 240 s3df
    sleep 300
done
