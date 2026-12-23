#!/bin/bash
# Glidein service for the 20261126-20261221 run: torino only, at most 40 glideins of
# 16 cores (80 corner quanta at once), 24 h each. Run on the host that runs
# `bps submit`; stop it when the run is done.
#
# Usage: scripts/run_in_env.sh bash scripts/service_new_nights.sh > service.out 2>&1

source /sdf/group/rubin/sw/tag/w_2026_48/loadLSST.bash
setup -t w_2026_48 lsst_distrib
setup -t w_2026_48 lsst_sitcom

while true
do
    allocateNodes.py --auto --account rubin:developers -n 40 -m 1-00:00:00 -q torino -g 240 s3df
    sleep 300
done
