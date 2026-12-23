#!/bin/bash
# Node service for RSO-1224. Modelled on service_all.sh, with two changes.
#
# 1. SEQUENTIAL calls in ONE script, one per partition -- never several service
#    scripts in parallel. allocateNodes.py --auto sizes itself to the *global*
#    HTCondor demand, so two independent loops each try to cover the whole
#    backlog and together over-request, leaving one partition's requests stuck
#    PENDING while the other fills. Sequential calls are self-limiting: the
#    second call already sees the glideins the first one created.
#
# 2. Per-partition caps sized to what was actually idle (2026-11-27: milano 148,
#    roma 40, torino 53 = 241 non-GPU nodes), with a little headroom left for
#    other users rather than claiming every last node.
#
# GPU partitions (ampere / ada / hopper) are deliberately omitted: Danish is
# CPU-only, so glideins there would burn scarce GPU nodes for nothing.
# service_all.sh includes ampere; that is not wanted here.
#
# Usage: nohup bash service_rso1224_cpu.sh > service_rso1224_cpu.out 2>&1 &

N_MILANO=140
N_ROMA=35
N_TORINO=50

lsstsw_root=/sdf/group/rubin/sw
source ${lsstsw_root}/loadLSST.bash
setup -v lsst_distrib
setup lsst_sitcom

# Order matters: allocateNodes --auto sizes to GLOBAL condor demand, so
# whichever partition is called first absorbs it and later ones get nothing.
# On 2026-12-01 milano was called first, saturated at 139 nodes (6 idle left),
# and torino sat at 49 idle with ZERO of ours while 4,712 jobs queued. Call the
# emptiest partition first. GPU partitions (ampere/ada/hopper) stay out: ISR
# and Danish are CPU-only and those nodes are scarce.
while true
do
    allocateNodes.py --auto --account rubin:developers -n ${N_TORINO} -m 4-00:00:00 -q torino -g 240 s3df
    sleep 120
    allocateNodes.py --auto --account rubin:developers -n ${N_MILANO} -m 4-00:00:00 -q milano -g 240 s3df
    sleep 120
    allocateNodes.py --auto --account rubin:developers -n ${N_ROMA}   -m 4-00:00:00 -q roma   -g 240 s3df
    sleep 360
done
