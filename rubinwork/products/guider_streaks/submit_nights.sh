#!/bin/bash
# Submit a Slurm array that builds one night of guider_streaks per task, from a file of
# day_obs values (one per line). Run from anywhere on an S3DF node with the LSST stack
# set up; the jobs inherit this shell's environment.
# Usage: submit_nights.sh NIGHTS_FILE [extra build_night args...]
# Prints the job id and the log path pattern.
set -euo pipefail
nights_file=$(readlink -f "$1"); shift
repo=$(cd "$(dirname "$0")/../../.." && pwd)
n=$(grep -c . "$nights_file")
logdir="$repo/guider/logs"
mkdir -p "$logdir"
stamp=$(date +%Y%m%d_%H%M%S)
jid=$(sbatch --parsable --partition=milano --account=rubin:developers@milano --qos=normal \
    --array=1-"$n" --cpus-per-task=4 --mem=16G --time=02:00:00 \
    --job-name=guider_streaks \
    --output="$logdir/guider_streaks_${stamp}_%a.out" \
    --wrap "cd '$repo' && night=\$(sed -n \"\${SLURM_ARRAY_TASK_ID}p\" '$nights_file') && \
OMP_NUM_THREADS=1 python -m rubinwork.products.guider_streaks.builders.build_night \
--night \$night --workers 4 $*")
echo "$jid $logdir/guider_streaks_${stamp}_<task>.out"
