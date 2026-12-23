#!/bin/bash
# cleanup_condor_scratch.sh
# Runs in background, monitors scratch space, deletes oldest dirs when full.
#
# Usage: nohup bash cleanup_condor_scratch.sh > cleanup_scratch.out 2>&1 &

SCRATCH_DIR="/sdf/scratch/users/s/scichris/condor_scratch"
CHECK_INTERVAL=300  # seconds between checks
MAX_USAGE_PCT=85    # trigger cleanup above this %
TARGET_USAGE_PCT=70 # clean until below this %

echo "$(date): Starting condor scratch cleanup monitor"
echo "  Dir: $SCRATCH_DIR"
echo "  Trigger: ${MAX_USAGE_PCT}%, Target: ${TARGET_USAGE_PCT}%"
echo "  Check interval: ${CHECK_INTERVAL}s"

while true; do
    # Get usage percentage for the filesystem containing SCRATCH_DIR
    usage=$(df "$SCRATCH_DIR" 2>/dev/null | awk 'NR==2 {gsub(/%/,""); print $5}')

    if [ -z "$usage" ]; then
        echo "$(date): WARNING - could not determine disk usage"
        sleep $CHECK_INTERVAL
        continue
    fi

    if [ "$usage" -gt "$MAX_USAGE_PCT" ]; then
        echo "$(date): Usage at ${usage}% (above ${MAX_USAGE_PCT}%), cleaning up..."

        # Get all subdirectories sorted by modification time (oldest first)
        dirs=$(find "$SCRATCH_DIR" -mindepth 1 -maxdepth 2 -type d -printf '%T@ %p\n' 2>/dev/null | sort -n | awk '{print $2}')

        for d in $dirs; do
            # Re-check usage
            usage=$(df "$SCRATCH_DIR" 2>/dev/null | awk 'NR==2 {gsub(/%/,""); print $5}')
            if [ "$usage" -le "$TARGET_USAGE_PCT" ]; then
                echo "$(date): Usage now at ${usage}%, done cleaning."
                break
            fi

            # Get size before deleting
            dir_size=$(du -sh "$d" 2>/dev/null | awk '{print $1}')
            echo "$(date): Removing $d ($dir_size)"
            rm -rf "$d"
        done

        usage=$(df "$SCRATCH_DIR" 2>/dev/null | awk 'NR==2 {gsub(/%/,""); print $5}')
        echo "$(date): Cleanup complete, usage now at ${usage}%"
    fi

    sleep $CHECK_INTERVAL
done
