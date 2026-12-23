#!/bin/bash
#
# Ask the running `cron_report.sh --loop` to regenerate the dashboard now
# instead of waiting out the rest of its 5-minute cycle.
#
#   bash RSO_report/refresh_now.sh
#
# The loop polls for this trigger file every POLL_INTERVAL (15s) while it
# sleeps, so a regeneration starts within a few seconds and the reports are
# rewritten a minute or two later depending on how many butler queries run.
#
# The web dashboard is served from a static-file-only host (CGI is not
# executed there), so the browser Reload button cannot do this itself — it
# only re-fetches whatever the loop last wrote. Run this over ssh to force
# fresh data, e.g. after a `bps restart`.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REFRESH_TRIGGER="$SCRIPT_DIR/.refresh"

if ! pgrep -f "cron_report.sh --loop" > /dev/null; then
    echo "Warning: no 'cron_report.sh --loop' process is running."
    echo "         Nothing will consume the trigger. Start the loop with:"
    echo "           nohup bash $SCRIPT_DIR/cron_report.sh --loop > $SCRIPT_DIR/cron_report.out 2>&1 &"
    echo "         (or run 'bash $SCRIPT_DIR/cron_report.sh' once, synchronously)"
    exit 1
fi

touch "$REFRESH_TRIGGER"
chmod 666 "$REFRESH_TRIGGER" 2>/dev/null
echo "Refresh requested — the loop will regenerate within ~15s."
echo "Follow along with:  tail -f $SCRIPT_DIR/cron_report.out"
