#!/bin/bash
#
# Cron wrapper for report_node_status.py
# Copied from /sdf/group/rubin/shared/scichris/RSO_report/ (Chris Suberlak), 2026-12-23;
# lives in rubin-work aos_processing/dashboard/
# alongside report_node_status.py and report_list.txt
#
# Run in a loop:
#   nohup bash cron_report.sh --loop > cron_report.out 2>&1 &
#
# report_list.txt format (one entry per line):
#   dirname|log_pattern|title
# e.g.:
#   RSO-514_LSSTCam_FAM_x1_bin|nohup_step1|RSO-514 FAM x1 bin paired step1
#   RSO-514_LSSTCam_FAM_x1_bin|nohup_step2|RSO-514 FAM x1 bin paired step2
#
# Lines starting with # are ignored.

# ── Config ──────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPORT_SCRIPT="$SCRIPT_DIR/report_node_status.py"
REPORT_LIST="$SCRIPT_DIR/report_list.txt"
OUTPUT_DIR="$HOME/public_html/BPS"     # https://s3df.slac.stanford.edu/people/$USER/BPS/index.html
BASE_DIR="/sdf/group/rubin/u/roodman/LSST/aos_processing"   # report_list.txt dirnames are relative to this
CHECK_BUTLER="${CHECK_BUTLER:-1}"  # Set to 1 to enable butler output checking
LOOP_INTERVAL="${LOOP_INTERVAL:-300}"   # seconds between automatic regenerations
POLL_INTERVAL="${POLL_INTERVAL:-15}"    # how often --loop checks for a manual trigger
REFRESH_TRIGGER="$SCRIPT_DIR/.refresh"  # touch this to force an immediate rerun
umask 022
# ────────────────────────────────────────────────────────────────────

mkdir -p "$OUTPUT_DIR"
chmod 755 "$HOME/public_html" "$OUTPUT_DIR"

slugify() {
    # Turn a title into a flat filename: spaces -> underscores, lowercase.
    # Path separators MUST be squashed too — a title like "RSO-919 CWFS 5/22-7/13"
    # would otherwise make the report a nested path (BPS/rso-919_cwfs_5/22-7/13...),
    # which breaks the relative "index.html" back-link inside the report.
    # Keep in sync with title_slug in report_node_status.py.
    echo "$1" | tr '/' '_' | tr ' ' '_' | tr '[:upper:]' '[:lower:]'
}

read_jobs() {
    # Read jobs from report_list.txt, skipping comments and blank lines
    JOBS=()
    if [ ! -f "$REPORT_LIST" ]; then
        echo "Warning: $REPORT_LIST not found. No reports to generate."
        return
    fi
    while IFS= read -r line; do
        # Skip comments and blank lines
        line=$(echo "$line" | sed 's/^[[:space:]]*//' | sed 's/[[:space:]]*$//')
        [[ -z "$line" ]] && continue
        [[ "$line" == \#* ]] && continue
        JOBS+=("$line")
    done < "$REPORT_LIST"
}

generate_reports() {
    read_jobs

    if [ ${#JOBS[@]} -eq 0 ]; then
        echo "No jobs found in $REPORT_LIST"
        return
    fi

    # Two entries whose titles slugify the same would overwrite each other's
    # HTML, silently showing one workdir's status under both names.
    declare -A SEEN_SLUGS=()

    for job in "${JOBS[@]}"; do
        IFS='|' read -r dirname log_pattern title <<< "$job"

        workdir="$BASE_DIR/$dirname"
        log_pattern="${log_pattern:-nohup_step1}"
        title="${title:-$dirname}"

        filename=$(slugify "$title")

        if [ -n "${SEEN_SLUGS[$filename]:-}" ]; then
            echo "Warning: duplicate report title '$title'"
            echo "         '$dirname' collides with '${SEEN_SLUGS[$filename]}' -> ${filename}.html; skipping."
            echo "         Give these entries distinct titles in report_list.txt."
            continue
        fi
        SEEN_SLUGS[$filename]="$dirname"

        if [ -d "$workdir" ]; then
            butler_flag=""
            if [ "$CHECK_BUTLER" = "1" ]; then
                butler_flag="--check-butler"
            fi
            python "$REPORT_SCRIPT" \
                --workdir "$workdir" \
                --log-pattern "$log_pattern" \
                --output "$OUTPUT_DIR/${filename}.html" \
                --title "$title" \
                $butler_flag
            chmod 644 "$OUTPUT_DIR/${filename}.html"
            [ -f "$OUTPUT_DIR/${filename}.html.status" ] && chmod 644 "$OUTPUT_DIR/${filename}.html.status"
        else
            echo "Warning: $workdir does not exist, skipping"
        fi
    done

    # Generate index page
    generate_index
}

generate_index() {
    local now
    now=$(date "+%Y-%m-%d %H:%M:%S")
    local epoch
    epoch=$(date +%s)

    cat > "$OUTPUT_DIR/index.html" << INDEXEOF
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="refresh" content="300">
<title>BPS Processing Dashboard</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=DM+Sans:wght@400;500;600&display=swap');
  :root { --bg: #0c0e14; --card: #151821; --border: #1e2230; --text: #c8cdd8; --text-dim: #6b7280; --text-bright: #e8ecf4;
          --accent: #6366f1; --cyan: #06b6d4; --green: #22c55e; --orange: #f59e0b; --blue: #3b82f6; --red: #ef4444; }
  * { margin: 0; padding: 0; box-sizing: border-box; }
  body { background: var(--bg); color: var(--text); font-family: 'DM Sans', sans-serif; padding: 2rem; }
  h1 { font-family: 'JetBrains Mono', monospace; font-size: 1.5rem; color: var(--text-bright); margin-bottom: 0.5rem; }
  h1 span { color: var(--accent); }
  .meta { font-size: 0.8rem; color: var(--text-dim); font-family: 'JetBrains Mono', monospace; margin-bottom: 1.5rem; }
  .timer { color: var(--cyan); font-weight: 600; }
  .reports { display: flex; flex-direction: column; gap: 0.8rem; max-width: 700px; }
  a.report-link { display: block; background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 1rem 1.2rem;
      color: var(--text-bright); text-decoration: none; font-family: 'JetBrains Mono', monospace; font-size: 0.9rem;
      border-left: 3px solid var(--text-dim);
      transition: border-color 0.2s, background 0.2s; }
  a.report-link:hover { border-color: var(--accent); background: #1a1e2a; }
  a.report-link .subtitle { font-size: 0.7rem; color: var(--text-dim); margin-top: 0.3rem; font-weight: 400; }
  a.report-link .title-row { display: flex; align-items: baseline; gap: 0.6rem; justify-content: space-between; }
  a.report-link .pct { font-size: 0.75rem; color: var(--text-dim); font-weight: 400; flex-shrink: 0; }
  /* Progress-derived colouring: green = all done, orange = errors, blue = running */
  a.s-done       { border-left-color: var(--green); }
  a.s-done .name { color: var(--green); }
  a.s-errors       { border-left-color: var(--orange); }
  a.s-errors .name { color: var(--orange); }
  a.s-running       { border-left-color: var(--blue); }
  a.s-running .name { color: var(--blue); }
  a.s-unknown       { border-left-color: var(--text-dim); }
  a.s-unknown .name { color: var(--text-dim); }
  a.report-link:hover.s-done    { border-left-color: var(--green); }
  a.report-link:hover.s-errors  { border-left-color: var(--orange); }
  a.report-link:hover.s-running { border-left-color: var(--blue); }
  .warn { color: var(--orange); }
  button.reload { font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; cursor: pointer;
      background: var(--card); color: var(--text-bright); border: 1px solid var(--border);
      border-radius: 6px; padding: 0.3rem 0.7rem; transition: border-color 0.2s, color 0.2s; }
  button.reload:hover { border-color: var(--accent); color: var(--accent); }
  button.reload:disabled { opacity: 0.6; cursor: default; border-color: var(--border); color: var(--text-dim); }
  .hint { font-size: 0.7rem; color: var(--text-dim); font-family: 'JetBrains Mono', monospace;
      margin-top: 0.6rem; line-height: 1.5; }
  .hint code { color: var(--cyan); }
  .legend { display: flex; gap: 1.2rem; margin: 1.2rem 0 0; padding: 0; font-size: 0.7rem;
      color: var(--text-dim); font-family: 'JetBrains Mono', monospace; flex-wrap: wrap; }
  .legend-item { display: flex; align-items: center; gap: 0.4rem; }
  .legend-dot { width: 8px; height: 8px; border-radius: 2px; }
  .footer { font-size: 0.7rem; color: var(--text-dim); margin-top: 1.5rem; font-family: 'JetBrains Mono', monospace; }
</style>
</head>
<body>
<h1><span>&#9654;</span> BPS Processing Dashboard</h1>
<div class="meta">
  Generated <strong>$now</strong> &mdash;
  Age: <span class="timer" id="timer">0s</span> &mdash;
  Auto-refresh: 5 min
  &nbsp;<button class="reload" id="reload" onclick="hardReload()">&#10227; Reload</button>
</div>
<div class="hint">
  Reload re-fetches this page bypassing the browser cache. It shows the latest
  data <em>already written</em> by the report loop &mdash; it cannot itself rerun
  the scan (this host serves static files only).<br>
  To force a fresh scan (e.g. after a <code>bps restart</code>), run over ssh:
  <code>bash $SCRIPT_DIR/refresh_now.sh</code>
</div>
<div class="reports">
INDEXEOF

    # Sort JOBS by RSO number descending for index display
    IFS=$'\n' SORTED_JOBS=($(for job in "${JOBS[@]}"; do echo "$job"; done | sort -t'-' -k2 -rn))
    unset IFS

    # Mirror the skip in generate_reports() so a colliding title yields one link
    declare -A LINKED_SLUGS=()

    for job in "${SORTED_JOBS[@]}"; do
        IFS='|' read -r dirname log_pattern title <<< "$job"
        title="${title:-$dirname}"
        filename=$(slugify "$title")

        [ -n "${LINKED_SLUGS[$filename]:-}" ] && continue
        LINKED_SLUGS[$filename]=1

        if [ -f "$OUTPUT_DIR/${filename}.html" ]; then
            # Read the sidecar written by report_node_status.py:
            #   state|pct|done|total|failed|days|days_done|has_errors|note
            state="unknown"; pct=""; done_n=""; total_n=""; failed_n=""
            days_n=""; days_done_n=""; has_errors="0"; note=""
            statusfile="$OUTPUT_DIR/${filename}.html.status"
            if [ -f "$statusfile" ]; then
                IFS='|' read -r state pct done_n total_n failed_n days_n days_done_n has_errors note \
                    < "$statusfile"
                # Only the four known states map to CSS classes below.
                case "$state" in
                    done|errors|running) ;;
                    *) state="unknown" ;;
                esac
            fi

            # Right-aligned progress readout; flag failures on a still-running job
            detail=""
            case "$state" in
                done)    detail="100% &mdash; ${days_n} days" ;;
                errors)  if [ -n "$note" ]; then
                             detail="$note"
                         else
                             detail="${pct}% &mdash; ${failed_n} failed"
                         fi ;;
                running) detail="${pct}% &mdash; ${days_done_n}/${days_n} days"
                         [ "$has_errors" = "1" ] && detail="$detail <span class=\"warn\">&#9888;</span>" ;;
                *)       detail="&mdash;" ;;
            esac

            cat >> "$OUTPUT_DIR/index.html" << LINKEOF
  <a class="report-link s-${state}" href="${filename}.html">
    <div class="title-row"><span class="name">$title</span><span class="pct">$detail</span></div>
    <div class="subtitle">$dirname &mdash; $log_pattern</div>
  </a>
LINKEOF
        fi
    done

    cat >> "$OUTPUT_DIR/index.html" << FOOTEREOF
</div>
<div class="legend">
  <div class="legend-item"><div class="legend-dot" style="background:var(--green)"></div> All finished</div>
  <div class="legend-item"><div class="legend-dot" style="background:var(--orange)"></div> Errors</div>
  <div class="legend-item"><div class="legend-dot" style="background:var(--blue)"></div> Running</div>
  <div class="legend-item"><div class="legend-dot" style="background:var(--text-dim)"></div> Unknown</div>
</div>
<div class="footer">cron_report.sh &mdash; $SCRIPT_DIR &mdash; reading from report_list.txt</div>
<script>
  const genTime = $epoch;
  const timerEl = document.getElementById('timer');
  function updateTimer() {
    const elapsed = Math.floor(Date.now() / 1000) - genTime;
    const h = Math.floor(elapsed / 3600);
    const m = Math.floor((elapsed % 3600) / 60);
    const s = elapsed % 60;
    let parts = [];
    if (h > 0) parts.push(h + 'h');
    if (m > 0 || h > 0) parts.push(m + 'm');
    parts.push(s + 's');
    timerEl.textContent = parts.join(' ');
  }
  updateTimer();
  setInterval(updateTimer, 1000);

  // Cache-busting reload: the meta-refresh and a plain F5 can both be served
  // from cache, which is how a "stale" dashboard usually happens. A unique
  // query string guarantees a trip back to the server.
  function hardReload() {
    const btn = document.getElementById('reload');
    btn.disabled = true;
    btn.textContent = '⟳ Reloading…';
    const url = window.location.pathname + '?t=' + Math.floor(Date.now() / 1000);
    window.location.replace(url);
  }
</script>
</body>
</html>
FOOTEREOF
    chmod 644 "$OUTPUT_DIR/index.html"
}

# If --loop flag, run continuously every 5 minutes
if [ "$1" = "--loop" ]; then
    echo "Starting report loop (every ${LOOP_INTERVAL}s, trigger: $REFRESH_TRIGGER)..."
    while true; do
        echo "$(date): Generating reports..."
        bash "$0"  # calls itself without --loop, re-reads the file each time

        # Sleep in short slices so a manual refresh request doesn't wait out
        # the full interval. `touch .refresh` (see refresh_now.sh) regenerates
        # within POLL_INTERVAL seconds instead of up to LOOP_INTERVAL.
        echo "$(date): Done. Sleeping ${LOOP_INTERVAL}s (checking for refresh trigger)..."
        waited=0
        while [ "$waited" -lt "$LOOP_INTERVAL" ]; do
            if [ -e "$REFRESH_TRIGGER" ]; then
                rm -f "$REFRESH_TRIGGER"
                echo "$(date): Refresh triggered manually after ${waited}s — regenerating now."
                break
            fi
            sleep "$POLL_INTERVAL"
            waited=$((waited + POLL_INTERVAL))
        done
    done
else
    generate_reports
fi
