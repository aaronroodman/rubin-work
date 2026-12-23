#!/usr/bin/env python
"""
Generate an HTML status report for BPS submissions.

Parses nohup log files to find submit directories, reads .node_status
files, generates a styled HTML dashboard with progress bars, and
for days with failures, scans job logs for errors and copies them
to the output directory for web access.

Usage:
    python report_node_status.py --workdir /sdf/group/rubin/shared/scichris/RSO-460_LSSTCam_FAM_x1_bin
    python report_node_status.py -w /path/to/workdir -o /path/to/output.html
    python report_node_status.py -w /path/to/workdir --log-pattern nohup_step2
"""

import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
import getpass
_USER = getpass.getuser()  # BPS output collections are u/<operator>/...

# HTCondor DAGMan status enum, as written in the /* "STATUS_*" */ inline
# comments of the .node_status file. The DagStatus field uses this same
# enum. (Confirmed against real files: 3=STATUS_SUBMITTED, 5=STATUS_DONE.)
# The previous mapping here was wrong for every code except 5=DONE — most
# notably 6 was labeled "HELD" when it actually means STATUS_ERROR (failed).
DAG_STATUS = {
    0: ("WAITING", "#a3a3a3"),   # STATUS_NOT_READY
    1: ("READY", "#f59e0b"),     # STATUS_READY
    2: ("PRERUN", "#3b82f6"),    # STATUS_PRERUN
    3: ("RUNNING", "#3b82f6"),   # STATUS_SUBMITTED
    4: ("POSTRUN", "#3b82f6"),   # STATUS_POSTRUN
    5: ("DONE", "#22c55e"),      # STATUS_DONE
    6: ("FAILED", "#ef4444"),    # STATUS_ERROR
    7: ("FUTILE", "#737373"),    # STATUS_FUTILE
}

# Map the STATUS_* name HTCondor writes in the file to (display, color).
# Preferred over the int enum above, since the file states its own label.
STATUS_NAME_DISPLAY = {
    "NOT_READY": ("WAITING", "#a3a3a3"),
    "READY": ("READY", "#f59e0b"),
    "PRERUN": ("PRERUN", "#3b82f6"),
    "SUBMITTED": ("RUNNING", "#3b82f6"),
    "POSTRUN": ("POSTRUN", "#3b82f6"),
    "DONE": ("DONE", "#22c55e"),
    "ERROR": ("FAILED", "#ef4444"),
    "FUTILE": ("FUTILE", "#737373"),
}


# DAG states that mean the submission is still in flight. Used by
# summarize_run() to decide the overall colour shown on the index page.
IN_FLIGHT_STATES = {
    "WAITING", "READY", "PRERUN", "RUNNING", "POSTRUN",
    # Log exists but bps hasn't written a submit dir / .node_status yet —
    # QG generation takes ~10 min, so this is normally "just started".
    "NO_SUBMIT_DIR", "NO_STATUS_FILE",
}

# DAG states that are terminal-but-bad.
ERROR_STATES = {"FAILED", "FUTILE", "EMPTY_GRAPH", "SUBMIT_FAILED"}


def summarize_run(results):
    """Condense per-day results into one overall state for the index page.

    Returns a dict with a 'state' of:
      done    — every day finished and every quantum completed
      errors  — nothing left running, but something failed
      running — at least one day still in flight
      unknown — no usable status found
    A run that is still going *and* has failures reports 'running' with
    has_errors set, so the index can show the colour and a warning glyph.
    """
    if not results:
        return {"state": "unknown", "pct": 0.0, "done": 0, "total": 0,
                "failed": 0, "days": 0, "days_done": 0, "has_errors": False,
                "note": ""}

    total = sum(r["total"] for r in results)
    done = sum(r["done"] for r in results)
    failed = sum(r["failed"] for r in results)
    days_done = sum(1 for r in results if r["status"] == "DONE")
    n_submit_failed = sum(1 for r in results if r["status"] == "SUBMIT_FAILED")
    n_empty = sum(1 for r in results if r["status"] == "EMPTY_GRAPH")

    running = any(r["status"] in IN_FLIGHT_STATES for r in results)
    has_errors = any(
        r["status"] in ERROR_STATES
        or r["errors"]
        or (r["failed"] > 0 and not r.get("transient_failures"))
        for r in results
    )
    all_done = all(r["status"] == "DONE" for r in results) and total > 0 and done == total

    if running:
        state = "running"
    elif has_errors:
        state = "errors"
    elif all_done:
        state = "done"
    else:
        state = "unknown"

    # Short human note for the index page when the plain %/failed counts
    # wouldn't explain the colour (e.g. a run that never got off the ground).
    note = ""
    if n_submit_failed:
        note = f"submit failed ({n_submit_failed})"
    elif n_empty:
        note = f"empty graph ({n_empty})"

    return {
        "state": state,
        "pct": (done / total * 100) if total > 0 else 0.0,
        "done": done, "total": total, "failed": failed,
        "days": len(results), "days_done": days_done,
        "has_errors": has_errors,
        "note": note,
    }


def write_status_sidecar(path, summary):
    """Write a one-line pipe-delimited summary for cron_report.sh to read.

    Format: state|pct|done|total|failed|days|days_done|has_errors|note
    """
    with open(path, "w") as f:
        f.write("|".join([
            summary["state"],
            f"{summary['pct']:.1f}",
            str(summary["done"]), str(summary["total"]), str(summary["failed"]),
            str(summary["days"]), str(summary["days_done"]),
            "1" if summary["has_errors"] else "0",
            summary.get("note", ""),
        ]) + "\n")


def parse_node_status(filepath):
    with open(filepath) as f:
        text = f.read()

    def extract(key):
        match = re.search(rf"{key}\s*=\s*(\d+)", text)
        return int(match.group(1)) if match else None

    ts_match = re.search(r'Timestamp\s*=\s*(\d+)', text)
    timestamp = int(ts_match.group(1)) if ts_match else None

    # The DagStatus line carries its own label as an inline C comment, e.g.
    #   DagStatus = 6; /* "STATUS_ERROR ()" */
    # Trust that string over the numeric enum — it's what HTCondor wrote.
    name_match = re.search(r'DagStatus\s*=\s*\d+;\s*/\*\s*"STATUS_(\w+)', text)
    dag_status_name = name_match.group(1) if name_match else None

    return {
        "DagStatus": extract("DagStatus"),
        "DagStatusName": dag_status_name,
        "NodesTotal": extract("NodesTotal"),
        "NodesDone": extract("NodesDone"),
        "NodesFailed": extract("NodesFailed"),
        "NodesQueued": extract("NodesQueued"),
        "NodesReady": extract("NodesReady"),
        "NodesUnready": extract("NodesUnready"),
        "NodesFutile": extract("NodesFutile"),
        "Timestamp": timestamp,
    }


def extract_submit_dir(nohup_log):
    with open(nohup_log) as f:
        content = f.read()

    # Method 1: "Writing quantum graph to '/path/to/file.qg'"
    match = re.search(r"Writing quantum graph to '([^']+)'", content)
    if match:
        return os.path.dirname(match.group(1))

    # Method 2: "--save-qgraph /path/to/file.qg"
    match = re.search(r"--save-qgraph\s+(\S+\.qg)", content)
    if match:
        return os.path.dirname(match.group(1))

    # Method 3: "Submit dir: /path/to/submit/dir"
    match = re.search(r"Submit dir:\s*(\S+)", content)
    if match:
        return match.group(1)

    return None


def extract_run_id(nohup_log):
    with open(nohup_log) as f:
        lines = [l.strip() for l in f.readlines() if l.strip()]
    for line in reversed(lines):
        match = re.search(r"Run Id:\s*(\S+)", line)
        if match:
            return match.group(1)
    return None


def check_empty_graph(nohup_log):
    with open(nohup_log) as f:
        return "QuantumGraph contains no quanta" in f.read()


def check_submit_failed(nohup_log):
    """True if `bps submit` itself died before creating a submit dir.

    A malformed YAML or a butler/QG error aborts submission with a Python
    traceback, so no submit dir or .node_status ever appears. Without this
    such a run looks indistinguishable from one that has only just started,
    and would be reported as "running" forever.
    """
    with open(nohup_log) as f:
        content = f.read()
    if "Traceback (most recent call last)" not in content:
        return False
    # A traceback in the tail means nothing recovered after it.
    tail = content[-4000:]
    return "Traceback (most recent call last)" in tail


def extract_day_obs(logfile):
    # Multi-day chunk labels (<first>_<last>, from submit_fam.py --multiday or
    # split_bps_yaml.py) must be kept whole so bps_step1_<label>.yaml resolves.
    match = re.search(r"(\d{8}_\d{8}|\d{8})", os.path.basename(logfile))
    if match:
        return match.group(1)
    # Single-submission "all days" runs carry no date in the filename:
    # nohup_step1b2_all.out / nohup_step2_all.out (submit_cwfs.py) and
    # nohup_step2_all_days.out (submit_fam.py --step2-only --all-days).
    if re.search(r"_all(?:_days)?(?:\.|$)", os.path.basename(logfile)):
        return "all"
    return "unknown"


def extract_per_day_collection(workdir, day_obs, log_pattern):
    """Extract the butler repo and run collection for a specific day_obs.

    Returns (repo, collection) tuple. Collection is the parent CHAINED
    collection (not the timestamped run), so it covers all restarts.
    """
    repo = None
    collection = None

    # Try BPS yaml first
    yaml_file = os.path.join(workdir, f"bps_{log_pattern.replace('nohup_', '')}_{day_obs}.yaml")
    if not os.path.exists(yaml_file):
        # Try step1/step2 patterns. day_obs "all" covers both the bps_*_all.yaml
        # (submit_cwfs.py) and bps_step2_all_days.yaml (submit_fam.py) spellings.
        day_tags = [day_obs, "all_days"] if str(day_obs) == "all" else [day_obs]
        for step in ["step1", "step2", "blitz"]:
            for tag in day_tags:
                candidate = os.path.join(workdir, f"bps_{step}_{tag}.yaml")
                if os.path.exists(candidate):
                    yaml_file = candidate
                    break
            if os.path.exists(yaml_file):
                break

    if os.path.exists(yaml_file):
        try:
            with open(yaml_file) as f:
                for line in f:
                    if "butlerConfig" in line and repo is None:
                        match = re.search(r'butlerConfig:\s*"?/repo/(\w+)"?', line)
                        if match:
                            repo = match.group(1)
                    if "payloadName" in line and collection is None:
                        match = re.search(r'payloadName:\s*"?([^"]+)"?', line)
                        if match:
                            payload = match.group(1).strip()
                            # payloadName is like "aos_fam_.../20260423"
                            # The parent collection is "u/scichris/<payload>"
                            collection = f"u/{_USER}/{payload}"
        except Exception:
            pass

    # Fallback: extract from nohup log
    if collection is None or repo is None:
        log_file = os.path.join(workdir, f"{log_pattern}_{day_obs}.out")
        if os.path.exists(log_file):
            try:
                with open(log_file) as f:
                    content = f.read()
                if repo is None:
                    match = re.search(r"--butler-config\s+/repo/(\w+)", content)
                    if match:
                        repo = match.group(1)
                if collection is None:
                    # Get the -o (output chained) collection
                    match = re.search(r"\s-o\s+(u/" + _USER + r"/[^\s]+)", content)
                    if match:
                        collection = match.group(1)
            except Exception:
                pass

    return repo or "embargo", collection


def extract_expected_quanta(workdir, day_obs, log_pattern):
    """Parse nohup log to get expected quanta per task from the QG summary.

    Returns dict like {'isr': 10206, 'calcZernikesTask': 10206, ...}
    """
    log_file = os.path.join(workdir, f"{log_pattern}_{day_obs}.out")
    if not os.path.exists(log_file):
        return {}

    expected = {}
    try:
        with open(log_file) as f:
            for line in f:
                # Match lines like " 10206                   calcZernikesTask"
                # or " 10206  isr" — search anywhere in line to handle
                # BPS log prefixes
                match = re.search(r'\b(\d+)\s+(\w+(?:Task)?)\s*$', line.rstrip())
                if match:
                    task = match.group(2)
                    count = int(match.group(1))
                    # Skip header/junk words
                    if task in ("Quanta", "Tasks", "total"):
                        continue
                    # Only keep plausible task names
                    if count > 0 and len(task) > 2:
                        expected[task] = count
    except Exception:
        pass

    return expected


_butler_cache = {}


def check_butler_outputs(repo, collection, day_obs, dataset_types=None):
    """Query butler for dataset counts in a collection.

    Parameters
    ----------
    repo : str
        Butler repo name (e.g. 'main', 'embargo')
    collection : str
        Butler collection to query
    day_obs : int or str
        Day of observation
    dataset_types : list of str, optional
        Dataset types to check. Defaults to common AOS outputs.

    Returns
    -------
    dict
        {dataset_type: count} for each dataset type found (skips types not in collection)
    """
    if dataset_types is None:
        dataset_types = ["post_isr_image", "donutTable",
            "donutStampsExtra", "donutStampsIntra",
            "donutStampsScienceSensor",
            "zernikes",
            # Monolithic blitz pipeline outputs: DonutBlitzMonolithTask emits
            # one donutBlitzResults per visit, FormatBlitzTask the two
            # aggregate tables. None of the step1 types above are produced.
            "donutBlitzResults",
            "aggregateAOSVisitTableRaw", "aggregateAOSVisitTableAvg",
        ]

    # Lazy import — only when --check-butler is used
    try:
        from lsst.daf import butler as dafButler
    except ImportError:
        return {}

    # Cache butler objects per repo
    if repo not in _butler_cache:
        try:
            _butler_cache[repo] = dafButler.Butler(f"/repo/{repo}")
        except Exception as e:
            print(f"  Warning: Could not open butler /repo/{repo}: {e}")
            return {}

    butler = _butler_cache[repo]

    # "all"-day runs (single submission over the whole input collection) have no
    # day_obs to filter on — count everything in the collection instead.
    query_kwargs = {"where": "instrument='LSSTCam'"}
    if str(day_obs) != "all":
        query_kwargs["day_obs"] = int(day_obs)

    counts = {}
    for dt in dataset_types:
        try:
            refs = list(butler.registry.queryDatasets(
                dt,
                collections=[collection],
                **query_kwargs
            ))
            if len(refs) > 0:
                counts[dt] = len(refs)
        except Exception:
            # Dataset type doesn't exist in this collection — skip silently
            pass

    return counts


def extract_collection_info(workdir, log_pattern):
    """Extract the payload collection and butler repo from BPS yaml or nohup logs.

    Returns (collection, repo) tuple.
    """
    collection = None
    repo = None

    # Try BPS yaml files first. bps_blitz_*.yaml is the monolithic blitz
    # pipeline (submit_cwfs.py --blitz-only), which has no step1/step2 split.
    yaml_files = sorted(glob.glob(os.path.join(workdir, "bps_step*.yaml")))
    if not yaml_files:
        yaml_files = sorted(glob.glob(os.path.join(workdir, "bps_blitz_*.yaml")))
    for yf in yaml_files[:1]:
        try:
            with open(yf) as f:
                for line in f:
                    if "payloadName" in line and collection is None:
                        match = re.search(r'payloadName:\s*"?([^"]+)"?', line)
                        if match:
                            payload = match.group(1).strip()
                            parts = payload.rsplit("/", 1)
                            if parts[0]:
                                collection = f"u/{_USER}/{parts[0]}"
                    if "butlerConfig" in line and repo is None:
                        match = re.search(r'butlerConfig:\s*"?/repo/(\w+)"?', line)
                        if match:
                            repo = match.group(1)
        except Exception:
            pass

    # Fallback: extract from nohup log
    if collection is None or repo is None:
        logs = sorted(glob.glob(os.path.join(workdir, f"{log_pattern}_*.out")))
        for log in logs[:1]:
            try:
                with open(log) as f:
                    content = f.read()
                if collection is None:
                    match = re.search(r"--output-run\s+(u/" + _USER + r"/[^\s]+)", content)
                    if match:
                        coll = match.group(1)
                        parts = coll.rsplit("/", 2)
                        if len(parts) >= 2:
                            collection = parts[0]
                if repo is None:
                    match = re.search(r"--butler-config\s+/repo/(\w+)", content)
                    if match:
                        repo = match.group(1)
            except Exception:
                pass

    return collection, repo or "embargo"


def format_day_obs(day_obs):
    if len(day_obs) == 8:
        return f"{day_obs[:4]}-{day_obs[4:6]}-{day_obs[6:]}"
    return day_obs


# ── Error analysis ──────────────────────────────────────────────────


def extract_error_info(filepath):
    """Extract error type and last lines from a .out file."""
    try:
        with open(filepath) as f:
            lines = f.readlines()
    except Exception:
        return None

    text = "".join(lines)

    has_error = False
    for pattern in ["Exception", "Traceback", "exit code"]:
        if pattern in text:
            has_error = True
            break

    if not has_error:
        return None

    # Find the last exception/error line
    error_line = None
    traceback_start = None
    for i, line in enumerate(lines):
        if "Traceback" in line:
            traceback_start = i
        if re.search(r"(Error|Exception):", line) and not line.strip().startswith("File"):
            error_line = i

    # Extract error type
    error_type = "Unknown error"
    if error_line is not None:
        match = re.search(r"(\w+(?:Error|Exception)):\s*(.*)", lines[error_line])
        if match:
            error_type = match.group(1)
            error_msg = match.group(2).strip()
            if len(error_msg) > 100:
                error_msg = error_msg[:100] + "..."
            error_type = f"{error_type}: {error_msg}"
        else:
            error_type = lines[error_line].strip()[:120]

    # Extract last few lines for preview
    if error_line is not None:
        start = max(0, error_line - 3)
        preview = "".join(lines[start:error_line + 1]).strip()
    else:
        preview = "".join(lines[-5:]).strip()

    # Extract task name from path
    parts = filepath.split(os.sep)
    task_name = "unknown"
    for i, p in enumerate(parts):
        if p == "jobs" and i + 1 < len(parts):
            task_name = parts[i + 1]
            break

    return {
        "task": task_name,
        "error_type": error_type,
        "preview": preview,
        "filepath": filepath,
        "filename": os.path.basename(filepath),
    }


def find_errors_for_day(submit_dir, max_errors=50):
    """Find all errors in a submit directory, return grouped by task+type."""
    jobs_dir = os.path.join(submit_dir, "jobs")
    if not os.path.isdir(jobs_dir):
        return {}

    # Use grep to quickly find files with errors — much faster than Python
    try:
        result = subprocess.run(
            ["grep", "-rl", "--include=*.out", "-E",
             "Exception|Traceback|exit code", jobs_dir],
            capture_output=True, text=True, timeout=60,
        )
        out_files = [f.strip() for f in result.stdout.strip().split("\n") if f.strip()]
    except Exception:
        # Fallback to Python scan if grep fails
        out_files = []
        for root, dirs, files in os.walk(jobs_dir):
            for f in files:
                if f.endswith(".out"):
                    filepath = os.path.join(root, f)
                    try:
                        with open(filepath) as fh:
                            fh.seek(0, 2)
                            size = fh.tell()
                            fh.seek(max(0, size - 2048))
                            tail = fh.read()
                        if "Exception" in tail or "Traceback" in tail or "exit code" in tail:
                            out_files.append(filepath)
                    except Exception:
                        pass
            if len(out_files) > max_errors:
                break

    if not out_files:
        return {}

    # Only process up to max_errors files
    out_files = out_files[:max_errors]

    errors_by_task = defaultdict(lambda: defaultdict(list))
    for filepath in out_files:
        info = extract_error_info(filepath)
        if info is not None:
            errors_by_task[info["task"]][info["error_type"]].append(info)

    return errors_by_task


def copy_error_logs(errors_by_task, output_dir, day_obs, title_slug):
    """Copy error log files to the output directory and return web-relative paths."""
    logs_dir = os.path.join(output_dir, "error_logs", title_slug, day_obs)
    os.makedirs(logs_dir, exist_ok=True)

    copied = []
    for task, error_types in errors_by_task.items():
        for error_type, examples in error_types.items():
            for i, ex in enumerate(examples[:3]):  # copy up to 3 per error type
                src = ex["filepath"]
                # Create a readable filename
                safe_task = task.replace("/", "_")
                dst_name = f"{safe_task}_{i}_{ex['filename']}"
                dst = os.path.join(logs_dir, dst_name)
                try:
                    shutil.copy2(src, dst)
                    os.chmod(dst, 0o777)
                    # Store relative path from output_dir
                    rel_path = os.path.join("error_logs", title_slug, day_obs, dst_name)
                    copied.append({
                        "task": task,
                        "error_type": error_type,
                        "rel_path": rel_path,
                        "filename": dst_name,
                        "src": src,
                    })
                except Exception:
                    pass

    return copied


# ── Status collection ──────────────────────────────────────────────


def collect_status(workdir, log_pattern, skip=0):
    pattern = os.path.join(workdir, f"{log_pattern}_*.out")
    # A `bps restart` reuses the original submit dir (whose .node_status the
    # original log already points at), so its nohup_<step>_<label>_restart<n>.out
    # would only add a duplicate NO_SUBMIT_DIR row.
    logs = sorted(l for l in glob.glob(pattern)
                  if not re.search(r"_restart\d+\.out$", l))

    if not logs:
        return []

    if skip:
        logs = logs[skip:]

    results = []
    for log in logs:
        day_obs = extract_day_obs(log)
        run_id = extract_run_id(log)

        if check_empty_graph(log):
            results.append({
                "day_obs": day_obs, "status": "EMPTY_GRAPH",
                "status_color": "#ef4444", "run_id": run_id,
                "total": 0, "done": 0, "failed": 0,
                "queued": 0, "ready": 0, "unready": 0,
                "pct": 0, "timestamp": None,
                "submit_dir": None, "errors": {},
                "transient_failures": False,
            })
            continue

        submit_dir = extract_submit_dir(log)
        if submit_dir is None:
            # Distinguish "bps submit crashed" from "just started, QG still building"
            failed_submit = check_submit_failed(log)
            results.append({
                "day_obs": day_obs,
                "status": "SUBMIT_FAILED" if failed_submit else "NO_SUBMIT_DIR",
                "status_color": "#ef4444" if failed_submit else "#a3a3a3",
                "run_id": run_id,
                "total": 0, "done": 0, "failed": 0,
                "queued": 0, "ready": 0, "unready": 0,
                "pct": 0, "timestamp": None,
                "submit_dir": None, "errors": {},
                "transient_failures": False,
            })
            continue

        status_files = glob.glob(os.path.join(submit_dir, "*.node_status"))
        if not status_files:
            results.append({
                "day_obs": day_obs, "status": "NO_STATUS_FILE",
                "status_color": "#a3a3a3", "run_id": run_id,
                "total": 0, "done": 0, "failed": 0,
                "queued": 0, "ready": 0, "unready": 0,
                "pct": 0, "timestamp": None,
                "submit_dir": submit_dir, "errors": {},
                "transient_failures": False,
            })
            continue

        info = parse_node_status(status_files[0])
        dag_code = info["DagStatus"]
        # Prefer the STATUS_* name written in the file; fall back to the enum.
        if info.get("DagStatusName") in STATUS_NAME_DISPLAY:
            dag_label, dag_color = STATUS_NAME_DISPLAY[info["DagStatusName"]]
        else:
            dag_label, dag_color = DAG_STATUS.get(dag_code, (f"UNKNOWN({dag_code})", "#737373"))

        total = info["NodesTotal"] or 0
        done = info["NodesDone"] or 0
        failed = info["NodesFailed"] or 0
        pct = (done / total * 100) if total > 0 else 0

        # Find errors if there are failures
        errors = {}
        transient_failures = False
        queued = info["NodesQueued"] or 0
        ready = info["NodesReady"] or 0
        unready = info["NodesUnready"] or 0
        remaining = queued + ready + unready

        if failed > 0 and submit_dir:
            # Only skip scan if every single node succeeded.
            # done == total means all quanta completed — failures were transient retries.
            # done < total means some quanta permanently failed — must scan.
            if done == total and total > 0:
                transient_failures = True
                print(f"  Skip scan: {day_obs} done={done}==total={total}, {failed} failures were transient")
            elif done > 0 and done / (done + failed) > 0.95 and remaining > 0 and dag_label == "RUNNING":
                # DAG is actively processing, >95% success rate, still has work to do
                transient_failures = True
                print(f"  Skip scan: {day_obs} still running, {done/(done+failed)*100:.0f}% success rate — transient")
            else:
                # Only scan if there are actually stuck/failed quanta
                jobs_dir = os.path.join(submit_dir, "jobs")
                if not os.path.isdir(jobs_dir):
                    print(f"  Warning: {day_obs} has {failed} failures but no jobs/ dir at {submit_dir}")
                    parent = os.path.dirname(submit_dir)
                    alt_jobs = os.path.join(parent, "jobs")
                    if os.path.isdir(alt_jobs):
                        submit_dir = parent
                        print(f"  Found jobs/ at parent: {parent}")
                try:
                    errors = find_errors_for_day(submit_dir)
                    if not errors and failed > 0:
                        transient_failures = True
                        print(f"  Info: {day_obs} has {failed} DAG failures but no pipeline errors — likely transient")
                except Exception as e:
                    print(f"  Warning: Error scanning failed for {day_obs}: {e}")

        results.append({
            "day_obs": day_obs, "status": dag_label,
            "status_color": dag_color, "run_id": run_id,
            "total": total, "done": done, "failed": failed,
            "queued": queued,
            "ready": ready,
            "unready": unready,
            "pct": pct, "timestamp": info["Timestamp"],
            "submit_dir": submit_dir, "errors": errors,
            "transient_failures": transient_failures,
        })

    return results


# ── HTML generation ────────────────────────────────────────────────


def read_file_content(filepath, max_lines=200):
    """Read file content, truncating if too long."""
    try:
        with open(filepath) as f:
            lines = f.readlines()
        if len(lines) > max_lines:
            head = lines[:50]
            tail = lines[-100:]
            content = "".join(head) + f"\n... [{len(lines) - 150} lines omitted] ...\n\n" + "".join(tail)
        else:
            content = "".join(lines)
        return content
    except Exception:
        return "(could not read file)"


def generate_error_html(errors_by_task, copied_logs, day_obs):
    """Generate HTML for error details for one day."""
    if not errors_by_task:
        return ""

    total_errors = sum(
        len(exs) for types in errors_by_task.values() for exs in types.values()
    )

    # Build lookup: (task, error_type) -> list of copied log info with content
    log_content = defaultdict(list)
    for cl in copied_logs:
        log_content[(cl["task"], cl["error_type"])].append(cl)

    html = f"""
    <tr class="error-row">
      <td colspan="10">
        <details>
          <summary class="error-summary">
            {total_errors} error(s) found &mdash; click to expand
          </summary>
          <div class="error-details">
    """

    for task in sorted(errors_by_task.keys()):
        error_types = errors_by_task[task]
        task_total = sum(len(v) for v in error_types.values())
        html += f'<div class="error-task">{task} ({task_total})</div>\n'

        for error_type in sorted(error_types.keys()):
            examples = error_types[error_type]
            html += f'<div class="error-type">[{len(examples)}x] {error_type}</div>\n'

            # Show full content of copied logs in scrollable boxes
            logs = log_content.get((task, error_type), [])
            for cl in logs:
                content = read_file_content(cl["src"])
                content_escaped = (content
                                   .replace("&", "&amp;")
                                   .replace("<", "&lt;")
                                   .replace(">", "&gt;"))
                html += f"""<details class="log-file-details">
  <summary class="log-file-summary">{cl["filename"]}<span class="log-path">{cl["src"]}</span></summary>
  <pre class="error-log-content">{content_escaped}</pre>
</details>
"""

    html += """
          </div>
        </details>
      </td>
    </tr>
    """
    return html


def generate_html(results, title, workdir, generation_time, output_dir, collection=None, repo=None):
    total_quanta = sum(r["total"] for r in results)
    total_done = sum(r["done"] for r in results)
    total_failed = sum(r["failed"] for r in results)
    total_pct = (total_done / total_quanta * 100) if total_quanta > 0 else 0
    n_done = sum(1 for r in results if r["status"] == "DONE")
    n_running = sum(1 for r in results if r["status"] == "RUNNING")
    # Days whose DAG ended in an error state (STATUS_ERROR). Previously
    # mislabeled "HELD"; count the FAILED status the parser now emits.
    n_held = sum(1 for r in results if r["status"] == "FAILED")

    gen_ts = generation_time.strftime("%Y-%m-%d %H:%M:%S")
    gen_epoch = int(generation_time.timestamp())

    # Slug for error log subdirectory
    title_slug = title.lower().replace(" ", "_").replace("/", "_")

    rows_html = ""
    for r in results:
        day_fmt = format_day_obs(r["day_obs"])
        pct_str = f"{r['pct']:.1f}"
        done_pct = (r["done"] / r["total"] * 100) if r["total"] > 0 else 0
        failed_pct = (r["failed"] / r["total"] * 100) if r["total"] > 0 else 0
        queued_pct = (r["queued"] / r["total"] * 100) if r["total"] > 0 else 0
        ready_pct = (r["ready"] / r["total"] * 100) if r["total"] > 0 else 0

        status_badge = (
            f'<span class="badge" style="background:{r["status_color"]}20;'
            f'color:{r["status_color"]};border:1px solid {r["status_color"]}40">'
            f'{r["status"]}</span>'
        )

        if r["timestamp"]:
            last_update = datetime.fromtimestamp(r["timestamp"]).strftime("%H:%M:%S")
        else:
            last_update = "\u2014"

        # Failed count — make it a link if there are errors
        if r["failed"] > 0 and r["errors"]:
            fail_cell = f'<td class="num fail-count">{r["failed"]:,} \u26a0</td>'
        elif r["failed"] > 0 and r.get("transient_failures"):
            fail_cell = f'<td class="num" style="color:#f59e0b">{r["failed"]:,} \u21bb</td>'
        else:
            fail_cell = f'<td class="num fail-count">{r["failed"]:,}</td>'

        rows_html += f"""
        <tr>
            <td class="day-obs">{day_fmt}</td>
            <td>{status_badge}</td>
            <td>
                <div class="progress-container">
                    <div class="progress-bar">
                        <div class="progress-done" style="width:{done_pct}%"></div>
                        <div class="progress-failed" style="width:{failed_pct}%"></div>
                        <div class="progress-queued" style="width:{queued_pct}%"></div>
                        <div class="progress-ready" style="width:{ready_pct}%"></div>
                    </div>
                    <span class="progress-label">{pct_str}%</span>
                </div>
            </td>
            <td class="num">{r['done']:,}</td>
            <td class="num">{r['total']:,}</td>
            {fail_cell}
            <td class="num">{r['queued']:,}</td>
            <td class="num">{r['ready']:,}</td>
            <td class="num">{r['unready']:,}</td>
            <td class="last-update">{last_update}</td>
        </tr>
"""
        # Add error details row if there are pipeline errors
        if r["failed"] > 0 and r["errors"]:
            copied = copy_error_logs(
                r["errors"], output_dir, r["day_obs"], title_slug
            )
            rows_html += generate_error_html(r["errors"], copied, r["day_obs"])
        # Show note for transient HTCondor failures
        elif r["failed"] > 0 and r.get("transient_failures"):
            rows_html += f"""
    <tr class="error-row">
      <td colspan="10">
        <div style="padding:0.4rem 1rem;font-family:'JetBrains Mono',monospace;font-size:0.7rem;color:#f59e0b">
          \u21bb {r["failed"]} HTCondor job failure(s) &mdash; no pipeline errors found. Likely transient (eviction/timeout/OOM), retried successfully.
        </div>
      </td>
    </tr>
"""
        # Show butler output counts if available
        if r.get("butler_counts"):
            counts = r["butler_counts"]
            expected = r.get("expected_quanta", {})
            butler_coll = r.get("butler_collection", "")
            butler_repo = r.get("butler_repo", "")

            # Butler dataset counts
            butler_cells = []
            for dt, ct in counts.items():
                if ct < 0:
                    continue
                color = "#22c55e" if ct > 0 else "#ef4444"
                butler_cells.append(f'<span style="color:{color}">{dt}={ct}</span>')

            # QG expected quanta per task
            qg_cells = []
            for task, ct in expected.items():
                qg_cells.append(f'{task}={ct}')

            if butler_cells:
                rows_html += f"""
    <tr class="error-row">
      <td colspan="10">
        <div style="padding:0.3rem 1rem;font-family:'JetBrains Mono',monospace;font-size:0.65rem;color:#6b7280">
          <span style="color:#6366f1">&#9656;</span>
          /repo/{butler_repo} &rarr;
          {' &nbsp;&bull;&nbsp; '.join(butler_cells)}
"""
            if qg_cells:
                rows_html += f"""
          <br>
          <span style="color:#6366f1">&#9656;</span>
          QG expected: {' &nbsp;&bull;&nbsp; '.join(qg_cells)}
"""
            if butler_cells:
                rows_html += """
        </div>
      </td>
    </tr>
"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<meta http-equiv="refresh" content="300">
<title>{title} \u2014 BPS Status</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=DM+Sans:wght@400;500;600;700&display=swap');
  :root {{
    --bg: #0c0e14; --card: #151821; --border: #1e2230;
    --text: #c8cdd8; --text-dim: #6b7280; --text-bright: #e8ecf4;
    --accent: #6366f1; --green: #22c55e; --red: #ef4444;
    --amber: #f59e0b; --blue: #3b82f6; --cyan: #06b6d4;
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ background: var(--bg); color: var(--text); font-family: 'DM Sans', sans-serif; padding: 2rem; min-height: 100vh; }}
  .header {{ margin-bottom: 2.5rem; }}
  .header h1 {{ font-family: 'JetBrains Mono', monospace; font-size: 1.5rem; font-weight: 700; color: var(--text-bright); letter-spacing: -0.02em; margin-bottom: 0.5rem; }}
  .header h1 span {{ color: var(--accent); }}
  .meta-row {{ display: flex; gap: 2rem; align-items: center; flex-wrap: wrap; }}
  .meta-item {{ font-size: 0.8rem; color: var(--text-dim); font-family: 'JetBrains Mono', monospace; }}
  .meta-item strong {{ color: var(--text); }}
  .timer {{ color: var(--cyan); font-weight: 600; }}
  .workdir {{ font-size: 0.7rem; color: var(--text-dim); font-family: 'JetBrains Mono', monospace; margin-top: 0.4rem; word-break: break-all; }}
  .summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 1rem; margin-bottom: 2rem; }}
  .stat-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 1rem 1.2rem; }}
  .stat-card .label {{ font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-dim); margin-bottom: 0.4rem; }}
  .stat-card .value {{ font-family: 'JetBrains Mono', monospace; font-size: 1.6rem; font-weight: 700; color: var(--text-bright); }}
  .stat-card .value.green {{ color: var(--green); }}
  .stat-card .value.blue {{ color: var(--blue); }}
  .stat-card .value.red {{ color: var(--red); }}
  .stat-card .value.amber {{ color: var(--amber); }}
  .overall-progress {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 1.2rem; margin-bottom: 2rem; }}
  .overall-progress .label {{ font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--text-dim); margin-bottom: 0.6rem; display: flex; justify-content: space-between; }}
  .overall-bar {{ height: 20px; background: var(--bg); border-radius: 10px; overflow: hidden; }}
  .overall-bar .fill {{ height: 100%; background: linear-gradient(90deg, var(--accent), var(--cyan)); border-radius: 10px; transition: width 0.5s ease; }}
  .table-wrap {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
  thead th {{ text-align: left; padding: 0.8rem 1rem; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-dim); border-bottom: 1px solid var(--border); white-space: nowrap; font-weight: 600; }}
  tbody tr {{ border-bottom: 1px solid var(--border); transition: background 0.15s; }}
  tbody tr:hover {{ background: #1a1e2a; }}
  tbody tr:last-child {{ border-bottom: none; }}
  td {{ padding: 0.7rem 1rem; white-space: nowrap; }}
  .day-obs {{ font-family: 'JetBrains Mono', monospace; font-weight: 600; color: var(--text-bright); }}
  .num {{ font-family: 'JetBrains Mono', monospace; text-align: right; color: var(--text); }}
  .fail-count {{ color: var(--red); }}
  .last-update {{ font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; color: var(--text-dim); }}
  .badge {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 4px; font-size: 0.7rem; font-weight: 600; font-family: 'JetBrains Mono', monospace; letter-spacing: 0.04em; }}
  .progress-container {{ display: flex; align-items: center; gap: 0.6rem; min-width: 180px; }}
  .progress-bar {{ flex: 1; height: 8px; background: var(--bg); border-radius: 4px; overflow: hidden; display: flex; }}
  .progress-done {{ background: var(--green); height: 100%; }}
  .progress-failed {{ background: var(--red); height: 100%; }}
  .progress-queued {{ background: var(--blue); height: 100%; opacity: 0.5; }}
  .progress-ready {{ background: var(--amber); height: 100%; opacity: 0.4; }}
  .progress-label {{ font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; color: var(--text-dim); min-width: 3.5em; text-align: right; }}
  .legend {{ display: flex; gap: 1.2rem; margin-top: 1rem; padding: 0.8rem 1rem; font-size: 0.7rem; color: var(--text-dim); flex-wrap: wrap; }}
  .legend-item {{ display: flex; align-items: center; gap: 0.4rem; }}
  .legend-dot {{ width: 8px; height: 8px; border-radius: 2px; }}
  .back-link {{ display: inline-block; margin-bottom: 1.5rem; font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: var(--accent); text-decoration: none; }}
  .back-link:hover {{ text-decoration: underline; }}
  .footer {{ margin-top: 1.5rem; font-size: 0.7rem; color: var(--text-dim); font-family: 'JetBrains Mono', monospace; }}

  /* Error details */
  .error-row td {{ padding: 0; }}
  .error-summary {{
    font-family: 'JetBrains Mono', monospace; font-size: 0.75rem;
    color: var(--red); cursor: pointer; padding: 0.5rem 1rem;
  }}
  .error-summary:hover {{ color: var(--text-bright); }}
  .error-details {{
    padding: 0.5rem 1.5rem 1rem 1.5rem;
    border-top: 1px solid var(--border);
  }}
  .error-task {{
    font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;
    font-weight: 600; color: var(--text-bright);
    margin-top: 0.8rem; margin-bottom: 0.3rem;
    padding-bottom: 0.2rem; border-bottom: 1px solid var(--border);
  }}
  .error-type {{
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem;
    color: var(--amber); margin: 0.4rem 0 0.2rem 0.5rem;
  }}
  .log-file-details {{
    margin: 0.3rem 0 0.3rem 1rem;
  }}
  .log-file-summary {{
    font-family: 'JetBrains Mono', monospace; font-size: 0.7rem;
    color: var(--cyan); cursor: pointer;
    padding: 0.2rem 0;
  }}
  .log-file-summary:hover {{ color: var(--text-bright); }}
  .log-file-summary .log-path {{
    display: block; font-size: 0.6rem; color: var(--text-dim);
    margin-top: 0.1rem; word-break: break-all;
  }}
  .error-log-content {{
    font-family: 'JetBrains Mono', monospace; font-size: 0.65rem;
    color: var(--text); background: var(--bg);
    padding: 0.8rem; margin: 0.3rem 0;
    border-radius: 4px; border: 1px solid var(--border);
    max-height: 400px; overflow-y: auto; overflow-x: auto;
    white-space: pre; tab-size: 4;
    line-height: 1.4;
  }}
</style>
</head>
<body>
<a href="index.html" class="back-link">&larr; All reports</a>
<div class="header">
  <h1><span>&#9654;</span> {title}</h1>
  <div class="meta-row">
    <div class="meta-item">Generated <strong>{gen_ts}</strong></div>
    <div class="meta-item">Age: <span class="timer" id="timer">0s</span></div>
    <div class="meta-item">Auto-refresh: 5 min</div>
  </div>
  <div class="workdir">{workdir}</div>
  {f'<div class="workdir" style="color:#6366f1">&#9656; /repo/{repo} &rarr; {collection}</div>' if collection else ''}
</div>
<div class="summary">
  <div class="stat-card"><div class="label">Total Quanta</div><div class="value">{total_quanta:,}</div></div>
  <div class="stat-card"><div class="label">Completed</div><div class="value green">{total_done:,}</div></div>
  <div class="stat-card"><div class="label">Failed</div><div class="value red">{total_failed:,}</div></div>
  <div class="stat-card"><div class="label">Days Done</div><div class="value green">{n_done}</div></div>
  <div class="stat-card"><div class="label">Days Running</div><div class="value blue">{n_running}</div></div>
  <div class="stat-card"><div class="label">Days Failed</div><div class="value red">{n_held}</div></div>
</div>
<div class="overall-progress">
  <div class="label"><span>Overall Progress</span><span>{total_pct:.1f}% \u2014 {total_done:,} / {total_quanta:,}</span></div>
  <div class="overall-bar"><div class="fill" style="width:{total_pct}%"></div></div>
</div>
<div class="table-wrap">
  <table>
    <thead><tr>
      <th>Day Obs</th><th>Status</th><th>Progress</th><th>Done</th><th>Total</th>
      <th>Failed</th><th>Queued</th><th>Ready</th><th>Unready</th><th>Updated</th>
    </tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
  <div class="legend">
    <div class="legend-item"><div class="legend-dot" style="background:var(--green)"></div> Done</div>
    <div class="legend-item"><div class="legend-dot" style="background:var(--red)"></div> Failed</div>
    <div class="legend-item"><div class="legend-dot" style="background:var(--blue);opacity:0.5"></div> Queued</div>
    <div class="legend-item"><div class="legend-dot" style="background:var(--amber);opacity:0.4"></div> Ready</div>
  </div>
</div>
<div class="footer">report_node_status.py</div>
<script>
  const genTime = {gen_epoch};
  const timerEl = document.getElementById('timer');
  function updateTimer() {{
    const elapsed = Math.floor(Date.now() / 1000) - genTime;
    const h = Math.floor(elapsed / 3600);
    const m = Math.floor((elapsed % 3600) / 60);
    const s = elapsed % 60;
    let parts = [];
    if (h > 0) parts.push(h + 'h');
    if (m > 0 || h > 0) parts.push(m + 'm');
    parts.push(s + 's');
    timerEl.textContent = parts.join(' ');
  }}
  updateTimer();
  setInterval(updateTimer, 1000);
</script>
</body>
</html>"""
    return html


def main():
    parser = argparse.ArgumentParser(description="Generate HTML status report for BPS jobs")
    parser.add_argument("--workdir", "-w", required=True, help="Processing directory containing nohup log files")
    parser.add_argument("--log-pattern", default="nohup_step1", help="Glob pattern prefix for log files (default: nohup_step1)")
    parser.add_argument("--skip", type=int, default=0, metavar="N", help="Skip the first N files (sorted by name)")
    parser.add_argument("--output", "-o", default=None, help="Output HTML file path. Defaults to <dirname>.html in workdir.")
    parser.add_argument("--title", default=None, help="Report title. Defaults to workdir directory name.")
    parser.add_argument("--check-butler", action="store_true",
                        help="Query butler for actual dataset counts per day (slower but more accurate)")
    args = parser.parse_args()

    workdir = os.path.abspath(args.workdir)
    if not os.path.isdir(workdir):
        print(f"Error: {workdir} is not a directory")
        sys.exit(1)

    results = collect_status(workdir, args.log_pattern, args.skip)
    if not results:
        print(f"No files matching '{args.log_pattern}_*.out' in {workdir}")
        sys.exit(1)

    # Optionally check butler for actual outputs
    if args.check_butler:
        print("  Checking butler outputs...")
        for r in results:
            day_obs = r["day_obs"]
            repo, coll = extract_per_day_collection(workdir, day_obs, args.log_pattern)
            if r["status"] == "DONE" and r["done"] == r["total"] and r["total"] > 0:

                if coll is None:
                    r["butler_counts"] = {}
                    r["butler_collection"] = None
                    r["butler_repo"] = repo
                    
                else:
                    r["butler_repo"] = repo
                    r["butler_collection"] = coll

                expected = extract_expected_quanta(workdir, day_obs, args.log_pattern)
                r["expected_quanta"] = expected

                counts = check_butler_outputs(repo, coll, day_obs)
                r["butler_counts"] = counts

                # Summarize
                count_strs = [f"{dt}={ct}" for dt, ct in counts.items()]
                print(f"    {day_obs}: {', '.join(count_strs) if count_strs else 'no datasets found'}")

                continue    
    else:
        for r in results:
            r["butler_counts"] = {}
            r["butler_collection"] = None
            r["butler_repo"] = None
            r["expected_quanta"] = {}

    title = args.title or os.path.basename(workdir)
    output_path = args.output or os.path.join(workdir, f"{title}.html")
    output_dir = os.path.dirname(output_path) or "."

    generation_time = datetime.now()
    collection, repo = extract_collection_info(workdir, args.log_pattern)
    html = generate_html(results, title, workdir, generation_time, output_dir, collection=collection, repo=repo)

    os.makedirs(output_dir, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(html)

    # Sidecar summary so the index page can colour-code this entry without
    # re-parsing the HTML.
    summary = summarize_run(results)
    write_status_sidecar(output_path + ".status", summary)
    print(f"  overall: {summary['state']} ({summary['pct']:.1f}%)")

    n_errors = sum(
        sum(len(exs) for types in r["errors"].values() for exs in types.values())
        for r in results if r["errors"]
    )

    print(f"Report written to {output_path}")
    print(f"  {len(results)} days, {sum(r['done'] for r in results):,}/{sum(r['total'] for r in results):,} quanta done")
    if n_errors:
        print(f"  {n_errors} error(s) found, logs copied to {output_dir}/error_logs/")


if __name__ == "__main__":
    main()

