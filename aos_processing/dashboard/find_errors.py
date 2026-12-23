#!/usr/bin/env python
"""
Find and summarize errors from BPS job output logs.

Scans .out files in the submit directory for a given day_obs,
groups errors by task and error type, and prints examples.

Usage:
    python find_errors.py --day 20260423
    python find_errors.py --day 20260423 --submit-dir /path/to/submit/dir
    python find_errors.py --day 20260423 --full     # show full tracebacks
    python find_errors.py --day 20260423 --limit 3  # show 3 examples per error type
    python find_errors.py --day 20260423 --log-pattern nohup_step1
"""

import argparse
import glob
import os
import re
import sys
from collections import defaultdict


def find_submit_dir_from_logs(log_pattern, day_obs):
    """Find submit dir from nohup log for a given day_obs."""
    pattern = f"{log_pattern}_{day_obs}.out"
    logs = glob.glob(pattern)
    if not logs:
        # Try with wildcard
        pattern = f"{log_pattern}_*{day_obs}*.out"
        logs = glob.glob(pattern)
    if not logs:
        return None

    with open(logs[0]) as f:
        for line in f:
            match = re.search(r"Writing quantum graph to '([^']+)'", line)
            if match:
                return os.path.dirname(match.group(1))
    return None


def extract_error_info(filepath):
    """Extract error type and last N lines from a .out file."""
    try:
        with open(filepath) as f:
            lines = f.readlines()
    except Exception:
        return None

    text = "".join(lines)

    # Check for common error patterns
    has_error = False
    for pattern in ["Exception", "Traceback", "exit code", "Error:"]:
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

    # Extract error type (last line matching XxxError: or XxxException:)
    error_type = "Unknown error"
    if error_line is not None:
        match = re.search(r"(\w+(?:Error|Exception)):\s*(.*)", lines[error_line])
        if match:
            error_type = match.group(1)
            error_msg = match.group(2).strip()
            # Truncate long messages
            if len(error_msg) > 120:
                error_msg = error_msg[:120] + "..."
            error_type = f"{error_type}: {error_msg}"
        else:
            error_type = lines[error_line].strip()[:150]

    # Extract traceback (last 15 lines before error)
    if error_line is not None:
        start = max(0, (traceback_start or error_line) - 2)
        traceback = "".join(lines[start:error_line + 1])
    else:
        traceback = "".join(lines[-15:])

    # Extract task name from path
    # Path is like: .../jobs/calcZernikesTask/quantum_xxx.out
    parts = filepath.split(os.sep)
    task_name = "unknown"
    for i, p in enumerate(parts):
        if p == "jobs" and i + 1 < len(parts):
            task_name = parts[i + 1]
            break

    return {
        "task": task_name,
        "error_type": error_type,
        "traceback": traceback.strip(),
        "filepath": filepath,
    }


def find_errors(submit_dir, limit=2, show_full=False):
    """Find all errors in a submit directory."""
    jobs_dir = os.path.join(submit_dir, "jobs")
    if not os.path.isdir(jobs_dir):
        print(f"No jobs directory found at {jobs_dir}")
        return

    # Find all .out files with errors
    # Use find for speed instead of Python glob
    out_files = []
    for root, dirs, files in os.walk(jobs_dir):
        for f in files:
            if f.endswith(".out"):
                out_files.append(os.path.join(root, f))

    print(f"Scanning {len(out_files)} output files...")

    # Group errors by task and error type
    errors_by_task = defaultdict(lambda: defaultdict(list))
    error_count = 0

    for filepath in out_files:
        info = extract_error_info(filepath)
        if info is not None:
            error_count += 1
            errors_by_task[info["task"]][info["error_type"]].append(info)

    if error_count == 0:
        print("No errors found!")
        return

    print(f"\nFound {error_count} errors across {len(errors_by_task)} task(s)\n")
    print("=" * 80)

    for task in sorted(errors_by_task.keys()):
        error_types = errors_by_task[task]
        total_task_errors = sum(len(v) for v in error_types.values())
        print(f"\n{'─' * 80}")
        print(f"  TASK: {task}  ({total_task_errors} failures)")
        print(f"{'─' * 80}")

        for error_type in sorted(error_types.keys()):
            examples = error_types[error_type]
            print(f"\n  [{len(examples)}x] {error_type}")

            shown = min(limit, len(examples))
            for i in range(shown):
                ex = examples[i]
                print(f"\n    Example {i + 1}:")
                print(f"      {ex['filepath']}")
                if show_full:
                    for line in ex["traceback"].split("\n"):
                        print(f"      {line}")
                else:
                    # Show just last 5 lines of traceback
                    tb_lines = ex["traceback"].split("\n")
                    for line in tb_lines[-5:]:
                        print(f"      {line}")

            if len(examples) > shown:
                print(f"\n    ... and {len(examples) - shown} more")

    print(f"\n{'=' * 80}")
    print(f"Summary: {error_count} total errors")
    for task in sorted(errors_by_task.keys()):
        total = sum(len(v) for v in errors_by_task[task].values())
        print(f"  {task}: {total}")

    # Print all error file paths for easy access
    print(f"\nAll error files:")
    for task in sorted(errors_by_task.keys()):
        for error_type in sorted(errors_by_task[task].keys()):
            for ex in errors_by_task[task][error_type]:
                print(f"  {ex['filepath']}")


def main():
    parser = argparse.ArgumentParser(description="Find and summarize BPS job errors")
    parser.add_argument("--day", required=True, help="day_obs to inspect (e.g. 20260423)")
    parser.add_argument("--submit-dir", default=None,
                        help="Submit directory path. If not given, extracted from nohup logs.")
    parser.add_argument("--log-pattern", default="nohup_step1",
                        help="Nohup log pattern to find submit dir (default: nohup_step1)")
    parser.add_argument("--limit", type=int, default=2,
                        help="Number of example tracebacks per error type (default: 2)")
    parser.add_argument("--full", action="store_true",
                        help="Show full tracebacks instead of last 5 lines")
    args = parser.parse_args()

    if args.submit_dir:
        submit_dir = args.submit_dir
    else:
        submit_dir = find_submit_dir_from_logs(args.log_pattern, args.day)
        if submit_dir is None:
            print(f"Could not find submit dir for day {args.day}")
            print(f"Searched for {args.log_pattern}_*{args.day}*.out in {os.getcwd()}")
            print("Use --submit-dir to specify manually")
            sys.exit(1)

    print(f"Day: {args.day}")
    print(f"Submit dir: {submit_dir}")

    find_errors(submit_dir, limit=args.limit, show_full=args.full)


if __name__ == "__main__":
    main()
