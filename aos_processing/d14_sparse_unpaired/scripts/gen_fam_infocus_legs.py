#!/usr/bin/env python
"""Identify the in-focus (``acq``) third leg of each FAM intra/extra group.

A FAM triplet is intra-focal + extra-focal (both ``observation_type='cwfs'``,
science sensors defocused -> donuts) plus an in-focus ``acq`` frame taken at
nominal focus.  The ``acq`` leg lands in its own single-exposure group, so it
cannot be joined to its ``cwfs`` pair on ``exposure.group``: across 2025+2026
only 132 of 3,629 FAM groups contain more than one ``observation_type``.
Day and ``science_program`` cuts leak badly in the other direction (BLOCK-T539
has 11,401 ``acq`` exposures but only ~435 anywhere near a ``cwfs`` frame), so
the leg has to be matched on time.

Matching rule (``--mode group``, the default and the defensible one): for each
FAM group, take the *single* nearest ``acq`` exposure in the same
``science_program`` and ``day_obs``, if it falls within ``--tol`` seconds of the
group's timespan.  That yields at most one leg per group and a clean 1:1
group <-> leg mapping, which is what a FAM-vs-CWFS wavefront comparison needs.

``--mode window`` is the looser "any acq within tol of any cwfs exposure" cut,
kept only for comparison -- it has no plateau in tol and can return more legs
than there are groups.

Outputs, into ``--outdir``:

  fam_infocus_legs.ecsv        one row per matched leg (exposure id, day_obs,
                               science_program, group, matched cwfs group, dt)
  fam_infocus_legs_by_day.txt  ``day_obs: id,id,...`` -- RSO-1223 submission
  fam_infocus_exclude_by_day.txt
                               same content, phrased as the per-day
                               ``exposure.id not in (...)`` clause RSO-1224
                               needs on FAM days

Usage:

    python gen_fam_infocus_legs.py                       # defaults, /repo/main
    python gen_fam_infocus_legs.py --tol 180 --report-only
    python gen_fam_infocus_legs.py --mode window --tol 120 --report-only
"""

import argparse
import bisect
import collections
import os

BASE_DIR = "/sdf/group/rubin/shared/scichris"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default="/repo/main", help="butler repo (default /repo/main)")
    p.add_argument("--instrument", default="LSSTCam")
    p.add_argument("--day-min", type=int, default=20250101)
    p.add_argument("--day-max", type=int, default=20261231)
    p.add_argument("--tol", type=float, default=120.0,
                   help="max seconds between the acq frame and the cwfs group (default 120)")
    p.add_argument("--mode", choices=("group", "window"), default="group",
                   help="'group' = nearest acq per FAM group (default); "
                        "'window' = any acq within tol of any cwfs exposure")
    p.add_argument("--outdir", default=os.path.join(BASE_DIR, "RSO-1223_LSSTCam_FAM_infocus_CWFS"))
    p.add_argument("--report-only", action="store_true",
                   help="print the summary and the tol sensitivity scan, write nothing")
    return p.parse_args()


def fetch(args):
    from lsst.daf.butler import Butler
    butler = Butler(args.repo)
    where = (f"instrument='{args.instrument}' "
             f"AND exposure.day_obs >= {args.day_min} AND exposure.day_obs <= {args.day_max} "
             "AND exposure.observation_type IN ('acq','cwfs')")
    recs = list(butler.registry.queryDimensionRecords("exposure", where=where))
    cwfs = [r for r in recs if r.observation_type == "cwfs"]
    acq = [r for r in recs if r.observation_type == "acq"]
    return cwfs, acq


def match_by_group(cwfs, acq, tol):
    """Nearest acq exposure per FAM group, within tol of the group timespan.

    Returns a list of (acq_record, cwfs_group, dt_seconds), one entry per
    matched group, and the set of groups left unmatched.
    """
    # acq frames keyed by (day_obs, science_program), time-sorted
    buckets = collections.defaultdict(list)
    for r in acq:
        buckets[(r.day_obs, r.science_program)].append((r.timespan.begin.unix_tai, r))
    for k in buckets:
        buckets[k].sort(key=lambda t: t[0])

    # collapse the cwfs exposures into groups
    groups = collections.defaultdict(list)
    for r in cwfs:
        groups[r.group].append(r)

    matched, unmatched = [], []
    for grp, members in groups.items():
        day = members[0].day_obs
        prog = members[0].science_program
        t0 = min(m.timespan.begin.unix_tai for m in members)
        t1 = max(m.timespan.end.unix_tai for m in members)
        cand = buckets.get((day, prog))
        if not cand:
            unmatched.append(grp)
            continue
        times = [c[0] for c in cand]
        # distance from the group's timespan, zero if the acq frame sits inside it
        best, best_dt = None, None
        i = bisect.bisect_left(times, t0)
        for j in range(max(0, i - 2), min(len(cand), i + 3)):
            t, rec = cand[j]
            dt = 0.0 if t0 <= t <= t1 else (t0 - t if t < t0 else t - t1)
            if dt <= tol and (best_dt is None or dt < best_dt):
                best, best_dt = rec, dt
        # also probe just past the group end, the usual triplet ordering
        i = bisect.bisect_left(times, t1)
        for j in range(max(0, i - 1), min(len(cand), i + 3)):
            t, rec = cand[j]
            dt = 0.0 if t0 <= t <= t1 else (t0 - t if t < t0 else t - t1)
            if dt <= tol and (best_dt is None or dt < best_dt):
                best, best_dt = rec, dt
        if best is None:
            unmatched.append(grp)
        else:
            matched.append((best, grp, best_dt))
    return matched, unmatched


def match_by_window(cwfs, acq, tol):
    """Any acq exposure within tol of any cwfs exposure on the same day."""
    times = collections.defaultdict(list)
    for r in cwfs:
        times[r.day_obs].append(r.timespan.begin.unix_tai)
    for d in times:
        times[d].sort()
    out = []
    for r in acq:
        ts = times.get(r.day_obs)
        if not ts:
            continue
        t = r.timespan.begin.unix_tai
        i = bisect.bisect_left(ts, t)
        for j in (i - 1, i):
            if 0 <= j < len(ts) and abs(ts[j] - t) <= tol:
                out.append((r, None, abs(ts[j] - t)))
                break
    return out, []


def main():
    args = parse_args()
    cwfs, acq = fetch(args)
    ngroups = len({r.group for r in cwfs})
    print(f"FAM cwfs exposures={len(cwfs)}  groups={ngroups}   acq exposures={len(acq)}")

    if args.report_only:
        print(f"\ntolerance scan (mode={args.mode}):")
        print(f"  {'tol[s]':>7s} {'legs':>7s} {'groups matched':>15s}")
        for tol in (30, 60, 90, 120, 180, 240, 300, 600):
            m, u = (match_by_group if args.mode == "group" else match_by_window)(cwfs, acq, tol)
            print(f"  {tol:7d} {len(m):7d} {ngroups - len(u):15d}")

    matcher = match_by_group if args.mode == "group" else match_by_window
    matched, unmatched = matcher(cwfs, acq, args.tol)
    legs = {m[0].id: m for m in matched}          # dedupe: one acq may serve two groups
    print(f"\nmode={args.mode} tol={args.tol:g}s -> {len(legs)} distinct in-focus legs "
          f"from {len(matched)} group matches; {len(unmatched)} groups unmatched")
    by_day = collections.defaultdict(list)
    for rec, _grp, _dt in legs.values():
        by_day[rec.day_obs].append(rec.id)
    for d in by_day:
        by_day[d].sort()
    print(f"days={len(by_day)}  programs={len({r[0].science_program for r in legs.values()})}  "
          f"max legs on one day={max(len(v) for v in by_day.values()) if by_day else 0}")

    if args.report_only:
        return

    os.makedirs(args.outdir, exist_ok=True)

    from astropy.table import Table
    t = Table(rows=[(rec.id, rec.day_obs, rec.science_program, rec.group, grp, dt)
                    for rec, grp, dt in legs.values()],
              names=("exposure", "day_obs", "science_program", "acq_group",
                     "cwfs_group", "dt_sec"))
    t.sort("exposure")
    p = os.path.join(args.outdir, "fam_infocus_legs.ecsv")
    t.write(p, overwrite=True)
    print(f"wrote {p}  ({len(t)} rows)")

    # Minimal data-id table for `pipetask qgraph --data-id-table`: dimension
    # columns only.  The richer ECSV above carries provenance columns
    # (science_program, cwfs_group, dt_sec) that are not dimensions and would
    # not join.
    dit = Table({"instrument": [args.instrument] * len(t),
                 "exposure": list(t["exposure"])})
    p = os.path.join(args.outdir, "fam_infocus_dataids.ecsv")
    dit.write(p, overwrite=True)
    print(f"wrote {p}  ({len(dit)} rows, data-id-table for qgraph)")

    p = os.path.join(args.outdir, "fam_infocus_legs_by_day.txt")
    with open(p, "w") as fh:
        for d in sorted(by_day):
            fh.write(f"{d}: {','.join(str(i) for i in by_day[d])}\n")
    print(f"wrote {p}")

    p = os.path.join(args.outdir, "fam_infocus_exclude_by_day.txt")
    with open(p, "w") as fh:
        fh.write("# RSO-1224 needs this clause appended on FAM days, to keep the\n"
                 "# in-focus legs that RSO-1223 owns out of the science/non-FAM-acq run.\n")
        for d in sorted(by_day):
            ids = ", ".join(str(i) for i in by_day[d])
            fh.write(f"{d}: and exposure.id not in ({ids})\n")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
