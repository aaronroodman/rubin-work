#!/usr/bin/env python
"""Pre-flight check for a BPS submit YAML: find (visit, detector) data IDs
matched by payload.dataQuery that have raws but no visit_detector_region
dimension record.

Why: the quantum-graph builder tolerates a missing visit_detector_region
record when it first expands data IDs, but then trips over it later in
QuantumGraphSkeleton.attach_dimension_records with

    KeyError: 'visit_detector_region'

For a 43k-visit CWFS graph that KeyError arrives ~11 hours into the build
(after all the per-quantum lookupFunction registry calls), so it is worth
the ~30 s to check up front.  Missing records are a registry-content issue
(ask in #data-curation); the workaround is to exclude the visit(s) from the
dataQuery, and this script prints the clause to do that.

Usage:
    source ~/link_to_scichris/WORK/aos_packages/setup_aos_*.sh
    python check_dimension_records.py RSO-936_CWFS_danish_binned_blended/bps_step1_all.yaml
    python check_dimension_records.py --repo /repo/main --query "instrument='LSSTCam' and ..."
"""
import argparse
import collections
import sys
import time

import yaml
from lsst.daf.butler import Butler


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bps_yaml", nargs="?", help="BPS submit YAML; payload.dataQuery / butlerConfig / inCollection are read from it")
    p.add_argument("--repo", help="Butler repo (overrides payload.butlerConfig)")
    p.add_argument("--query", help="Data query (overrides payload.dataQuery)")
    p.add_argument("--raw-collection", default="LSSTCam/raw/all", help="Collection to search for raws (default: LSSTCam/raw/all)")
    p.add_argument("--chunk", type=int, default=2000, help="Visits per visit_detector_region query (default 2000)")
    return p.parse_args()


def main():
    args = parse_args()
    repo, query = args.repo, args.query
    if args.bps_yaml:
        with open(args.bps_yaml) as f:
            cfg = yaml.safe_load(f)
        payload = cfg.get("payload", {})
        repo = repo or payload.get("butlerConfig")
        query = query or payload.get("dataQuery")
    if not repo or not query:
        sys.exit("Need a bps yaml with payload.butlerConfig/dataQuery, or --repo and --query")

    print(f"repo : {repo}")
    print(f"query: {query[:160]}{'...' if len(query) > 160 else ''}")
    t0 = time.time()
    butler = Butler(repo)

    # (visit, detector) pairs that will become quanta: raws matched by the query.
    with butler.query() as q:
        q = q.join_dataset_search("raw", [args.raw_collection]).where(query)
        rows = list(q.data_ids(["visit", "detector"]))
    pairs = {(r["visit"], r["detector"]) for r in rows}
    visits = sorted({v for v, _ in pairs})
    detectors = sorted({d for _, d in pairs})
    print(f"matched {len(pairs)} (visit, detector) raws over {len(visits)} visits and {len(detectors)} detectors "
          f"[{time.time() - t0:.0f}s]")
    if not pairs:
        sys.exit("query matched nothing")

    # visit_detector_region records for those visits, restricted to those detectors.
    have = set()
    det_list = ",".join(map(str, detectors))
    for i in range(0, len(visits), args.chunk):
        chunk = visits[i:i + args.chunk]
        where = f"instrument='LSSTCam' and visit in ({','.join(map(str, chunk))}) and detector in ({det_list})"
        with butler.query() as q:
            have.update((r.visit, r.detector) for r in q.where(where).dimension_records("visit_detector_region"))
    print(f"found {len(have)} visit_detector_region records [{time.time() - t0:.0f}s]")

    missing = sorted(pairs - have)
    if not missing:
        print("\nOK: every (visit, detector) in the query has a visit_detector_region record.")
        return 0

    by_visit = collections.defaultdict(list)
    for v, d in missing:
        by_visit[v].append(d)
    with butler.query() as q:
        recs = {r.id: r for r in q.where(f"instrument='LSSTCam' and visit in ({','.join(map(str, by_visit))})").dimension_records("visit")}

    print(f"\nPROBLEM: {len(missing)} (visit, detector) pairs on {len(by_visit)} visit(s) lack visit_detector_region:")
    for v in sorted(by_visit):
        r = recs.get(v)
        extra = f"day_obs={r.day_obs} program={r.science_program} reason={r.observation_reason}" if r else ""
        print(f"  visit {v}: detectors {by_visit[v]}  {extra}")
    print("\nThese would kill the quantum graph build with KeyError: 'visit_detector_region'.")
    print("Report to #data-curation, and meanwhile append this to the dataQuery to skip them:")
    print(f"\n    and visit not in ({', '.join(map(str, sorted(by_visit)))})\n")
    return 1


if __name__ == "__main__":
    sys.exit(main())
