#!/usr/bin/env python
"""Split a single-DAG bps_step1_all.yaml into N balanced multi-day chunks.

Why: a quantum graph over ~43k CWFS visits takes ~11 h to build (stock ts_wep)
and holds one Postgres connection open the whole time, so any registry blip
kills it (RSO-936/938, 2026-09-14). N chunks build N times faster in parallel
and a failure only costs one chunk.

What it does:
  * reads payload.dataQuery / butlerConfig from the input yaml and pulls the
    ``exposure.day_obs in (...)`` list out of it
  * counts visits per day with one cheap butler query (raws on one WAVEFRONT
    detector, same selection as the dataQuery), then packs days in
    chronological order into N groups of roughly equal visit count
  * writes bps_step1_<first>_<last>.yaml per group, identical to the input
    except for the day list and ``payloadName: <payload>/<first>_<last>`` (so
    each chunk gets its own parent chained collection, like the per-day
    submit_cwfs.py layout; fold them into the target with butler
    collection-chain afterwards)
  * writes submit_chunks.sh with the nohup bps submit lines

Usage:
    source ~/link_to_scichris/WORK/aos_packages/setup_aos_*.sh
    python split_bps_yaml.py RSO-938_CWFS_danish_binned_unblended/bps_step1_all.yaml --chunks 10
    python split_bps_yaml.py ... --chunks 10 --dry-run
"""
import argparse
import os
import re
import sys

from lsst.daf.butler import Butler

COUNT_DETECTOR = 191  # one WAVEFRONT detector: one raw == one visit


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bps_yaml", help="single-DAG bps_step1_all.yaml to split")
    p.add_argument("--chunks", type=int, required=True, help="number of chunks to emit")
    p.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    return p.parse_args()


def query_visit_counts(repo, data_query, days):
    """{day_obs: n_visits} for the days in the query, counted on one detector."""
    butler = Butler(repo)
    where = data_query + f" and detector={COUNT_DETECTOR}"
    counts = {d: 0 for d in days}
    with butler.query() as q:
        q = q.join_dataset_search("raw", ["LSSTCam/raw/all"]).where(where)
        for row in q.data_ids(["exposure"]).with_dimension_records():
            counts[row.records["exposure"].day_obs] += 1
    return counts


def pack_days(counts, n_chunks):
    """Pack chronologically ordered days into n_chunks contiguous groups,
    minimising the largest group's visit count (dynamic programming over
    split points; 69 days x 10 chunks is tiny)."""
    days = sorted(counts)
    n = len(days)
    if n_chunks >= n:
        return [([d], counts[d]) for d in days]
    prefix = [0]
    for d in days:
        prefix.append(prefix[-1] + counts[d])
    seg = lambda i, j: prefix[j] - prefix[i]  # visits in days[i:j]
    INF = float("inf")
    # best[k][j] = minimal max-chunk size splitting days[:j] into k chunks
    best = [[INF] * (n + 1) for _ in range(n_chunks + 1)]
    cut = [[0] * (n + 1) for _ in range(n_chunks + 1)]
    best[0][0] = 0
    for k in range(1, n_chunks + 1):
        for j in range(k, n + 1):
            for i in range(k - 1, j):
                v = max(best[k - 1][i], seg(i, j))
                if v < best[k][j]:
                    best[k][j], cut[k][j] = v, i
    groups, j = [], n
    for k in range(n_chunks, 0, -1):
        i = cut[k][j]
        groups.append((days[i:j], seg(i, j)))
        j = i
    return groups[::-1]


def main():
    args = parse_args()
    src = os.path.abspath(args.bps_yaml).replace("/sdf/data/rubin/shared/", "/sdf/group/rubin/shared/")
    workdir = os.path.dirname(src)
    text = open(src).read()

    m_query = re.search(r'^  dataQuery:\s*"(.*)"\s*$', text, re.M)
    m_repo = re.search(r'^  butlerConfig:\s*"?([^"\n]+)"?\s*$', text, re.M)
    m_payload = re.search(r'^  payloadName:\s*"?([^"\n]+)"?\s*$', text, re.M)
    if not (m_query and m_repo and m_payload):
        sys.exit("could not find payload.dataQuery / butlerConfig / payloadName in the yaml")
    data_query, repo, payload = m_query.group(1), m_repo.group(1).strip(), m_payload.group(1).strip()

    # Chunk filenames keep the input's step name, so a blitz yaml splits into
    # bps_blitz_<first>_<last>.yaml / nohup_blitz_* rather than being
    # relabelled step1 -- which would also hide them from the RSO_report
    # dashboard, whose report_list.txt entries key on the log prefix.
    m_step = re.match(r"bps_(.+?)_all\.yaml$", os.path.basename(src))
    step = m_step.group(1) if m_step else "step1"

    m_days = re.search(r"exposure\.day_obs in \(([\d,\s]+)\)", data_query)
    if not m_days:
        sys.exit("dataQuery has no 'exposure.day_obs in (...)' clause to split on")
    days = [int(x) for x in m_days.group(1).split(",")]
    print(f"repo={repo}  payload={payload}  days={len(days)}  chunks={args.chunks}")

    counts = query_visit_counts(repo, data_query, days)
    total = sum(counts.values())
    empty = [d for d, n in counts.items() if n == 0]
    if empty:
        print(f"WARNING: {len(empty)} day(s) match no visits: {empty}")
    groups = pack_days(counts, args.chunks)
    print(f"{total} visits total, ideal {total / args.chunks:.0f} per chunk\n")

    submit_lines = []
    for group_days, n in groups:
        label = f"{group_days[0]}_{group_days[-1]}"
        day_list = ", ".join(str(d) for d in group_days)
        new_query = data_query[:m_days.start(1)] + day_list + data_query[m_days.end(1):]
        chunk_text = text.replace(m_query.group(0), f'  dataQuery: "{new_query}"')
        chunk_text = chunk_text.replace(m_payload.group(0), f'  payloadName: "{payload}/{label}"')
        yaml_path = os.path.join(workdir, f"bps_{step}_{label}.yaml")
        log_path = os.path.join(workdir, f"nohup_{step}_{label}.out")
        print(f"  {label}: {len(group_days):2d} days, {n:6d} visits, {n * 8:7d} (visit,detector) quanta-rows")
        submit_lines.append(f"nohup bps submit {yaml_path} > {log_path} 2>&1 &")
        if not args.dry_run:
            with open(yaml_path, "w") as f:
                f.write(chunk_text)

    script = os.path.join(workdir, "submit_chunks.sh")
    body = "#!/bin/bash\n# generated by split_bps_yaml.py from " + os.path.basename(src) + "\n" + \
           "# source the AOS setup script first; each line starts one independent DAG\n" + \
           "\n".join(submit_lines) + "\n"
    if args.dry_run:
        print(f"\n[dry run] would write {len(groups)} yamls and {script}:\n" + body)
    else:
        with open(script, "w") as f:
            f.write(body)
        os.chmod(script, 0o750)
        print(f"\nwrote {len(groups)} yamls and {script}")
        print(f"\nsubmit all chunks with:\n    bash {script}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
