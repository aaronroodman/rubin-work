#!/usr/bin/env python
"""Emit RSO-1231 ISR-only bps YAMLs, one per RSO-936 day range.

RSO-936's post_isr_image datasets were pruned for storage; its isr_log /
isr_metadata survive (343,096 each) so we know ISR covered 42,883 visits x 8
WAVEFRONT detectors. The AIDonut tickets need the pixels regenerated.

The dataQuery for each chunk is copied VERBATIM out of the corresponding
RSO-936 bps_step1_<range>.yaml, so the exposure selection is identical by
construction rather than re-derived (and it already carries RSO-936's
`visit not in (2026060700131)` exclusion -- the same bad visit that later cost
RSO-1224 a 924 s quantum-graph build).

Clustering is kept, and matters more here than anywhere else in this campaign:
343,096 ISR quanta submitted unclustered would be 3.4x the 100k
MAX_JOBS_PER_OWNER schedd cap. RSO-936 clustered `isr, generateDonutDirectDetectTask`
by detector partitioned on exposure with partitionMaxClusters 10000; this keeps
the same scheme with isr alone.

Usage:
    python gen_rso1231_bps.py            # write all chunks
    python gen_rso1231_bps.py --dry-run
"""

import argparse
import glob
import os
import re

BASE_DIR = "/sdf/group/rubin/shared/scichris"
SRC_DIR = os.path.join(BASE_DIR, "RSO-936_CWFS_danish_binned_blended")
WORKDIR = os.path.join(BASE_DIR, "RSO-1231_LSSTCam_CWFS_postisr_regen")
PIPELINE = os.path.join(BASE_DIR, "lsstCamCwfsUSDF_IsrOnly_RSO1231.yaml")

# ISR output is independent of binning / paired / refitWcs / blended -- those
# describe the Zernike fitting, not the pixels -- so the collection is named for
# what it actually is rather than inheriting RSO-936's fitting suffixes.
COLLECTION = "LSSTCam/runs/aos/cwfs/isr/rso1231/post_isr_image"

TEMPLATE = """computeSite: s3df
pipelineYaml: {pipeline}#isr-only
payload:
  butlerConfig: "/repo/main"
  payloadName: "{collection}/{label}"
  inCollection: "LSSTCam/defaults"
  dataQuery: "{query}"
wmsConfig:
  DAGMAN_MAX_JOBS_IDLE: 1500
# Without clustering this chunk alone would be ~34k single-quantum jobs, and
# all ten together 343k -- 3.4x the 100k schedd cap. Same scheme RSO-936 used.
clusterAlgorithm: lsst.ctrl.bps.quantum_clustering_funcs.dimension_clustering
cluster:
  cluster1:
    pipetasks: isr
    dimensions: detector
    equalDimensions: exposure:visit
    partitionDimensions: exposure
    partitionMaxClusters: 10000
pipetask:
  isr:
    # ISR is single-threaded and light; the cost here is I/O and output volume,
    # not CPU. 4 GiB covers an LSSTCam half-chip comfortably.
    requestCpus: 1
    requestMemory: 4096
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    srcs = sorted(glob.glob(os.path.join(SRC_DIR, "bps_step1_*.yaml")))
    srcs = [s for s in srcs if "_all" not in os.path.basename(s)]
    if not srcs:
        raise SystemExit(f"no RSO-936 bps_step1_*.yaml found in {SRC_DIR}")

    if not args.dry_run:
        os.makedirs(WORKDIR, exist_ok=True)

    total_days = 0
    for s in srcs:
        label = re.search(r"bps_step1_(\d{8}_\d{8})\.yaml", os.path.basename(s))
        if not label:
            print(f"  skip (unparsed name): {s}")
            continue
        label = label.group(1)
        text = open(s).read()
        m = re.search(r'dataQuery:\s*"(.+?)"\s*$', text, re.M)
        if not m:
            print(f"  skip (no dataQuery): {s}")
            continue
        query = m.group(1)
        ndays = len(re.findall(r"\d{8}", re.search(r"day_obs in \(([^)]*)\)", query).group(1)))
        total_days += ndays

        body = TEMPLATE.format(pipeline=PIPELINE, collection=COLLECTION,
                               label=label, query=query)
        out = os.path.join(WORKDIR, f"bps_isr_{label}.yaml")
        if args.dry_run:
            print(f"  [dry] {out}  ({ndays} days, query {len(query)} chars)")
        else:
            with open(out, "w") as fh:
                fh.write(body)
            print(f"  wrote {out}  ({ndays} days)")

    print(f"\n{len(srcs)} chunks, {total_days} day_obs total")
    if not args.dry_run:
        print(f"workdir: {WORKDIR}")
        print("submit one chunk with:")
        print(f"  cd {WORKDIR} && nohup bps submit bps_isr_<label>.yaml "
              f"> nohup_isr_<label>.out 2>&1 &")


if __name__ == "__main__":
    main()
