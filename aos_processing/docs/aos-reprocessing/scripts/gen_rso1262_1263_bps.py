#!/usr/bin/env python
"""Emit the four bps YAMLs for RSO-1262 (sparse) and RSO-1263 (dense 4..28).

Same exposures, same everything, differing in exactly one config field:
wavefrontFit.nollIndices. 1262 fits the 15-term sparse set used by
RSO-1222/1252; 1263 fits contiguous 4..28 (25 terms), which keeps
max(noll) = 28 so zk_deviation_* stays width 29 and the two are directly
differenceable without reindexing.

Scope is WHOLE NIGHTS rather than the seqNum windows where the AI-donut /
TARTS AOS pipelines were active. Two reasons: it adds only ~15% more exposures
while including the surrounding visits as a baseline processed by a different
algorithm, and `day_obs in (...)` cannot be silently wrong the way a remembered
seqNum boundary can. The AOS pipeline name itself lives in consDB / the
summit sidecar metadata, NOT in any exposure record field -- observation_reason
says things like 'infocus_initial_alignment' regardless of which AOS pipeline
processed it.

Nights split by block association (the blocks do not share nights):
  aidonut : 20261207, 20261213, 20261214   (AOS_AI_DONUT_BINNED2 ran here)
  tarts   : 20261208                       (AOS_TARTS_UNPAIRED ran here)

/repo/embargo, not /repo/main -- this is all within the embargo window.

Usage: python gen_rso1262_1263_bps.py [--dry-run]
"""

import argparse
import os

BASE_DIR = "/sdf/group/rubin/shared/scichris"
REPO = "/repo/embargo"
BANDS = "'u', 'g', 'r', 'i', 'z', 'y'"
IN_COLLECTION = ("LSSTCam/calib/DM-55048/intrinsicZernikes.v1.0/intrinsics.20260528a,"
                 "LSSTCam/defaults")

# ONE submission per ticket covering all four nights. There is no processing
# reason to split aidonut vs tarts: same pipeline, same config, same repo --
# only the day list differed, and since whole nights are taken and the blocks
# do not share nights, each visit's day_obs already identifies the block
# (20261208 = TARTS, the rest = AI donut). Splitting only bought two extra
# ~28 min quantum-graph builds and two extra collections per ticket.
NIGHTS = {
    "all": [20261207, 20261208, 20261213, 20261214],
}

TICKETS = {
    1262: dict(
        workdir="RSO-1262_LSSTCam_CWFS_sparse_aidonut_tarts",
        pipeline=os.path.join(BASE_DIR, "lsstCamCwfsUSDF_SparseUnpairedBlitz_RSO1223.yaml"),
        flavour="sparse",
    ),
    1263: dict(
        workdir="RSO-1263_LSSTCam_CWFS_dense_aidonut_tarts",
        pipeline=os.path.join(BASE_DIR, "lsstCamCwfsUSDF_DenseUnpairedBlitz_RSO1263.yaml"),
        flavour="dense",
    ),
}

TEMPLATE = """computeSite: s3df
pipelineYaml: {pipeline}
payload:
  butlerConfig: "{repo}"
  payloadName: "LSSTCam/runs/aos/cwfs/danish_1_4_0/wep_blitz_rso{rso}/dv_blitz_rso{rso}/bin_x2/unpaired/{flavour}/donutBlitz/{label}"
  inCollection: "{in_collection}"
  dataQuery: "{query}"
wmsConfig:
  DAGMAN_MAX_JOBS_IDLE: 1500
pipetask:
  donutBlitzCornerTask:
    requestCpus: 8
    # 8192 is the value RSO-1071 (92k visits) and RSO-1224 (138k visits) both
    # completed on. Only 8 detectors per quantum, so corner mode satisfies the
    # forkPool contract at the default hangTimeout -- no override needed.
    requestMemory: 8192
    # requestCpus alone leaves the task serial on one core; the count has to
    # reach pipetask itself via --cores-per-quantum.
    runQuantumCommand: >-
      ${{CTRL_MPEXEC_DIR}}/bin/pipetask {{runPreCmdOpts}} run-qbb
      {{butlerConfig}}
      {{fileDistributionEndPoint}}{{qgraphFile}}
      --qgraph-node-id {{qgraphNodeId}}
      --cores-per-quantum 8
      {{extraRunQuantumOptions}}
  formatBlitzUnpairedTask:
    requestMemory: 4096
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for rso, spec in TICKETS.items():
        wd = os.path.join(BASE_DIR, spec["workdir"])
        if not args.dry_run:
            os.makedirs(wd, exist_ok=True)
        for label, days in NIGHTS.items():
            daylist = ", ".join(str(d) for d in days)
            query = (
                "instrument='LSSTCam' "
                "and exposure.observation_type in ('acq', 'science') "
                "and detector.purpose in ('WAVEFRONT') "
                f"and exposure.day_obs in ({daylist}) "
                f"and band in ({BANDS})"
            )
            body = TEMPLATE.format(pipeline=spec["pipeline"], repo=REPO, rso=rso,
                                   flavour=spec["flavour"], label=label,
                                   in_collection=IN_COLLECTION, query=query)
            out = os.path.join(wd, f"bps_blitz_{label}.yaml")
            if args.dry_run:
                print(f"  [dry] {out}")
            else:
                with open(out, "w") as fh:
                    fh.write(body)
                print(f"  wrote {out}")


if __name__ == "__main__":
    main()
