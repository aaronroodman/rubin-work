#!/usr/bin/env python
"""Emit the bps_blitz_all.yaml for RSO-1222, RSO-1223 and RSO-1224.

The three runs share a fit configuration (v1 Batoid intrinsics, unpaired,
sparse 15-term set including Z22, v4_speed pylon mask, spider shadows on,
opticsModel at its LSST_{band} default) and differ only in what they select:

  RSO-1222  FAM intra/extra pairs, 189 SCIENCE detectors, all out of focus.
            observation_type='cwfs'.  One quantum per group.
  RSO-1223  the in-focus (acq) third leg of those same FAM groups, on the 8
            WAVEFRONT detectors.  Selected by an explicit --data-id-table,
            because the leg has its own single-exposure group id and no
            dimension predicate isolates it -- see gen_fam_infocus_legs.py.
  RSO-1224  everything else on the WAVEFRONT detectors: all `science` visits
            plus all non-FAM `acq`, with RSO-1223's legs excluded by id.

Day lists are read live from the registry so they cannot drift from the data.

Usage:
    python gen_rso1222_1224_bps.py            # write all three
    python gen_rso1222_1224_bps.py --dry-run   # print paths + counts only
"""

import argparse
import os

BASE_DIR = "/sdf/group/rubin/shared/scichris"
REPO = "/repo/main"
BANDS = "'u', 'g', 'r', 'i', 'z', 'y'"

# Visits with no visit_detector_region record. These do not fail early -- the
# KeyError: 'visit_detector_region' is raised at the very END of the quantum
# graph build, so one bad visit costs the whole build (924 s on the RSO-1224
# 20260526_20260619 chunk, 2026-11-25). Found with check_dimension_records.py,
# which should be run on every chunk yaml before submitting. The real fix is
# butler define-visits --check-detector-regions; this is the workaround.
#   2026060700131 -- day_obs 20260607, BLOCK-407, template_blob_g_33.0,
#                    all 8 WAVEFRONT detectors missing.
BAD_VISITS = (2026060700131,)
BAD_VISIT_CLAUSE = (" and visit not in (" + ", ".join(str(v) for v in BAD_VISITS) + ")"
                    if BAD_VISITS else "")

# v1 = the Batoid (design-optics) intrinsics.  Pinned ahead of LSSTCam/defaults
# because defaults resolves intrinsicZernikes to v2.1, which folds in as-built
# metrology and would double-count what danish already traces.
IN_COLLECTION = ("LSSTCam/calib/DM-55048/intrinsicZernikes.v1.0/intrinsics.20260528a,"
                 "LSSTCam/defaults")

LEGS_DIR = os.path.join(BASE_DIR, "RSO-1223_LSSTCam_FAM_infocus_CWFS")
DATA_ID_TABLE = os.path.join(LEGS_DIR, "fam_infocus_dataids.ecsv")

FAM_PIPELINE = os.path.join(BASE_DIR, "lsstCamFamUSDF_SparseUnpairedBlitz_RSO1222.yaml")
CWFS_PIPELINE = os.path.join(BASE_DIR, "lsstCamCwfsUSDF_SparseUnpairedBlitz_RSO1223.yaml")

TICKETS = {
    1222: dict(
        workdir="RSO-1222_LSSTCam_FAM_sparse_unpaired",
        pipeline=FAM_PIPELINE,
        collection=("LSSTCam/runs/aos/fam/danish_1_4_0/wep_blitz_rso1222/"
                    "dv_blitz_rso1222/bin_x2/unpaired/sparse/donutBlitz"),
    ),
    1223: dict(
        workdir="RSO-1223_LSSTCam_FAM_infocus_CWFS",
        pipeline=CWFS_PIPELINE,
        collection=("LSSTCam/runs/aos/cwfs/danish_1_4_0/wep_blitz_rso1223/"
                    "dv_blitz_rso1223/bin_x2/unpaired/sparse/donutBlitz/fam_infocus"),
    ),
    1224: dict(
        workdir="RSO-1224_LSSTCam_CWFS_science_nonfam_acq",
        pipeline=CWFS_PIPELINE,
        # No trailing component here: payloadName appends "/all" below, and
        # split_bps_yaml.py appends "/<first>_<last>" per chunk on top of that.
        collection=("LSSTCam/runs/aos/cwfs/danish_1_4_0/wep_blitz_rso1224/"
                    "dv_blitz_rso1224/bin_x2/unpaired/sparse/donutBlitz"),
    ),
}

# --- resource blocks ------------------------------------------------------
# FAM runs 189 detectors inside one quantum through forkPool, so it needs the
# raised hangTimeout: the _fork_map contract (forkPool.py:166-171) wants
# ceil(n_units / n_workers) * unit_timeout <= hangTimeout, i.e.
# ceil(189/8) * 300 = 7200.  The shipped 1800 cost RSO-1186 two groups.
# Corner mode only has 8 units, satisfies the contract at the default, and so
# needs no override -- RSO-1071 ran it without one.
FAM_PIPETASK = """pipetask:
  donutBlitzFamTask:
    requestCpus: 8
    # RSO-1186 measured a ~10GB peak against a 64GB request, which throttled
    # packing; 24GB keeps headroom over the 8x fork spike seen on ~17% of
    # visits while fitting far more jobs per node.
    requestMemory: 24576
    # requestCpus alone leaves the task serial on one core: the cores count
    # has to reach pipetask itself via --cores-per-quantum.
    runQuantumCommand: >-
      ${CTRL_MPEXEC_DIR}/bin/pipetask {runPreCmdOpts} run-qbb
      {butlerConfig}
      {fileDistributionEndPoint}{qgraphFile}
      --qgraph-node-id {qgraphNodeId}
      --cores-per-quantum 8
      {extraRunQuantumOptions}"""

CWFS_PIPETASK = """pipetask:
  donutBlitzCornerTask:
    requestCpus: 8
    # RSO-1071 completed 92k visits of this exact task at 8192. Note the
    # tension: the blitz *monolith* task was separately measured forking 8x to
    # ~23GB on ~17% of visits against an 8GiB request. If this run shows
    # held/evicted jobs on memory, raise this first.
    requestMemory: 8192
    runQuantumCommand: >-
      ${CTRL_MPEXEC_DIR}/bin/pipetask {runPreCmdOpts} run-qbb
      {butlerConfig}
      {fileDistributionEndPoint}{qgraphFile}
      --qgraph-node-id {qgraphNodeId}
      --cores-per-quantum 8
      {extraRunQuantumOptions}
  formatBlitzUnpairedTask:
    requestMemory: 4096"""


def fmt_days(days):
    return ", ".join(str(d) for d in sorted(days))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from lsst.daf.butler import Butler
    from astropy.table import Table

    butler = Butler(REPO)
    where = ("instrument='LSSTCam' AND exposure.day_obs >= 20250101 "
             "AND exposure.day_obs <= 20261231 "
             "AND exposure.observation_type IN ('acq','science','cwfs')")
    recs = list(butler.registry.queryDimensionRecords("exposure", where=where))

    legs = sorted(int(i) for i in Table.read(DATA_ID_TABLE)["exposure"])
    legset = set(legs)

    fam_days = {r.day_obs for r in recs if r.observation_type == "cwfs"}
    c1224 = [r for r in recs if r.observation_type in ("acq", "science")
             and r.id not in legset]
    days_1224 = {r.day_obs for r in c1224}
    leg_days = {r.day_obs for r in recs if r.id in legset}

    print(f"RSO-1222: {len([r for r in recs if r.observation_type=='cwfs'])} cwfs exposures, "
          f"{len({r.group for r in recs if r.observation_type=='cwfs'})} groups, {len(fam_days)} days")
    print(f"RSO-1223: {len(legs)} in-focus legs, {len(leg_days)} days")
    print(f"RSO-1224: {len(c1224)} exposures, {len(days_1224)} days")

    queries = {
        1222: ("instrument='LSSTCam' and exposure.observation_type in ('cwfs') "
               "and detector.purpose in ('SCIENCE') "
               f"and exposure.day_obs in ({fmt_days(fam_days)}) "
               f"and band in ({BANDS})"),
        1223: ("instrument='LSSTCam' and exposure.observation_type in ('acq') "
               "and detector.purpose in ('WAVEFRONT') "
               f"and exposure.day_obs in ({fmt_days(leg_days)}) "
               f"and band in ({BANDS})"),
        1224: ("instrument='LSSTCam' and exposure.observation_type in ('acq', 'science') "
               "and detector.purpose in ('WAVEFRONT') "
               f"and exposure.day_obs in ({fmt_days(days_1224)}) "
               f"and band in ({BANDS}) "
               f"and exposure.id not in ({', '.join(str(i) for i in legs)})"
               + BAD_VISIT_CLAUSE),
    }

    extras = {
        # The data-id table is what actually restricts RSO-1223 to the FAM
        # in-focus legs; the day list above only narrows the QG build.
        1223: f'  extraQgraphOptions: "--data-id-table {DATA_ID_TABLE}"\n',
        1222: '  extraQgraphOptions: "-c donutBlitzFamTask:hangTimeout=7200"\n',
    }

    for rso, spec in TICKETS.items():
        wd = os.path.join(BASE_DIR, spec["workdir"])
        out = os.path.join(wd, "bps_blitz_all.yaml")
        body = (
            "computeSite: s3df\n"
            f"pipelineYaml: {spec['pipeline']}\n"
            "payload:\n"
            f'  butlerConfig: "{REPO}"\n'
            f'  payloadName: "{spec["collection"]}/all"\n'
            f'  inCollection: "{IN_COLLECTION}"\n'
            f'  dataQuery: "{queries[rso]}"\n'
            + extras.get(rso, "")
            + "wmsConfig:\n  DAGMAN_MAX_JOBS_IDLE: 1500\n"
            + (FAM_PIPETASK if rso == 1222 else CWFS_PIPETASK) + "\n"
        )
        if args.dry_run:
            print(f"\n--- would write {out}  ({len(body)} bytes)")
            continue
        os.makedirs(wd, exist_ok=True)
        with open(out, "w") as fh:
            fh.write(body)
        print(f"wrote {out}  ({len(body)} bytes)")


if __name__ == "__main__":
    main()
