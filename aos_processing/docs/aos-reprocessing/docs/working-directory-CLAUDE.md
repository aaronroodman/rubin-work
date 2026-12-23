# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A working directory (not a packaged repo — no git, no tests, no build) for **Rubin Observatory / LSST Active Optics System (AOS) wavefront-sensing reprocessing** at SLAC's S3DF. The scripts here generate and submit LSST batch-processing (BPS) jobs that run the wavefront-estimation pipeline (`ts_wep` + `donut.viz`) over camera data, then report on job progress.

Two work modes recur throughout:
- **CWFS** — corner wavefront sensors (`detector.purpose = WAVEFRONT`). See `submit_cwfs.py`.
- **FAM** — Full Array Mode / science-sensor defocused pairs (`detector.purpose = SCIENCE`, `observation_type = cwfs`). See `submit_fam.py`.

Two Zernike-fitting algorithms are used, selected purely by which pipeline YAML you pass: **Danish** and **AI Donut**.

`/sdf/data/rubin/shared/scichris` and `/sdf/group/rubin/shared/scichris` are the **same directory** (bind mount, identical inode). All scripts hardcode `BASE_DIR = "/sdf/group/rubin/shared/scichris"` — prefer that path when generating file references so they match existing scripts.

## Environment

Nothing runs without the LSST stack sourced first:

```bash
source /sdf/group/rubin/sw/loadLSST.bash
setup lsst_distrib
setup lsst_sitcom
```

This provides `bps`, `butler`, `allocateNodes.py`, and the `lsst.ts.wep` / `lsst.donut.viz` / `danish` Python modules. The `submit_*.py` scripts import nothing from the stack directly but shell out to `bps`/`butler` and read `TS_WEP_DIR` / `DONUT_VIZ_DIR` env vars to report package versions.

## The submission workflow

`submit_cwfs.py` and `submit_fam.py` are **YAML generators**, not runners. They write `bps_step*.yaml` files into a per-ticket workdir and print the `nohup bps submit ... &` command for you to run — they do not submit jobs themselves (except in `--dry-run`, which prints instead of writing). Typical flow:

1. **step1** (`--step1-only`): ISR → donut detection → cutouts → Zernike estimation. Runs per detector.
2. **step2** (`--step2-only`): aggregation + visit-level tables/plots. Auto-discovers the step1 output collection by grepping `nohup_step1_<day>.out` in the workdir (`find_collection_from_log`), so **step1 must have been submitted and its log must exist** before generating step2.
3. **chain** (`--chain-only`): prints `butler collection-chain` commands that fold the run collections (read back from the nohup logs) into a final named `--target` collection.

Additional CWFS modes: `--use-fam-triplet-cwfs` (queries `acq` observations across a fixed set of `BLOCK-T*` science programs instead of `--block`), and `--step1b2-only` (reuse donut stamps from a prior run under a different algorithm — requires `--in-collection`; skips ISR/detection).

Key argument semantics:
- `--target` doubles as both the final chained collection name **and** the intermediate BPS payload name.
- `--pipeline`: bare filename resolves relative to the workdir; absolute path used as-is.
- `--workdir` defaults to `RSO-<rso>_LSSTCam_CWFS_<binning>_bin` (cwfs) or `RSO-<rso>_LSSTCam_FAM_<binning>_bin` (fam); override with an explicit bare name (→ under BASE_DIR) or absolute path.
- `--binning` is `x1` or `x2`; it only feeds the default workdir name, and drives `estimateZernikes.binning` inside the pipeline YAML (not the submit script).

Every generated step also appends a `dirname|log_pattern|title` line to `RSO_report/report_list.txt`, which drives the dashboard (below).

`ai_donut_submit_cwfs.py` and the many `old_*submit*.py` / `old_report_node_status_*.py` files are **superseded snapshots** — the live scripts are `submit_cwfs.py`, `submit_fam.py`, and `RSO_report/report_node_status.py`. Don't edit the `old_*` copies.

## Pipeline YAMLs

`lsstCam*.yaml` at the top level are thin overrides: they `import` a production pipeline from `$DONUT_VIZ_DIR/pipelines/production/...`, exclude the RubinTV plotting tasks, and tweak a few task configs (donut selection limits, `estimateZernikes.binning`, `maxDonutsPerDetector`). The submit scripts reference these by `<yaml>#<subset>` (e.g. `#step1a-detectors,step1b-detectors`, `#step2-visits`) — the `subsets`/`steps` blocks in the YAML define those labels.

`render_yaml.py` is a standalone Jinja2 renderer (`day_obs` substitution) for templated YAMLs — separate from the string-`.format()` templating the submit scripts use internally.

## Compute allocation

BPS jobs need glideIn workers from the SLURM batch farm. The `service_40_*.sh` scripts (torino / milano / roma / ampere are SLURM partitions) loop `allocateNodes.py --auto` every 10 min to keep ~40–120 nodes allocated. Start them detached:

```bash
nohup bash service_40_milano.sh > service_40_milano.out 2>&1 &
```

Check workers with `squeue -u $USER | wc -l`. Both submit scripts print a reminder listing whichever `service_*.sh` exist in the workdir. `cleanup_condor_scratch.sh` is a background monitor that deletes oldest dirs in `/sdf/scratch/users/s/scichris/condor_scratch` when it exceeds 85% full.

## Reporting dashboard

`RSO_report/` builds an HTML BPS status dashboard published to `/sdf/home/s/scichris/public_html/BPS/`.

- `report_list.txt` — the job list (`dirname|log_pattern|title`), auto-appended by the submit scripts; `#`-prefixed lines are ignored.
- `report_node_status.py` — parses nohup logs → HTCondor `.node_status` files → per-day progress bars; with `--check-butler` it also queries the butler for output completeness and scans failed job logs for errors.
- `cron_report.sh --loop` — regenerates every report + an `index.html` every 5 minutes:

```bash
nohup bash RSO_report/cron_report.sh --loop > RSO_report/cron_report.out 2>&1 &
```

## Conventions

- Work is organized per JIRA ticket: `RSO-<n>_...` (current) and `DM-<n>_...` (older). New processing runs get a fresh `RSO-<n>_LSSTCam_{CWFS,FAM}_<binning>_bin` dir.
- Butler repos are `/repo/main` and `/repo/embargo` (`--repo main|embargo`).
- Output collections live under `u/scichris/...`; the collection-discovery regexes in the submit scripts are hardcoded to that user prefix.
- Prefer `--dry-run` when generating YAMLs for an unfamiliar ticket to preview the query and paths before writing.
