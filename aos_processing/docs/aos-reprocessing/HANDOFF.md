# AOS wavefront reprocessing — handoff

Written December 2026 as a succession document. The `aos-reprocessing` skill in
this repo covers *how* to run these campaigns; this file covers *where
everything is*, *what only exists in someone's head*, and *what will break*.

Intended readers: whoever inherits AOS wavefront reprocessing at USDF.

---

## 1. Start here

Everything needed lives under **`/sdf/group/rubin/shared/scichris/`** (readable
by `rubin_users`). Nothing essential is in a personal directory any more — see
§6 for the one exception.

```bash
# the environment (sources w_latest, sets up the three AOS packages)
source /sdf/group/rubin/shared/scichris/aos_packages/setup_aos_blitz_danish_1.4.0_v4_mask.sh

# sanity: all three must be true
echo $TS_WEP_DIR $DONUT_VIZ_DIR        # both non-empty
python -c "import danish, danish._danish, lsst.ts.wep.blitz; print(danish.__version__)"
```

`CLAUDE.md` in that directory is the orientation doc for the working tree
itself; read it before the skill.

---

## 2. What is where

| | path |
|---|---|
| working directory, all tickets | `/sdf/group/rubin/shared/scichris/` |
| AOS package clones + setup script | `.../aos_packages/` |
| pipeline overrides | `.../lsstCam*_RSO12*.yaml` |
| YAML generators | `.../gen_*.py` |
| chunking / pre-flight helpers | `.../split_bps_yaml.py`, `.../check_dimension_records.py` |
| worker service | `.../service_rso1224_cpu.sh` |
| watchdog | `.../watchdog_bps_multi.sh` |
| scratch janitor | `.../cleanup_condor_scratch.sh` |
| dashboard generator + job list | `.../RSO_report/` (`report_list.txt`) |
| per-ticket workdirs | `.../RSO-<n>_*/` |

**Note:** `/sdf/data/rubin/shared/scichris` and `/sdf/group/rubin/shared/scichris`
are the same directory (bind mount, identical inode). Scripts hardcode the
`/sdf/group/...` form; prefer it for consistency.

The `old_*submit*.py` files are superseded snapshots. Don't edit them.

---

## 3. Pinned package provenance

Cloned into `aos_packages/` on 2026-12-15, pinned by commit:

| package | directory | commit | describe | branch it came from |
|---|---|---|---|---|
| ts_wep | `ts_wep_blitz` | `866b49cd` | `v17.13.0-192-g866b49cd` | `blitz` — **branch since deleted upstream** |
| donut_viz | `donut_viz_tickets_RSO-1059` | `9793073c` | `v4.13.0-10-g9793073` | `tickets/RSO-1059` |
| danish | `danish_v4_mask_model` | `31efff26` | `v1.4.0-1-g31efff2` | `v4_mask_model` |

### Two things that will surprise you

**The ts_wep `blitz` branch no longer exists on GitHub.** It was present on
2026-11-25 and gone by 2026-12-15. Commit `866b49cd` was preserved by cloning
the then-existing local checkout, so **`aos_packages/ts_wep_blitz` may now be
the only reachable copy**. Do not delete it without first pushing that commit
somewhere durable. If the campaign continues, rebase onto whatever branch
absorbed it and re-verify these four commits are present:
`eeb4a19c` (correctly rotated intrinsics up to `_ZK_JMAX` — the runs depend on
it), `918ccd1f`, `ea7ee74d`, `8f0a31b2`.

**donut_viz is on a ticket branch and that is correct.** `tickets/RSO-1059` is
~96 commits *ahead* of `origin/blitz` and is the only place
`FormatBlitzUnpairedTask` and the `lsstCam*UnpairedBlitz.yaml` pipelines exist.
Switching it to `origin/blitz` deletes the pipelines the overrides import.
ts_wep is the opposite case. **Do not generalise between the two packages** —
check which branch actually contains the task and pipelines you need.

---

## 4. What has been processed

All collections are in `/repo/main` unless noted. Counts verified against
independently derived expectations; config verified from the butler-stored
`*Task_config`, not the output table metadata.

| ticket | what | outputs | chained collection |
|---|---|---|---|
| RSO-1222 | FAM intra/extra pairs, 2025+26, 3,629 groups | 3,602 `donutBlitzFamResults` | `LSSTCam/runs/aos/fam/danish_1_4_0_31efff2/wep_blitz_866b49cd/dv_blitz_9793073c/bin_x2/unpaired/sparse/donutBlitz` |
| RSO-1223 | FAM in-focus (`acq`) legs, corner sensors | 3,585 `donutBlitzCornerResults` | same prefix → `aos/cwfs/.../donutBlitz/fam_infocus` |
| RSO-1224 | all `science` + non-FAM `acq`, corner, 15 chunks | 138,482 (+549,510 `zernikes`) | same prefix → `aos/cwfs/.../donutBlitz/all` |
| RSO-1231 | `post_isr_image` regen over RSO-936's 69 nights | 343,104 `post_isr_image` (~8.3 TB) | `LSSTCam/runs/aos/cwfs/isr/rso1231/w_2026_48/dv_blitz_9793073c/post_isr_image`, **and** appended to RSO-936's `.../danish_1_2_0/wep_17_10_0/dv_4_9_0/bin_x2/paired/refitWcs/blended` |
| RSO-1252 | BLOCK-T724 rotator stability, FAM 189 sensors | 57 | `/repo/embargo`: `LSSTCam/runs/aos/fam/w_2026_49/danish_1_4_0_31efff2/.../donutBlitz/rotator_stability` |
| RSO-1253 | same test, in-focus legs, corner | 57 | `/repo/embargo`: `.../aos/cwfs/w_2026_49/.../donutBlitz/fam_infocus/rotator_stability` |
| RSO-1262 | AIDonut+TARTS nights (20261207/08/13/14), corner, **sparse** | 1,272 visits | in progress — chain as `.../w_2026_49/.../unpaired/sparse/donutBlitz/all` |
| RSO-1263 | same exposures, **dense Z4–28** | 1,272 visits | in progress — `.../unpaired/dense/donutBlitz/all` |

~760,000 quanta, **zero pipeline errors**.

### Shared fit configuration

v1 Batoid intrinsics pinned explicitly; unpaired; `bin_x2`; sparse 15-term Noll
set `[4,5,6,7,8,9,10,11,14,15,20,21,22,27,28]` (or dense 4–28 for RSO-1263);
`maskModel: RubinObsc_v4_speed_cadaper_r_rtpp0_azp45_pp0d0_pylon.yaml`;
`modelSpiderShadows: True`; `opticsModel` left at its `LSST_{band}` default.
Rationale for each is in `references/config.md`.

### The stack weekly differs per ticket

The setup script sources `w_latest`, a moving target. 1222/1223/1224 ran
`w_2026_47`, 1231 `w_2026_48`, 1252/1253/1262/1263 `w_2026_49`. Read the actual
weekly from a run's `submit/**/*.env.info.yaml` (`SETUP_LSST_DISTRIB`) and put
it in the collection name. Earlier chains predate that convention and carry no
weekly component.

---

## 5. Who to ask

The single hardest thing to reconstruct from artifacts.

| topic | person |
|---|---|
| `intrinsicZernikes` provenance, v1 vs v2.1 semantics, the generator | **gmegia** (Guillem Megias Homar) |
| danish, mask models, optics models, `batoid` | **jmeyers314** (Josh Meyers) |
| what to process and why; AOS science priorities | **Aaron**, **Bryce** |
| observing blocks, what ran on a given night | **Jackie** |
| registry gaps (`visit_detector_region`, missing visits) | **#data-curation** |

Things that exist only as conversations:

- **No generator for any shipped `intrinsicZernikes` product exists on this
  filesystem.** All three have `N_INPUTS = 0` and no `*_config`/`*_log`, so
  there is no butler provenance to recover. gmegia is the lead.
- The **v4_speed mask files** arrived by direct message and are still not in a
  danish release — they live only on the `v4_mask_model` branch.
- The choice of **v1 over v2.1 intrinsics** came from Aaron, not documentation:
  v1 is the Batoid design optics, v2.x folds in as-built metrology, and danish
  already traces the design optics so v2.x would double-count.

---

## 6. What you must supply yourself

| | note |
|---|---|
| `~/.lsst/rsp_token` | RSP token for consDB (`ConsDbClient`). Personal; get your own. |
| `~/.lsst/aws-credentials.ini` | S3 access (the embargo datastore is `s3://embargo@rubin-summit-users`) |
| `~/.lsst/postgres-credentials.txt` | registry access |
| `~/public_html/BPS/` | the dashboard publishes to the **owner's** public_html; `RSO_report/cron_report.sh` will need repointing to yours |
| danish editable install | `pip install -e aos_packages/danish_v4_mask_model --no-deps` writes into *your* `~/.local`. The setup script does it automatically on first source. If it fails with a `.cargo` permission error, set `CARGO_HOME` to somewhere writable. |

---

## 7. Known open items

- **RSO-1231's ~8.3 TB of `post_isr_image` has no deletion plan.** These were
  pruned once before for storage, and regenerated for the AIDonut tickets.
  Someone should own when they go away again.
- **RSO-1262/1263 are unchained** pending completion.
- **RSO-1252/1253 outputs live in `/repo/embargo`.** When BLOCK-T724's raws
  transfer to `/repo/main`, the *outputs* will not follow — they need
  re-running or an explicit transfer.
- Visit `2026060700131` lacks `visit_detector_region` and is excluded by every
  query. Exposure `2026032600447` has raws but no visit record. Both were
  reported but may be unfixed.
- Earlier chains (1222/1223/1224/1231) carry no stack weekly in their names;
  renaming them would break references others may hold.

---

## 8. The five things most likely to waste your day

Full detail in `references/operations.md`; these are the ones that actually
recurred.

1. **The node service must run on the same login node you submitted from.**
   `allocateNodes.py --auto` sizes to the *local* schedd only. Sessions migrate
   between login nodes. This cost 16 hours once.
2. **The node service dies** — a bounded `for i in {1..500}` loop expires after
   ~83 h, and it has also died unexplained. Check it is alive every time you
   check progress; a supervisor wrapper was itself killed.
3. **`pgrep -f` / `pkill -f` match your own shell**, so they kill your session,
   inflate counts, and silently skip `pgrep … || start` guards.
4. **Run `check_dimension_records.py` before every large submit.** One visit
   missing `visit_detector_region` raises `KeyError` only at the *end* of a
   quantum-graph build.
5. **Verify config from the butler `*Task_config`, not the output table.** The
   table has no spider-shadow key at all, so that assertion is uncheckable
   there — and a thin pipeline override shows `nollIndices` *twice* under
   `--show pipeline`, so eyeballing it proves nothing.

A sixth, less obvious: **a completeness shortfall with a clean DAG is usually a
registry gap, not a pipeline bug** — chase it to the visit records.
