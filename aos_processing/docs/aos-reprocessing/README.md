# aos-reprocessing

Documentation, agent skill, and tooling for **Rubin Observatory / LSST Active
Optics System (AOS) wavefront reprocessing** with BPS at SLAC S3DF (USDF).

Covers corner wavefront sensor (CWFS) and Full Array Mode (FAM) reprocessing
with the `donut blitz` pipelines and the Danish Zernike fitter: scoping data,
building pipeline and submission YAMLs, allocating glidein workers, monitoring,
verifying outputs, and chaining butler collections.

Distilled from a campaign of ~760,000 quanta across eight RSO tickets
(RSO-1222, 1223, 1224, 1231, 1252, 1253, 1262, 1263) with zero pipeline errors.
The hard-won content is operational, not algorithmic.

---

## Start here

| if you want to… | read |
|---|---|
| inherit this work / find everything | **[HANDOFF.md](HANDOFF.md)** |
| understand how to run a campaign | **[SKILL.md](SKILL.md)** |
| know what has already been processed | **[COLLECTIONS.md](COLLECTIONS.md)** |
| look up a specific detail | [`references/`](references/) |

`HANDOFF.md` is the one to read first if you are picking this up cold — it says
where everything lives on disk, **who to ask about what**, what you must supply
yourself (tokens, credentials), and the open items nobody owns yet.

---

## Using this as a Claude Code skill

The repository root *is* the skill, so it can be installed directly:

```bash
git clone https://github.com/suberlak/aos-reprocessing.git \
  ~/.claude/skills/aos-reprocessing
# or, per-project:
git clone https://github.com/suberlak/aos-reprocessing.git \
  <project>/.claude/skills/aos-reprocessing
```

Claude will then load it automatically when asked to reprocess CWFS or FAM
wavefront data, submit bps jobs for an RSO ticket, or diagnose a stalled AOS
run. It is equally usable as plain documentation by a human — nothing here
requires an agent.

---

## Layout

```
SKILL.md          entry point: decision tree, workflow, non-negotiables
HANDOFF.md        succession doc: paths, provenance, contacts, open items
COLLECTIONS.md    generated manifest of every AOS output collection
references/
  queries.md        obstype / detector-purpose semantics, selecting FAM
                    triplet legs, embargo vs main, consDB access
  config.md         intrinsics, Noll sets (sparse/dense), mask and optics
                    models, pipeline override anatomy, package branches
  submission.md     bps YAML anatomy, resources, clustering, chunking,
                    schedd caps, pre-flight and transform
  operations.md     glidein workers, monitoring, the failure modes that
                    actually happen
  verification.md   output verification and collection chaining
scripts/          helpers referenced by the docs (see caveat below)
pipelines/        the four pipeline override YAMLs as worked examples
docs/             orientation doc for the S3DF working directory
```

---

## Caveats

**The scripts here are copies.** They are mirrored from
`/sdf/group/rubin/shared/scichris/` for reference and reviewability. The
versions that actually run are the ones on disk at USDF, and these copies will
drift. Treat `scripts/` as documentation of intent; re-copy before relying on
it.

**Paths are USDF-specific.** Everything assumes
`/sdf/group/rubin/shared/scichris/` and `/repo/main` or `/repo/embargo`. None of
it is portable off S3DF without edits.

**`COLLECTIONS.md` is a snapshot.** Regenerate it rather than editing by hand:

```bash
source /sdf/group/rubin/shared/scichris/aos_packages/setup_aos_blitz_danish_1.4.0_v4_mask.sh
python /sdf/group/rubin/shared/scichris/gen_collection_manifest.py > COLLECTIONS.md
```

**One upstream branch has already disappeared.** The ts_wep `blitz` branch that
this campaign ran on was deleted from GitHub between 2026-11-25 and 2026-12-15.
Commit `866b49cd` survives only in the clone at
`/sdf/group/rubin/shared/scichris/aos_packages/ts_wep_blitz`. See HANDOFF §3
before assuming any pinned ref is still fetchable.

---

## The five things most likely to waste a day

Detail in [`references/operations.md`](references/operations.md); these recurred.

1. **The node service must run on the same login node you submitted from** —
   `allocateNodes.py --auto` sizes to the *local* schedd only, and sessions
   migrate between login nodes.
2. **The node service dies**, including from a bounded `for i in {1..500}` loop
   silently expiring after ~83 h. Check it every time you check progress.
3. **`pgrep -f` / `pkill -f` match your own shell**, so they kill your session
   and silently skip `pgrep … || start` guards.
4. **Run `check_dimension_records.py` before every large submit** — a single
   visit missing `visit_detector_region` raises `KeyError` only at the *end* of
   a quantum-graph build.
5. **Verify config from the butler `*Task_config`, not the output table** — the
   table has no spider-shadow key, and a thin pipeline override shows
   `nollIndices` twice under `--show pipeline`.

A sixth: **a completeness shortfall with a clean DAG is usually a registry gap**
(a missing visit record), not a pipeline bug.
