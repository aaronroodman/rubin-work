# CLAUDE.md — Instructions for Claude Code

## Project Overview
This repository contains Jupyter notebooks and Python scripts for Vera C. Rubin Observatory work, organized by topic. It is used on both the Rubin Science Platform (Summit and USDF) and locally.

## Repository Structure
Each topic directory has `code/`, `notebooks/` and `output/` subdirectories, and `docs/`
where it has prose documentation. Most topics also carry a `README.md` indexing their
scope — skim its index when entering an unfamiliar topic rather than reading it whole.

AOS / wavefront:
- `aos/` — the main AOS topic: measured intrinsic wavefront (MIW), FAM coadds, DZ
  fitting, sensitivity/v-mode studies. Largest directory. Key docs:
  `docs/miw_coadd_equations.md` (derivations), `docs/status/miw_investigation_handoff.md` (portable
  state of the MIW investigation), `docs/camera_gravity.md`
- `smatrix/` — batoid_rubin DZ sensitivity-matrix construction and convention
  choices (`docs/conventions.md`, `docs/miw_astig_coma_investigation.md`)
- `wfs/` — corner wavefront sensor (CWFS) studies: sky foreground, ISR-processed
  image inspection, Danish pupil-mask findings, ts_wep dataflow
- `olr/` — Open Loop Reproduction: a Snakemake pipeline reproducing the open-loop
  WFS wavefront for a night of AOS operations
- `optatmo/` — standalone Optics+Atmosphere PSF moment tools; a differentiable
  rebuild of the old PIFF `optatmo3` ideas
- `thermal_focus/` — prediction of the uniform-defocus error from thermal telemetry, so
  focus can be set open-loop; includes a standalone numpy-only online calculator
  (`docs/thermal_focus.md`)

Image quality / PSF / instrument:
- `psf/`, `guider/`, `camera/`, `nightlyiq/` (image quality image-by-image for a
  given `day_obs`, combining science-image PSF metrics with guider/AOS/pointing
  diagnostics), `blocks/`

Optical design / prescription (no data needed):
- `optics/` — batoid ray-trace studies: telecentricity, pupil geometry
- `filters/` — interference-filter design study for future narrow/medium-band
  imaging (multilayer dielectric stacks via `tmm_fast`, autograd on layer
  thicknesses); the f/1.23 beam is what limits narrow bands

Environment:
- `airflow/` — dome and telescope airflow: outside wind against the TMA top-ring sonic
  anemometers and other air-flow telemetry

Survey / astrometry / other:
- `survey/`, `wcs/`, `astrometry/`, `starcolor/`, `des/`, `alerts/`

Support:
- `value_added/` — the value-added DuckDB database of per-exposure engineering telemetry,
  derived quantities and recovered optical state, plus the builders that maintain it. A
  **service topic**: it maintains a product other topics consume, read through
  `rubinwork.products.value_added` (`docs/schema.md`, `docs/status/build_progress.md`)
- `rubinwork/` — the installable package: `common/` (shared utilities), the libraries
  moved out of the topics (`aos_state`, `open_loop`, `smatrix`), and `products/` (the
  catalog and manifest writer)
- `notes/` — working notes for Slack posts and Summit-Operations tech notes; each
  note is a self-contained dated directory, drafted in plain Markdown.
  `notes/claude-memory/` is an **archive** of old Claude notes-to-self. The rules in
  the `CLAUDE.md` files are complete; do not read the archive unless Aaron asks
- `scratch/` — work-in-progress, not yet organized

Note: `alerts/` and the top-level `output/` currently have no git-tracked content
(local/gitignored output only).

### Topic independence and shared code

The topic directories are **mostly independent lines of work** that happen to share one
git history. A session working in one topic should stay in it: do not refactor, rename,
or "fix" files in a sibling topic as a side effect of a task, and do not assume a
convention found in one topic applies in another.

Launch Claude from the **repo root**, not a subdirectory, so `common/` and git context
stay visible. Per-topic scoping comes from nested `CLAUDE.md` files, which load when
files in that subtree are touched:

- `aos/CLAUDE.md` — MIW, FAM coadds, DZ fitting, sensitivity/v-modes
- `guider/CLAUDE.md` — guider pipeline, `summit_utils` fork state, bias/streak work

Shared code lives in **`rubinwork/common/`** (`utils.py`, `telemetry_clients.py`,
`ess_telemetry.py`, `dof_telemetry.py`, `consdb_efd.py`, `visit_telemetry.py`,
`FocalPlaneInterpolator.py`, `psf_moments_consdb.py`, plus
`rubinwork/common/scripts/`). Genuinely shared helpers belong there rather than being
copied between topics.

**`rubinwork` is an installed package** (`pip install --user -e .` from the repo root,
`pyproject.toml`). New code imports `from rubinwork.common import utils`, with no
`sys.path` work. Alongside `common/` it holds the libraries moved in phase 1 of the
reorganization — `rubinwork.aos_state`, `rubinwork.open_loop` and
`rubinwork.smatrix` (`compute_smatrix`, `normalization_weights`,
`regularized_inversion`) — and `rubinwork.products` (`catalog`, `manifest`), the only
sanctioned way to reach product data.

The compatibility shims at the old paths were removed on 2026-10-24; import from
`rubinwork` only.

One coupling is real and intentional — know it before refactoring:

- The guider and the science-CCD sides of the moment comparison share one galsim-HSM
  estimator, **`rubinwork.hsm_moments`**. Changing it changes guider results. It was
  `moments_hsm` in `optatmo/code`, reached from `guider/code/` by `sys.path.insert` and so
  invisible to static import checks; phase 3a made it a library, with a shim at the old
  path. The sharing is deliberate — a second copy would confound the comparison.

`aos_state` used to be the other one: `blocks/`, `olr/`, `optatmo/`, `smatrix/`,
`thermal_focus/` and `value_added/` all reached into `aos/code` for the v-modes, the DOF
sets and the per-corner Zernike recovery. It is now `rubinwork.aos_state`, a library, so
that is no longer a cross-topic reach.

Beware one naming collision: in `aos/code/`, `common` in an import almost always means
`lsst.ts.intrinsic.wavefront.common` — an **external** package — not this repo's
`common/`. Read the full import path before acting.

## Working with Aaron

Standing rules that apply to every session in this repo, on every machine. They are
complete as written here; there is no need to consult `notes/claude-memory/` for them.

### Writing: plain, short, direct
Applies to everything you write: chat replies, code comments, docstrings, commit
messages, READMEs and docs. Aaron finds verbose, inflated prose a real problem.

- **Lead with the answer.** No preamble, no restating the question, no closing recap.
- Short sentences and common words, one idea per sentence. Cut every word that does
  not change the meaning.
- No filler or inflation: "it's worth noting", "importantly", "essentially", "in order
  to", "comprehensive", "leverage", "ensure", "seamlessly", "key insight", "delve".
- Explanations are a few plain sentences. Use headers and bullets only for content that
  is a list or a reference. Bold only for a hard rule or a warning.
- Default length: a chat answer is a few sentences unless Aaron asks for depth. Report a
  result as the number with units plus one line of interpretation, not a narrative of
  the steps you took.
- Code comments say *why*, and only where the code does not already say it. No comments
  that restate the line, no change-history comments ("now uses X", "fixed bug"), no
  banners around trivial code.
- Commit messages: one summary line of at most 72 characters; add a short body only
  when the reason is not obvious.
- Before sending, reread and cut by a third.

Bad: "This function is responsible for computing the robust scatter of the residuals,
which is an important quantity that allows us to effectively assess the fit quality."
Good: "Robust scatter (nMAD) of the fit residuals, in µm of wavefront."

### Autonomy and hard stops
Default to **acting without asking** on routine coding and analysis work that is
already well-scoped; only ask when genuinely unsure what to do. Three exceptions
are hard MUST-ASK rules, no exceptions:

1. **Deleting any files** — ask first, always.
2. **Submitting any batch job** — Slurm `sbatch` / `condor_submit` on S3DF, in
   practice `run_snake.sh --mode batch`. Never submit unasked; **show Aaron the exact
   submit command and get his explicit OK first**. With that OK, submit it yourself.
   See Batch jobs below.
3. **Connecting to SLAC / USDF from the laptop** — `ssh slacrd`, USDF,
   `/repo/main` Butler. Ask before opening the connection, or hand Aaron a
   runnable snippet to execute himself (his established preference). Local work in
   `rubin-work/` needs no permission.

### Batch jobs
**Ask, then submit.** Show Aaron the exact submit command and wait for his explicit OK;
with that OK, run it yourself. Then give him the monitoring command. Both commands are
copy-paste-ready even when you are the one running the submit, so he can follow the job
or rerun it himself.

Scope of an OK: it covers the job you showed. A **stated set** covers itself — if he
OKs "submit all three nights", submit all three without asking again. Anything he did
not picture when he said go is a new ask: a different script, different arguments, a
resubmit after a failure, or a job you thought of afterwards.

Submit only from an s3df node (`slacrd`), never from an RSP pod — there is no Slurm
there. Check first if unsure: `command -v sbatch`.

After submitting, report the job ID and the log path. The log path depends on the topic:

- **`aos/`** — one job per invocation, log `aos/logs/batch_<timestamp>.out`. The script
  does *not* print the path, so monitor the newest log. Submit:
  ```bash
  cd ~/notebooks/rubin-work/aos && ./run_snake.sh --mode batch
  ```
  Monitor:
  ```bash
  tail -f "$(ls -t ~/notebooks/rubin-work/aos/logs/batch_*.out | head -1)"
  ```
- **`guider/`** — **one job per night**, so `--day-obs A,B,C` is three submissions and
  three asks unless Aaron OKs the set. Logs are
  `guider/logs/batch_<night>_<timestamp>.out`, and the script prints each path as it
  submits. Submit:
  ```bash
  cd ~/notebooks/rubin-work/guider && ./run_snake.sh --day-obs 20260706 --mode batch
  ```
  Monitor:
  ```bash
  tail -f "$(ls -t ~/notebooks/rubin-work/guider/logs/batch_20260706_*.out | head -1)"
  ```

Also useful alongside the tail: `squeue -u roodman` for queue state. For a local
(non-batch) detached run, the log is `logs/run_<timestamp>.log` (`aos/`) or
`logs/run_<tag>_<timestamp>.log` (`guider/`, which prints it).

### Running a study to completion
When Aaron asks for a study pass to run "to the end", do every step in the prompt before
ending your turn.

1. Don't end your turn to report intermediate results, to ask a question the prompt
   already answers, or to wait for a job. A short progress line is fine; then keep going.
2. Long jobs (over about 5 minutes):
   - run them with the Bash tool's `run_in_background`, so the harness notifies you when
     they finish;
   - never use a shell `&` or `nohup` alone: you are not notified when those finish;
   - one notification per step, not per chunk: launch a single driver script
     (`run_in_background`) that splits the step into chunks (per donut side, per
     detector), runs them in parallel internally, and exits when all are done. Don't
     launch one background task per chunk;
   - never poll in the conversation (sleep, check, repeat). If you must wait on
     something the harness can't track, use one Monitor until-loop.
3. Commit after each step (code plus a short Log line), so a stop loses nothing. Push at
   the end, and at least every couple of hours.
4. If a step fails, fix it if you can. If you can't, record why in the Log, skip it, and
   continue with the steps that don't depend on it.
5. Stop early only for: a deletion that isn't pre-approved, a batch submission that
   isn't pre-approved, a result that contradicts the premise of the remaining steps, or a
   question the prompt really can't answer. Even then, first finish every independent
   step.
6. If the context window gets tight, write the state to the study Log (done, running,
   next) and commit, then continue.
7. End with the full report the prompt asks for, and only once every step is done or
   recorded as skipped with a reason.
8. Where a study keeps them, a pass updates `findings.md`, `figure_index.csv` and the
   conventions in `method.md` before it finishes.
9. Report-back copy commands for study output are one `rsync` mirroring the study's
   `output/` tree, excluding `images/` and `*_isr_bin4/`, not per-file copies.

### Commands handed to Aaron
Give the **full copy-paste-ready command — no `...`, no `<placeholder>`, no
abbreviation**. Spell out the entire seq_num list, the full collection name, every
argument. If a value is genuinely unknown, ask for it rather than leaving an
ellipsis.

Two things to get right in those commands:
- **Repo sync:** say "run your gitpull script", not `git pull` — Aaron uses his own
  `gitpull` wrapper. Claude's own commits/pushes still use git
  directly.
- **Python interpreter:** MacPorts `/opt/local/bin/python3` on the laptop; bare
  `python` on the RSP / USDF, where the stack interpreter is on PATH and the
  MacPorts binary does not exist.
- **Aaron's interactive shells already set up the LSST stack via `.bashrc`** — do
  not prepend `source .../loadLSST.bash && setup lsst_distrib` to snippets he runs
  himself.

### Paths across environments
Use the `/sdf/group/rubin/u/roodman/LSST/...` form in any code or config that might
run in batch — it resolves identically in the RSP notebook, the RSP terminal, and on
slaciana/sdfiana batch nodes. The `/home/r/roodman/u/LSST/...` form is **RSP-only**
and silently fails in a Slurm job. Where the stack sets
`$TS_CONFIG_MTTCS_DIR`, prefer it and keep the hardcoded path as fallback.

### EFD and ConsDB time scales
**Any new code that reads the EFD checks the time scale of every timestamp it compares.**
ConsDB and value-added `obs_start`, `obs_end` and `obs_start_mjd` are TAI; the raw EFD index
is UTC, 37 s behind. Convert TAI to UTC (`Time(x, scale='tai').utc`) before building a
window or an as-of match, and leave `convert_influx_index=False` (the default): `True`
labels every EFD sample 37 s early. Say in a comment which scale each time is in. The
audit and its numbers: `aos/docs/telemetry.md` section 7.

### Reporting numbers
**Every numerical value carries (a) the name of the quantity and (b) its units** —
or an explicit "dimensionless" with the ratio's numerator and denominator named. No
bare numbers, ever: not in prose, tables, captions, plot labels, print statements,
or commit messages. In particular:

- Ratios: `sigma_emp/sigma_RLM = 8.5 (dimensionless; empirical over formal
  coefficient error)`, not "inflation 8.5".
- Correlations: give the statistic, both variables with units, and `n`.
- chi2: always as `chi2/dof`, with dof stated.
- Fractions: say *of what*, and say **power vs amplitude** explicitly — they differ
  by a square.
- Angles/field: give deg and the frame (OCS/CCS).
- Tables: units in the header row once, not per cell.

### Fitting AOS data
Prefer **robust** methods over plain OLS for Zernike/DZ correlations, corner
comparisons, and calibration lines — and **ask which robust method** before
implementing rather than defaulting to OLS. Defaults if he
doesn't specify: **Huber** for linear fits (statsmodels `RLM(y, X, M=HuberT())`, as
in `aos/code/dz_fitting.py`); report **both** Pearson r and Spearman rho for
correlations; `nmad(residuals)` for robust scatter RMS.

### Context hygiene (cost control)
Every turn re-reads the whole conversation, so tokens pulled into context are paid for
on every later call. Keep it small:

- Locate code with `rg`/`grep` first; Read with `offset`/`limit` for the section needed,
  not whole files. Do not re-read a file already read this session unless it changed.
- **Never Read a `.ipynb` whole** — outputs and embedded images are huge. Extract the
  code with `jupyter nbconvert --to script --stdout <nb>.ipynb` or
  `jq -r '.cells[] | select(.cell_type=="code") | .source | join("")' <nb>.ipynb`.
- Pipe long command output through `head`, `tail` or `grep`; never `cat` logs, large
  CSV/parquet dumps or notebook JSON. For a failing test or pipeline run, show only the
  tail of the log.
- Data products and logs (`output/`, `logs/`, `*.parquet`, `*.fits`): when a task needs
  them, look with `tail`/`grep` or a short Python summary (`df.shape`, `df.columns`,
  `df.describe()`, a few rows) rather than reading the whole file.
- Long reference docs (handoffs, equation docs): grep for the section the task needs.
- Batch independent tool calls; stop at natural checkpoints and summarize rather than
  iterating indefinitely. Before ending a multi-phase task, write status and next steps
  into its plan file so the next phase can start in a fresh session.

## Conventions

### Studies, libraries and products
Three kinds of code (`notes/status/organization_plan.md` section 2):

- **study** — answers one question, usually by plotting product data. A directory
  `<topic>/<study>/` with `study.md` (front matter, Question, Current answer, Log),
  `code/`, `notebooks/`, `figures/` (the few committed PNGs the Log cites) and `output`,
  a gitignored symlink to `<data root>/studies/<topic>/<study>/`. Nothing imports a
  study, and a study never reads another study's output.
- **library** — `rubinwork/`, imported, writes no data. Never imports a product.
- **product** — `rubinwork/products/<name>/`, writes data in variants and dated builds
  with a manifest. Read only through `rubinwork.products.catalog`, never by building a
  path. A configuration change is a new variant in its `variants.yaml`.

Each study run writes into a dated directory made by
`rubinwork.common.study_run("<topic>/<study>", "<label>")`, whose `run.json` records the
git commit, the command and the product builds read.

`STUDIES.md`, `PRODUCTS.md` and `PRODUCT_MAP.md` at the repo root are generated
(`python -m rubinwork.studies index`, `python -m rubinwork.products.catalog index`,
`python -m rubinwork.studies map`; `/review` runs all three); never edit them by hand.
What each product is: `rubinwork/products/README.md`. `/review` also rebuilds the HTML site,
`site/index.html` at the repo root (`python -m rubinwork.studies site`), gitignored.

Most topics are not yet in this layout: their code is still in `<topic>/code/<study>/`,
notebooks in `<topic>/notebooks/<study>/`, docs in `<topic>/docs/studies/` and output in
`<topic>/output/<study>/`. Work there keeps the old layout until phase 5 converts the
topic; new work starts a study.

### Skills
Project skills in `.claude/skills/`:

| skill | use when |
|---|---|
| `/start-study` | before writing new analysis code: a new study, a library or a product change |
| `/wrap` | ending work on a study: Log entry, answer, status, `uses:`, commit (no push) |
| `/review` | regenerating the indexes and reporting stale studies and rule violations |
| `rubin-doc-style` | writing a README, `study.md` or any `.md`; where each kind of doc lives |
| `rubin-docstrings` | writing docstrings (Rubin DM numpydoc, units, frames) |
| `rubin-notebooks` | creating, naming or moving a notebook |

The short forms: before writing new code, **agree which study it belongs to** (ask
rather than guess; `/start-study` proposes); docs describe content, define acronyms,
and carry a status line.

### Imports
**Code imports the installed package directly, with no `sys.path` work:**

```python
from rubinwork.common.utils import nmad
from rubinwork.products import catalog
```

This works in a script, a notebook and a batch job alike, as long as
`pip install --user -e .` has been run from the repo root once per environment. A
study's script reaching its own `code/` modules runs from that directory, or adds
only that directory to `sys.path`.

**Old topic code, until the phase 5 shims go.** Topic directories are not a package,
and their scripts run as `python code/x.py`, so relative imports fail. Code there that
reaches a sibling module in the same topic uses, at the top of the file:

```python
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[N]))  # repo root
```

`N` is **2** for `<topic>/code/x.py`, **3** for `<topic>/code/<study>/x.py`. In a
notebook use `rubinwork.common.utils.repo_root()`. Do not add this idiom to new code.

Rules:
- **Never hardcode `/home/r/roodman/...` or `/sdf/...` in import bootstrapping.** The
  `/home/...` form is RSP-only and fails silently in a Slurm job.
- Genuinely shared helpers belong in `rubinwork/common/`, not copied between topics.
- Reaching into a sibling topic's `code/` is a real dependency — see
  Topic independence above before adding one.

### Code style
- Python code should follow PEP 8
- Use descriptive variable names
- Shared utility functions go in `rubinwork/common/`
- Docstrings: Rubin DM numpydoc with units on physical quantities (`rubin-docstrings` skill)
- Prefer `lsst.daf.butler` for data access on RSP
- Prefer `astropy` units and coordinates
- Use `matplotlib` for plotting (RSP standard)

### Git workflow
- Commit messages should be descriptive: "Added M1M3 force analysis notebook" not "update"
- Notebook outputs are committed to git (no stripping) so plots and commentary are preserved
- Do NOT commit large data files (FITS, Parquet, HDF5)
- When creating new notebooks, always start from `common/notebook_template.ipynb`

### RSP environment
- Code should work on the Rubin Science Platform (both Summit and USDF)
- The LSST Science Pipelines stack is available in RSP notebooks
- Butler repos are accessed via `/repo/main` (USDF) or site-specific paths
- EFD data is accessed via `lsst_efd_client`
