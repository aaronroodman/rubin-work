# Notes → tech notes

Working notes for Slack posts and Summit-Operations tech-note material. Each note is a
self-contained, dated directory. **Drafting is plain Markdown** (great for Slack);
**the tech note is `lsstdoc` LaTeX** (full power — equations, cross-refs, citations).
Markdown → LaTeX is a clean one-step `pandoc` conversion, *as long as the Markdown stays
plain* (see Conventions).

## Index

| Note | Date | Status | Slack | Target tech note |
|------|------|--------|-------|------------------|
| [aos-measured-intrinsics](aos-measured-intrinsics/) | 2026-06 | draft | — | [SOTN-006](https://github.com/lsst-so/sotn-006) (Measured Intrinsic Wavefront) |
| [aos-bounce-test-summary](aos-bounce-test-summary/) | 2026-09 | draft | — | — (elevation and rotator bounce tests) |
| [ts-ofc-rso-1007](ts-ofc-rso-1007/) | 2026-10 | draft | — | — (ts_ofc PR #124: DZ state estimator, RBR) |
| [20261122-aos-bounce-aba](20261122-aos-bounce-aba/) | 2026-11 | draft | — | — (BLOCK-T720 A–B–A bounce, 22/12 recovery) |
| [20261122-aos-elevation-pairs](20261122-aos-elevation-pairs/) | 2026-11 | draft | — | — (elevation dependence of Deviation − Trim from science visit pairs, against the bounce test) |
| [20261206-aos-bounce-aba-d14s](20261206-aos-bounce-aba-d14s/) | 2026-12 | draft | — | — (bounce tests on the Danish 1.4 sparse fit: BLOCK-T720 22/12 against d13, BLOCK-T724 camera hexapod) |
| [20261219-optatmo-jatis](20261219-optatmo-jatis/) | 2026-12 | draft | — | JATIS paper (optics and atmosphere PSF-moment wavefront fitting, against the CWFS) |

*Status:* draft → posted (Slack) → in-technote. Fill the Slack column with the message
permalink once posted.

## Layout per note

```
<YYYYMMDD>-<topic-slug>/
  note.md             # the draft (plain Markdown — Slack post + pandoc source)
  figures/            # committed PNG (Slack/Markdown) AND PDF (vector, for LaTeX)
  make_figures.py     # regenerates every figure (PNG+PDF) from pipeline outputs
  provenance.md       # param_set / mi_name, git SHA, day_obs range, stack, caveats
  convert_to_latex.sh # note.md -> <name>_body.tex (pandoc + figure/Unicode fixups)
  two_epochs.tex      # lsstdoc wrapper (title/author/abstract + \input body)
  two_epochs_body.tex # pandoc-generated body (regenerable; don't hand-edit heavily)
```

`notes/` lives at the **repo top level** on purpose: it's outside the `*/output/*`
gitignore rule, so figures are versioned (unlike everything under `<topic>/output/`).

## `notes/status/` — repo-wide working state

`notes/` proper is for **outward-facing deliverables** (Slack posts → tech notes). Plans
and working state that span the whole repo — and so belong to no single topic — go in
`notes/status/` instead, mirroring the `<topic>/docs/status/` convention. Currently:

| doc | what it holds |
|---|---|
| [`status/organization_plan.md`](status/organization_plan.md) | the plan for reorganizing the repo around products, libraries and studies: decisions, target layout, version naming, migration phases |
| [`status/memory_cleanup_plan.md`](status/memory_cleanup_plan.md) | the phased `CLAUDE.md` / memory / code-cleanup plan for this repo |
| [`status/parallel_claude_sessions.md`](status/parallel_claude_sessions.md) | running several Claude Code sessions on one working tree: what collides, git worktrees, subagents |
| [`status/item2_optical_state_build_handoff.md`](status/item2_optical_state_build_handoff.md) | the handoff that drove the three-scheme optical-state build, now [completed item 7](todos/completed-todos.md#7-open-loop-and-deviation-recovered-optical-state-for-science-visits-three-schemes): the three code findings behind its decisions, and what was rejected |
| [`status/item5_miw_pupil_model_handoff.md`](status/item5_miw_pupil_model_handoff.md) | [item 5](todos/todo-ideas.md) step A, the MIW on the v1000 pupil model: complete — the build, why the difference has no pupil-rim signature, what step B should expect, and why the `_legacy` baseline was proposed and declined |
| [`../aos/intra_extra/item7_giant_donuts_handoff.md`](../aos/intra_extra/item7_giant_donuts_handoff.md) | [item 7](todos/todo-ideas.md), giant donuts and the pupil models: state of the single-donut intra/extra Z11 test |
| [`status/ts_ofc_rso1007_handoff.md`](status/ts_ofc_rso1007_handoff.md) | ts_ofc PR #124 (RSO-1007, double-Zernike estimator and Range-Bounded Recovery): branch state, the push and review still to do, and the PR's lint and no-cosmetic-change constraints |

Topic-specific docs stay in their topic (`<topic>/docs/`), not here.

## `notes/todos/` — the Active Optics System (AOS) idea queue

Aaron's own queue of AOS work: items he intends to do, written as an idea plus collapsed
detail rather than as a specification.

| doc | what it holds |
|---|---|
| [`todos/todo-ideas.md`](todos/todo-ideas.md) | new and in-process items, each with goals, known collections, scope and answerable open questions |
| [`todos/completed-todos.md`](todos/completed-todos.md) | items delivered, with what was delivered and the original scope retained |
| [`todos/todo-style.md`](todos/todo-style.md) | how an item in the queue is written |

## Conventions

- **Draft in plain Markdown.** Do NOT use MyST directives (` ```{figure} `, `{cite}`,
  `{numref}`): `pandoc` turns those into literal junk. Plain Markdown (headings, tables,
  `![cap](figures/x.png)`, `$math$`) converts to clean LaTeX. (If you ever target Sphinx
  instead, *then* MyST is fine — but we're going LaTeX.)
- **Figures: PNG + PDF.** `make_figures.py` writes both. Markdown/Slack use the PNG; the
  LaTeX `\includegraphics{figures/x}` (no extension) picks the vector PDF.
- Commit figures here (small, and they *are* the deliverable). Never stage them under any
  `<topic>/output/` — that path is gitignored.
- Record provenance while it's fresh.

## Converting a note to `lsstdoc` LaTeX

1. Regenerate figures as PDF: `python make_figures.py`.
2. Body: `./convert_to_latex.sh` → `<name>_body.tex` (runs pandoc, drops the H1 — it
   becomes `\title` — strips `.png` so pdflatex uses the vector PDFs, drops pandoc's
   caption-less-longtable counter, and maps the Unicode glyphs to LaTeX).
3. Wrapper: an `lsstdoc` skeleton (`\documentclass[…]{lsstdoc}`, `\title`/`\author`/
   `\setDocRef`/`\setDocAbstract`, `\input{<name>_body.tex}`). The wrapper preamble
   defines the pandoc shims (`\pandocbounded`, `\tightlist`, `\real`, …) so the fragment
   compiles — see `two_epochs.tex`. Body compiles clean (tested with an `article`
   stand-in; `lsstdoc` is a superset).
4. Build with **`lsst-texmf`** ([github.com/lsst/lsst-texmf](https://github.com/lsst/lsst-texmf))
   on `TEXMFHOME`, or from a technote repo created from the `documenteer`/`lsst-texmf`
   template.

**Which series / format:** Summit-Ops/Camera tech notes come in both flavors — LaTeX
(e.g. [ctn-001](https://ctn-001.lsst.io), [ctn-002](https://ctn-002.lsst.io)) and Sphinx
([ctn-003](https://ctn-003.lsst.io)). We're using LaTeX. Established SIT-Com series is
`sitcomtn-NNN` under [github.com/lsst-sitcom](https://github.com/lsst-sitcom); operations
docs collect at [obs-ops.lsst.io](https://obs-ops.lsst.io). **Confirm the exact
operations-era handle** (LSST technote index / docs team) before reserving a number, and
copy the preamble from a known-good note in that series to match house style.
