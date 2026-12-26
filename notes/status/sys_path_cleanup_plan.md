# sys.path cleanup — todo for the reorg session

Status: **steps 1, 2 and 4 done 2026-12-25**; dead shim tests, the value_added sibling
inserts and the LUT-deck reaches fixed 2026-12-26; step 3 noted, not done; one cross-study
reach (bounce_tables test) waits for Aaron (Log). Repo-wide work; belongs to the reorg
session.

## Why

`rubinwork` is a pip package (`pyproject.toml`, editable install: `pip install --user -e .`
from the repo root, once per environment). Imports need no `sys.path` work (root
`CLAUDE.md`, "Imports"). Much code still carries the bootstrapping from before the
package existed:

- **165 files** call `sys.path.insert(...)`, mostly
  `sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[N]))`. By top dir:
  aos 108, rubinwork 16, thermal_focus 9, nightlyiq 7, guider 6, smatrix 5, blocks 4,
  wfs 2, optatmo 2, camera 2, wcs 1, psf 1, olr 1, astrometry 1
  (`git grep -l 'sys.path.insert' -- '*.py' '*.ipynb'`).
- **`rubinwork.common.utils.repo_root()`** still inserts the repo root into `sys.path` as a
  side effect, as well as returning the path. It is called from 72 files
  (`git grep -l 'repo_root('`): aos 34, rubinwork 21, optics 5, notes 3, and 2 or fewer
  elsewhere. About 26 calls are bare `repo_root()`, whose return value is unused: the
  old sys.path bootstrap.

The cost: imports that work only by accident of `sys.path`, invisible to static import
checks (the `rubinwork.hsm_moments` story in root `CLAUDE.md`), and a fragile dependency
on the repo's layout. The 2026-12-25 breakage is the example.
`repo_root()` found the root by a top-level `common/` directory. When 07b97592 moved
`common/` into `rubinwork/common`, every call failed. Fixed by changing the marker to
`pyproject.toml` plus `rubinwork/`, with tests in `rubinwork/common/tests/test_repo_root.py`.

## Plan

1. **`repo_root()`**: drop the `sys.path.insert` side effect so it only returns the path.
   First make every bare `repo_root()` caller import what it needs from the installed
   package instead. Update its docstring (the "Notes" still describes the two-line
   `parents[N]` idiom as the way scripts bootstrap).
2. **The `sys.path.insert` lines**: go **one topic per commit**, so a problem points at
   one topic. For each line, decide which kind it is:
   - **Redundant**: it adds the repo root, or a `parents[N]` that is the repo root, and
     the file imports only `rubinwork.*`. Delete it.
   - **Needed for the study's own code**: a study script reaching its own `code/`
     modules. Keep it, in the form `CLAUDE.md` sanctions: add only that directory.
   - **A cross-study or cross-topic reach**, importing another study's or topic's
     `code/`. Do not delete it blind. Code two studies share moves into `rubinwork/`
     (root `CLAUDE.md`). List these for Aaron rather than fixing them silently.
3. **Paths built from `repo_root()`** into the old layout (`repo_root() / 'aos' /
   'output' / ...`; about 45 calls build paths): out of scope here, apart from noting
   them. Reading product data goes through `rubinwork.products.catalog`. Fixing these is
   a per-study layout change.
4. Verify after each topic: `python -m pytest -q rubinwork` from the repo root, and
   `python -c "import <module>"` from `/tmp` for each changed script module, so nothing
   leans on the current directory. A notebook needs only its import cell to run, not
   the whole notebook.
5. Update root `CLAUDE.md` "Imports" if the rules change (e.g. `repo_root()` no longer
   touching `sys.path`).

## Constraints

- **Batch jobs**: a script that runs under Slurm must still import after the change.
  Test the import from a non-interactive shell with the stack set up, not just in the
  session. Do not submit test jobs without Aaron's OK.
- **Sibling sessions**: other sessions have uncommitted edits in the tree. Commit only
  the lines you changed (`git apply --cached` with a patch, or stage per file after
  checking `git diff`). Never `git add -A`.
- `aos/` study code uses `common` as a module name that is **not** `rubinwork.common`
  (root `CLAUDE.md`, naming collision). Read the full import path before acting.
- The laptop install must keep working. It imports from the clone through its own
  `pip install -e .`.

## Rejected (2026-12-25), so not to re-propose

- **Restoring a top-level `common/`, or a `common -> rubinwork/common` symlink, to
  satisfy the old marker.** That would be a directory whose only job is to be a marker,
  or two paths to one package. A symlink in git is also a file, and output-dir symlinks
  already cause trouble (`.gitignore`).

## Log

### 2026-12-26 — value_added inserts and the LUT-deck reaches

- `7f03ae38`: the four value_added files that put `builders/` on `sys.path` and imported
  a sibling by bare name now use package imports. The bare imports loaded
  `build_optical_state` and `build_efd_db` a second time as top-level modules. The
  builders' usage lines and the missing-database message named `value_added/code/`, which
  is gone; they now give `python -m rubinwork.products.value_added.builders.<name>`. Also
  the stale `m1m3_thermal_r2` docstring.
- `a9fbbd56`: the deck's ΔLUT and LUT figures and their binning helpers (663 lines of
  `notes/20261213-aos-lut-deck/make_figures.py`) are now
  `rubinwork.products.visit_pairs_lut.figures`, with `variant` and `out_dir` as keywords
  in place of the `VPL_VARIANT` and `OUT` globals and the `LUT_DECK_*` environment
  variables. `aos/dlut_fit_method` (`score.py`, `evaluate.py`) and `aos/astro_state`
  (`lut_22_14.py`) import it; the deck imports it back. Check: the deck's 49 figure
  functions on `v23post-cells-extrap140` and the 13 moved ones on
  `v23post-cells-22_14pt` redrawn before and after, 77 PNGs pixel-identical;
  `score.score_table()` equal (36 rows × 12 columns); the two study code paths drawn
  directly, 22 PNGs identical. `pytest rubinwork`: 630 passed, 1 skipped.

### 2026-12-25 — dead shim tests removed

Removed the 11 shim tests that had skipped since the shims went on 2026-10-24 (13 test
items: `test_coadds.py` 1, `test_miw.py` 2, `test_guider_moments.py` 4 with one
parametrized over 3 builders, `test_value_added.py` 4), plus
`test_the_notebooks_still_import_efd_db_by_bare_name`, which skipped on a missing notebook
and checked for the bare `import efd_db` the shim served. The two notebooks it lists that
still exist import the package. Also dropped the constants, helper and imports only those
tests used. `pytest rubinwork`: 628 passed, 1 skipped (was 628 passed, 15 skipped).

### 2026-12-25 — steps 1 and 2

**Step 1** (`aed0e1f6`): `repo_root()` returns the path only; a test checks it leaves
`sys.path` alone. Only one bare `repo_root()` call existed, not about 26: the test that
expects the error. No code imports a top-level repo directory as a package, so nothing
leaned on the side effect.

**Step 2**: 183 insert lines in 164 files before, 145 in 135 after. Each was classified by
evaluating the inserted directory and checking which of the file's imports resolve there.
Removed, one commit per topic:

| topic | commit | files | removed |
|---|---|---|---|
| optatmo | `09acb5e0` | 1 | inserted `optatmo/` (its comment said repo root); imports only `rubinwork` |
| olr | `068ddcca` | 1 | repo-root insert in a notebook |
| psf | `a6f5a3ac` | 1 | repo-root insert in a notebook |
| wfs | `edea696d` | 2 | repo-root inserts in two notebooks |
| blocks | `17c27af3` | 1 | two repo-root inserts and a dead `aos/code` insert (t539 notebook) |
| smatrix | `e8c024e1` | 5 | three vmode notebooks (repo root, `smatrix/code`, `aos/code`, the `code/*/` loop; none imported from); two regularized_inversion scripts (own dir, no sibling import) |
| guider | `5b3a742a` | 3 | two nightly_qa scripts (own dir, no sibling import); a repo-root insert in roi_quality |
| nightlyiq | `36f3eee9` | 2 | repo-root inserts in two notebooks |
| thermal_focus | `fd4ce604` | 3 | own dir, no sibling import |
| rubinwork | `7a815e95` | 5 | two value_added builders (own dir unused; `parents[3]` = `rubinwork/`); the notebook template's insert; the idiom in two docstrings |
| aos | `6e50644e` | 6 | own dir, no sibling import |

`import sys` (and `pathlib`/`Path`) went with an insert when nothing else used it. Each
changed script loads from `/tmp`, each changed notebook's imports run, and
`pytest rubinwork` passes after each group (628 passed, 15 skipped).

**Kept** (the form root `CLAUDE.md` allows, or not a repo path):

- 92 aos and 21 other inserts that add the file's own study `code/` and import a sibling
  from it.
- `guider/guider_atmo_sim/code/guider_atmo_night.py`: loads siblings by path, and those
  import each other by name.
- `aos/unpaired_intra_vs_extra`: the notebook and `_build_nb.py` add the study directory,
  because `thermal_selection.py` sits there rather than in `code/` (a layout fix).
- `aos/giant_donut_pupil/notebooks/hand_label_giant_donuts_v2.ipynb`: the repo-root insert
  is deliberate; its comment says the kernel may lack the rubinwork install.
- Directories outside the repo: the psfws package dir (`fetch_cp_weather.py`), the blitz
  checkout (`rubinwork/giant_donuts/fit_giant_donut.py`), the exported ts_ofc
  (`aos/aos_byvisit/code/byvisit.py`), rubin-optical-model (`obscuration_v402.py`).
- Four value_added builders and tests reaching sibling builders (`build_optical_state`,
  `build_efd_db`): converted to package imports 2026-12-26.

**For Aaron, not fixed:**

- Cross-study or cross-topic reaches:
  - The LUT-deck reaches of `aos/dlut_fit_method` and `aos/astro_state`: fixed, see the
    2026-12-26 entry.
  - `rubinwork/products/bounce_tables/tests/test_bounce_tables.py` imports study code:
    `aos/bounce/code/bounce_lib.py` (line 280) and `aos/cwfs_lut/code/bounce_compare.py`
    (lines 522, 534).
- Dead shim tests: done, see the next entry.
- A stale docstring in `m1m3_thermal_r2.py`: fixed, see the 2026-12-26 entry.

**Step 3**, noted: 12 files build a path into an `output/` directly from `repo_root()`
(e.g. `aos/intra_extra` notebooks, `smatrix/tilt_rows`, `aos/astro_state`), plus
`smatrix/vmode/notebooks/ofc_conversion_constants.ipynb`'s `_TOPIC / 'output'`.

**Step 5**: no change to root `CLAUDE.md`; its rules already match.
