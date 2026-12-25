# sys.path cleanup — todo for the reorg session

Status: **not started** (written 2026-12-25). Repo-wide work; belongs to the reorg session.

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
