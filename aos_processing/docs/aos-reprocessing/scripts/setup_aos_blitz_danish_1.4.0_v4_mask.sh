#!/usr/bin/env bash
# AOS environment for the Danish 1.4 blitz campaign (RSO-1222 .. RSO-1263).
#
# This is the SHARED relocation of the original
# $WORK/aos_packages/setup_aos_wep_blitz_donut_viz_blitz_danish_1.4.0_v4_mask_model.sh,
# which lived in a personal directory. Everything here is under
# /sdf/group/rubin/shared/scichris/ so it survives account changes.
#
# Package provenance (cloned 2026-12-15, pinned by commit):
#   ts_wep    866b49cd  v17.13.0-192-g866b49cd   (was branch `blitz`)
#   donut_viz 9793073c  v4.13.0-10-g9793073      (branch tickets/RSO-1059)
#   danish    31efff26  v1.4.0-1-g31efff2        (branch v4_mask_model)
#
# !! The ts_wep `blitz` branch NO LONGER EXISTS on GitHub !! It was deleted
# between 2026-11-25 and 2026-12-15. Commit 866b49cd was preserved by cloning
# from the then-existing local checkout, so THIS CLONE IS NOW THE ONLY COPY
# reachable without GitHub support. Do not delete
# aos_packages/ts_wep_blitz without first pushing 866b49cd somewhere durable.
# A `local-origin` remote is kept on that clone for reference.
#
# donut_viz is on a TICKET branch and that is correct: tickets/RSO-1059 is ~96
# commits AHEAD of origin/blitz and is the only place FormatBlitzUnpairedTask
# and the lsstCam*UnpairedBlitz.yaml pipelines exist. Switching it to
# origin/blitz deletes the pipelines. ts_wep is the opposite case -- do not
# generalise between the two packages.

AOS=/sdf/group/rubin/shared/scichris/aos_packages

source /sdf/group/rubin/sw/w_latest/loadLSST.bash
setup lsst_distrib
setup lsst_sitcom

setup -kr "$AOS/ts_wep_blitz"
setup -kr "$AOS/donut_viz_tickets_RSO-1059"

# Only re-install danish when it is not already importable *from this checkout*.
# The editable install regenerates danish/_version.py and rebuilds
# danish/_danish*.so in place, so sourcing this while batch jobs are running
# lets a job import the package mid-write and die with
#   ImportError: cannot import name '__version__' from 'danish._version'
#   ModuleNotFoundError: No module named 'danish._danish'
#
# The check imports danish._danish (the compiled extension) with PYTHONPATH
# pinned to this checkout, which is what makes it meaningful: at this point
# EUPS has not set danish up, so a bare `import danish` resolves the stack's own
# bundled copy (which exists, reports a similar version, and LACKS the v4
# masks). It deliberately does not compare __version__: vcs-versioning derives
# that from git describe. Force with DANISH_FORCE_INSTALL=1.
_danish_want="$AOS/danish_v4_mask_model"
if [[ "${DANISH_FORCE_INSTALL:-0}" == "1" ]] || ! PYTHONPATH="$_danish_want" python -c "
import danish, danish._danish
" >/dev/null 2>&1; then
    echo "setup_aos: building danish (C++ extension, takes a few minutes)..."
    python -m pip install -e "$_danish_want"/ --no-deps
fi
unset _danish_want
setup -kr "$AOS/danish_v4_mask_model"

export LSST_ALLOW_IMPLICIT_THREADS=True

# --- sanity, cheap and worth it -------------------------------------------
# An empty DONUT_VIZ_DIR is what produces
#   No proxy ResourcePath available for eups://donut_viz/...
# and breaks getenv=True restarts.
if [[ -z "${DONUT_VIZ_DIR:-}" || -z "${TS_WEP_DIR:-}" ]]; then
    echo "setup_aos: WARNING -- TS_WEP_DIR or DONUT_VIZ_DIR is empty; eups setup failed"
fi
