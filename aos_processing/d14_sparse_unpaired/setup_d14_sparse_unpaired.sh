#!/usr/bin/env bash
# Environment for the d14_sparse_unpaired CWFS processing: the RSO-1224 configuration
# (Danish 1.4 sparse, unpaired blitz, v4_speed pylon mask, spider shadows).
#
# Stack pinned to w_2026_48: the pipe_base version recorded in the RSO-1224 runs'
# `packages` dataset (g483a95da16+1d4793312b) is w_2026_48's. Chris's script sourced
# w_latest, which has since moved.
#
# Packages, at the RSO-1224 commits, cloned from /sdf/group/rubin/shared/scichris/aos_packages
# (none of the three commits is on GitHub any more):
#   ts_wep    866b49cd  v17.13.0-192-g866b49cd
#   donut_viz 9793073c  v4.13.0-10-g9793073   (branch tickets/RSO-1059 at the time)
#   danish    31efff26  v1.4.0-1-g31efff2     (branch v4_mask_model), built in place
#
# danish is built in place (python setup.py build_ext --inplace) and set up with EUPS,
# which puts the checkout on PYTHONPATH; nothing is pip-installed into ~/.local.
#
# D14_TS_WEP picks the ts_wep checkout under $PKG: `ts_wep` (default, the RSO-1224 commit)
# or `ts_wep_wcs` (branch d14_sparse_unpaired_wcs, which adds the per-sensor WCS offsets to
# the zernikes metadata; plan_wcs_meta.md).
#
# Usage: [D14_TS_WEP=ts_wep_wcs] source setup_d14_sparse_unpaired.sh

PKG=/sdf/group/rubin/u/roodman/LSST/aos_processing/d14_sparse_unpaired

# The weekly loader only activates the shared conda env (lsst-scipipe-14.1.0, which holds
# w_2026_47 to w_2026_50); the EUPS tag picks the weekly.
source /sdf/group/rubin/sw/tag/w_2026_48/loadLSST.bash
setup -t w_2026_48 lsst_distrib
setup -t w_2026_48 lsst_sitcom

setup -kr "$PKG/${D14_TS_WEP:-ts_wep}"
setup -kr "$PKG/donut_viz"
setup -kr "$PKG/danish"

export LSST_ALLOW_IMPLICIT_THREADS=True

if [[ -z "${DONUT_VIZ_DIR:-}" || -z "${TS_WEP_DIR:-}" || -z "${DANISH_DIR:-}" ]]; then
    echo "setup_d14_sparse_unpaired: WARNING -- TS_WEP_DIR, DONUT_VIZ_DIR or DANISH_DIR is empty"
fi
