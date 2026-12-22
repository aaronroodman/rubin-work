"""Image positions per DOF step at the field points of the sparse_fit donut scan.

For each of the 940 scan configurations (FAM and CWFS points, intra and extra) and one
DOF, the image positions of `rubinwork.smatrix.tilt_sensitivity` (chief ray, centroid,
Z-tilt, template match) of the donut, and of the in-focus star at the same field angle,
at DOF steps k × `rubinwork.smatrix.scan_points.SCAN_STEP` (k = −1, 0, +1; −2..+2 at
the 26 check points, for linearity). The optics and field points are the scan's
(`rubinwork.smatrix.scan_points.configs`, corner points in DVCS as the scan traced
them), so these are the rows of the same matrix as ``fitted_smatrix``.

Run from the repository root: make the run directory once, then one DOF per call (a batch
array task each, which must not write ``run.json`` at the same time)::

    python smatrix/tilt_rows/code/trace_rows.py --setup --date 20261222
    python smatrix/tilt_rows/code/trace_rows.py --dof 1 --date 20261222

writes ``dof_01.npz`` into run ``<date>_trace``. ``--points N`` keeps the first N
configurations of each kind, for a quick check.
"""
import argparse
import time

import numpy as np

from rubinwork.common import study_run
from rubinwork.common.utils import repo_root
from rubinwork.smatrix.scan_points import SCAN_STEP, config_kind, configs
from rubinwork.smatrix.tilt_sensitivity import PositionTracer

MEASURES = ("chief", "centroid", "ztilt", "template")
CONFIG = {"fam": "fam", "cwfs": "cwfs"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dof", type=int)
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--date", default=None)
    ap.add_argument("--points", type=int, default=None)
    ap.add_argument("--label", default="trace")
    a = ap.parse_args(argv)

    if a.setup:
        print(study_run("smatrix/tilt_rows", a.label, date=a.date).path)
        return
    out = repo_root() / "smatrix/tilt_rows/output" / f"{a.date or time.strftime('%Y%m%d')}_{a.label}"
    if not out.is_dir():
        raise SystemExit(f"{out} missing: run with --setup first")
    cfg = configs("all", corner_frame="dvcs")
    name = np.array([c[0] for c in cfg])
    thx, thy = np.array([c[1] for c in cfg]), np.array([c[2] for c in cfg])
    side, inst = np.array([c[3] for c in cfg]), np.array([c[4] for c in cfg])
    kind = np.array([config_kind(n) for n in name])
    idx = np.arange(len(kind))
    if a.points:
        idx = np.concatenate([idx[kind == k][:a.points] for k in ("fam", "cwfs", "check")])

    T = PositionTracer(grid_nx=256)
    t0 = time.time()
    n, nk = len(idx), 5
    donut = np.full((n, nk, len(MEASURES), 2), np.nan)
    focus = np.full((n, nk, 3, 2), np.nan)
    zrel_d = np.full((n, nk, 2), np.nan)
    zrel_f = np.full((n, nk, 2), np.nan)
    ks = np.arange(-2, 3)
    step = SCAN_STEP[a.dof]
    optics = {}
    focus_cache = {}
    for row, i in enumerate(idx):
        T._templates.clear()           # about 5 MB per point; each is used only here
        config = "fam" if inst[i] == "LsstFamCam" else "cwfs"
        th = (float(thx[i]), float(thy[i]))
        use = ks if kind[i] == "check" else np.array([-1, 0, 1])
        for k in use:
            if k not in optics:
                d = np.zeros(50)
                d[a.dof] = k * step
                optics[k] = T.optic(d)
            optic = optics[k]
            m = T.measure(optic, *th, config, side[i], template=True)
            ik = k + 2
            donut[row, ik] = [m[q] for q in MEASURES]
            zrel_d[row, ik] = m["zrel"]
            fkey = (th, k)
            if fkey not in focus_cache:
                f = T.measure(optic, *th, "focus")
                focus_cache[fkey] = ([f[q] for q in MEASURES[:3]], f["zrel"])
            focus[row, ik], zrel_f[row, ik] = focus_cache[fkey]
        if row % 50 == 0:
            print(f"dof {a.dof}: {row + 1}/{n} points, {time.time() - t0:.0f} s", flush=True)
    np.savez(out / f"dof_{a.dof:02d}.npz", index=idx, name=name[idx],
             thx=thx[idx], thy=thy[idx], side=side[idx], kind=kind[idx],
             instrument=inst[idx], step=step, ks=ks, donut=donut,
             focus=focus, zrel_donut=zrel_d, zrel_focus=zrel_f,
             measures=np.array(MEASURES), z2_calibration=T.z2_calibration(),
             wavelength=T.wavelength, seconds=time.time() - t0)
    print(out / f"dof_{a.dof:02d}.npz", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
