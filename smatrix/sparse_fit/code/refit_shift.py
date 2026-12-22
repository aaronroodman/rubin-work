"""Danish fitted shift of the saved scan donuts against ray-traced image positions.

For one DOF, refits a subset of the saved donuts (``donuts_<config>.fits``) at k = −1, 0,
+1 steps (``--ks``; the five-point −2..2 for the fitted rows) with each fit set, keeping Danish's fitted shift (dx, dy, arcsec), and traces
the same optics with `rubinwork.smatrix.tilt_sensitivity.PositionTracer`: chief ray,
ray centroid (G-tilt), chief + Noll 2, 3 (Z-tilt) and template match, µm. A stamp is
centred on its own chief ray, so the Danish position is chief + 50 µm per arcsec × shift.

The first configuration is also fit after rolling the nominal stamp one binned pixel
(20 µm = 0.4 arcsec) in +column and +row, which fixes the sign and axes of the shift.

Run from ``smatrix/sparse_fit/code``: make the run directory once, then one DOF per call::

    python refit_shift.py --setup --date 20261222
    python refit_shift.py --dof 6 --date 20261222

writes ``shift_dof_NN.npz`` into run ``<date>_refit_shift``.
"""
import argparse
import glob
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

import donut_leakage as dl
from refit_images import FWHM_TOL, OUT_ROOT, RETRY_FACTOR, _one, _setup
from rubinwork.common import study_run
from rubinwork.smatrix.tilt_sensitivity import PositionTracer

UM_PER_ARCSEC = 50.0
MEASURES = ("chief", "centroid", "ztilt", "template")


def subset(fam_every, cwfs_every, check=True):
    """Configuration names: every `fam_every`-th FAM point (both sides), every
    `cwfs_every`-th CWFS point (none if 0), and the check points if `check`."""
    names = []
    fam_pts = []
    for c in dl.configs("fam"):
        base = c[0].rsplit("_", 1)[0]
        if base not in fam_pts:
            fam_pts.append(base)
    keep = set(fam_pts[::fam_every])
    names += [c[0] for c in dl.configs("fam") if c[0].rsplit("_", 1)[0] in keep]
    if cwfs_every:
        names += [c[0] for c in dl.configs("cwfs")][::cwfs_every]
    if check:
        names += [c[0] for c in dl.configs("check")]
    return names


def files_for(dof):
    """donuts files holding `dof`, by configuration (fill runs override the first run)."""
    g = dof // 5 * 5
    runs = sorted(glob.glob(f"{OUT_ROOT}/2026111?_bf_dof{g:02d}_{g + 4:02d}")) + \
        sorted(glob.glob(f"{OUT_ROOT}/2026111?_bf_fill_dof{g:02d}_{g + 4:02d}"))
    out = {}
    for r in runs:
        for f in glob.glob(f"{r}/donuts_*.fits"):
            out[Path(f).stem.removeprefix("donuts_")] = f
    return out


def fit_set_shifts(fac, ref, idx, th, images, i0):
    """Danish fits of `images` (`images[i0]` nominal), cold start with a warm retry from
    the nominal fit if lost."""
    f0 = _one(fac, ref, idx, th, images[i0])
    res = []
    for b, img in enumerate(images):
        c = f0 if b == i0 else _one(fac, ref, idx, th, img)
        if b != i0 and (abs(c["fwhm"] - f0["fwhm"]) > FWHM_TOL
                        or c["cost"] > RETRY_FACTOR * f0["cost"]):
            w = _one(fac, ref, idx, th, img, x0=f0["x"])
            c = w if w["cost"] < c["cost"] else c
        res.append(c)
    return f0, res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dof", type=int)
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--date", default=None)
    ap.add_argument("--label", default="refit_shift")
    ap.add_argument("--fam-every", type=int, default=6)
    ap.add_argument("--cwfs-every", type=int, default=2)
    ap.add_argument("--no-check", action="store_true", help="skip the 26 check points")
    ap.add_argument("--ks", type=int, nargs="+", default=[-1, 0, 1])
    ap.add_argument("--no-template", action="store_true")
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--nchunks", type=int, default=1)
    ap.add_argument("--max-configs", type=int, default=None)
    a = ap.parse_args(argv)
    if 0 not in a.ks:
        raise SystemExit("--ks must include 0")
    if a.setup:
        print(study_run("smatrix/sparse_fit", a.label, date=a.date).path)
        return
    out = Path(OUT_ROOT) / f"{a.date or time.strftime('%Y%m%d')}_{a.label}"
    if not out.is_dir():
        raise SystemExit(f"{out} missing: run with --setup first")

    dl._init(list(range(50)), {})
    T = PositionTracer(grid_nx=256)
    files = files_for(a.dof)
    names = [n for n in subset(a.fam_every, a.cwfs_every, not a.no_check) if n in files]
    names = names[a.chunk::a.nchunks][:a.max_configs]
    fsets = list(dl.FIT_SETS)
    ks_run = list(a.ks)
    i0 = ks_run.index(0)
    n, nf, nk = len(names), len(fsets), len(ks_run)
    shift = np.full((n, nf, nk, 2), np.nan)      # arcsec, at ks_run
    fwhm = np.full((n, nf, nk), np.nan)
    cost = np.full((n, nf, nk), np.nan)
    pos = np.full((n, nk, len(MEASURES), 2), np.nan)
    thx, thy, step = np.zeros(n), np.zeros(n), np.zeros(n)
    side, inst = [], []
    roll = {}
    t0 = time.time()
    for row, name in enumerate(names):
        with fits.open(files[name]) as h:
            hdr = h[0].header
            ks = [int(k) for k in hdr["STEPS_K"].split()]
            tab = h["DOFS"].data
            i = list(tab["idof"]).index(a.dof)
            sgn = dl.stored_sign(hdr)[a.dof]
            images = [h["NOMINAL"].data.astype(float) if k == 0
                      else h["STEPS"].data[i, ks.index(k)].astype(float) for k in ks_run]
            step[row] = tab["step"][i] * sgn          # ts_ofc DOF per k
            thx[row], thy[row] = hdr["THX_DEG"], hdr["THY_DEG"]
            side.append(hdr["SIDE"].strip())
            inst.append(hdr["INSTR"].strip())
        th, fac, refs = _setup(name)
        for f, fs in enumerate(fsets):
            f0, res = fit_set_shifts(fac, refs[fs], dl.FIT_SETS[fs], th, images, i0)
            for b, c in enumerate(res):
                p = dict(zip(("flux", "dx", "dy"), c["x"][:3]))
                shift[row, f, b] = p["dx"], p["dy"]
                fwhm[row, f, b], cost[row, f, b] = c["fwhm"], c["cost"]
            if row == 0:
                for ax, lab in ((1, "col"), (0, "row")):
                    r = _one(fac, refs[fs], dl.FIT_SETS[fs], th, np.roll(images[i0], 1, ax))
                    roll[f"{fs}_{lab}"] = r["x"][1:3] - f0["x"][1:3]
        config = "fam" if inst[-1] == "LsstFamCam" else "cwfs"
        T._templates.clear()
        T._optics.clear()                    # steps differ per configuration
        for b, k in enumerate(ks_run):
            d = np.zeros(50)
            d[a.dof] = k * step[row]
            m = T.measure(T.optic(d), thx[row], thy[row], config, side[-1],
                          template=not a.no_template)
            pos[row, b] = [m.get(q, (np.nan, np.nan)) for q in MEASURES]
        if row % 20 == 0:
            print(f"dof {a.dof}: {row + 1}/{n} configurations, {time.time() - t0:.0f} s",
                  flush=True)
    tag = f"shift_dof_{a.dof:02d}" + (f"_c{a.chunk:02d}" if a.nchunks > 1 else "")
    np.savez(out / f"{tag}.npz", name=np.array(names), thx=thx, thy=thy, ks=ks_run,
             side=np.array(side), instrument=np.array(inst), step=step,
             fit_sets=np.array(fsets), shift=shift, fwhm=fwhm, cost=cost, pos=pos,
             measures=np.array(MEASURES), um_per_arcsec=UM_PER_ARCSEC,
             roll_fit_sets=np.array(list(roll)), roll_shift=np.array(list(roll.values())),
             z2_calibration=T.z2_calibration(), seconds=time.time() - t0)
    print(out / f"{tag}.npz", f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
