"""Merge the five-point Danish-shift files into Noll 2, 3 response slopes.

Reads ``shift_dof_NN[_cMM].npz`` from one ``refit_shift.py`` run. Per configuration, DOF
and fit set the Danish image position is chief + 50 µm per arcsec × fitted shift (the
stamp is centred on its own chief ray). A quadratic in the DOF through the good points
gives the image slope, µm of image per DOF unit (µm or deg, ts_ofc sign convention).
Points whose fit is lost (fwhm more than ``FWHM_TOL`` from the nominal fit's) are
dropped, as in ``merge_refit.py``. The traced measures (chief, centroid = G-tilt, ztilt)
are fitted the same way.

The slopes are converted to Noll 2, 3 µm of wavefront with the inverse of the run's
``z2_calibration`` (batoid Zernike sign, about −4.21 image µm per wavefront µm), so
`rubinwork.smatrix.field_fit.fam_smatrix` reads the output as it reads
``responses.npz``.

Output ``shift_responses.npz`` in a run directory: ``name``, ``thx``, ``thy`` (deg),
``side``, ``instrument``, ``kind`` (all fam), ``step`` (n, 50), ``z2_calibration``, and
per source (each fit set, and ``chief``, ``centroid``, ``ztilt``): ``{s}__noll`` = [2, 3],
``{s}__slope`` (n, 50, 2) µm of wavefront per DOF unit, ``{s}__img_slope`` (n, 50, 2) µm
of image per DOF unit, ``{s}__curv`` (n, 50) µm of image at the largest |DOF|,
``{s}__scatter`` (n, 50) rms µm of image about the fit, and for fit sets ``{s}__ndrop``.

Usage::

    python merge_shift.py --run 20261222_refit_shift_fam --label shift_responses
"""
import argparse
import glob

import numpy as np

import donut_leakage as dl
from refit_images import FWHM_TOL, OUT_ROOT
from rubinwork.common import study_run

TRACED = ("chief", "centroid", "ztilt")


def _fit(h, f):
    """Slope (2,), curvature and rms scatter in units of `f`, for `f` (npts, 2)."""
    deg = 2 if len(h) >= 3 else 1
    V = np.vander(h, deg + 1)
    c, *_ = np.linalg.lstsq(V, f, rcond=None)
    hm = np.max(np.abs(h))
    curv = np.linalg.norm(c[0]) * hm ** 2 if deg == 2 else np.nan
    scat = np.sqrt(np.mean(np.sum((f - V @ c) ** 2, 1))) if len(h) > deg + 1 else np.nan
    return c[-2], curv, scat


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", required=True)
    p.add_argument("--label", default="shift_responses")
    a = p.parse_args(argv)
    files = sorted(glob.glob(f"{OUT_ROOT}/{a.run}/shift_dof_*.npz"))
    if not files:
        raise SystemExit(f"no shift files in {OUT_ROOT}/{a.run}")

    fam = [c for c in dl.configs("fam")]
    index = {c[0]: i for i, c in enumerate(fam)}
    n, ndof = len(fam), 50
    d0 = np.load(files[0])
    fsets = [str(s) for s in d0["fit_sets"]]
    measures = [str(m) for m in d0["measures"]]
    cal = d0["z2_calibration"]
    calinv = np.linalg.inv(cal)
    sources = fsets + list(TRACED)
    out = dict(name=np.array([c[0] for c in fam]), thx=np.array([c[1] for c in fam]),
               thy=np.array([c[2] for c in fam]), side=np.array([c[3] for c in fam]),
               instrument=np.array([c[4] for c in fam]),
               kind=np.array(["fam"] * n), step=np.full((n, ndof), np.nan),
               z2_calibration=cal)
    for s in sources:
        out[f"{s}__noll"] = np.array([2, 3])
        out[f"{s}__img_slope"] = np.full((n, ndof, 2), np.nan)
        out[f"{s}__curv"] = np.full((n, ndof), np.nan)
        out[f"{s}__scatter"] = np.full((n, ndof), np.nan)
    for fs in fsets:
        out[f"{fs}__ndrop"] = np.full((n, ndof), -1, dtype=int)

    for f in files:
        d = np.load(f)
        if not np.allclose(d["z2_calibration"], cal):
            raise ValueError(f"{f}: z2_calibration differs from {files[0]}")
        idof = int(f.split("shift_dof_")[1][:2])
        ks = d["ks"] if "ks" in d else np.array([-1, 0, 1])   # the first subset run
        i0 = list(ks).index(0)
        u = float(d["um_per_arcsec"])
        for r, name in enumerate(d["name"]):
            if str(name) not in index:                  # CWFS and check points
                continue
            i = index[str(name)]
            step = d["step"][r]
            h = ks * step
            out["step"][i, idof] = step
            chief = d["pos"][r, :, measures.index("chief")]          # (nk, 2) µm
            for q in TRACED:
                s, c, sc = _fit(h, d["pos"][r, :, measures.index(q)])
                out[f"{q}__img_slope"][i, idof] = s
                out[f"{q}__curv"][i, idof], out[f"{q}__scatter"][i, idof] = c, sc
            for b, fs in enumerate(fsets):
                fw = d["fwhm"][r, b]
                good = np.abs(fw - fw[i0]) <= FWHM_TOL
                dpos = chief + u * d["shift"][r, b]                  # (nk, 2) µm
                s, c, sc = _fit(h[good], dpos[good])
                out[f"{fs}__img_slope"][i, idof] = s
                out[f"{fs}__curv"][i, idof], out[f"{fs}__scatter"][i, idof] = c, sc
                out[f"{fs}__ndrop"][i, idof] = np.sum(~good)

    for s in sources:
        out[f"{s}__slope"] = out[f"{s}__img_slope"] @ calinv.T
    missing = np.isnan(out["step"])
    run = study_run("smatrix/sparse_fit", a.label)
    np.savez(f"{run.path}/shift_responses.npz", **out)
    for fs in fsets:
        nd = out[f"{fs}__ndrop"]
        print(f"{fs}: scans with dropped points {np.sum(nd > 0)}, "
              f"with 2+ dropped {np.sum(nd > 1)} (of {nd.size})")
    print(f"missing (configuration, DOF) {missing.sum()} of {missing.size}; "
          f"DOF with any missing: {np.flatnonzero(missing.any(0)).tolist()}")
    print(f"wrote {run.path}/shift_responses.npz")


if __name__ == "__main__":
    main()
