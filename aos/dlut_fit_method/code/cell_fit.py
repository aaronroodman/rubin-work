"""ΔLUT from binned cell slopes: fit the LUT polynomial's derivatives to per-cell slopes.

Cells of mean elevation x mean camera rotator angle. Elevation-pair cells give dDOF/dEl,
rotator-pair cells give dDOF/dRotAng: per cell a Huber fit of DOF₂ − DOF₁ on [1, ΔEl, ΔRot]
with night-clustered errors, at least 50 pairs. Per DOF, the derivatives of
Σ c_ij El^i RotAng^j at each cell's mean (El, RotAng) are fit to the cell slopes by weighted
least squares, weights 1/(σ² + floor²), one floor per slope type set so χ²/dof = 1.
Camera axes use both cell types (v23 terms; Cam dz elevation terms and a linear rotator
slope); M2 axes the elevation cells, elevation powers 1-4.

Elevation pairs from the variant named (22/12 or 10/8); rotator pairs in Camera 5/5 from
``v23post-2step``, every pair passing the rotator cut (both-cut pairs included).

Run from the repo root: ``python aos/dlut_fit_method/code/cell_fit.py``; writes the cell
tables, coefficients, ``score.csv`` and ``cell_fit.pdf`` into a ``cell_fit`` run directory.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.backends.backend_pdf import PdfPages

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as EV  # noqa: E402
import score as SC  # noqa: E402
from rubinwork import visit_pairs as VP  # noqa: E402
from rubinwork.common import hexapod_lut, study_run  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402
from rubinwork.products.visit_pairs_lut.builders.build import AXIS_DOF  # noqa: E402

ELEVATION_SOURCES = {"22/12": "v23post-el22_12-rot5_5", "10/8": "v23post-el10_8-rot5_5"}
ROTATOR_SOURCE = "v23post-2step"
EL_EDGES = [25, 35, 45, 55, 65, 75, 85]
MIN_PAIRS = 50
BASE_LUT_TAG = "v0.24.2"


def rot_edges(el_lo, kind):
    """Rotator cell edges [deg] for one elevation band and cell type."""
    if kind == "elevation":
        return list(range(-80, 81, 20))
    if el_lo < 35:
        return [-80, -40, 0, 80]
    if el_lo < 45:
        return list(range(-80, 81, 20))
    return list(range(-80, 81, 10))


def with_mid(p):
    return p.assign(emid=p.el_1_deg + 0.5 * p.d_el_deg, rmid=p.rot_1_deg + 0.5 * p.d_rot_deg)


def cell_slopes(pairs, kind, dofs):
    """One row per (cell, DOF): the slope on ΔEl (elevation) or ΔRot (rotator), its
    night-clustered error, and the cell's mean El and RotAng [deg]."""
    k = 1 if kind == "elevation" else 2
    rows = []
    for lo, hi in zip(EL_EDGES[:-1], EL_EDGES[1:]):
        edges = rot_edges(lo, kind)
        for r0, r1 in zip(edges[:-1], edges[1:]):
            c = pairs[(pairs.emid >= lo) & (pairs.emid < hi) & (pairs.rmid >= r0)
                      & (pairs.rmid < r1)]
            if len(c) < MIN_PAIRS:
                continue
            X = sm.add_constant(np.column_stack([c.d_el_deg, c.d_rot_deg]))
            for d in dofs:
                y = c[f"d_need_dof{d}"].to_numpy(float)
                ok = np.isfinite(y)
                if ok.sum() < MIN_PAIRS:
                    continue
                f = sm.RLM(y[ok], X[ok], M=sm.robust.norms.HuberT()).fit()
                cov = VP.huber_cluster_cov(X[ok], y[ok], c.day_obs.to_numpy()[ok], f.params,
                                           f.scale)
                rows.append({"kind": kind, "dof": d, "el_lo": lo, "el_hi": hi, "rot_lo": r0,
                             "rot_hi": r1, "n": int(ok.sum()), "el": c.emid[ok].mean(),
                             "rot": c.rmid[ok].mean(), "slope": f.params[k],
                             "err": float(np.sqrt(cov[k, k]))})
    return pd.DataFrame(rows)


def derivative_design(el, rot, terms, kind):
    """d/dEl or d/dRotAng [per deg] of the scaled terms (El/90)^i (RotAng/90)^j."""
    s = hexapod_lut.POLY_SCALE_DEG
    e, t = np.asarray(el, float) / s, np.asarray(rot, float) / s
    if kind == "elevation":
        cols = [i * e ** max(i - 1, 0) * t ** j / s if i else np.zeros_like(e)
                for i, j in terms]
    else:
        cols = [j * e ** i * t ** max(j - 1, 0) / s if j else np.zeros_like(e)
                for i, j in terms]
    return np.column_stack(cols)


def fit_surface(cells, terms, n_iter=30):
    """Weighted least squares of the derivatives to the cell slopes; floors per kind."""
    X = np.vstack([derivative_design(g.el, g.rot, terms, k) for k, g in cells.groupby("kind")])
    y = np.concatenate([g.slope.to_numpy() for _, g in cells.groupby("kind")])
    err = np.concatenate([g.err.to_numpy() for _, g in cells.groupby("kind")])
    kinds = np.concatenate([[k] * len(g) for k, g in cells.groupby("kind")])
    floor = {k: 0.0 for k in set(kinds)}
    for _ in range(n_iter):
        sig2 = err ** 2 + np.array([floor[k] ** 2 for k in kinds])
        w = 1.0 / sig2
        A = X.T @ (X * w[:, None])
        theta = np.linalg.solve(A, X.T @ (w * y))
        r = y - X @ theta
        for k in floor:
            m = kinds == k
            if np.sum(r[m] ** 2 / err[m] ** 2) <= m.sum():
                floor[k] = 0.0
                continue
            lo, hi = 0.0, float(np.max(np.abs(r[m]))) + float(np.max(err[m]))
            for _ in range(60):
                f = 0.5 * (lo + hi)
                lo, hi = (f, hi) if np.sum(r[m] ** 2 / (err[m] ** 2 + f ** 2)) > m.sum() \
                    else (lo, f)
            floor[k] = 0.5 * (lo + hi)
    cov = np.linalg.inv(A)
    chi2 = {k: float(np.sum(r[kinds == k] ** 2 / sig2[kinds == k]) / (kinds == k).sum())
            for k in floor}
    coef, cov_n = hexapod_lut.scaled_to_native(theta, cov, terms)
    pulls = r / np.sqrt(sig2)
    return coef, cov_n, floor, chi2, pulls


def fit_all(el_cells, rot_cells):
    base = hexapod_lut.load_config(tag=BASE_LUT_TAG)
    rows, diag = [], []
    for hexa in ("camera", "m2"):
        coeffs = base[f"{hexa}_config"]["elevation_rotation_coeffs"]
        for axis, dof in AXIS_DOF[hexa].items():
            if hexa == "camera":
                c0 = np.asarray(coeffs[hexapod_lut.AXES.index(axis)], float)
                terms = hexapod_lut.poly_terms(c0.shape, rotation=axis != "z")
                if axis == "z":
                    terms = terms + [(0, 1)]
                cells = pd.concat([el_cells[el_cells.dof == dof],
                                   rot_cells[rot_cells.dof == dof]])
            else:
                terms = [(i, 0) for i in range(1, 5)]
                cells = el_cells[el_cells.dof == dof]
            coef, cov, floor, chi2, pulls = fit_surface(cells, terms)
            for (i, j), c, e in zip(terms, coef, np.sqrt(np.diag(cov))):
                rows.append({"hexapod": hexa, "axis": axis, "dof": dof, "i": i, "j": j,
                             "coeff": c, "err": e})
            diag.append({"hexapod": hexa, "axis": axis, "n_cells": len(cells),
                         "n_terms": len(terms),
                         **{f"floor_{k}": v for k, v in floor.items()},
                         **{f"chi2dof_{k}": v for k, v in chi2.items()}})
    return pd.DataFrame(rows), pd.DataFrame(diag)


def main():
    run = study_run("aos/dlut_fit_method", "cell_fit")
    rp = with_mid(vpl.load_table("pairs", ROTATOR_SOURCE))
    rp = rp[rp.d_rot_deg.abs().between(2, 15) & (rp.d_el_deg.abs() < 5)]
    rot_cells = cell_slopes(rp, "rotator", range(5, 10))
    rot_cells.to_csv(run.path / "cells_rotator.csv", index=False)
    tables = {c: vpl.load_table("delta_coeffs", c)
              for c in ("v23post-el22_12-rot5_5", "v23post-wf10_8", "v23post-2step")}
    diags = []
    for name, src in ELEVATION_SOURCES.items():
        ep = with_mid(vpl.load_table("pairs", src))
        ep = ep[ep.kind == "elevation"]
        el_cells = cell_slopes(ep, "elevation", range(10))
        el_cells.to_csv(run.path / f"cells_elevation_{name.replace('/', '_')}.csv",
                        index=False)
        coeffs, diag = fit_all(el_cells, rot_cells)
        label = f"cells, elevation {name} + rotator 5/5"
        coeffs.to_csv(run.path / f"coeffs_{name.replace('/', '_')}.csv", index=False)
        tables[label] = coeffs
        diags.append(diag.assign(elevation=name))
    diag = pd.concat(diags, ignore_index=True)
    diag.to_csv(run.path / "fit_diagnostics.csv", index=False)
    t = SC.score_table(tables)
    t.to_csv(run.path / "score.csv", index=False)
    med = t[["needed"] + list(tables)].median()
    av = t[t.band == "all rotator"][["at_deg", "needed"] + list(tables)]
    pd.set_option("display.width", 250)
    print(diag.round(4).to_string(index=False))
    print(t.round(3).to_string(index=False))
    print("\nmedian AOS FWHM left over all rows (arcsec):\n" + med.round(4).to_string())
    print("\nelevation pairs, all rotator angles:\n" + av.round(3).to_string(index=False))
    with PdfPages(run.path / "cell_fit.pdf") as pdf:
        EV.text_page(pdf, "ΔLUT from binned cell slopes", [
            "Cells of mean El x mean RotAng: elevation-pair cells 10 x 20 deg (El 25-85, "
            "RotAng -80 to 80), slope dDOF/dEl; rotator-pair cells 10 deg of El x 10 deg of "
            "RotAng above 45 deg El, 20 deg at 35-45, three cells at 25-35 (edges -80, -40, "
            "0, 80), slope dDOF/dRotAng. At least 50 pairs; Huber, night-clustered errors.",
            "Fit per DOF: the polynomial's derivatives at each cell's mean (El, RotAng) to "
            "the cell slopes, weights 1/(σ² + floor²), floors per slope type set so "
            "χ²/dof = 1. Camera: v23 terms, Cam dz elevation terms plus a linear rotator "
            "slope. M2: elevation powers 1-4, elevation cells only.",
            f"Elevation pairs: {ELEVATION_SOURCES}; rotator pairs: {ROTATOR_SOURCE} "
            "(Camera 5/5, both-cut pairs included).",
            "Score as in score.py. Median AOS FWHM left (arcsec): " + ", ".join(
                f"{k} {v:.3f}" for k, v in med.items()) + ".",
        ], mono="Elevation pairs, all rotator angles (AOS FWHM, arcsec):\n" +
           av.round(3).to_string(index=False) + "\n\nFloors and χ²/dof per DOF:\n" +
           diag.round(4).to_string(index=False))
        EV.score_figure(t, run.path / "score.png")
        EV.image_page(pdf, run.path / "score.png", "AOS FWHM needed and left after each ΔLUT")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
        for ax, (kind, cells) in zip(axes, (("elevation", el_cells), ("rotator", rot_cells))):
            c = cells[cells.dof == 6]
            sc = ax.scatter(c.rot, c.el, c=c.n, s=60, cmap="Blues", norm=plt.Normalize(0))
            ax.set_xlabel("mean camera rotator angle (deg)")
            ax.set_ylabel("mean elevation (deg)")
            ax.set_title(f"{kind}-pair cells used (colour: pairs)")
            ax.set_xlim(-90, 90)
            ax.set_ylim(25, 85)
            fig.colorbar(sc, ax=ax)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print(run.path)


if __name__ == "__main__":
    main()
