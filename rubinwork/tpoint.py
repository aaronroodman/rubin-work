"""TPOINT pointing-model terms in the residual convention of the value-added ``pointing``
group, and Huber fits of their changes.

The error r is encoder-derived minus plate-solved, arcsec, in cross-elevation (toward
increasing azimuth, ΔA cos E) and elevation. A change Δc of a TPOINT term moves the mount
so that r changes by +Δc times its basis function, so the term changes that zero r
satisfy (TPOINT formulas)::

    r_xel = ΔCA + ΔIA cos E + ΔNPAE sin E + ΔAN sin A sin E + ΔAW cos A sin E
    r_el  = -ΔIE + ΔTF cos E + ΔAN cos A - ΔAW sin A

fit jointly to both axes, AN and AW shared.

Rubin's TCSpk generic terms (lsst-ts/tcspk_source_lsst_161203, ``ptermg.c``) are
evaluated as TCSpk does, including its rotator scaling: R = rotator angle [deg] ×
(π/2) / 180, half the angle in radians, so HSSR2 is sin(rotator angle) and PSR1 is linear
in half-radians. TCSpk applies a result 'S' like CA, 'E' like IE and 'Z' like TF, which
in the residual convention is::

    S: r_xel += c f        E: r_el -= c f        Z: r_el += c f

for a term of coefficient c and basis function f. Measured on sky (astrometry
lut_v24_pointing): MTAOS collOffset ca acts as +CA and ce as +IE.

Inputs are a `pandas.DataFrame` with ``altitude_deg``, ``azimuth_deg_consdb`` and
``rotator_angle_deg`` [deg] (ConsDB, as `rubinwork.products.value_added` joins them) and,
for fits, ``pointing_dxel_arcsec`` and ``pointing_del_arcsec`` [arcsec].
"""
import re

import numpy as np
import statsmodels.api as sm

__all__ = ["EPOCHS", "MODEL", "TERMS", "MAX_OFFSET", "design", "variables", "generic",
           "fit"]

# Pointing epochs since the 2026-02-17 model: (first day_obs, last day_obs, description).
EPOCHS = {"A1": (20260217, 20260418, "2026-02-17 model, no MTAOS collimation offset"),
          "A2": (20260420, 20260520, "as A1, after the 2026-04-19 S-matrix normalization "
                                     "change: the Trim's pointing uncorrected"),
          "B": (20260601, 20260714, "MTAOS collimation offset on, June-July"),
          "C": (20261026, 20261217, "MTAOS collimation offset on, after the shutdown")}
# The model in force since 2026-02-17 (MTPtg.logevent_pointingModel), arcsec.
MODEL = {"IA": -4.6218, "IE": -171.1259, "CA": 41.2552, "NPAE": 0.0, "AN": 2.4016,
         "AW": 31.1278, "TF": -46.1338}
TERMS = ["IA", "CA", "NPAE", "AN", "AW", "IE", "TF"]
# Exposures with a total offset above this are dropped, arcsec.
MAX_OFFSET = 300.0


def design(v, rotator=False):
    """Stacked (cross-el, el) design matrix of the standard TPOINT terms.

    Parameters
    ----------
    v : `pandas.DataFrame`
        Exposures; see the module docstring for the columns.
    rotator : `bool`, optional
        Add camera-rotator shapes (cos R, sin R, cos 2R, sin 2R) on each axis.

    Returns
    -------
    X : `numpy.ndarray`
        Shape ``(2 n, n_terms)``: cross-elevation rows, then elevation rows.
    y : `numpy.ndarray`
        Shape ``(2 n,)``, r in the same order, arcsec.
    names : `list` [`str`]
        Column names.
    """
    E = np.deg2rad(v.altitude_deg.to_numpy(float))
    A = np.deg2rad(v.azimuth_deg_consdb.to_numpy(float))
    n = len(v)
    z = np.zeros(n)
    xel = np.column_stack([np.cos(E), np.ones(n), np.sin(E), np.sin(A) * np.sin(E),
                           np.cos(A) * np.sin(E), z, z])
    el = np.column_stack([z, z, z, np.cos(A), -np.sin(A), -np.ones(n), np.cos(E)])
    X = np.vstack([xel, el])
    names = list(TERMS)
    if rotator:
        R = np.deg2rad(v.rotator_angle_deg.to_numpy(float))
        shapes = {"cosR": np.cos(R), "sinR": np.sin(R), "cos2R": np.cos(2 * R),
                  "sin2R": np.sin(2 * R)}
        for ax in ("xel", "el"):
            for k, s in shapes.items():
                col = np.concatenate([s, z]) if ax == "xel" else np.concatenate([z, s])
                X = np.column_stack([X, col])
                names.append(f"{ax}_{k}")
    y = np.concatenate([v.pointing_dxel_arcsec.to_numpy(), v.pointing_del_arcsec.to_numpy()])
    return X, y, names


def variables(v):
    """TCSpk input coordinates [rad]; R carries TCSpk's half-angle scaling."""
    E = np.deg2rad(v.altitude_deg.to_numpy(float))
    return {"E": E, "Z": np.pi / 2 - E,
            "R": v.rotator_angle_deg.to_numpy(float) * (np.pi / 2) / 180.0}


def generic(name, var):
    """Residual-space basis columns (xel, el) of one TCSpk P or H term, coefficient 1.

    Parameters
    ----------
    name : `str`
        Term name, e.g. ``"PSR1"``, ``"HZCR2"``, ``"HSSR2CE"``.
    var : `dict`
        From `variables`.
    """
    if name[0] == "P":
        m = re.fullmatch(r"P([SEZ])([EZR])(\d?)(?:([EZR])(\d?))?", name)
        r, c1, i1, c2, i2 = m.groups()
        f = var[c1] ** int(i1 or 1)
        if c2:
            f = f * var[c2] ** int(i2 or 1)
    else:
        m = re.fullmatch(r"H([SEZ])([SC])([EZR])(\d?)(?:([SC])([EZR])(\d?))?", name)
        r, f1, c1, i1, f2, c2, i2 = m.groups()
        fn = {"S": np.sin, "C": np.cos}
        f = fn[f1](int(i1 or 1) * var[c1])
        if c2:
            f = f * fn[f2](int(i2 or 1) * var[c2])
    z = np.zeros_like(f)
    return {"S": (f, z), "E": (z, -f), "Z": (z, f)}[r]


def fit(v, rotator=False, extra=()):
    """Huber fit of TPOINT term changes, optionally with rotator shapes or TCSpk terms.

    Parameters
    ----------
    v : `pandas.DataFrame`
        Exposures; see the module docstring.
    rotator : `bool`, optional
        Add the rotator shapes of `design`.
    extra : sequence of `str`, optional
        TCSpk generic terms to add (`generic`).

    Returns
    -------
    params, errors : `dict`
        Coefficient and its standard error per term, arcsec.
    res_xel, res_el : `numpy.ndarray`
        Residuals after the fit, arcsec.
    """
    X, y, names = design(v, rotator)
    extra = list(extra)
    if extra:
        var = variables(v)
        for t in extra:
            X = np.column_stack([X, np.concatenate(generic(t, var))])
    names = names + extra
    r = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    res = y - X @ r.params
    n = len(v)
    return dict(zip(names, r.params)), dict(zip(names, r.bse)), res[:n], res[n:]
