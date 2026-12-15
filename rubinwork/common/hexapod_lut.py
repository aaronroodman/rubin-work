"""Nominal hexapod look-up table (LUT) and the per-visit LUT difference.

The hexapod Commandable SAL Component (CSC) adds a compensation offset to every commanded
position. `lsst.ts.mthexapod.Compensation` computes it as

    offset = polyval2d(elevation, rotation, C_er) + P_az(azimuth) + P_T(temperature)
             + filter z offset,

per axis (x, y, z, u, v, w), and publishes it with its inputs in
``MTHexapod.logevent_compensationOffset``. This module re-evaluates that formula with a
fixed, *nominal* configuration so that

    ΔLUT = applied offset − nominal offset

is zero whenever the nominal configuration was running and otherwise measures how far the
LUT in use differed from it. Adding ΔLUT to the Trim gives the hexapod position relative to
the nominal LUT.

The nominal configuration is ``MTHexapod/v7/_init.yaml`` of ts_config_mttcs at tag
`NOMINAL_TAG`, read from git so that later edits to the checkout do not change it. Its LUT
is laser_rotation_elevation v23 (default since 2025-12-19) with the v0 filter offsets as
updated 2026-01-28.

Units: x, y, z in µm; u, v, w in deg; elevation, azimuth and rotation in deg; temperature
in deg C.
"""

import functools
import os
import pathlib
import subprocess

import numpy as np
import yaml
from numpy.polynomial.polynomial import polyval, polyval2d

__all__ = ['NOMINAL_TAG', 'NOMINAL_FILE', 'AXES', 'DOF_AXES', 'config_repo', 'load_config',
           'nominal_offset', 'nominal_lut_dof', 'delta_lut_dof', 'POLY_SCALE_DEG',
           'poly_terms', 'poly_design', 'scaled_to_native']

NOMINAL_TAG = 'v0.24.2'
NOMINAL_FILE = 'MTHexapod/v7/_init.yaml'

#: CSC axis order of the coefficient lists.
AXES = ('x', 'y', 'z', 'u', 'v', 'w')
#: Axis order of one hexapod's five DOF (`lut_dof0..4`, `lut_dof5..9`): z, x, y, u, v.
DOF_AXES = ('z', 'x', 'y', 'u', 'v')
#: value_added DOF block -> CSC sub-configuration.
HEXAPODS = {'m2': 'm2_config', 'camera': 'camera_config'}

_FALLBACK_REPO = '/sdf/group/rubin/u/roodman/LSST/packages/ts_config_mttcs'


def config_repo():
    """ts_config_mttcs checkout: ``$TS_CONFIG_MTTCS_DIR``, else the group-space clone."""
    return pathlib.Path(os.environ.get('TS_CONFIG_MTTCS_DIR') or _FALLBACK_REPO)


@functools.lru_cache(maxsize=8)
def load_config(tag=NOMINAL_TAG, path=NOMINAL_FILE, repo=None):
    """Hexapod CSC configuration at a ts_config_mttcs git tag.

    Parameters
    ----------
    tag : `str`, optional
        Git tag or commit of ts_config_mttcs.
    path : `str`, optional
        File in the repository.
    repo : `str` or `None`, optional
        Checkout; default `config_repo`.

    Returns
    -------
    config : `dict`
        Keys ``m2_config`` and ``camera_config``, each with ``elevation_rotation_coeffs``,
        ``azimuth_coeffs``, ``temperature_coeffs``, ``min_temperature``,
        ``max_temperature`` and ``filter_offsets``.
    """
    repo = str(repo or config_repo())
    text = subprocess.run(['git', '-C', repo, 'show', f'{tag}:{path}'], check=True,
                          capture_output=True, text=True).stdout
    return yaml.safe_load(text)


def _ranged(c, x, lo, hi):
    """`lsst.ts.mthexapod.RangedPolynomial`: polynomial inside [lo, hi], linear outside."""
    c = np.asarray(c, float)
    lin = c[1] if len(c) > 1 else 0.0
    xc = np.clip(x, lo, hi)
    return polyval(xc, c) + lin * (x - xc)


def nominal_offset(sub, elevation, rotation, azimuth, temperature, filter_name):
    """Compensation offset of one hexapod, as the CSC computes it.

    Parameters
    ----------
    sub : `dict`
        One sub-configuration of `load_config` (``m2_config`` or ``camera_config``).
    elevation, rotation, azimuth : `numpy.ndarray`
        Compensation inputs [deg], shape (n,).
    temperature : `numpy.ndarray`
        Compensation input [deg C], shape (n,). The CSC records 0 when the temperature
        term is disabled, and the term's coefficients are then zero.
    filter_name : `numpy.ndarray` of `str`
        Physical filter (``r_57``, ``i_39``, ...), shape (n,). A name absent from
        ``filter_offsets`` gives NaN in z.

    Returns
    -------
    offset : `numpy.ndarray`
        Shape (n, 6), axes `AXES`; x, y, z in µm and u, v, w in deg.
    """
    el, rot, az, temp = (np.asarray(a, float) for a in (elevation, rotation, azimuth,
                                                        temperature))
    out = np.empty((len(el), 6))
    for i in range(6):
        v = polyval2d(el, rot, np.asarray(sub['elevation_rotation_coeffs'][i], float))
        if 'azimuth_coeffs' in sub:
            v = v + polyval(az, np.asarray(sub['azimuth_coeffs'][i], float))
        if 'temperature_coeffs' in sub:
            v = v + _ranged(sub['temperature_coeffs'][i], temp, sub['min_temperature'],
                            sub['max_temperature'])
        out[:, i] = v
    fo = sub.get('filter_offsets', {})
    out[:, 2] += np.array([fo[f].get('z_offset', 0.0) if f in fo else np.nan
                           for f in np.asarray(filter_name, object)])
    return out


def nominal_lut_dof(inputs, filter_name, config=None):
    """Nominal LUT in the value_added DOF order, ``lut_dof0..9``.

    Parameters
    ----------
    inputs : `dict` [`str`, `numpy.ndarray`]
        Compensation inputs per hexapod: keys ``{m2,camera}_{elevation,rotation,azimuth,
        temperature}``, deg and deg C, each shape (n,).
    filter_name : `numpy.ndarray` of `str`
        Physical filter per visit, shape (n,).
    config : `dict` or `None`, optional
        `load_config` output; default the nominal tag.

    Returns
    -------
    lut : `numpy.ndarray`
        Shape (n, 10): M2 (z, x, y, u, v) then camera (z, x, y, u, v); µm and deg.
    """
    config = config or load_config()
    cols = []
    for hex_, sub in HEXAPODS.items():
        off = nominal_offset(config[sub], inputs[f'{hex_}_elevation'],
                             inputs[f'{hex_}_rotation'], inputs[f'{hex_}_azimuth'],
                             inputs[f'{hex_}_temperature'], filter_name)
        cols += [off[:, AXES.index(a)] for a in DOF_AXES]
    return np.column_stack(cols)


def delta_lut_dof(applied, inputs, filter_name, config=None):
    """ΔLUT = applied − nominal, shape (n, 10), in `nominal_lut_dof` order; µm and deg."""
    return np.asarray(applied, float) - nominal_lut_dof(inputs, filter_name, config)


# ---- the polynomial basis, for fitting a change to the LUT ----
POLY_SCALE_DEG = 90.0
"""Elevation and rotation are divided by this inside `poly_design`, so the powers stay O(1)."""


def poly_terms(shape, rotation=True):
    """(i, j) powers of elevation and rotation for a coefficient matrix of ``shape``.

    The constant (0, 0) is left out: visit pairs measure differences, which it cancels.
    With ``rotation=False`` only the elevation powers (j = 0) are kept.
    """
    n_el, n_rot = shape
    return [(i, j) for i in range(n_el) for j in range(n_rot if rotation else 1)
            if (i, j) != (0, 0)]


def poly_design(elevation, rotation, terms):
    """Design matrix (n, len(terms)) of (e/90)^i (t/90)^j, elevation and rotation in deg."""
    e = np.asarray(elevation, float) / POLY_SCALE_DEG
    t = np.asarray(rotation, float) / POLY_SCALE_DEG
    return np.column_stack([e ** i * t ** j for i, j in terms])


def scaled_to_native(coef, cov, terms):
    """Coefficients of `poly_design` to the CSC's polyval2d units (per deg^(i+j))."""
    s = np.array([POLY_SCALE_DEG ** -(i + j) for i, j in terms])
    return coef * s, cov * np.outer(s, s)
