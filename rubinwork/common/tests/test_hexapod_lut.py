"""Tests of the nominal hexapod LUT evaluator."""

import subprocess

import numpy as np
import pytest

from rubinwork.common import hexapod_lut as hl


def _sub(c0):
    """Sub-configuration whose x..w offsets are c0[i] + elevation + 2 rotation."""
    er = [[[c, 2.0], [1.0, 0.0]] for c in c0]
    return {'elevation_rotation_coeffs': er,
            'azimuth_coeffs': [[0.0, 0.5] for _ in range(6)],
            'temperature_coeffs': [[0.0, 1.0, 1.0] for _ in range(6)],
            'min_temperature': -1.0, 'max_temperature': 1.0,
            'filter_offsets': {'r_57': {'z_offset': 0.0}, 'i_39': {'z_offset': -10.0}}}


def test_formula_and_filter():
    sub = _sub([1, 2, 3, 4, 5, 6])
    off = hl.nominal_offset(sub, [10.0], [1.0], [2.0], [0.5], np.array(['i_39']))
    # x: 1 + 10 + 2*1 + 0.5*2 + (0.5 + 0.25) = 14.75; z adds the -10 filter offset.
    assert off[0, 0] == pytest.approx(14.75)
    assert off[0, 2] == pytest.approx(16.75 - 10.0)
    assert np.isnan(hl.nominal_offset(sub, [10.0], [1.0], [2.0], [0.0],
                                      np.array(['zz']))[0, 2])


def test_temperature_is_linear_outside_range():
    # RangedPolynomial: y(max) + C1 (x - max) above the range.
    sub = _sub([0] * 6)
    a = hl.nominal_offset(sub, [0.0], [0.0], [0.0], [3.0], np.array(['r_57']))
    assert a[0, 0] == pytest.approx((1.0 + 1.0) + 1.0 * (3.0 - 1.0))


def test_dof_order_and_delta_zero():
    cfg = {'m2_config': _sub([1, 2, 3, 4, 5, 6]), 'camera_config': _sub([7, 8, 9, 10, 11, 12])}
    inp = {f'{h}_{k}': np.zeros(1) for h in ('m2', 'camera')
           for k in ('elevation', 'rotation', 'azimuth', 'temperature')}
    lut = hl.nominal_lut_dof(inp, np.array(['r_57']), cfg)
    assert lut[0].tolist() == [3, 1, 2, 4, 5, 9, 7, 8, 10, 11]     # z, x, y, u, v per hexapod
    assert np.all(hl.delta_lut_dof(lut, inp, np.array(['r_57']), cfg) == 0)


def test_nominal_reproduces_applied_event():
    """One camera compensationOffset event of 2026-07-14 00:00:20 UTC, band r."""
    try:
        cfg = hl.load_config()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip('ts_config_mttcs checkout with the nominal tag not available')
    off = hl.nominal_offset(cfg['camera_config'], [30.026664], [-0.081147], [359.806779],
                            [0.0], np.array(['r_57']))[0]
    applied = [-1774.217859, 3020.942768, -1618.630218, 0.032797, 0.019295]
    np.testing.assert_allclose(off[:5], applied, atol=2e-6)


def test_poly_design_native_units_match_polyval2d():
    """Coefficients fit on the scaled design, converted to native, evaluate the same."""
    from numpy.polynomial.polynomial import polyval2d

    terms = hl.poly_terms((4, 6))
    assert (0, 0) not in terms and len(terms) == 23
    rng = np.random.default_rng(3)
    coef = rng.normal(size=len(terms))
    el = rng.uniform(20, 90, 50)
    rot = rng.uniform(-90, 90, 50)
    scaled = hl.poly_design(el, rot, terms) @ coef
    native, _ = hl.scaled_to_native(coef, np.eye(len(terms)), terms)
    c = np.zeros((4, 6))
    for (i, j), v in zip(terms, native):
        c[i, j] = v
    np.testing.assert_allclose(polyval2d(el, rot, c), scaled, rtol=1e-10, atol=1e-10)
    assert hl.poly_terms((5, 1), rotation=False) == [(1, 0), (2, 0), (3, 0), (4, 0)]
