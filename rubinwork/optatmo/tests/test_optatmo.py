"""Tests for rubinwork.optatmo: frames, binning, and the v-mode basis."""
import numpy as np
import pandas as pd
import pytest

from rubinwork.optatmo import data_fit, frames, vmode_basis
from rubinwork.optatmo.jax_optatmo import MOMENT_LABELS


def test_rotate_field_round_trip():
    x, y = np.array([0.3, -1.1]), np.array([0.7, 0.2])
    a = np.deg2rad(37.0)
    xo, yo = frames.rotate_field(x, y, a)
    xb, yb = frames.rotate_field(xo, yo, -a)
    assert np.allclose([xb, yb], [x, y])


def test_dvcs_to_ccs_moments_is_an_involution():
    m = np.random.default_rng(1).normal(size=(5, 12))
    assert np.allclose(frames.dvcs_to_ccs_moments(frames.dvcs_to_ccs_moments(m)), m)


def _stars(n=60, det=10):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({'detector': det, 'x': rng.uniform(0, 4000, n),
                       'y': rng.uniform(0, 4000, n),
                       'thx_dvcs_deg': rng.uniform(0.0, 0.09, n),
                       'thy_dvcs_deg': rng.uniform(0.0, 0.09, n)})
    for k in MOMENT_LABELS:
        df[k] = rng.normal(0.1, 0.01, n)
        df[k + '_err'] = 0.01
    return df


def test_bins_stay_on_one_detector():
    a, b = _stars(det=10), _stars(det=11)
    prep = data_fit.load_and_prep(pd.concat([a, b], ignore_index=True), rot_deg=0.0)
    binned = data_fit.bin_grid(prep, cell_deg=0.10, min_n=3)
    assert set(binned['detector']) == {10, 11}
    assert binned['n'].sum() == len(prep['thx'])


def test_old_column_names_read():
    df = _stars().rename(columns={'thx_dvcs_deg': 'thx_ccs_deg',
                                  'thy_dvcs_deg': 'thy_ccs_deg'})
    prep = data_fit.load_and_prep(df, rot_deg=10.0)
    assert len(prep['thx']) > 0


def test_unit_basis_columns():
    b = {'U_eff': np.array([[3.0, 0.0], [4.0, 2.0]])}
    u = vmode_basis.unit_basis(b)
    assert np.allclose(np.linalg.norm(u['U_eff'], axis=0), 1.0)
    assert np.allclose(u['col_norm'], [5.0, 2.0])


def test_state_estimator_basis_v1():
    pytest.importorskip('lsst.ts.ofc')
    b = vmode_basis.vmode_basis()
    assert b['U_eff'].shape == (30 * 21, 34)
    # v1 column norm is the first singular value of the 50-DOF slab (µm).
    assert np.linalg.norm(b['U_eff'][:, 0]) == pytest.approx(17.43, abs=0.02)
