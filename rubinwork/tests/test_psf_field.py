"""Tests of `rubinwork.psf_field` on synthetic PSF fields over the LSSTCam geometry."""
import numpy as np
import pandas as pd
import pytest

from rubinwork import psf_field as pf
from rubinwork.psf_shape import azel_rotation


@pytest.fixture(scope='module')
def geom():
    return pf.camera_geometry()


def _w(geom, rot, dets):
    fa = np.array([geom[d]['fa'] for d in dets]) @ azel_rotation(rot).T
    return (fa[:, 0] + 1j * fa[:, 1]) / pf.R0_DEG


def _model(coef, w):
    return sum(coef[f'a{m}{n}'] * w ** m * np.conj(w) ** n for m, n in pf.SPIN_TERMS)


def _random_coef(rng, scale):
    return {f'a{m}{n}': scale * (rng.normal() + 1j * rng.normal()) for m, n in pf.SPIN_TERMS}


def test_fit_recovers_spin_terms(geom):
    rng = np.random.default_rng(1)
    dets = [d for d in geom if d not in pf.CORNER_DETECTORS]
    w = _w(geom, 17.0, dets)
    coef = _random_coef(rng, 0.02)
    fit = pf.fit_field(w, _model(coef, w), spin=2)
    for k, v in coef.items():
        assert abs(fit['coef'][k] - v) < 1e-10
    assert fit['n'] == 181 and fit['n_rej'] == 0


def test_fit_recovers_scalar_terms(geom):
    dets = [d for d in geom if d not in pf.CORNER_DETECTORS]
    w = _w(geom, -30.0, dets)
    a00, a10, a11, a20 = 0.5, 0.01 - 0.02j, 0.03, -0.004 + 0.006j
    q = a00 + 2 * (a10 * w).real + a11 * np.abs(w) ** 2 + 2 * (a20 * w ** 2).real
    c = pf.fit_field(w, q, spin=0)['coef']
    assert abs(c['a00'] - a00) < 1e-10 and abs(c['a11'] - a11) < 1e-10
    assert abs(c['a10'] - a10) < 1e-10 and abs(c['a20'] - a20) < 1e-10


def test_tukey_rejects_outlier(geom):
    rng = np.random.default_rng(2)
    dets = [d for d in geom if d not in pf.CORNER_DETECTORS]
    w = _w(geom, 0.0, dets)
    coef = _random_coef(rng, 0.02)
    q = _model(coef, w) + 0.003 * (rng.normal(size=w.size) + 1j * rng.normal(size=w.size))
    q[10] += 0.5
    fit = pf.fit_field(w, q, spin=2)
    assert fit['n_rej'] >= 1
    assert abs(fit['coef']['a00'] - coef['a00']) < 0.003


def _pixel_frame_ccd(geom, rot, eps_coef, t_arcsec2, coma_coef):
    """Per-CCD ConsDB-like rows for a PSF pattern fixed in Az/El, seen at rotator `rot`."""
    dets = np.array(sorted(geom))
    w = _w(geom, rot, dets)
    eps = _model(eps_coef, w)
    m_az = np.zeros((dets.size, 2, 2))
    m_az[:, 0, 0] = t_arcsec2 * (1 + eps.real) / 2
    m_az[:, 1, 1] = t_arcsec2 * (1 - eps.real) / 2
    m_az[:, 0, 1] = m_az[:, 1, 0] = t_arcsec2 * eps.imag / 2
    r = azel_rotation(rot)
    jinv = np.linalg.inv(np.array([geom[d]['jac'] for d in dets]))
    m_pix = jinv @ r.T @ m_az @ r @ np.transpose(jinv, (0, 2, 1))
    coma_pix = np.exp(-1j * pf.azel_angle(rot)) * _model(coma_coef, w)
    return pd.DataFrame({
        'detector': dets, 'psf_ixx': m_pix[:, 0, 0], 'psf_iyy': m_pix[:, 1, 1],
        'psf_ixy': m_pix[:, 0, 1],
        'psf_sigma': np.linalg.det(m_pix) ** 0.25,
        'psf_coma_1': coma_pix.real, 'psf_coma_2': coma_pix.imag})


@pytest.mark.parametrize('rot', [-45.7, 0.0, 50.9])
def test_sky_fixed_pattern_same_at_any_rotator(geom, rot):
    rng = np.random.default_rng(4)
    eps_coef = _random_coef(rng, 0.02)
    coma_coef = _random_coef(rng, 0.05)
    row = pf.visit_metrics(_pixel_frame_ccd(geom, rot, eps_coef, 0.36, coma_coef), rot, geom)
    for k, v in eps_coef.items():
        assert abs(row[f'pf_eps_{k}_re'] + 1j * row[f'pf_eps_{k}_im'] - v) < 1e-6
        assert abs(row[f'pf_teps_{k}_re'] + 1j * row[f'pf_teps_{k}_im'] - 0.36 * v) < 1e-6
    for k, v in coma_coef.items():
        assert abs(row[f'pf_coma_{k}_re'] + 1j * row[f'pf_coma_{k}_im'] - v) < 1e-10
    assert abs(row['pf_t_a00'] - 0.36) < 1e-6 and abs(row['pf_t_a11']) < 1e-6
    assert row['pf_n_ccd'] == 181


def test_zernike_on_components_is_the_spin_fit(geom):
    # Z1-Z6 fit to e1 and e2 separately, positions in units of R0, gives the spin
    # coefficients through the mapping of psf_field.md section 5.
    rng = np.random.default_rng(5)
    dets = [d for d in geom if d not in pf.CORNER_DETECTORS]
    w = _w(geom, 12.0, dets)
    coef = _random_coef(rng, 0.02)
    eps = _model(coef, w)
    z = pf.nb_zernike_basis(w.real, w.imag)
    c = np.linalg.lstsq(z, eps, rcond=None)[0]
    mapped = {'a00': c[0] - np.sqrt(3) * c[3], 'a11': 2 * np.sqrt(3) * c[3],
              'a10': c[1] - 1j * c[2], 'a01': c[1] + 1j * c[2],
              'a20': np.sqrt(6) * (c[5] - 1j * c[4]) / 2,
              'a02': np.sqrt(6) * (c[5] + 1j * c[4]) / 2}
    for k, v in coef.items():
        assert abs(mapped[k] - v) < 1e-10


def test_nb_emag_first_order(geom):
    # Small field terms on a dominant mean whisker: the first-order formulas reproduce an
    # ordinary least-squares Z1-Z6 fit of |e| in the notebook's frame.
    rng = np.random.default_rng(6)
    rot = 33.0
    coef = _random_coef(rng, 0.001)
    coef['a00'] = 0.08 * np.exp(0.7j)
    dets = np.array(sorted(geom))
    emag = np.abs(_model(coef, _w(geom, rot, dets)))
    mm = np.array([geom[d]['mm'] for d in dets])
    z = pf.nb_zernike_basis(mm[:, 0] / pf.NB_NORM_RAD, mm[:, 1] / pf.NB_NORM_RAD)
    c_fit = np.linalg.lstsq(z, emag, rcond=None)[0]
    c_pred = pf.nb_emag_from_spin(coef, rot)
    scale = np.abs(c_fit[1:]).max()
    np.testing.assert_allclose(c_pred[1:], c_fit[1:], atol=0.05 * scale)
    assert abs(c_pred[0] - c_fit[0]) < 1e-3


def test_column_names_match_visit_metrics(geom):
    rng = np.random.default_rng(7)
    row = pf.visit_metrics(_pixel_frame_ccd(geom, 5.0, _random_coef(rng, 0.02), 0.4,
                                            _random_coef(rng, 0.05)), 5.0, geom)
    assert set(row) == set(pf.column_names())
