"""Low-order fits of PSF quantities across the LSSTCam focal plane, in the Az/El frame.

Each visit's per-CCD PSF quantities from the Consolidated Database (ConsDB)
``ccdvisit1_quicklook`` table are fit with six terms in normalized field position
w = (x + i y) / 1.75 deg:

    q(w) = a00 + a10 w + a01 w̄ + a20 w² + a11 w w̄ + a02 w̄²

The coefficients are complex for a field of nonzero spin (ellipticity, anisotropy,
coma, trefoil, fourth-order ellipticity) and constrained to a real field for a scalar
(size, kurtosis). Positions and quantities are in the RubinTV Az/El frame of
`rubinwork.psf_shape` (+x increasing azimuth, +y increasing elevation). Second moments
are mapped from pixels to the sky with the camera model's Jacobian at each CCD centre
before that rotation.

The module also reproduces the two Z1-Z6 fits of the Times Square nightly report notebook
(``nightly_report_ts_version.ipynb``), on its own CCD selection, frame and
normalization.

Definitions, frames and the link between the two fits: ``value_added/docs/psf_field.md``.
"""
import numpy as np

from rubinwork.psf_shape import azel_rotation

__all__ = ['CORNER_DETECTORS', 'NB_EDGE_DETECTORS', 'R0_DEG', 'SPIN_TERMS', 'FIELDS',
           'camera_geometry', 'azel_angle', 'tukey_irls', 'fit_field', 'nb_zernike_basis',
           'nb_fit', 'nb_emag_from_spin', 'visit_metrics', 'column_names']

#: The 8 science CCDs at the focal-plane corners, 1.894 deg from the centre, which receive
#: almost no light: R01_S00, R03_S02, R10_S00, R14_S02, R30_S20, R34_S22, R41_S20, R43_S22.
CORNER_DETECTORS = (0, 20, 27, 65, 123, 161, 168, 188)

#: The 32 edge CCDs the nightly report notebook drops from its ellipticity fit.
NB_EDGE_DETECTORS = (0, 1, 2, 3, 18, 19, 20, 23, 64, 65, 68, 71, 155, 158, 160, 161, 185,
                     186, 187, 188, 168, 169, 176, 165, 123, 124, 120, 117, 30, 33, 27, 28)

#: Field radius that normalizes w [deg].
R0_DEG = 1.75

#: The six terms as (m, n): a_mn multiplies w^m w̄^n.
SPIN_TERMS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2))

#: Fitted fields: name -> (spin, units of the field and its coefficients).
FIELDS = {
    'eps': (2, 'dimensionless'),
    'teps': (2, 'arcsec^2'),
    't': (0, 'arcsec^2'),
    'coma': (1, 'dimensionless'),
    'tref': (3, 'dimensionless'),
    'e4': (2, 'dimensionless'),
    'kurt': (0, 'dimensionless'),
}

SIG2FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))
ARCSEC_PER_RAD = 180.0 / np.pi * 3600.0
NB_NORM_RAD = 1.9          # notebook normalization of focal-plane mm
NB_PIXEL_SCALE = 0.2       # notebook pixel scale [arcsec/pixel]
MIN_CCD = 30               # fewer CCDs than this gives NaN coefficients


def camera_geometry():
    """Centre positions and pixel-to-sky Jacobians of the 189 LSSTCam science CCDs.

    Returns
    -------
    geom : `dict` [`int`, `dict`]
        Detector id (0 to 188) -> ``{'fa': (x, y)`` field angle of the CCD centre [deg],
        DVCS axes; ``'mm': (x, y)`` focal-plane position of the centre [mm], DVCS;
        ``'jac'``: `numpy.ndarray` (2, 2) ∂(field angle)/∂(pixel) at the centre
        [arcsec/pixel]``}``.

    Notes
    -----
    From the obs_lsst camera model (afw ``PIXELS`` -> ``FIELD_ANGLE``), not the visit
    WCS. Every science CCD has yaw 0, so the Jacobian is diagonal up to the small
    radial/tangential anisotropy of the field distortion.
    """
    import lsst.geom as geom
    from lsst.afw.cameraGeom import FIELD_ANGLE, FOCAL_PLANE, PIXELS
    from lsst.obs.lsst import LsstCam

    out = {}
    for det in LsstCam.getCamera():
        i = det.getId()
        if i > 188:
            continue
        centre = geom.Point2D(det.getBBox().getCenter())
        fp = det.getTransform(PIXELS, FOCAL_PLANE).applyForward(centre)
        to_fa = det.getTransform(PIXELS, FIELD_ANGLE)
        fa = to_fa.applyForward(centre)
        out[i] = {'fa': (np.degrees(fa.getX()), np.degrees(fa.getY())),
                  'mm': (fp.getX(), fp.getY()),
                  'jac': np.asarray(to_fa.getJacobian(centre)) * ARCSEC_PER_RAD}
    return out


def azel_angle(rot_tel_pos_deg):
    """Rotation angle ψ from DVCS to Az/El [rad]: Az/El vectors are R(ψ) times DVCS ones.

    Parameters
    ----------
    rot_tel_pos_deg : `float`
        Camera rotator angle [deg] (ConsDB ``physical_rotator_angle``).

    Returns
    -------
    psi : `float`
        ψ = −(90 deg + rotator angle), in radians, wrapped to (−π, π].
    """
    r = azel_rotation(rot_tel_pos_deg)
    return float(np.arctan2(r[1, 0], r[0, 0]))


def tukey_irls(a, q, clip=3.0, max_iter=50, tol=1e-6):
    """Least-squares fit with Tukey bisquare reweighting, real or complex.

    Parameters
    ----------
    a : `numpy.ndarray`
        Design matrix, shape (n, p), real or complex.
    q : `numpy.ndarray`
        Data, shape (n,), real or complex; complex data needs a complex `a`.
    clip : `float`, optional
        Tukey cutoff in units of the robust scale.
    max_iter : `int`, optional
        Most reweighting passes.
    tol : `float`, optional
        Stop when no coefficient changes by more than this (units of the coefficients).

    Returns
    -------
    coef : `numpy.ndarray`
        Coefficients, shape (p,).
    weights : `numpy.ndarray`
        Final Tukey weights, shape (n,), 0 for rejected points.

    Notes
    -----
    For real data this is the loop of the nightly report notebook's ``fit_zernike_irls``:
    scale ŝ = 1.4826 median|r − median r|. For complex data ŝ = median|r| / sqrt(ln 2),
    the robust root mean square of |r| for a circular Gaussian. Points with
    |r| ≥ clip·ŝ get weight 0.
    """
    is_complex = np.iscomplexobj(q)
    coef = np.linalg.lstsq(a, q, rcond=None)[0]
    w = np.ones(len(q))
    for _ in range(max_iter):
        old = coef
        r = q - a @ coef
        if is_complex:
            s = np.median(np.abs(r)) / np.sqrt(np.log(2.0))
        else:
            s = 1.4826 * np.median(np.abs(r - np.median(r)))
            if s < 1e-12:
                s = np.std(r)
        if s < 1e-12:
            break
        u = np.abs(r) / (clip * s)
        w = np.where(u < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        aw = a.conj().T * w
        coef = np.linalg.solve(aw @ a, aw @ q)
        if np.max(np.abs(coef - old)) < tol:
            break
    return coef, w


def _design(w, spin):
    """Design matrix for a field of this spin: complex six terms, or real six for a scalar."""
    if spin:
        return np.stack([w ** m * np.conj(w) ** n for m, n in SPIN_TERMS], 1)
    x, y = w.real, w.imag
    # q = a00 + 2 Re(a10 w) + a11 |w|^2 + 2 Re(a20 w^2), real parameters
    # [a00, Re a10, Im a10, a11, Re a20, Im a20].
    return np.stack([np.ones_like(x), 2 * x, -2 * y, x ** 2 + y ** 2,
                     2 * (x ** 2 - y ** 2), -4 * x * y], 1)


def fit_field(w, q, spin, robust=True):
    """Fit one field over the focal plane.

    Parameters
    ----------
    w : `numpy.ndarray`
        CCD positions, complex, (x + i y) / `R0_DEG` in the Az/El frame [dimensionless].
    q : `numpy.ndarray`
        The field at those positions; complex for spin > 0, real for spin 0 [any unit].
    spin : `int`
        Spin of the field: 0, 1, 2 or 3.
    robust : `bool`, optional
        Tukey IRLS (`tukey_irls`) if True, ordinary least squares if False.

    Returns
    -------
    fit : `dict`
        ``'coef'``: `dict` term name (``'a00'`` ...) -> coefficient, complex for spin > 0;
        for spin 0, ``a00`` and ``a11`` real and ``a10``, ``a20`` complex. Units of `q`.
        ``'rms'``: root mean square of |residual| over CCDs with nonzero weight.
        ``'n'``: CCDs fit. ``'n_rej'``: CCDs with zero weight. ``'frac'``: over CCDs with
        nonzero weight, 1 − Σ|r|²/Σ|q|² for spin > 0 and 1 − Σr²/Σ(q − mean q)² for spin 0
        [dimensionless]. All NaN if fewer than `MIN_CCD` finite CCDs.
    """
    good = np.isfinite(w) & np.isfinite(q)
    w, q = w[good], q[good]
    names = [f'a{m}{n}' for m, n in SPIN_TERMS]
    nan_c = np.nan + 1j * np.nan
    if len(q) < MIN_CCD:
        coef = ({k: nan_c for k in names} if spin else
                {'a00': np.nan, 'a10': nan_c, 'a11': np.nan, 'a20': nan_c})
        return {'coef': coef, 'rms': np.nan, 'n': len(q), 'n_rej': 0, 'frac': np.nan}
    a = _design(w, spin)
    if spin:
        q = q.astype(complex)
    if robust:
        c, wt = tukey_irls(a, q)
    else:
        c, wt = np.linalg.lstsq(a, q, rcond=None)[0], np.ones(len(q))
    r = q - a @ c
    keep = wt > 0
    rms = float(np.sqrt(np.mean(np.abs(r[keep]) ** 2)))
    # Spin fields: share of the mean square about zero (the mean is a pattern term).
    # Scalars: share of the variance about the CCD mean.
    ref = q[keep] if spin else q[keep] - q[keep].mean()
    frac = float(1.0 - np.sum(np.abs(r[keep]) ** 2) / np.sum(np.abs(ref) ** 2))
    if spin:
        coef = dict(zip(names, c))
    else:
        coef = {'a00': c[0], 'a10': c[1] + 1j * c[2], 'a11': c[3], 'a20': c[4] + 1j * c[5]}
    return {'coef': coef, 'rms': rms, 'n': int(len(q)), 'n_rej': int((~keep).sum()),
            'frac': frac}


def nb_zernike_basis(xn, yn):
    """Z1-Z6 (Noll) of the nightly report notebook, columns of shape (n, 6).

    Parameters
    ----------
    xn, yn : `numpy.ndarray`
        Normalized positions [dimensionless]; the notebook uses focal-plane mm / 1.9.
    """
    rho2 = xn ** 2 + yn ** 2
    return np.stack([np.ones_like(xn), 2 * xn, 2 * yn, np.sqrt(3) * (2 * rho2 - 1),
                     np.sqrt(6) * 2 * xn * yn, np.sqrt(6) * (xn ** 2 - yn ** 2)], 1)


def nb_fit(x_mm, y_mm, v):
    """The notebook's ``fit_zernike_irls(..., max_noll=6, radius=1.9)`` on one scalar.

    Parameters
    ----------
    x_mm, y_mm : `numpy.ndarray`
        DVCS focal-plane positions of the CCD centres [mm].
    v : `numpy.ndarray`
        The scalar per CCD [any unit].

    Returns
    -------
    c : `numpy.ndarray`
        Z1..Z6 coefficients, shape (6,), units of `v` per normalized unit; NaN if fewer
        than `MIN_CCD` finite CCDs.
    """
    good = np.isfinite(x_mm) & np.isfinite(y_mm) & np.isfinite(v)
    if good.sum() < MIN_CCD:
        return np.full(6, np.nan)
    z = nb_zernike_basis(x_mm[good] / NB_NORM_RAD, y_mm[good] / NB_NORM_RAD)
    return tukey_irls(z, v[good])[0]


def nb_emag_from_spin(coef, rot_tel_pos_deg):
    """First-order prediction of the notebook's Z1-Z6 of |e| from the spin-2 fit of ε.

    Parameters
    ----------
    coef : `dict` [`str`, `complex`]
        ε coefficients ``a00`` ... ``a02`` from `fit_field` (Az/El, w in units of
        `R0_DEG`) [dimensionless].
    rot_tel_pos_deg : `float`
        Camera rotator angle [deg].

    Returns
    -------
    c : `numpy.ndarray`
        Predicted notebook coefficients c1..c6 [dimensionless], basis `nb_zernike_basis`
        on DVCS mm / 1.9.

    Notes
    -----
    Expands |a00 + δ(w)| to first order in δ, so it holds only where the mean whisker
    dominates. Equations: ``value_added/docs/psf_field.md`` section 5. The notebook's
    focal-plane mm are converted at 0.0055556 deg/mm; the true 0.005552 to 0.005556 deg/mm
    changes the result by under 0.1%.
    """
    psi = azel_angle(rot_tel_pos_deg)
    a00 = coef['a00']
    u = np.conj(a00) / abs(a00)
    g = {f'a{m}{n}': u * coef[f'a{m}{n}'] * np.exp(1j * (m - n) * psi)
         for m, n in SPIN_TERMS[1:]}
    ax = g['a10'].real + g['a01'].real
    ay = g['a01'].imag - g['a10'].imag
    ar = g['a11'].real
    ac = g['a20'].real + g['a02'].real
    a_s = g['a02'].imag - g['a20'].imag
    s = R0_DEG / (NB_NORM_RAD * NB_PIXEL_SCALE * 100.0 / 3600.0)
    return np.array([abs(a00) + ar / (2 * s ** 2), ax / (2 * s), ay / (2 * s),
                     ar / (2 * np.sqrt(3) * s ** 2), a_s / (np.sqrt(6) * s ** 2),
                     ac / (np.sqrt(6) * s ** 2)])


def _num(df, col):
    if col not in df:
        return np.full(len(df), np.nan)
    return np.asarray(df[col], dtype=float)


def visit_metrics(ccd, rot_tel_pos_deg, geom):
    """All ``psf_field`` columns for one visit.

    Parameters
    ----------
    ccd : `pandas.DataFrame`
        One row per CCD: ``detector``, ``psf_ixx``, ``psf_iyy``, ``psf_ixy`` [pixel²]
        (PSF model at the CCD centre, pixel frame), ``psf_sigma`` [pixel], and optionally
        ``psf_coma_1/2``, ``psf_trefoil_1/2``, ``psf_e4_1/2``, ``psf_kurtosis``
        (per-CCD star medians of HSM standardized moments, pixel frame, dimensionless).
    rot_tel_pos_deg : `float`
        Camera rotator angle [deg].
    geom : `dict`
        `camera_geometry` output.

    Returns
    -------
    row : `dict` [`str`, `float`]
        Keyed by `column_names`.
    """
    ccd = ccd[ccd['detector'].astype(int).isin(geom.keys())]
    det = ccd['detector'].astype(int).to_numpy()
    ixx, iyy, ixy = _num(ccd, 'psf_ixx'), _num(ccd, 'psf_iyy'), _num(ccd, 'psf_ixy')
    psi = azel_angle(rot_tel_pos_deg)
    rot = azel_rotation(rot_tel_pos_deg)
    row = {'pf_rot_deg': float(rot_tel_pos_deg), 'pf_psi_deg': float(np.degrees(psi))}

    # Notebook fits: pixel moments, DVCS mm, its own CCD selections.
    mm = np.array([geom[d]['mm'] for d in det]).reshape(-1, 2)
    t_pix = ixx + iyy
    with np.errstate(invalid='ignore', divide='ignore'):
        emag_pix = np.hypot(ixx - iyy, 2 * ixy) / t_pix
    keep_nb = ~np.isin(det, NB_EDGE_DETECTORS)
    c_e = nb_fit(mm[keep_nb, 0], mm[keep_nb, 1], emag_pix[keep_nb])
    c_f = nb_fit(mm[:, 0], mm[:, 1], _num(ccd, 'psf_sigma') * SIG2FWHM * NB_PIXEL_SCALE)
    for j in range(6):
        row[f'pf_nb_emag_z{j + 1}'] = float(c_e[j])
        row[f'pf_nb_fwhm_z{j + 1}'] = float(c_f[j])

    # Spin fits: 181 CCDs, moments to the sky with J, then to Az/El.
    use = ~np.isin(det, CORNER_DETECTORS)
    det, ixx, iyy, ixy = det[use], ixx[use], iyy[use], ixy[use]
    sub = ccd[use]
    fa = np.array([geom[d]['fa'] for d in det]).reshape(-1, 2) @ rot.T
    w = (fa[:, 0] + 1j * fa[:, 1]) / R0_DEG
    jac = np.array([geom[d]['jac'] for d in det]).reshape(-1, 2, 2)
    m_pix = np.stack([np.stack([ixx, ixy], -1), np.stack([ixy, iyy], -1)], -2)
    m = rot @ jac @ m_pix @ np.transpose(jac, (0, 2, 1)) @ rot.T
    t = m[:, 0, 0] + m[:, 1, 1]
    teps = (m[:, 0, 0] - m[:, 1, 1]) + 2j * m[:, 0, 1]
    with np.errstate(invalid='ignore', divide='ignore'):
        eps = teps / t
        fwhm = SIG2FWHM * np.sqrt(np.sqrt(m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] ** 2))
    finite = np.isfinite(t)
    row['pf_n_ccd'] = int(finite.sum())
    rot_s = {s: np.exp(1j * s * psi) for s in (1, 2, 3)}
    fields = {
        'eps': eps, 'teps': teps, 't': t,
        'coma': rot_s[1] * (_num(sub, 'psf_coma_1') + 1j * _num(sub, 'psf_coma_2')),
        'tref': rot_s[3] * (_num(sub, 'psf_trefoil_1') + 1j * _num(sub, 'psf_trefoil_2')),
        'e4': rot_s[2] * (_num(sub, 'psf_e4_1') + 1j * _num(sub, 'psf_e4_2')),
        'kurt': _num(sub, 'psf_kurtosis'),
    }
    for name, (spin, _) in FIELDS.items():
        f = fit_field(w, fields[name], spin)
        for k, v in f['coef'].items():
            if np.iscomplexobj(v) or isinstance(v, complex):
                row[f'pf_{name}_{k}_re'] = float(np.real(v))
                row[f'pf_{name}_{k}_im'] = float(np.imag(v))
            else:
                row[f'pf_{name}_{k}'] = float(v)
        for k in ('rms', 'n', 'n_rej', 'frac'):
            row[f'pf_{name}_{k}'] = f[k]
    good = fwhm[np.isfinite(fwhm)]
    p05, p50, p95 = (np.percentile(good, [5, 50, 95]) if good.size
                     else (np.nan, np.nan, np.nan))
    row.update({'pf_fwhm_p05': float(p05), 'pf_fwhm_p50': float(p50),
                'pf_fwhm_p95': float(p95),
                'pf_fwhm_95_05': float(np.sqrt(max(p95 ** 2 - p05 ** 2, 0.0)))})
    return row


def column_names():
    """``psf_field`` columns -> (DuckDB type, units and meaning)."""
    cols = {'pf_rot_deg': ('DOUBLE', 'deg (ConsDB physical_rotator_angle)'),
            'pf_psi_deg': ('DOUBLE', 'deg (rotation DVCS -> Az/El, -(90 + rotator angle))'),
            'pf_n_ccd': ('INTEGER', 'dimensionless (CCDs with finite moments, of 181)')}
    for name, (spin, unit) in FIELDS.items():
        terms = ([f'a{m}{n}' for m, n in SPIN_TERMS] if spin else ['a00', 'a10', 'a11', 'a20'])
        for k in terms:
            what = f'{unit} ({name} spin-{spin} coefficient {k}, Az/El, w in units of 1.75 deg)'
            if spin or k in ('a10', 'a20'):
                cols[f'pf_{name}_{k}_re'] = ('DOUBLE', what + ', real part')
                cols[f'pf_{name}_{k}_im'] = ('DOUBLE', what + ', imaginary part')
            else:
                cols[f'pf_{name}_{k}'] = ('DOUBLE', what)
        cols[f'pf_{name}_rms'] = ('DOUBLE', f'{unit} (RMS |residual| of the {name} fit)')
        cols[f'pf_{name}_n'] = ('INTEGER', f'dimensionless (CCDs in the {name} fit)')
        cols[f'pf_{name}_n_rej'] = ('INTEGER', f'dimensionless (CCDs Tukey-rejected, {name})')
        frac = ('1 - sum|r|^2/sum|q|^2' if spin else '1 - sum r^2/sum(q - mean q)^2')
        cols[f'pf_{name}_frac'] = ('DOUBLE', f'dimensionless ({frac}, {name})')
    for p in ('p05', 'p50', 'p95'):
        cols[f'pf_fwhm_{p}'] = ('DOUBLE', f'arcsec (FWHM {p} over CCDs, determinant radius)')
    cols['pf_fwhm_95_05'] = ('DOUBLE', 'arcsec (sqrt(p95^2 - p05^2) of FWHM over CCDs)')
    for j in range(1, 7):
        cols[f'pf_nb_emag_z{j}'] = ('DOUBLE', f'dimensionless (notebook Z{j} of |e|, '
                                    '157 CCDs, pixel moments, DVCS mm/1.9)')
        cols[f'pf_nb_fwhm_z{j}'] = ('DOUBLE', f'arcsec (notebook Z{j} of FWHM, 189 CCDs, '
                                    'DVCS mm/1.9)')
    return cols
