"""Robust noise covariance from repeated wavefront measurements.

Used by the ``fam_covariance`` and ``cwfs_covariance`` products. Import as
``from rubinwork.common import covariance``.
"""
import pathlib

import numpy as np

from rubinwork.common.utils import nmad

__all__ = ["COVM86_PATH", "covm86", "nearest_psd_cov", "ogk_cov", "robust_cov", "trio_index"]

COVM86_PATH = pathlib.Path(__file__).resolve().parent / "covM86.mat"


def robust_cov(Z):
    """Robust covariance of the columns of `Z`.

    The diagonal is nMAD^2; each off-diagonal term is
    (nMAD(a + b)^2 - nMAD(a - b)^2) / 4.

    Parameters
    ----------
    Z : `numpy.ndarray`, shape (n, p)
        Samples in rows, any unit.

    Returns
    -------
    C : `numpy.ndarray`, shape (p, p)
        In the unit of `Z`, squared.
    """
    p = Z.shape[1]
    s = np.array([nmad(Z[:, a]) for a in range(p)])
    C = np.diag(s ** 2)
    for a in range(p):
        for b in range(a + 1, p):
            C[a, b] = C[b, a] = (nmad(Z[:, a] + Z[:, b]) ** 2
                                 - nmad(Z[:, a] - Z[:, b]) ** 2) / 4
    return C


def ogk_cov(Z, n_iter=1):
    """Orthogonalized Gnanadesikan-Kettenring (OGK) robust covariance, positive definite.

    Maronna & Zamar (2002): standardize each column by its nMAD, take the pairwise robust
    correlation `robust_cov` of the standardized columns, rotate the data into that
    matrix's eigenvectors, and use the nMAD^2 of each rotated column as its variance. The
    result is positive definite by construction, and its scale is nMAD-based like
    `robust_cov`.

    One pass overestimates the variance of the weakest directions, because the eigenvectors
    of the pairwise matrix are not those of the covariance. Each further pass repeats OGK
    on the data rotated into the eigenvectors of the previous estimate; about 5 passes
    remove the bias (`aos/ogk_covariance`).

    Parameters
    ----------
    Z : `numpy.ndarray`, shape (n, p)
        Samples in rows, any unit; centre them first.
    n_iter : `int`, optional
        Number of passes.

    Returns
    -------
    C : `numpy.ndarray`, shape (p, p)
        In the unit of `Z`, squared.

    Raises
    ------
    ValueError
        If a column's nMAD is zero or not finite, for example a constant column.
    """
    s = np.array([nmad(Z[:, a]) for a in range(Z.shape[1])])
    bad = np.flatnonzero(~(np.isfinite(s) & (s > 0)))
    if bad.size:
        raise ValueError(f"ogk_cov: columns {bad.tolist()} have zero or non-finite nMAD "
                         f"(constant or empty); drop them before estimating")
    Y = Z / s
    U = robust_cov(Y)
    np.fill_diagonal(U, 1.0)
    _, E = np.linalg.eigh(U)
    lam = np.array([nmad(c) for c in (Y @ E).T]) ** 2
    C = (E * lam) @ E.T * np.outer(s, s)
    for _ in range(n_iter - 1):
        _, E = np.linalg.eigh(C)
        C = E @ ogk_cov(Z @ E) @ E.T
    return (C + C.T) / 2


def nearest_psd_cov(C, eig_floor=1e-3, n_iter=500, tol=1e-10):
    """Nearest positive-definite covariance with the same diagonal.

    Higham's alternating projections (2002) on the correlation matrix, then eigenvalues
    clipped at `eig_floor` and the unit diagonal restored. The variances of `C` are kept
    exactly; only the correlations move.

    Parameters
    ----------
    C : `numpy.ndarray`, shape (n, n)
        Symmetric covariance with a positive diagonal; may be indefinite (a robust
        pairwise estimate usually is).
    eig_floor : `float`, optional
        Smallest eigenvalue of the repaired correlation matrix (dimensionless).
    n_iter : `int`, optional
    tol : `float`, optional
        Frobenius-norm convergence of the correlation matrix.

    Returns
    -------
    C_psd : `numpy.ndarray`, shape (n, n)
        Same unit as `C`.
    n_done : `int`
        Iterations used.

    Raises
    ------
    ValueError
        If a diagonal entry of `C` is not positive and finite.
    """
    s = np.sqrt(np.diag(C))
    bad = np.flatnonzero(~(np.isfinite(s) & (s > 0)))
    if bad.size:
        raise ValueError(f"nearest_psd_cov: diagonal entries {bad.tolist()} are not "
                         f"positive and finite; drop those rows and columns first")
    R = (C + C.T) / 2 / np.outer(s, s)
    Y, dS = R.copy(), np.zeros_like(R)
    for n_done in range(1, n_iter + 1):
        Rk = Y - dS
        w, V = np.linalg.eigh(Rk)
        X = (V * np.maximum(w, eig_floor)) @ V.T
        dS = X - Rk
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        done = np.linalg.norm(Y_new - Y) < tol
        Y = Y_new
        if done:
            break
    w, V = np.linalg.eigh((Y + Y.T) / 2)
    X = (V * np.maximum(w, eig_floor)) @ V.T
    d = np.sqrt(np.diag(X))
    X = X / np.outer(d, d)
    return X * np.outer(s, s), n_done


def trio_index(day_obs, mjd, trim, max_gap_min):
    """Middle rows i of the trios (i-1, i, i+1) used for second differences.

    A trio is kept when its three rows are on one night, t(i+1) - t(i-1) is at most
    `max_gap_min`, and the Trim is identical for the three, so they sit in one FAM block.
    The rows must already be sorted by night and time.

    Parameters
    ----------
    day_obs : `numpy.ndarray`, shape (n,)
        Observing night of each row.
    mjd : `numpy.ndarray`, shape (n,)
        Time of each row, days.
    trim : `numpy.ndarray`, shape (n, m)
        Trim of each row, one column per degree of freedom.
    max_gap_min : `float`
        Largest t(i+1) - t(i-1), minutes.

    Returns
    -------
    i : `numpy.ndarray` [`int`]
        Middle-row indices; x[i+1] - 2 x[i] + x[i-1] is the second difference.
    """
    i = np.arange(1, len(day_obs) - 1)
    ok = ((day_obs[i - 1] == day_obs[i + 1])
          & ((mjd[i + 1] - mjd[i - 1]) * 1440 <= max_gap_min)
          & np.all(trim[i - 1] == trim[i], axis=1) & np.all(trim[i + 1] == trim[i], axis=1))
    return i[ok]


def covm86(path=None):
    """The old LSST simulation's corner wavefront sensor (CWFS) covariance, ``covM86.mat``.

    Parameters
    ----------
    path : `str` or `pathlib.Path`, optional
        The ``.mat`` file; default `COVM86_PATH`, the committed copy. ``covM`` in it is 76 x 76, nm^2, 4 CWFS x Noll 4-22,
        sensor-major.

    Returns
    -------
    labels : `list` [`tuple`]
        ``(sensor, j)`` of each row and column; sensor 0-3, in the file's order.
    cov : `numpy.ndarray`, shape (76, 76)
        µm^2 of wavefront.
    """
    import scipy.io
    c = scipy.io.loadmat(COVM86_PATH if path is None else path)["covM"]
    labels = [(a, j) for a in range(4) for j in range(4, 23)]
    return labels, np.asarray(c, float) / 1e6
