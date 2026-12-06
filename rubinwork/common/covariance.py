"""Robust noise covariance from repeated wavefront measurements.

Used by the ``fam_covariance`` and ``cwfs_covariance`` products. Import as
``from rubinwork.common import covariance``.
"""
import numpy as np

from rubinwork.common.utils import nmad

__all__ = ["covm86", "robust_cov", "trio_index"]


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


def covm86(path):
    """The old LSST simulation's corner wavefront sensor (CWFS) covariance, ``covM86.mat``.

    Parameters
    ----------
    path : `str` or `pathlib.Path`
        The ``.mat`` file; ``covM`` in it is 76 x 76, nm^2, 4 CWFS x Noll 4-22,
        sensor-major.

    Returns
    -------
    labels : `list` [`tuple`]
        ``(sensor, j)`` of each row and column; sensor 0-3, in the file's order.
    cov : `numpy.ndarray`, shape (76, 76)
        µm^2 of wavefront.
    """
    import scipy.io
    c = scipy.io.loadmat(path)["covM"]
    labels = [(a, j) for a in range(4) for j in range(4, 23)]
    return labels, np.asarray(c, float) / 1e6
