"""Maximum a posteriori (MAP) optical-state recovery from double-Zernike (DZ) fits.

The solve itself is `lsst.ts.ofc.DoubleZernikeStateEstimator.dof_map`. This module
sets its inputs:

- ``noise_in_grid``: a noise covariance reordered to the estimator's (k, j) grid;
- ``prior_sigma``: the prior width of each DoF, a scale ``c`` per DoF group times the
  DoF's range;
- ``fit_scales``: the group scales ``c`` and a noise scale ``s^2`` per night, by
  maximizing the marginal likelihood of the DZ fits,
  w ~ N(0, S P S^T + s^2 N);
- ``night_noise_scales``: ``s^2`` per night with ``c`` held fixed.

The prior mean is zero: a DZ fit is measured from the current state, so the DoF are a
change from it. DoF are in the ts_ofc order and units (µm, deg for tilts).
"""

import numpy as np
from scipy.optimize import minimize

# Ten DoF groups, each with its own prior scale c. The x/y pairs share one scale by
# symmetry; the bending modes split at the closed-loop set (M1M3 1-7, M2 1-5).
PRIOR_GROUPS = {
    "M2_dz": [0], "M2_dxdy": [1, 2], "M2_rxry": [3, 4],
    "Cam_dz": [5], "Cam_dxdy": [6, 7], "Cam_rxry": [8, 9],
    "B1_1-7": list(range(10, 17)), "B1_8-20": list(range(17, 30)),
    "B2_1-5": list(range(30, 35)), "B2_6-20": list(range(35, 50)),
}
GROUP_NAMES = list(PRIOR_GROUPS)
LOG_C_BOUNDS = (np.log(1e-4), np.log(10.0))


def noise_in_grid(labels, cov, kj_grid):
    """A (k, j) covariance reordered to an estimator's ``kj_grid``.

    Parameters
    ----------
    labels : `list` [`tuple`]
        ``(k, j)`` of each row of `cov`.
    cov : `numpy.ndarray`, shape (n, n)
        µm^2 of wavefront.
    kj_grid : `list` [`tuple`]
        Target order; every entry must be in `labels`.

    Returns
    -------
    `numpy.ndarray`, shape (len(kj_grid), len(kj_grid))
    """
    idx = {tuple(int(x) for x in q): i for i, q in enumerate(labels)}
    missing = [q for q in kj_grid if tuple(q) not in idx]
    if missing:
        raise KeyError(f"covariance lacks (k, j) terms {missing}")
    o = [idx[tuple(q)] for q in kj_grid]
    return cov[np.ix_(o, o)]


def group_index(n_dof=50):
    """Group number of each DoF, ``(n_dof,)``."""
    g = np.empty(n_dof, dtype=int)
    for n, dofs in enumerate(PRIOR_GROUPS.values()):
        g[dofs] = n
    return g


def prior_sigma(ranges, c, dof_idx=None):
    """Prior width per DoF, ``c[group] * range``, physical DoF units.

    Parameters
    ----------
    ranges : `numpy.ndarray`
        Allowed range per used DoF (µm, deg).
    c : `numpy.ndarray` or `float`
        One scale per group of `PRIOR_GROUPS`, or one for all; dimensionless.
    dof_idx : `list` [`int`], optional
        ts_ofc 50-DoF index of each entry of `ranges`; all 50 by default.
    """
    c = np.broadcast_to(np.asarray(c, dtype=float), (len(PRIOR_GROUPS),))
    g = group_index(50)[list(range(50)) if dof_idx is None else list(dof_idx)]
    return c[g] * np.asarray(ranges, dtype=float)


def _night_nll(W, SPS, N, s2):
    """Negative log marginal likelihood of one night's rows of DZ fits."""
    L = np.linalg.cholesky(SPS + s2 * N)
    Z = np.linalg.solve(L, W.T)
    return 0.5 * (np.sum(Z * Z) + W.shape[0] * 2.0 * np.sum(np.log(np.diag(L))))


def _split(wavefront, night):
    keys = np.unique(night)
    return keys, [wavefront[night == k] for k in keys]


def night_noise_scales(wavefront, night, sensitivity, noise_covariance, sigma):
    """Noise scale ``s^2`` of each night at fixed prior widths, by marginal likelihood.

    Parameters
    ----------
    wavefront : `numpy.ndarray`, shape (n_visits, n_kj)
        DZ fits in the estimator's ``kj_grid`` order, µm; rows must be finite.
    night : `numpy.ndarray`, shape (n_visits,)
        Grouping key, e.g. ``day_obs``.
    sensitivity : `numpy.ndarray`, shape (n_kj, n_dof)
        µm of wavefront per DoF unit.
    noise_covariance : `numpy.ndarray`, shape (n_kj, n_kj)
        µm^2.
    sigma : `numpy.ndarray`, shape (n_dof,)
        Prior widths, DoF units.

    Returns
    -------
    s2 : `numpy.ndarray`, shape (n_visits,)
        Dimensionless, per visit (its night's value).
    by_night : `dict`
        ``night -> s^2``.
    """
    SPS = (sensitivity * sigma**2) @ sensitivity.T
    keys, Ws = _split(wavefront, night)
    by_night = {}
    for k, W in zip(keys, Ws):
        r = minimize(lambda t: _night_nll(W, SPS, noise_covariance, np.exp(t[0])), [0.0],
                     method="L-BFGS-B", bounds=[(np.log(1e-2), np.log(1e2))])
        by_night[k] = float(np.exp(r.x[0]))
    return np.array([by_night[k] for k in night]), by_night


def fit_scales(wavefront, night, sensitivity, noise_covariance, ranges, c0=0.5,
               free=None):
    """Group prior scales ``c`` and per-night noise scales ``s^2`` by marginal likelihood.

    Maximizes the likelihood of w ~ N(0, S P(c) S^T + s_n^2 N) over the visits jointly in
    log c (one per group of `PRIOR_GROUPS`) and log s_n^2 (one per night).

    Parameters
    ----------
    wavefront, night, sensitivity, noise_covariance
        As in `night_noise_scales`.
    ranges : `numpy.ndarray`, shape (50,)
        Allowed range per DoF.
    c0 : `float`, optional
        Starting value of every c, dimensionless.
    free : `list` [`str`], optional
        Groups to fit; the others stay at `c0`. All by default.

    Returns
    -------
    result : `dict`
        ``c`` (per group), ``c_err_log`` (1-sigma error of ln c from the inverse
        Hessian; nan where it is not positive), ``s2`` (``night -> s^2``), ``nll``,
        ``at_bound`` (groups whose c reached a bound).
    """
    keys, Ws = _split(wavefront, night)
    gi = group_index(len(ranges))
    names = GROUP_NAMES if free is None else list(free)
    fi = [GROUP_NAMES.index(g) for g in names]
    # Per-group S P S^T at unit c, so each evaluation only sums them.
    base = []
    for n in range(len(GROUP_NAMES)):
        cols = gi == n
        Sg = sensitivity[:, cols] * ranges[cols][None, :]
        base.append(Sg @ Sg.T)
    base = np.array(base)
    logc = np.full(len(GROUP_NAMES), np.log(c0))

    def unpack(t):
        lc = logc.copy()
        lc[fi] = t[:len(fi)]
        return lc, t[len(fi):]

    def nll(t):
        lc, ls = unpack(t)
        SPS = np.tensordot(np.exp(2 * lc), base, axes=1)
        return sum(_night_nll(W, SPS, noise_covariance, np.exp(s)) for W, s in zip(Ws, ls))

    t0 = np.r_[logc[fi], np.zeros(len(keys))]
    bounds = [LOG_C_BOUNDS] * len(fi) + [(np.log(1e-2), np.log(1e2))] * len(keys)
    r = minimize(nll, t0, method="L-BFGS-B", bounds=bounds)
    lc, ls = unpack(r.x)
    err = np.full(len(GROUP_NAMES), np.nan)
    H = _hessian(nll, r.x)
    try:
        cov = np.linalg.inv(H)
        d = np.diag(cov)[:len(fi)]
        err[fi] = np.where(d > 0, np.sqrt(np.abs(d)), np.nan)
    except np.linalg.LinAlgError:
        pass
    at_bound = [GROUP_NAMES[i] for i in fi
                if min(abs(lc[i] - LOG_C_BOUNDS[0]), abs(lc[i] - LOG_C_BOUNDS[1])) < 1e-3]
    return dict(c=dict(zip(GROUP_NAMES, np.exp(lc))), c_err_log=dict(zip(GROUP_NAMES, err)),
                s2=dict(zip(keys, np.exp(ls))), nll=float(r.fun), at_bound=at_bound,
                success=bool(r.success))


def _hessian(f, x, h=1e-3):
    """Central-difference Hessian of a scalar function."""
    n = len(x)
    H = np.empty((n, n))
    f0 = f(x)
    for i in range(n):
        for j in range(i, n):
            e_i = np.zeros(n)
            e_i[i] = h
            e_j = np.zeros(n)
            e_j[j] = h
            if i == j:
                H[i, i] = (f(x + e_i) - 2 * f0 + f(x - e_i)) / h**2
            else:
                H[i, j] = H[j, i] = (f(x + e_i + e_j) - f(x + e_i - e_j)
                                     - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h**2)
    return H


def bimodality_coefficient(x):
    """Sarle's bimodality coefficient per column; above 5/9 (0.556) suggests two modes.

    Parameters
    ----------
    x : `numpy.ndarray`, shape (n, m)

    Returns
    -------
    `numpy.ndarray`, shape (m,), dimensionless
    """
    from scipy.stats import kurtosis, skew
    n = x.shape[0]
    g = skew(x, axis=0, bias=False)
    k = kurtosis(x, axis=0, bias=False)
    return (g**2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))


def map_hinge(sensitivity, wavefront, noise_covariance, sigma, ranges, noise_scale=1.0,
              weight=1e3, max_iter=50):
    """MAP with a flat-bottomed range penalty added, per visit.

    Minimizes (w - S d)^T (s^2 N)^-1 (w - S d) + sum (d_j / sigma_j)^2
    + weight * sum max(0, |d_j| / r_j - 1)^2. The added term is zero inside the range
    and quadratic outside it, so the objective is convex and piecewise quadratic; it is
    solved exactly by iterating on the set of DoFs outside their range.

    Parameters
    ----------
    sensitivity : `numpy.ndarray`, shape (n_kj, n_dof)
        µm of wavefront per DoF unit.
    wavefront : `numpy.ndarray`, shape (n_visits, n_kj)
        µm; rows must be finite.
    noise_covariance : `numpy.ndarray`, shape (n_kj, n_kj)
        µm^2.
    sigma : `numpy.ndarray`, shape (n_dof,)
        Gaussian prior widths, DoF units; `numpy.inf` for none.
    ranges : `numpy.ndarray`, shape (n_dof,)
        Allowed ranges, DoF units.
    noise_scale : `float` or `numpy.ndarray`, optional
        s^2, one value or one per visit; dimensionless.
    weight : `float`, optional
        Weight of the range term, in chi2 units; dimensionless.
    max_iter : `int`, optional
        Iterations on the out-of-range set.

    Returns
    -------
    dof : `numpy.ndarray`, shape (n_visits, n_dof)
    cov : `numpy.ndarray`, shape (n_visits, n_dof, n_dof)
        Inverse Hessian at the solution (Laplace approximation), DoF units squared.
    n_iter : `numpy.ndarray`, shape (n_visits,)
        Iterations used; ``max_iter`` means the set did not settle.
    """
    W = np.atleast_2d(wavefront)
    s2 = np.broadcast_to(np.asarray(noise_scale, float), (len(W),))
    Ninv = np.linalg.inv(noise_covariance)
    F = sensitivity.T @ Ninv @ sensitivity
    b_all = W @ (Ninv @ sensitivity)
    prior = 1.0 / np.asarray(sigma, float) ** 2
    hinge = weight / np.asarray(ranges, float) ** 2
    dof = np.empty((len(W), sensitivity.shape[1]))
    cov = np.empty((len(W), sensitivity.shape[1], sensitivity.shape[1]))
    n_it = np.empty(len(W), dtype=int)
    for i in range(len(W)):
        base = F / s2[i] + np.diag(prior)
        b = b_all[i] / s2[i]
        d = np.linalg.solve(base, b)
        act = np.zeros(len(d), bool)
        sgn = np.zeros(len(d))
        for it in range(max_iter):
            new_act = np.abs(d) > ranges
            new_sgn = np.sign(d) * new_act
            if it > 0 and np.array_equal(new_act, act) and np.array_equal(new_sgn, sgn):
                break
            act, sgn = new_act, new_sgn
            H = base + np.diag(hinge * act)
            d = np.linalg.solve(H, b + weight * sgn / ranges)
        dof[i] = d
        cov[i] = np.linalg.inv(base + np.diag(hinge * (np.abs(d) > ranges)))
        n_it[i] = it + 1
    return dof, cov, n_it


def same_state_pairs(day_obs, mjd, trim, max_gap_min=6.0, pointing=None, max_move_deg=0.2):
    """Consecutive visits of one night with identical Trim and pointing, as index pairs.

    Parameters
    ----------
    day_obs, mjd : `numpy.ndarray`, shape (n,)
        Night and time (MJD, days) of each visit.
    trim : `numpy.ndarray`, shape (n, n_dof)
        Commanded Trim per visit; NaN rows never pair.
    max_gap_min : `float`, optional
        Longest gap between the two visits, minutes.
    pointing : `numpy.ndarray`, shape (n, m), optional
        Angles that set the open-loop state (e.g. elevation, azimuth, rotator), deg.
        A pair needs every one within `max_move_deg`; the look-up table moves the
        state with elevation and the rotator, so the same Trim is not the same state.
    max_move_deg : `float`, optional
        Largest change in any `pointing` angle within a pair, deg.

    Returns
    -------
    first, second : `numpy.ndarray` [`int`]
        Indices into the inputs, ``second`` the later visit of each pair.
    """
    o = np.lexsort((mjd, day_obs))
    a, b = o[:-1], o[1:]
    t = np.asarray(trim, float)
    ok = ((day_obs[a] == day_obs[b]) & ((mjd[b] - mjd[a]) * 1440.0 <= max_gap_min)
          & np.all(np.isfinite(t[a]) & np.isfinite(t[b]), axis=1)
          & np.all(np.isclose(t[a], t[b], rtol=0, atol=1e-9), axis=1))
    if pointing is not None:
        p = np.asarray(pointing, float)
        dp = np.abs((p[b] - p[a] + 180.0) % 360.0 - 180.0)
        ok &= np.all(dp <= max_move_deg, axis=1)
    return a[ok], b[ok]


def pair_noise_scale(wavefront, first, second, noise_covariance):
    """``s^2`` from pairs of visits in the same state, whitened by ``N``.

    The median of ``|L^-1 (w_b - w_a)|^2 / 2`` over pairs with every term finite, over
    the median of chi2 with ``n_kj`` degrees of freedom.

    Returns
    -------
    s2 : `float`
        Dimensionless; `numpy.nan` with no usable pair.
    n_pairs : `int`
    """
    from scipy.stats import chi2
    D = wavefront[second] - wavefront[first]
    D = D[np.all(np.isfinite(D), axis=1)]
    if len(D) == 0:
        return float("nan"), 0
    L = np.linalg.cholesky(noise_covariance)
    Z = np.linalg.solve(L, D.T)
    return float(np.median((Z**2).sum(0) / 2.0) / chi2.median(D.shape[1])), len(D)


def group_values(c):
    """Prior scales per group of `PRIOR_GROUPS` from one value or a ``{group: c}`` dict.

    A dict must name every group.
    """
    if isinstance(c, dict):
        missing = [g for g in GROUP_NAMES if g not in c]
        if missing:
            raise KeyError(f"prior_c lacks groups {missing}")
        return np.array([float(c[g]) for g in GROUP_NAMES])
    return np.full(len(GROUP_NAMES), float(c))
