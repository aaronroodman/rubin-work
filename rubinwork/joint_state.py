"""Joint recovery of the optical state from the corner wavefront and the pointing.

The model and notation are in ``aos/astro_state/plan_3c_equations.md`` (eqn 6). Per
visit, the 60 corner deviations Z (4 corners × 15 Noll terms, OCS, µm of wavefront) and
the pointing datum Δp (cross-elevation, elevation; arcsec) are fit together for the
state in the first n modes of the corner recovery basis:

    W_z Z = W_z A dev,        Δp / σ_B = −Q dev / σ_B,

with dev = −x' the recovered deviation (the ``visit_dof`` sign), A the corner sensitivity
in the stored sign (60, n_dof) and Q the pointing per DOF unit in the true sign (2, n_dof).
W_z whitens the wavefront rows with the corner covariance C. The inputs come from products
the caller loads; this module reads no data.
"""
import numpy as np

from rubinwork.common.utils import nmad
from rubinwork.smatrix.field_fit import field_basis

__all__ = ["Z2_IMAGE_UM_PER_UM", "UM_PER_ARCSEC", "astro_matrix", "pointing_matrix", "mode_columns",
           "corner_model", "estimator", "pointing_datum", "epoch_cut", "azimuth_terms",
           "JointRecovery", "spin_pairs", "corner_ccs_matrix", "corner_ccs_rotate",
           "fit_corner_ccs", "corner_ccs_median"]

Z2_IMAGE_UM_PER_UM = -4.20761918   # image µm per µm of Noll 2 (3), batoid sign
UM_PER_ARCSEC = 50.0               # focal-plane µm per arcsec


def astro_matrix(S_astro):
    """(ca, ce) per hexapod DOF unit from the Noll 2, 3 rows at the field centre.

    Parameters
    ----------
    S_astro : `numpy.ndarray`
        Double-Zernike sensitivity of the ``fitted_smatrix *_astro`` variant, shape
        (k ≥ 31, j ≥ 4, dof ≥ 10), µm of wavefront per µm or deg.

    Returns
    -------
    ca_ce : `numpy.ndarray`
        Shape (2, 10), arcsec per µm or deg, in the convention of the deployed MTAOS
        ``pointing_correction_matrix``: −(image x, y in OCS) / 50 µm per arcsec.
    """
    B = field_basis(30, np.array([0.0]), np.array([0.0]))[0]
    z = np.einsum("k,kjd->jd", B, S_astro[1:31, 2:4, :10])
    return -Z2_IMAGE_UM_PER_UM * z / UM_PER_ARCSEC


def pointing_matrix(S_astro, n_dof=22):
    """Pointing Q per DOF unit, true sign, (cross-el, el) rows, shape (2, ``n_dof``).

    Q = (ca, −ce) on the 10 hexapod DOF, zero on the bending modes [arcsec per µm or deg].
    """
    ca_ce = astro_matrix(S_astro)
    Q = np.zeros((2, n_dof))
    Q[:, :10] = np.vstack([ca_ce[0], -ca_ce[1]])
    return Q


def corner_model(basis):
    """Corner sensitivity A (stored sign), normalization weights w and basis V.

    Parameters
    ----------
    basis : `dict`
        From `rubinwork.aos_state.corner_recovery_basis`: ``U``, ``s``, ``V``,
        ``norm_vector``.

    Returns
    -------
    A : `numpy.ndarray`
        Shape (60, n_dof), µm of wavefront per µm or deg; Z = A dev.
    w : `numpy.ndarray`
        Shape (n_dof,), µm or deg per normalized unit.
    V : `numpy.ndarray`
        Shape (n_dof, n_dof), the corner recovery basis in normalized DOF.
    """
    w, V = basis["norm_vector"].astype(float), basis["V"]
    A = (basis["U"] @ np.diag(basis["s"]) @ V.T) / w[None, :]
    return A, w, V


def mode_columns(n, modes=None):
    """Columns of the recovery basis kept: the first `n`, or the 1-based `modes` if given.

    Parameters
    ----------
    n : `int`
        Number of leading modes kept when `modes` is None.
    modes : sequence of `int`, optional
        1-based mode numbers to keep, e.g. ``[1, 2, 3, 4, 5, 6, 7, 9, 10]`` to drop mode 8.

    Returns
    -------
    cols : `list` [`int`]
        0-based column indices into V.
    """
    if modes is None:
        return list(range(int(n)))
    cols = sorted({int(m) - 1 for m in modes})
    if cols[0] < 0:
        raise ValueError(f"modes are 1-based, got {list(modes)}")
    return cols


def estimator(A, Q, w, V, C, n, pointing, weighted, sigma_z=0.050, sigma_b=0.1, modes=None):
    """Linear maps from Z (wavefront only) and from [Z; Δp] (with pointing) to dev.

    Parameters
    ----------
    A, Q, w, V : `numpy.ndarray`
        From `corner_model` and `pointing_matrix`.
    C : `numpy.ndarray`
        Corner covariance (60, 60), µm², in the row order of A.
    n : `int`
        Modes of the corner recovery basis kept.
    pointing : `bool`
        Return the map with the pointing rows too.
    weighted : `bool`
        Whiten the wavefront rows with C; otherwise 1/``sigma_z`` per row.
    sigma_z : `float`, optional
        Per-row wavefront error of the unweighted fit [µm].
    sigma_b : `float`, optional
        Pointing error per axis [arcsec].
    modes : sequence of `int`, optional
        1-based modes kept, overriding `n` (see `mode_columns`).

    Returns
    -------
    M_wf : `numpy.ndarray`
        Shape (n_dof, 60): dev = M_wf Z.
    M_pt : `numpy.ndarray` or `None`
        Shape (n_dof, 62): dev = M_pt [Z; Δp]; `None` without pointing.
    """
    Wz = np.linalg.cholesky(np.linalg.inv(C)).T if weighted else np.eye(len(A)) / sigma_z
    B = w[:, None] * V[:, mode_columns(n, modes)]
    Gw = Wz @ A @ B
    M_wf = B @ np.linalg.solve(Gw.T @ Gw, Gw.T @ Wz)
    if not pointing:
        return M_wf, None
    Gp = -Q @ B / sigma_b
    G = np.vstack([Gw, Gp])
    H = np.linalg.solve(G.T @ G, G.T)
    M_pt = B @ np.hstack([H[:, :len(A)] @ Wz, H[:, len(A):] / sigma_b])
    return M_wf, M_pt


def pointing_datum(dxel_rtv, del_rtv, colloff_ca, colloff_ce):
    """Δp = Δp^RTV + Δp^coll, shape (n, 2), (cross-el, el) [arcsec].

    Δp^coll = (CA, −CE) adds back the Trim's pointing that MTPtg removed. A missing
    collimation offset (before 2026-05-21) counts as zero.
    """
    ca = np.nan_to_num(np.asarray(colloff_ca, float))
    ce = np.nan_to_num(np.asarray(colloff_ce, float))
    return np.column_stack([np.asarray(dxel_rtv, float) + ca, np.asarray(del_rtv, float) - ce])


def epoch_cut(dp, epoch, cut_nmad=5.0):
    """Remove each epoch's median from Δp and flag outliers.

    Parameters
    ----------
    dp : `numpy.ndarray`
        Shape (n, 2) [arcsec].
    epoch : array_like
        Epoch label per row.
    cut_nmad : `float`, optional
        Rows with |Δp − epoch median| above this many nMAD (over all rows) on either axis
        are flagged.

    Returns
    -------
    dp_c : `numpy.ndarray`
        Δp less its epoch median [arcsec].
    good : `numpy.ndarray`
        `bool`, rows that pass.
    zero : `dict`
        Epoch median per label [arcsec].
    """
    dp_c = np.array(dp, float)
    epoch = np.asarray(epoch)
    zero = {}
    for ep in np.unique(epoch):
        m = epoch == ep
        zero[ep] = np.median(dp_c[m], axis=0)
        dp_c[m] -= zero[ep]
    lim = cut_nmad * np.array([nmad(dp_c[:, 0]), nmad(dp_c[:, 1])])
    return dp_c, ~(np.abs(dp_c) > lim).any(axis=1), zero


def azimuth_terms(dp, el_deg, az_deg, rot_deg, night, poly_scale_deg=90.0):
    """Fit the azimuth-dependent part of the pointing datum, to be subtracted.

    The hexapod LUT depends on elevation and rotator angle only, so pointing that depends
    on azimuth is a pointing-model error (TPOINT AN, AW and the like). Per axis, a Huber
    fit of Δp on

    - azimuth terms: sin A, cos A, sin 2A, cos 2A, each alone and times sin E (the AN, AW
      shapes are among them);
    - nuisance terms, kept: one constant per night and El^i RotAng^j (i ≤ 3, j ≤ 5, the
      LUT basis, angles over ``poly_scale_deg``), so the azimuth terms take nothing that
      a function of (El, RotAng) or a nightly offset could carry.

    Parameters
    ----------
    dp : `numpy.ndarray`
        Shape (n, 2), (cross-el, el) [arcsec].
    el_deg, az_deg, rot_deg : array_like
        Elevation, azimuth and camera rotator angle per row [deg].
    night : array_like
        Night label per row.
    poly_scale_deg : `float`, optional
        Angle scale of the polynomial [deg].

    Returns
    -------
    az_part : `numpy.ndarray`
        Shape (n, 2), the fitted azimuth terms [arcsec].
    coeffs : `dict`
        Per axis, ``{term: (coefficient, error)}`` [arcsec].
    """
    import pandas as pd
    import statsmodels.api as sm

    E, A = np.deg2rad(np.asarray(el_deg, float)), np.deg2rad(np.asarray(az_deg, float))
    e = np.asarray(el_deg, float) / poly_scale_deg
    r = np.asarray(rot_deg, float) / poly_scale_deg
    harm = {"sinA": np.sin(A), "cosA": np.cos(A), "sin2A": np.sin(2 * A),
            "cos2A": np.cos(2 * A)}
    az = {**harm, **{f"{k}_sinE": v * np.sin(E) for k, v in harm.items()}}
    names = list(az)
    Xa = np.column_stack([az[k] for k in names])
    poly = np.column_stack([e ** i * r ** j for i in range(4) for j in range(6) if i + j > 0])
    nights = pd.get_dummies(pd.Series(np.asarray(night))).to_numpy(float)
    X = np.hstack([Xa, poly, nights])
    out, coeffs = np.zeros_like(np.asarray(dp, float)), {}
    for a, ax in enumerate(("xel", "el")):
        f = sm.RLM(np.asarray(dp, float)[:, a], X, M=sm.robust.norms.HuberT()).fit()
        out[:, a] = Xa @ f.params[:len(names)]
        coeffs[ax] = {k: (float(c), float(s)) for k, c, s in
                      zip(names, f.params[:len(names)], f.bse[:len(names)])}
    return out, coeffs


class JointRecovery:
    """Per-visit recovery with wavefront and pointing, and its projection of an offset.

    Parameters
    ----------
    A, Q, w, V, C : `numpy.ndarray`
        As in `estimator`.
    n_modes : `int`
        Modes kept.
    sigma_b : `float`, optional
        Pointing error per axis [arcsec].
    A_src, Q_src : `numpy.ndarray`, optional
        Corner sensitivity (60, n_src) and pointing (2, n_src) of a larger DOF set the
        offsets passed to `project` live on (the 22-DOF Trim seen by a 10-DOF recovery).
        Default: the recovery's own.
    src_idx : sequence of `int`, optional
        50-DOF indices of the source DOF set, kept for the caller.
    modes : sequence of `int`, optional
        1-based modes kept, overriding `n_modes` (see `mode_columns`).
    """

    def __init__(self, A, Q, w, V, C, n_modes, sigma_b=0.1, A_src=None, Q_src=None,
                 src_idx=None, modes=None):
        self.A, self.Q = A, Q
        self.A_src = A if A_src is None else A_src
        self.Q_src = Q if Q_src is None else Q_src
        self.src_idx = src_idx
        _, self.M = estimator(A, Q, w, V, C, n_modes, True, True, sigma_b=sigma_b, modes=modes)
        self.modes = mode_columns(n_modes, modes)
        # The whitened design of the estimator, kept for `fit_corner_ccs`.
        self.Wz = np.linalg.cholesky(np.linalg.inv(C)).T
        self.sigma_b = sigma_b
        B = w[:, None] * V[:, self.modes]
        self.G_wf = self.Wz @ A @ B
        self.G_pt = np.vstack([self.G_wf, -Q @ B / sigma_b])

    def recover(self, z, dp):
        """dev (n, n_dof) [µm, deg] and the wavefront residual rms [µm] per visit."""
        dev = np.hstack([z, dp]) @ self.M.T
        resid = z - dev @ self.A.T
        return dev, np.sqrt(np.mean(resid ** 2, axis=1))

    def project(self, x):
        """Π x: the part of a DOF offset x (n, n_src) the joint recovery returns, (n, n_dof).

        An offset x' = x makes Z = −A_src x and Δp = Q_src x; the recovery gives dev = −Π x.
        """
        x = np.atleast_2d(x)
        return np.hstack([x @ self.A_src.T, -(x @ self.Q_src.T)]) @ self.M.T


# ---------------------------------------------------------------------------
# A camera-fixed corner term (aos/astro_state/plan_3e.md, Plan 1)
# ---------------------------------------------------------------------------
def spin_pairs(zk_noll):
    """Noll pairs (a, b) of equal radial order and azimuthal order m > 0, with m.

    Parameters
    ----------
    zk_noll : sequence of `int`
        Noll indices of the corner basis, in its row order.

    Returns
    -------
    pairs : `list` of `tuple`
        ``(i_a, i_b, m)``: positions in `zk_noll` of the lower and higher Noll index, and m.
    """
    import galsim

    nm = {j: galsim.zernike.noll_to_zern(j) for j in zk_noll}
    out = []
    for i, a in enumerate(zk_noll):
        for k, b in enumerate(zk_noll):
            if b > a and nm[a][1] != 0 and nm[a][0] == nm[b][0] and abs(nm[a][1]) == abs(nm[b][1]):
                out.append((i, k, abs(nm[a][1])))
    return out


def _rotation_blocks(zk_noll, theta_deg):
    """Per spin pair, the 2x2 CCS-to-OCS blocks at each rotator angle.

    The same rotation as `rubinwork.common.frames.ccs_to_ocs_zk` (``zk @
    zernikeRotMatrix(jmax, -theta)``). Shape (n, n_pairs, 2, 2): rows are the OCS (a, b)
    coefficients, columns the CCS (a, b).
    """
    import galsim

    th = np.radians(np.atleast_1d(np.asarray(theta_deg, float)))
    t0 = 0.3
    R0 = galsim.zernike.zernikeRotMatrix(max(zk_noll), -t0)
    pairs = spin_pairs(zk_noll)
    out = np.empty((len(th), len(pairs), 2, 2))
    for p, (ia, ib, m) in enumerate(pairs):
        a, b = zk_noll[ia], zk_noll[ib]
        sgn = np.sign(R0[a, b] / np.sin(m * t0))       # R[a, b] = sgn sin(m theta)
        c, sn = np.cos(m * th), np.sin(m * th)
        out[:, p, 0, 0], out[:, p, 0, 1] = c, -sgn * sn
        out[:, p, 1, 0], out[:, p, 1, 1] = sgn * sn, c
    return out


def corner_ccs_matrix(theta_deg, zk_noll, n_corner=4):
    """Map from the camera-fixed corner parameters to the OCS corner deviation.

    Parameters
    ----------
    theta_deg : array_like
        Camera rotator angle rotTelPos per visit [deg], shape (n,).
    zk_noll : sequence of `int`
        Noll indices of the corner basis, in its row order.
    n_corner : `int`, optional
        Corners, rows corner-major.

    Returns
    -------
    R : `numpy.ndarray`
        Shape (n, n_corner * len(zk_noll), n_par) with n_par = n_corner × n_pairs × 2,
        parameters ordered corner, spin pair (`spin_pairs`), then (a, b). Rows of Noll
        terms with m = 0 are zero: a camera-fixed m = 0 term does not rotate.
    """
    blk = _rotation_blocks(zk_noll, theta_deg)
    pairs = spin_pairs(zk_noll)
    nz, npair = len(zk_noll), len(pairs)
    R = np.zeros((blk.shape[0], n_corner * nz, n_corner * npair * 2))
    for k in range(n_corner):
        for p, (ia, ib, _m) in enumerate(pairs):
            col = (k * npair + p) * 2
            for r, row in enumerate((ia, ib)):
                R[:, k * nz + row, col:col + 2] = blk[:, p, r, :]
    return R


def corner_ccs_rotate(c, theta_deg, zk_noll, n_corner=4):
    """The OCS corner deviation of camera-fixed parameters c at each rotator angle, (n, 60)."""
    return np.einsum("nij,j->ni", corner_ccs_matrix(theta_deg, zk_noll, n_corner), np.asarray(c, float))


def fit_corner_ccs(jr, z, dp, theta_deg, pair_ids, zk_noll, use_pointing=True, huber_k=2.0,
                   n_iter=8, chunk=4000):
    """Fit camera-fixed corner parameters c from visit pairs, the state eliminated per pair.

    Model per visit: [Z; Δp] = H dev + [R(θ) c; 0], with R from `corner_ccs_matrix`. For each
    pair the whitened difference is projected onto the complement of the estimator's state
    space, P = I − G (GᵀG)⁻¹ Gᵀ (G = ``jr.G_pt``, or ``jr.G_wf`` without the pointing rows),
    and c is the weighted least-squares solution over all pairs. Huber weights per pair, on
    the norm of its projected residual over the median norm (IRLS).

    Parameters
    ----------
    jr : `JointRecovery`
        The joint recovery; its whitening and design are used.
    z : `numpy.ndarray`
        Corner deviation per visit (n_visit, 60) [µm, OCS], rows as `theta_deg`.
    dp : `numpy.ndarray`
        Pointing datum per visit (n_visit, 2) [arcsec].
    theta_deg : `numpy.ndarray`
        Camera rotator angle rotTelPos per visit (n_visit,) [deg].
    pair_ids : `numpy.ndarray`
        (n_pair, 2) row indices into the visit arrays, (first, second).
    zk_noll : sequence of `int`
        Noll indices of the corner basis.
    use_pointing : `bool`, optional
        Eliminate the state with the pointing rows (`True`) or the wavefront alone.
    huber_k : `float`, optional
        Huber threshold in units of the median projected-residual norm.
    n_iter : `int`, optional
        IRLS iterations.
    chunk : `int`, optional
        Pairs per block.

    Returns
    -------
    fit : `dict`
        ``c`` (n_par,) [µm, CCS], ``cov`` (n_par, n_par) [µm²], ``cond`` (condition number of
        the normal matrix, dimensionless), ``n_pairs``, ``rms_before`` and ``rms_after`` (rms
        of the projected, whitened pair residual, dimensionless), ``frac_down`` (fraction of
        pairs with Huber weight below 1).
    """
    G = jr.G_pt if use_pointing else jr.G_wf
    P = np.eye(G.shape[0]) - G @ np.linalg.solve(G.T @ G, G.T)
    Wz = jr.Wz
    yw = z @ Wz.T
    if use_pointing:
        yw = np.hstack([yw, dp / jr.sigma_b])
    i1, i2 = pair_ids[:, 0], pair_ids[:, 1]
    n_par = corner_ccs_matrix([0.0], zk_noll).shape[2]

    def blocks():
        for s in range(0, len(i1), chunk):
            a, b = i1[s:s + chunk], i2[s:s + chunk]
            dR = corner_ccs_matrix(theta_deg[b], zk_noll) - corner_ccs_matrix(theta_deg[a], zk_noll)
            D = np.einsum("ij,njk->nik", Wz, dR)
            if use_pointing:
                D = np.concatenate([D, np.zeros((len(a), 2, n_par))], axis=1)
            yield s, np.einsum("ij,njk->nik", P, D), (yw[b] - yw[a]) @ P.T

    w = np.ones(len(i1))
    c = np.zeros(n_par)
    rank = G.shape[0] - G.shape[1]
    for it in range(n_iter + 1):
        N = np.zeros((n_par, n_par))
        rhs = np.zeros(n_par)
        r = np.empty(len(i1))
        for s, PD, Py in blocks():
            ws = w[s:s + len(Py)]
            N += np.einsum("n,nik,nil->kl", ws, PD, PD)
            rhs += np.einsum("n,nik,ni->k", ws, PD, Py)
            r[s:s + len(Py)] = np.linalg.norm(Py - PD @ c, axis=1)
        if it == 0:
            r0 = r.copy()
        if it == n_iter:
            break
        c = np.linalg.solve(N, rhs)
        med = np.median(r)
        w = np.minimum(1.0, huber_k * med / np.maximum(r, 1e-12))
    s2 = np.sum(w * r ** 2) / max(len(r) * rank - n_par, 1)
    return dict(c=c, cov=np.linalg.inv(N) * s2, cond=float(np.linalg.cond(N)),
                n_pairs=int(len(r)), rms_before=float(np.sqrt(np.mean(r0 ** 2) / rank)),
                rms_after=float(np.sqrt(np.mean(r ** 2) / rank)),
                frac_down=float(np.mean(w < 1.0)))


def corner_ccs_median(z, theta_deg, zk_noll, n_corner=4):
    """Camera-fixed parameters c as the per-corner median CCS deviation over visits.

    Parameters
    ----------
    z : `numpy.ndarray`
        Corner deviation per visit (n, 60) [µm, OCS].
    theta_deg : `numpy.ndarray`
        Camera rotator angle rotTelPos per visit (n,) [deg].
    zk_noll : sequence of `int`
        Noll indices of the corner basis.

    Returns
    -------
    c : `numpy.ndarray`
        (n_par,) [µm, CCS], ordered as `corner_ccs_matrix`.
    """
    blk = _rotation_blocks(zk_noll, theta_deg)        # OCS = blk @ CCS; blocks are rotations
    pairs = spin_pairs(zk_noll)
    nz = len(zk_noll)
    c = []
    for k in range(n_corner):
        for p, (ia, ib, _m) in enumerate(pairs):
            o = z[:, [k * nz + ia, k * nz + ib]]
            ccs = np.einsum("nji,nj->ni", blk[:, p], o)   # inverse = transpose
            c.extend(np.median(ccs, axis=0))
    return np.asarray(c)
