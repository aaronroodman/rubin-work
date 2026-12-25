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

__all__ = ["Z2_IMAGE_UM_PER_UM", "UM_PER_ARCSEC", "astro_matrix", "pointing_matrix",
           "corner_model", "estimator", "pointing_datum", "epoch_cut", "azimuth_terms",
           "JointRecovery"]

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


def estimator(A, Q, w, V, C, n, pointing, weighted, sigma_z=0.050, sigma_b=0.1):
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

    Returns
    -------
    M_wf : `numpy.ndarray`
        Shape (n_dof, 60): dev = M_wf Z.
    M_pt : `numpy.ndarray` or `None`
        Shape (n_dof, 62): dev = M_pt [Z; Δp]; `None` without pointing.
    """
    Wz = np.linalg.cholesky(np.linalg.inv(C)).T if weighted else np.eye(len(A)) / sigma_z
    B = w[:, None] * V[:, :n]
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
    """

    def __init__(self, A, Q, w, V, C, n_modes, sigma_b=0.1, A_src=None, Q_src=None,
                 src_idx=None):
        self.A, self.Q = A, Q
        self.A_src = A if A_src is None else A_src
        self.Q_src = Q if Q_src is None else Q_src
        self.src_idx = src_idx
        _, self.M = estimator(A, Q, w, V, C, n_modes, True, True, sigma_b=sigma_b)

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
