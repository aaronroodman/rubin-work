"""The v-mode wavefront basis for the fit, from the OFC `StateEstimator`.

Each v-mode's Double-Zernike (DZ) wavefront is the sensitivity matrix applied to
the DOF vector that ``StateEstimator.get_dofs_from_vmodes`` returns for a unit
amplitude in that mode. By default no SVD is built here: the v-modes, their
normalization and their signs are the ones `rubinwork.aos_state.make_state_estimator`
gives, so a fitted amplitude is in the same units as every other v-mode in the
repository. With ``svd_focal_max`` the modes come instead from the SVD of the
estimator's normalized sensitivity matrix restricted to focal k 1 to
``svd_focal_max`` and the kept pupil terms (the old ``famcwfs_prod`` basis used k 1
to 6); same normalization and DOF convention, signs matched to the estimator's.

The basis is a `dict` with the keys `vmode_fit.build_vmode_design` reads:
``U_eff`` (n_kj, n_modes), µm of wavefront per unit v-mode amplitude;
``kj_grid`` (n_kj, 2), (focal Noll k, pupil Noll j); ``iZs``, the pupil Noll
indices. The field Zernikes are on a 1.75 deg radius, the sensitivity matrix's
own normalization, in the OCS frame at rotator angle 0 deg.

Requires the LSST stack (`lsst.ts.ofc`) and ``$TS_CONFIG_MTTCS_DIR``.
"""
import numpy as np

from rubinwork import aos_state

__all__ = ["vmode_basis", "unit_basis", "save_basis", "load_basis"]


def vmode_basis(dof_set="all_50", n_modes=34, noll=None, focal_max=None,
                state_estimator=None, svd_focal_max=None):
    """Double-Zernike wavefront of each v-mode at unit amplitude.

    Parameters
    ----------
    dof_set : `str`, optional
        Key into `rubinwork.aos_state.DOF_SETS`.
    n_modes : `int`, optional
        Number of v-modes kept.
    noll : `list` [`int`], optional
        Pupil Noll indices kept. Default `rubinwork.aos_state.ZK_NOLL`
        (Z4 to Z26 without Z20, Z21).
    focal_max : `int`, optional
        Highest focal (field) Noll index kept. Default: the highest one with a
        nonzero entry for the kept pupil terms (30, all of them, in the v13
        matrix; 18.6% of a column's power is above focal k 6 for some modes).
    state_estimator : `lsst.ts.ofc.state_estimator.StateEstimator`, optional
        Built with `rubinwork.aos_state.make_state_estimator` from `dof_set`
        and `n_modes` if not given. Not modified.
    svd_focal_max : `int`, optional
        If given, take the v-modes from the SVD of the normalized sensitivity
        matrix over focal k 1 to `svd_focal_max` and pupil `noll` only, rather
        than the estimator's SVD over the whole matrix. Each mode's sign is set so
        that its right singular vector has a non-negative dot product with the
        estimator's mode of the same index.

    Returns
    -------
    basis : `dict`
        ``U_eff``, ``kj_grid``, ``iZs``, ``dof_set``, ``n_modes`` and
        ``dofs`` (n_modes, 50), the physical DOF vector of each unit v-mode.
    """
    se = state_estimator or aos_state.make_state_estimator(dof_set=dof_set,
                                                           n_modes=n_modes)
    noll = list(aos_state.ZK_NOLL if noll is None else noll)
    S = np.asarray(se.ofc_data.sensitivity_matrix, float)   # (focal k, pupil j, 50)
    n_used = len(se.ofc_data.dof_idx)
    if n_modes > int(se.truncate_index):
        raise ValueError(f"asked for {n_modes} v-modes; the StateEstimator keeps "
                         f"{se.truncate_index}")
    if svd_focal_max is None:
        unit = np.eye(n_used)
        d = np.array([se.get_dofs_from_vmodes(unit[i]) for i in range(n_modes)])
        # get_dofs_from_vmodes returns only the used DOFs; place them in the 50.
        dofs = np.zeros((n_modes, S.shape[-1]))
        dofs[:, np.asarray(se.ofc_data.dof_idx)] = d if d.shape[1] == n_used else \
            d[:, np.asarray(se.ofc_data.dof_idx)]
    else:
        dof_idx = np.asarray(se.ofc_data.dof_idx)
        slab = S[1:int(svd_focal_max) + 1][:, noll, :].reshape(-1, S.shape[-1])
        _, _, Vh = np.linalg.svd(slab[:, dof_idx] @ se.normalization_matrix,
                                 full_matrices=False)
        Vh = Vh[:n_modes] * np.sign(np.sum(Vh[:n_modes] * se.Vh[:n_modes], axis=1)
                                    + 1e-300)[:, None]
        # Same map as StateEstimator.get_dofs_from_vmodes: DOF = N @ Vh_i, 50 long.
        dofs = np.zeros((n_modes, S.shape[-1]))
        dofs[:, dof_idx] = Vh @ se.normalization_matrix
    W = np.einsum("kjd,vd->kjv", S, dofs)
    if focal_max is None:
        nonzero = np.flatnonzero(np.abs(S[:, noll, :]).max(axis=(1, 2)) > 0)
        k_hi = int(nonzero.max())
    else:
        k_hi = int(focal_max)
    kj = np.array([(k, j) for k in range(1, k_hi + 1) for j in noll], int)
    U_eff = np.array([W[k, j] for k, j in kj])
    return dict(U_eff=U_eff, kj_grid=kj, iZs=np.array(noll), dof_set=dof_set,
                n_modes=int(n_modes), dofs=dofs,
                svd_focal_max=-1 if svd_focal_max is None else int(svd_focal_max))


def unit_basis(basis):
    """The basis with each v-mode column scaled to unit norm, for the fit.

    The v-mode columns' norms are close to the singular values (17.4 µm of wavefront for
    v1 in the v13 ``all_50`` set, falling steeply), so raw amplitudes make the
    fit badly conditioned. Fit in unit-norm amplitudes ``A_unit`` and report
    ``A = A_unit / col_norm``, the `StateEstimator` v-mode amplitude.

    Returns
    -------
    unit : `dict`
        A copy of `basis` with unit-norm ``U_eff`` and ``col_norm`` (µm of
        wavefront per unit v-mode amplitude, over the kept (k, j) grid).
    """
    norm = np.linalg.norm(basis["U_eff"], axis=0)
    return dict(basis, U_eff=basis["U_eff"] / norm, col_norm=norm)


def save_basis(basis, path):
    """Write a basis to ``.npz`` (for a product build's record of what it used)."""
    np.savez(path, **basis)


def load_basis(path):
    """Read a basis written by `save_basis`, or an old ``ofc_svd_*.npz``."""
    with np.load(path) as d:
        return {k: d[k] for k in d.files}
