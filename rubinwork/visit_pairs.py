"""Pairs of science visits on one night and the change in optical state across each pair.

A pair is two visits a few minutes apart, in the same band, whose elevation or camera
rotator angle changes inside a set window. The state comes from the corner wavefront
sensors (CWFS) through `rubinwork.aos_state`. The Huber fits carry night-clustered errors,
since pairs from one night share visits and that night's alignment. Used by the
``aos/elevation_pairs`` and ``aos/rotator_pairs`` studies.
"""
import numpy as np
import pandas as pd

from rubinwork import aos_state

#: Corner rafts in `aos_state.SENSOR_NAMES` order.
RAFTS = ['R00', 'R04', 'R40', 'R44']


def find_pairs(sci, max_dt_min, d_el=(0.0, np.inf), d_rot=(0.0, np.inf), max_daz=None,
               consecutive_only=False):
    """Pair science visits within each night by elevation and rotator change.

    Parameters
    ----------
    sci : `pandas.DataFrame`
        One row per science visit with ``day_obs``, ``seq_num``, ``visit_id``, ``band``,
        ``science_program``, ``obs_start_mjd`` [d], ``altitude_deg`` [deg],
        ``azimuth_deg_consdb`` [deg] and ``rotator_angle_deg`` [deg].
    max_dt_min : `float`
        Maximum time between the two visit starts [min].
    d_el, d_rot : `tuple` [`float`, `float`], optional
        Window ``[lo, hi)`` on |elevation change| and |camera rotator angle change| [deg].
    max_daz : `float` or `None`, optional
        Maximum |azimuth change| [deg], wrapped to +-180 deg; `None` applies no cut.
    consecutive_only : `bool`, optional
        Keep only pairs whose visits are consecutive among the night's science visits.

    Returns
    -------
    pairs : `pandas.DataFrame`
        One row per pair, earlier visit ``_1`` and later ``_2``, with ``d_el_deg``,
        ``d_az_deg``, ``d_rot_deg`` (later minus earlier, [deg]) and ``dt_min`` [min].
    """
    rows = []
    for day_obs, g in sci.groupby('day_obs'):
        g = g.sort_values('obs_start_mjd').reset_index(drop=True)
        t = g['obs_start_mjd'].to_numpy(float) * 1440.0
        el = g['altitude_deg'].to_numpy(float)
        az = g['azimuth_deg_consdb'].to_numpy(float)
        rot = g['rotator_angle_deg'].to_numpy(float)
        band = g['band'].to_numpy()
        i, j = np.triu_indices(len(g), 1)
        if consecutive_only:
            keep = j == i + 1
            i, j = i[keep], j[keep]
        d_az = (az[j] - az[i] + 180.0) % 360.0 - 180.0
        a_el, a_rot = np.abs(el[j] - el[i]), np.abs(rot[j] - rot[i])
        ok = ((a_el >= d_el[0]) & (a_el < d_el[1]) & (a_rot >= d_rot[0]) & (a_rot < d_rot[1])
              & (band[i] == band[j]) & (t[j] - t[i] <= max_dt_min))
        if max_daz is not None:
            ok &= np.abs(d_az) < max_daz
        for a, b, daz in zip(i[ok], j[ok], d_az[ok]):
            rows.append({'day_obs': day_obs,
                         'seq_num_1': g.at[a, 'seq_num'], 'seq_num_2': g.at[b, 'seq_num'],
                         'visit_id_1': g.at[a, 'visit_id'], 'visit_id_2': g.at[b, 'visit_id'],
                         'band': band[a], 'science_program': g.at[a, 'science_program'],
                         'el_1_deg': el[a], 'el_2_deg': el[b], 'd_el_deg': el[b] - el[a],
                         'az_1_deg': az[a], 'd_az_deg': daz,
                         'rot_1_deg': rot[a], 'rot_2_deg': rot[b], 'd_rot_deg': rot[b] - rot[a],
                         'dt_min': t[b] - t[a]})
    return pd.DataFrame(rows)


def attach_deltas(pairs, per_visit, cols, prefix=''):
    """Add per-visit values at both ends of each pair and their change (2 minus 1).

    Parameters
    ----------
    pairs : `pandas.DataFrame`
        Output of `find_pairs`.
    per_visit : `pandas.DataFrame`
        Indexed by ``visit_id``, carrying `cols`.
    cols : `list` [`str`]
        Columns to difference.
    prefix : `str`, optional
        Output columns are ``<prefix><col>_1``, ``<prefix><col>_2`` and ``d_<prefix><col>``.

    Returns
    -------
    pairs : `pandas.DataFrame`
    """
    v1 = per_visit.reindex(pairs['visit_id_1'])[cols].to_numpy(float)
    v2 = per_visit.reindex(pairs['visit_id_2'])[cols].to_numpy(float)
    new = {}
    for k, c in enumerate(cols):
        new[f'{prefix}{c}_1'] = v1[:, k]
        new[f'{prefix}{c}_2'] = v2[:, k]
        new[f'd_{prefix}{c}'] = v2[:, k] - v1[:, k]
    return pd.concat([pairs, pd.DataFrame(new, index=pairs.index)], axis=1)


def corner_deviation(ccd, visit_ids, zk_noll=aos_state.ZK_NOLL):
    """Per-corner OCS deviation wavefront (total minus intrinsic) from `cwfs_science`.

    Parameters
    ----------
    ccd : `pandas.DataFrame`
        The `cwfs_science` ``ccd_visits`` table.
    visit_ids : `array_like` [`int`]
        Visits wanted.
    zk_noll : `list` [`int`], optional
        Noll indices, in the sensitivity matrix's row order.

    Returns
    -------
    z_dev : `pandas.DataFrame`
        Indexed by ``visit_id``, ``4 * len(zk_noll)`` columns ``z{j}_{raft}``, corner-major
        in `RAFTS` order, µm of wavefront in OCS. Only visits with every value finite.

    Notes
    -----
    Each raft's value is the mean of its two half-chips' quality-cut medians (SW0
    extra-focal, SW1 intra-focal), so a raft needs both halves. The per-raft MTAOS mean in
    ``raft_visits`` would be closer to what the summit used, but it is NaN on 0.449 of
    raft rows (dimensionless fraction of all raft rows) in build 20261026.
    """
    sub = ccd[ccd['visit'].isin(np.asarray(visit_ids))]
    cols = {}
    for j in zk_noll:
        cols[f'z{j}'] = (sub[f'zk_OCS_median_z{j}'] - sub[f'zk_intrinsic_OCS_median_z{j}'])
    dev = pd.DataFrame(cols).assign(visit=sub['visit'], raft=sub['raft'])
    n_half = dev.groupby(['visit', 'raft']).size()
    raft = dev.groupby(['visit', 'raft']).mean()
    raft = raft[n_half == 2]
    wide = raft.unstack('raft')
    want = [(f'z{j}', r) for r in RAFTS for j in zk_noll]
    wide = wide.reindex(columns=pd.MultiIndex.from_tuples(want))
    wide.columns = [f'{z}_{r}' for z, r in want]
    wide.index.name = 'visit_id'
    return wide[np.isfinite(wide.to_numpy()).all(axis=1)]


def corner_deviation_donuts(donuts, zk_noll):
    """Per-visit OCS corner deviation from a `cwfs_tables` ``donuts`` table.

    The `corner_deviation` layout from per-donut rows: per half-chip the median of
    ``zk_OCS - zk_intrinsic_OCS`` over its donuts, then per raft the mean of its two halves.

    Parameters
    ----------
    donuts : `pandas.DataFrame`
        ``day_obs``, ``fam_seq_num``, ``detector`` (``R00_SW0`` ...), and the per-donut arrays
        ``zk_OCS`` and ``zk_intrinsic_OCS`` in µm of wavefront, ordered as `zk_noll`.
    zk_noll : `list` [`int`]
        The Noll indices of those arrays.

    Returns
    -------
    z_dev : `pandas.DataFrame`
        Columns ``day_obs``, ``seq_num`` (the FAM key visit) and ``4 * len(zk_noll)`` columns
        ``z{j}_{raft}``, corner-major in `RAFTS` order, µm of wavefront in OCS. Only visits with
        both halves of every raft and every value finite.

    Notes
    -----
    No donut quality cut is applied; `cwfs_science` medians are over quality-cut donuts.
    """
    zk = np.stack(donuts['zk_OCS'].to_numpy()) - np.stack(donuts['zk_intrinsic_OCS'].to_numpy())
    df = pd.DataFrame({f'z{j}': zk[:, i] for i, j in enumerate(zk_noll)})
    df = df.assign(day_obs=donuts['day_obs'].to_numpy(), seq_num=donuts['fam_seq_num'].to_numpy(),
                   raft=donuts['detector'].str[:3].to_numpy(), half=donuts['detector'].to_numpy())
    half = df.groupby(['day_obs', 'seq_num', 'raft', 'half']).median()
    n = half.groupby(['day_obs', 'seq_num', 'raft']).size()
    raft = half.groupby(['day_obs', 'seq_num', 'raft']).mean()[n == 2]
    wide = raft.unstack('raft')
    want = [(f'z{j}', r) for r in RAFTS for j in zk_noll]
    wide = wide.reindex(columns=pd.MultiIndex.from_tuples(want))
    wide.columns = [f'{z}_{r}' for z, r in want]
    wide = wide[np.isfinite(wide.to_numpy()).all(axis=1)]
    return wide.reset_index()


def recover_states(z_dev, trim, state_estimator, n_modes, dof_set='standard_22'):
    """Deviation DOF, Trim and optical state per visit, in DOF and v-mode space.

    Parameters
    ----------
    z_dev : `pandas.DataFrame`
        From `corner_deviation`, µm of wavefront in OCS.
    trim : `pandas.DataFrame`
        Indexed by ``visit_id``, columns ``dof0``..``dof49``: the commanded Trim [µm, deg].
    state_estimator : `lsst.ts.ofc.state_estimator.StateEstimator`
        From `aos_state.make_state_estimator`.
    n_modes : `int`
        v-modes retained (12 for the 22/12 scheme).
    dof_set : `str`, optional
        Key into `aos_state.DOF_SETS`; the estimator's DOF set.

    Returns
    -------
    out : `pandas.DataFrame`
        Indexed by ``visit_id``. For each DOF ``k`` in the estimator's DOF set:
        ``dev_dof{k}`` (recovered from the deviation alone, R(Dev)), ``trim_dof{k}``,
        ``need_dof{k}`` = R(Dev) + Trim, and ``state_dof{k}`` = Trim − R(Dev) [µm, deg]; and
        the same four for the v-modes, ``*_v{m}`` [dimensionless]. ``resid_rms_um`` is the
        subspace residual [µm of wavefront].

    Notes
    -----
    ``need`` is the DOF the telescope needed beyond the LUT. It adds the Trim because the
    stored sensitivity matrix is the negative of the true one
    (``smatrix/docs/smatrix_ofc_sign.md``). ``state`` (`open_loop.optical_state_dofs`) has the
    Trim sign reversed; it is kept only for the older notebooks. A visit without a finite
    Trim is dropped.
    """
    from rubinwork import open_loop
    idx = aos_state.DOF_SETS[dof_set]
    vids = [v for v in z_dev.index if v in trim.index]
    tr = trim.reindex(vids)[[f'dof{k}' for k in range(50)]].to_numpy(float)
    good = np.isfinite(tr).all(axis=1)
    vids = list(np.asarray(vids)[good])
    tr = tr[good]
    dev = np.full((len(vids), 50), np.nan)
    resid = np.full(len(vids), np.nan)
    for i, v in enumerate(vids):
        z = z_dev.loc[v].to_numpy(float)
        d, _, zc = aos_state.recover_optical_state(z, state_estimator, n_modes=n_modes)
        dev[i] = d
        resid[i] = np.sqrt(np.mean((z - zc) ** 2))
    state = open_loop.optical_state_dofs(dev, tr)
    need = dev + tr
    arms = (('dev', dev), ('trim', tr), ('need', need), ('state', state))
    vm = {name: aos_state.vmodes_from_dofs(x, state_estimator, n_modes=n_modes)
          for name, x in arms}
    cols = {}
    for name, x in arms:
        for k in idx:
            cols[f'{name}_dof{k}'] = x[:, k]
        for m in range(n_modes):
            cols[f'{name}_v{m + 1}'] = vm[name][:, m]
    cols['resid_rms_um'] = resid
    return pd.DataFrame(cols, index=pd.Index(vids, name='visit_id'))



def project_dofs(dof, state_estimator, n_modes, source_estimator=None):
    """Part of a DOF vector the corner-wavefront recovery can see.

    ``Π x = R(S x)``: the DOF that `aos_state.recover_optical_state` would return for the
    corner wavefront a DOF offset ``x`` makes. When the offset and the recovery share a DOF
    set, it is a projection, ``w V_k V_kᵀ (x / w)`` in the `aos_state.corner_recovery_basis`
    SVD, with ``w`` the normalization weights. When the offset has DOF the recovery lacks
    (a Trim on M2 seen by a camera-hexapod-only recovery), ``source_estimator`` supplies the
    wavefront of those DOF, and an M2 offset lands partly on the camera DOF.

    Parameters
    ----------
    dof : `numpy.ndarray`
        Shape ``(n, 50)`` or ``(50,)``, µm and deg.
    state_estimator : `lsst.ts.ofc.state_estimator.StateEstimator`
        The recovery's estimator, from `aos_state.make_state_estimator`.
    n_modes : `int`
        Modes kept in the recovery (12 for 22/12, 5 for the camera hexapod).
    source_estimator : `lsst.ts.ofc.state_estimator.StateEstimator`, optional
        An estimator whose DOF set covers every nonzero DOF of ``dof``, on the same matrix
        and Zernike selection. Default: ``state_estimator``, and DOF outside its set are
        ignored.

    Returns
    -------
    projected : `numpy.ndarray`
        Same shape as ``dof``, µm and deg; zero outside the recovery's DOF set.
    """
    tgt = aos_state.corner_recovery_basis(state_estimator)
    V, idx, w = tgt["V"][:, :n_modes], tgt["dof_indices"], tgt["norm_vector"]
    x = np.atleast_2d(np.asarray(dof, dtype=float))
    out = np.zeros_like(x)
    if source_estimator is None or source_estimator is state_estimator:
        out[:, idx] = w * ((x[:, idx] / w) @ V @ V.T)
        return out.reshape(np.shape(dof))
    src = aos_state.corner_recovery_basis(source_estimator)
    sens = (src["U"] * src["s"]) @ src["V"].T / src["norm_vector"]  # µm per DOF unit
    U, s = tgt["U"][:, :n_modes], tgt["s"][:n_modes]
    P = w[:, None] * (V @ ((U.T @ sens) / s[:, None]))  # recovery DOF per source DOF
    out[:, idx] = x[:, src["dof_indices"]] @ P.T
    return out.reshape(np.shape(dof))


def huber_lines_fixed_scale(x, y, freq, scale, start, t=1.345, max_iter=50, tol=1e-6):
    """Huber robust lines ``y = a + b x`` for many columns at once, with the scale held fixed.

    The bootstrap engine: one call fits every column of ``y`` by iteratively reweighted
    least squares with Huber weights at a fixed residual scale. With ``scale`` set to the
    converged scale of a statsmodels ``RLM(..., M=HuberT())`` fit and ``freq`` all ones, it
    returns that fit's parameters. Holding the scale fixed across bootstrap resamples drops
    a second-order term from the slope error and avoids a median per iteration.

    Parameters
    ----------
    x : `numpy.ndarray`
        Shape ``(n,)``, the regressor (the elevation or rotator change, deg).
    y : `numpy.ndarray`
        Shape ``(n, m)``, one column per quantity, in that quantity's units.
    freq : `numpy.ndarray`
        Shape ``(n,)``, non-negative frequency weights (resample counts) [dimensionless].
    scale : `numpy.ndarray`
        Shape ``(m,)``, fixed residual scale per column, in the units of ``y``.
    start : `numpy.ndarray`
        Shape ``(2, m)``, starting ``(a, b)`` per column.
    t : `float`, optional
        Huber threshold in units of ``scale`` [dimensionless]; statsmodels' default.
    max_iter : `int`, optional
    tol : `float`, optional
        Stop when no parameter moves by more than ``tol`` times its column's scale.

    Returns
    -------
    params : `numpy.ndarray`
        Shape ``(2, m)``: intercept ``a`` (units of y) and slope ``b`` (units of y per unit
        x) per column.
    """
    a, b = np.array(start[0], float), np.array(start[1], float)
    xc = x[:, None]
    for _ in range(max_iter):
        u = np.abs(y - a - b * xc) / scale
        w = freq[:, None] * np.minimum(1.0, t / np.maximum(u, 1e-300))
        sw, sx, sy = w.sum(0), (w * xc).sum(0), (w * y).sum(0)
        sxx, sxy = (w * xc ** 2).sum(0), (w * xc * y).sum(0)
        b_new = (sw * sxy - sx * sy) / (sw * sxx - sx ** 2)
        a_new = (sy - b_new * sx) / sw
        done = np.all(np.abs(np.r_[a_new - a, b_new - b]) <= tol * np.r_[scale, scale])
        a, b = a_new, b_new
        if done:
            break
    return np.vstack([a, b])


def night_bootstrap(x, y, nights, masks, scale, start, n_boot=1000, seed=20261120):
    """Slope errors from resampling whole nights, for several sub-samples at once.

    Pairs from one night share visits and that night's alignment, so they are not
    independent; drawing nights with replacement keeps that correlation inside each draw.

    Parameters
    ----------
    x, y : `numpy.ndarray`
        As in `huber_lines_fixed_scale`; ``y`` shape ``(n, m)``.
    nights : `numpy.ndarray`
        Shape ``(n,)``, the ``day_obs`` of each pair.
    masks : `dict` [`str`, `numpy.ndarray`]
        Sub-sample name to boolean mask of shape ``(n,)``.
    scale, start : `dict` [`str`, `numpy.ndarray`]
        Per sub-sample, the fixed scale ``(m,)`` and starting parameters ``(2, m)``, from the
        statsmodels fit of that sub-sample.
    n_boot : `int`, optional
        Number of resamples.
    seed : `int`, optional

    Returns
    -------
    slopes : `dict` [`str`, `numpy.ndarray`]
        Per sub-sample, the resampled slopes, shape ``(n_boot, m)``, units of y per unit x.
    """
    rng = np.random.default_rng(seed)
    uniq, night_idx = np.unique(nights, return_inverse=True)
    out = {k: np.empty((n_boot, y.shape[1])) for k in masks}
    sub = {k: (x[m], y[m], night_idx[m]) for k, m in masks.items()}
    for i in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        for k, (xs, ys, ni) in sub.items():
            out[k][i] = huber_lines_fixed_scale(xs, ys, counts[ni].astype(float),
                                                scale[k], start[k])[1]
    return out


def huber_cluster_slope_err(x, y, clusters, params, scale, t=1.345):
    """Cluster-robust (sandwich) slope errors of Huber lines, for many columns at once.

    Pairs from one night share visits and that night's alignment, so the errors treat
    each night as one independent unit: ``V = A^-1 B A^-1 nc / (nc - 1)``, with ``A`` the
    summed Huber derivative and ``B`` the sum over nights of the outer product of each
    night's summed score. On the 20261120 sample it matched a 1000-resample night bootstrap
    to within 5% for every quantity, at a cost of under a second.

    Parameters
    ----------
    x : `numpy.ndarray`
        Shape ``(n,)``, the regressor (the elevation or rotator change, deg).
    y : `numpy.ndarray`
        Shape ``(n, m)``, one column per quantity, in that quantity's units.
    clusters : `numpy.ndarray`
        Shape ``(n,)``, the cluster label of each row (here ``day_obs``).
    params : `numpy.ndarray`
        Shape ``(2, m)``, fitted intercept and slope per column.
    scale : `numpy.ndarray`
        Shape ``(m,)``, the fit's residual scale per column, in the units of ``y``.
    t : `float`, optional
        Huber threshold in units of ``scale`` [dimensionless].

    Returns
    -------
    slope_err : `numpy.ndarray`
        Shape ``(m,)``, units of y per unit x.
    """
    xc = x[:, None]
    u = (y - params[0] - params[1] * xc) / scale
    psi = np.clip(u, -t, t)
    dpsi = (np.abs(u) < t).astype(float)
    a00, a01, a11 = dpsi.sum(0) / scale, (dpsi * xc).sum(0) / scale, (dpsi * xc ** 2).sum(0) / scale
    _, ci = np.unique(clusters, return_inverse=True)
    nc = ci.max() + 1
    g0 = np.zeros((nc, y.shape[1]))
    g1 = np.zeros((nc, y.shape[1]))
    np.add.at(g0, ci, psi)
    np.add.at(g1, ci, psi * xc)
    b00, b01, b11 = (g0 * g0).sum(0), (g0 * g1).sum(0), (g1 * g1).sum(0)
    det = a00 * a11 - a01 ** 2
    var = (a01 ** 2 * b00 - 2 * a01 * a00 * b01 + a00 ** 2 * b11) / det ** 2 * nc / (nc - 1)
    return np.sqrt(var)


def huber_cluster_cov(X, y, clusters, params, scale, t=1.345):
    """Cluster-robust (sandwich) covariance of a Huber fit with several regressors.

    The multi-regressor form of `huber_cluster_slope_err`, one column of ``y`` at a time:
    ``V = A^-1 B A^-1 nc / (nc - 1)``, with ``A = sum psi'(u) X^T X / scale`` and ``B`` the
    sum over clusters of the outer product of each cluster's summed score ``psi(u) X``.

    Parameters
    ----------
    X : `numpy.ndarray`
        Shape ``(n, p)``, the design matrix, its first column the constant.
    y : `numpy.ndarray`
        Shape ``(n,)``, in the quantity's units.
    clusters : `numpy.ndarray`
        Shape ``(n,)``, the cluster label of each row (here ``day_obs``).
    params : `numpy.ndarray`
        Shape ``(p,)``, the fitted parameters.
    scale : `float`
        The fit's residual scale, in the units of ``y``.
    t : `float`, optional
        Huber threshold in units of ``scale`` [dimensionless].

    Returns
    -------
    cov : `numpy.ndarray`
        Shape ``(p, p)``, in the units of the parameters.
    """
    u = (y - X @ params) / scale
    psi = np.clip(u, -t, t)
    dpsi = (np.abs(u) < t).astype(float)
    A = (X * dpsi[:, None]).T @ X / scale
    _, ci = np.unique(clusters, return_inverse=True)
    nc = ci.max() + 1
    g = np.zeros((nc, X.shape[1]))
    np.add.at(g, ci, psi[:, None] * X)
    Ai = np.linalg.inv(A)
    return Ai @ (g.T @ g) @ Ai * nc / (nc - 1)


def need_visits(sci, ccd, state_estimator, n_modes, dof_set, zk_noll, dofs, visit_ids=None,
                source_estimator=None, source_dof_set='standard_22', joint=None, pointing=None,
                z_correction=None):
    """Per science visit, the DOF needed beyond the LUT: need = R(Dev) + Π(Trim + ΔLUT).

    Parameters
    ----------
    sci : `pandas.DataFrame`
        Science visits: ``visit_id`` and the Trim ``dof0..49`` with ΔLUT already added
        [µm, deg].
    ccd : `pandas.DataFrame`
        The corner-sensor table `corner_deviation` reads.
    state_estimator
        StateEstimator of ``dof_set`` and ``n_modes``.
    n_modes : `int`
    dof_set : `str`
        `rubinwork.aos_state.DOF_SETS` key.
    zk_noll : `list` [`int`]
        Corner Zernike Noll indices.
    dofs : `list` [`int`]
        DOF to return, 50-DOF indices.
    visit_ids : array_like, optional
        Visits to recover; default every visit of ``sci``.
    source_estimator, source_dof_set : optional
        As in `need_pairs`: the Trim on ``source_dof_set`` projected into a reduced scheme.
    joint : `rubinwork.joint_state.JointRecovery`, optional
        Recover from the corner wavefront and the pointing together, on ``dof_set``; the
        Trim is projected with ``joint.project``. ``state_estimator`` is then unused.
    pointing : `pandas.DataFrame`, optional
        With ``joint``: indexed by ``visit_id``, ``dp_xel``, ``dp_el``, the pointing datum
        [arcsec]. Visits not in it are dropped.
    z_correction : `pandas.DataFrame`, optional
        Subtracted from the corner deviation before the recovery: indexed by ``visit_id``,
        the `corner_deviation` columns [µm of wavefront, OCS]. Visits not in it are dropped.

    Returns
    -------
    per : `pandas.DataFrame`
        Indexed by ``visit_id``, visits with a complete corner deviation and a finite Trim:
        ``dev_dof{k}`` (R(Dev)), ``trim_dof{k}`` (Π(Trim + ΔLUT)), ``need_dof{k}`` [µm, deg]
        and ``resid_rms_um``, the recovery residual [µm of wavefront].
    """
    dof_idx = aos_state.DOF_SETS[dof_set]
    if visit_ids is None:
        visit_ids = sci['visit_id'].to_numpy()
    z_dev = corner_deviation(ccd, np.unique(visit_ids), zk_noll=zk_noll)
    if z_correction is not None:
        z_dev = (z_dev - z_correction.reindex(index=z_dev.index, columns=z_dev.columns)).dropna()
    sci_i = sci.set_index('visit_id')
    if joint is not None:
        return _need_visits_joint(z_dev, sci_i, joint, pointing, dof_idx, dofs)
    pvis = recover_states(z_dev, sci_i, state_estimator, n_modes, dof_set)
    vids = pvis.index.to_numpy()
    dev50 = np.zeros((len(vids), 50))
    trim50 = np.zeros_like(dev50)
    for k in dof_idx:
        dev50[:, k] = pvis[f'dev_dof{k}']
    trim_idx = dof_idx if source_estimator is None else aos_state.DOF_SETS[source_dof_set]
    trim50[:, trim_idx] = sci_i.loc[vids, [f'dof{k}' for k in trim_idx]].to_numpy(float)
    trim_p = project_dofs(trim50, state_estimator, n_modes, source_estimator=source_estimator)
    cols = {}
    for name, x in (('dev', dev50), ('trim', trim_p), ('need', dev50 + trim_p)):
        cols.update({f'{name}_dof{k}': x[:, k] for k in dofs})
    cols['resid_rms_um'] = pvis['resid_rms_um'].to_numpy()
    return pd.DataFrame(cols, index=pvis.index)


def _need_visits_joint(z_dev, sci_i, joint, pointing, dof_idx, dofs):
    """`need_visits` with a `rubinwork.joint_state.JointRecovery`."""
    vids = [v for v in z_dev.index if v in sci_i.index and v in pointing.index]
    trim_idx = dof_idx if joint.src_idx is None else list(joint.src_idx)
    tr = sci_i.loc[vids, [f'dof{k}' for k in trim_idx]].to_numpy(float)
    good = np.isfinite(tr).all(axis=1)
    vids, tr = list(np.asarray(vids)[good]), tr[good]
    dev, resid = joint.recover(z_dev.loc[vids].to_numpy(float),
                               pointing.loc[vids, ['dp_xel', 'dp_el']].to_numpy(float))
    dev50, trim_p = np.zeros((len(vids), 50)), np.zeros((len(vids), 50))
    dev50[:, dof_idx] = dev
    trim_p[:, dof_idx] = joint.project(tr)
    cols = {}
    for name, x in (('dev', dev50), ('trim', trim_p), ('need', dev50 + trim_p)):
        cols.update({f'{name}_dof{k}': x[:, k] for k in dofs})
    cols['resid_rms_um'] = resid
    return pd.DataFrame(cols, index=pd.Index(vids, name='visit_id'))


def need_pairs(sci, ccd, state_estimator, n_modes, dof_set, max_dt_min, el_cuts, rot_cuts,
               zk_noll, dofs, source_estimator=None, source_dof_set='standard_22', joint=None,
               pointing=None, z_correction=None):
    """Elevation and rotator pairs with the DOF needed beyond the LUT at both ends.

    need = R(Dev) + Π(Trim + ΔLUT): the corner-sensor deviation recovered into DOF plus the
    Trim (with ΔLUT added) projected onto the kept modes (`project_dofs`).

    Parameters
    ----------
    sci : `pandas.DataFrame`
        Science visits of the nights to use: ``visit_id``, ``day_obs``, ``band``,
        ``obs_start_mjd``, ``altitude_deg``, ``azimuth_deg_consdb``,
        ``rotator_angle_deg`` and the Trim ``dof0..49`` with ΔLUT already added [µm, deg].
    ccd : `pandas.DataFrame`
        The corner-sensor table `corner_deviation` reads.
    state_estimator
        StateEstimator of ``dof_set`` and ``n_modes``.
    n_modes : `int`
    dof_set : `str`
        `rubinwork.aos_state.DOF_SETS` key.
    max_dt_min : `float`
        Largest time between the two visits of a pair [min].
    el_cuts, rot_cuts : `dict`
        `find_pairs` ``d_el``/``d_rot`` windows of the elevation and rotator pairs [deg].
    zk_noll : `list` [`int`]
        Corner Zernike Noll indices.
    dofs : `list` [`int`]
        DOF to carry, 50-DOF indices.
    source_estimator : optional
        For a reduced scheme (e.g. Camera 5/5): the StateEstimator of ``source_dof_set``,
        so the Trim on all of those DOF is projected into the kept ones (`project_dofs`).
    source_dof_set : `str`, optional
        DOF set of the Trim when ``source_estimator`` is given.
    joint, pointing : optional
        As in `need_visits`: the joint wavefront and pointing recovery.
    z_correction : `pandas.DataFrame`, optional
        As in `need_visits`.

    Returns
    -------
    pairs : `pandas.DataFrame`
        One row per pair, a pair in both sets kept once (``in_both``): ``kind``
        (``elevation`` or ``rotator``), the `find_pairs` columns, ``el_2_deg``,
        ``rot_2_deg``, and ``need_dof{k}_1``, ``need_dof{k}_2``, ``d_need_dof{k}``.
    """
    pe = find_pairs(sci, max_dt_min, max_daz=None, **el_cuts).assign(kind='elevation')
    pr = find_pairs(sci, max_dt_min, max_daz=None, **rot_cuts).assign(kind='rotator')
    pv = np.unique(np.r_[pe['visit_id_1'], pe['visit_id_2'], pr['visit_id_1'],
                         pr['visit_id_2']])
    per = need_visits(sci, ccd, state_estimator, n_modes, dof_set, zk_noll, dofs,
                      visit_ids=pv, source_estimator=source_estimator,
                      source_dof_set=source_dof_set, joint=joint,
                      pointing=pointing, z_correction=z_correction)[[f'need_dof{k}' for k in dofs]]
    both = pd.concat([pe, pr], ignore_index=True)
    both['in_both'] = both.duplicated(['visit_id_1', 'visit_id_2'], keep=False)
    both = both.drop_duplicates(['visit_id_1', 'visit_id_2'], keep='first').reset_index(
        drop=True)
    both = attach_deltas(both, per, [f'need_dof{k}' for k in dofs])
    both = both[both[f'd_need_dof{dofs[0]}'].notna()].reset_index(drop=True)
    both['el_2_deg'] = both['el_1_deg'] + both['d_el_deg']
    both['rot_2_deg'] = both['rot_1_deg'] + both['d_rot_deg']
    return both


def cell_slopes(pairs, kind, dofs, el_edges, rot_edges, min_pairs=50):
    """Per cell of mean elevation x mean camera rotator angle, the slope of each DOF change.

    In each cell, a Huber fit of DOF₂ − DOF₁ on [1, ΔEl, ΔRot] with night-clustered errors.

    Parameters
    ----------
    pairs : `pandas.DataFrame`
        Visit pairs with ``el_1_deg``, ``d_el_deg``, ``rot_1_deg``, ``d_rot_deg``,
        ``day_obs`` and ``d_need_dof{k}``.
    kind : `str`
        ``"elevation"`` keeps the slope on ΔEl, ``"rotator"`` the slope on ΔRot.
    dofs : iterable of `int`
        DOF indices to fit.
    el_edges : sequence of `float`
        Edges of the mean-elevation bands [deg].
    rot_edges : callable
        ``rot_edges(el_lo)`` gives the mean-rotator cell edges [deg] for the band starting
        at ``el_lo`` [deg].
    min_pairs : `int`, optional
        Fewest pairs a cell needs.

    Returns
    -------
    cells : `pandas.DataFrame`
        One row per (cell, DOF): ``kind``, ``dof``, band edges, ``n``, the mean ``el`` and
        ``rot`` [deg], ``slope`` and ``err`` [DOF unit per deg].
    """
    import statsmodels.api as sm

    k = 1 if kind == 'elevation' else 2
    emid = (pairs.el_1_deg + 0.5 * pairs.d_el_deg).to_numpy()
    rmid = (pairs.rot_1_deg + 0.5 * pairs.d_rot_deg).to_numpy()
    rows = []
    for lo, hi in zip(el_edges[:-1], el_edges[1:]):
        edges = rot_edges(lo)
        for r0, r1 in zip(edges[:-1], edges[1:]):
            m = (emid >= lo) & (emid < hi) & (rmid >= r0) & (rmid < r1)
            if m.sum() < min_pairs:
                continue
            c = pairs[m]
            X = sm.add_constant(np.column_stack([c.d_el_deg, c.d_rot_deg]), has_constant='add')
            for d in dofs:
                y = c[f'd_need_dof{d}'].to_numpy(float)
                ok = np.isfinite(y)
                if ok.sum() < min_pairs:
                    continue
                f = sm.RLM(y[ok], X[ok], M=sm.robust.norms.HuberT()).fit()
                cov = huber_cluster_cov(X[ok], y[ok], c.day_obs.to_numpy()[ok], f.params,
                                        f.scale)
                rows.append({'kind': kind, 'dof': d, 'el_lo': lo, 'el_hi': hi, 'rot_lo': r0,
                             'rot_hi': r1, 'n': int(ok.sum()), 'el': emid[m][ok].mean(),
                             'rot': rmid[m][ok].mean(), 'slope': f.params[k],
                             'err': float(np.sqrt(cov[k, k]))})
    return pd.DataFrame(rows)


def copy_wide_cells(cells, kind, el_lo, edges):
    """Spread the wide cells of one elevation band over narrower ones.

    Each new cell (``edges``) inside a wide cell gets the wide cell's slope at its own
    centre; its error is the wide cell's times sqrt(number of copies), so the copies weigh
    in a fit as the one cell did.

    Parameters
    ----------
    cells : `pandas.DataFrame`
        `cell_slopes` output, with a ``source`` column or without.
    kind : `str`
        Cell kind to spread.
    el_lo : `float`
        Lowest elevation of the band [deg].
    edges : sequence of `float`
        RotAng edges of the new cells [deg].

    Returns
    -------
    cells : `pandas.DataFrame`
        The band's wide cells replaced by copies, ``source`` = ``copied``.
    """
    cells = cells.assign(source=cells.get('source', 'measured'))
    wide = (cells.kind == kind) & (cells.el_lo == el_lo)
    edges = np.asarray(edges, float)
    new = []
    for r in cells[wide].itertuples(index=False):
        inside = [(a, b) for a, b in zip(edges[:-1], edges[1:])
                  if a >= r.rot_lo - 1e-9 and b <= r.rot_hi + 1e-9]
        for a, b in inside:
            new.append({**r._asdict(), 'rot_lo': a, 'rot_hi': b, 'rot': 0.5 * (a + b),
                        'err': r.err * np.sqrt(len(inside)), 'source': 'copied'})
    return pd.concat([cells[~wide], pd.DataFrame(new)], ignore_index=True)


def fill_cells(cells, kind, el_edges, rot_edges, min_pairs):
    """Replace thin or empty cells by a linear extrapolation of the nearest full cells.

    Along elevation for ``kind`` ``elevation`` (the same RotAng cell in other bands), along
    RotAng for ``rotator`` (other cells of the same band). Cells from `copy_wide_cells`
    count as full. The two nearest cells with at
    least ``min_pairs`` pairs on one side give a line through their slopes at their mean
    angles, evaluated at the cell centre; with full cells on both sides it interpolates
    between the nearest of each. The error is propagated from the two slopes.

    Parameters
    ----------
    cells : `pandas.DataFrame`
        `cell_slopes` output, with a ``source`` column or without.
    kind : `str`
        ``elevation`` or ``rotator``.
    el_edges : sequence of `float`
        Elevation band edges [deg].
    rot_edges : callable
        ``rot_edges(el_lo)``, the RotAng cell edges of a band [deg].
    min_pairs : `int`
        Fewest pairs a cell needs to be kept.

    Returns
    -------
    cells : `pandas.DataFrame`
        Thin cells replaced, filled ones added, ``source`` = ``extrapolated`` (``n`` is the
        pairs the cell had, 0 if none).
    """
    cells = cells.assign(source=cells.get('source', 'measured'))
    mine = cells[cells.kind == kind]
    along_el = kind == 'elevation'
    grid = [(lo, hi, a, b) for lo, hi in zip(el_edges[:-1], el_edges[1:])
            for a, b in zip(rot_edges(lo)[:-1], rot_edges(lo)[1:])]
    drop, new = [], []
    for dof in sorted(mine.dof.unique()):
        d = mine[mine.dof == dof]
        ok = (d.n >= min_pairs) | (d.source == 'copied')
        full = d[ok]
        for lo, hi, a, b in grid:
            here = d[(d.el_lo == lo) & np.isclose(d.rot_lo, a)]
            if len(here) and ok[here.index].iloc[0]:
                continue
            if along_el:
                line = full[np.isclose(full.rot_lo, a)]
                x0, pos = 0.5 * (lo + hi), line.el.to_numpy()
            else:
                line = full[full.el_lo == lo]
                x0, pos = 0.5 * (a + b), line.rot.to_numpy()
            if len(line) < 2:
                continue
            below, above = line[pos < x0], line[pos > x0]
            if len(below) and len(above):
                pick = pd.concat([below.iloc[[np.argmax(pos[pos < x0])]],
                                  above.iloc[[np.argmin(pos[pos > x0])]]])
            else:
                side = below if len(below) else above
                sp = side.el.to_numpy() if along_el else side.rot.to_numpy()
                pick = side.iloc[np.argsort(np.abs(sp - x0))[:2]]
                if len(pick) < 2:
                    continue
            p = pick.el.to_numpy() if along_el else pick.rot.to_numpy()
            w = (x0 - p[1]) / (p[0] - p[1])  # slope(x0) = w s0 + (1 - w) s1
            s0, s1 = pick.slope.to_numpy()
            e0, e1 = pick.err.to_numpy()
            other = (pick.rot if along_el else pick.el).mean()
            drop += list(here.index)
            new.append({'kind': kind, 'dof': dof, 'el_lo': lo, 'el_hi': hi, 'rot_lo': a,
                        'rot_hi': b, 'n': int(here.n.iloc[0]) if len(here) else 0,
                        'el': x0 if along_el else other, 'rot': other if along_el else x0,
                        'slope': w * s0 + (1 - w) * s1,
                        'err': float(np.hypot(w * e0, (1 - w) * e1)),
                        'source': 'extrapolated'})
    return pd.concat([cells.drop(index=drop), pd.DataFrame(new)], ignore_index=True)


def derivative_design(elevation, rotation, terms, kind, scale=90.0):
    """Derivative of the polynomial terms (El/scale)^i (RotAng/scale)^j.

    Parameters
    ----------
    elevation, rotation : array-like
        Elevation and camera rotator angle [deg].
    terms : list of (`int`, `int`)
        (i, j) powers.
    kind : `str`
        ``"elevation"`` for d/dEl, ``"rotator"`` for d/dRotAng.
    scale : `float`, optional
        Angle scale [deg], `rubinwork.common.hexapod_lut.POLY_SCALE_DEG`.

    Returns
    -------
    X : `numpy.ndarray`
        (n, len(terms)) design [per deg].
    """
    e = np.asarray(elevation, float) / scale
    t = np.asarray(rotation, float) / scale
    if kind == 'elevation':
        cols = [i * e ** max(i - 1, 0) * t ** j / scale for i, j in terms]
    else:
        cols = [j * e ** i * t ** max(j - 1, 0) / scale for i, j in terms]
    return np.column_stack(cols)


def _floor_for_unit_chi2(r, err):
    """Error floor f with sum r² / (err² + f²) = n; zero if already at or below n."""
    if np.sum(r ** 2 / err ** 2) <= len(r):
        return 0.0
    lo, hi = 0.0, float(np.max(np.abs(r)) + np.max(err))
    for _ in range(60):
        f = 0.5 * (lo + hi)
        lo, hi = (f, hi) if np.sum(r ** 2 / (err ** 2 + f ** 2)) > len(r) else (lo, f)
    return 0.5 * (lo + hi)


def fit_cell_slopes(cells, terms, scale=90.0, n_iter=30):
    """Fit the polynomial's derivatives to cell slopes, weights 1/(err² + floor²).

    One floor per slope kind, iterated so each kind has chi2/dof = 1 (zero where the errors
    alone give chi2/dof <= 1).

    Parameters
    ----------
    cells : `pandas.DataFrame`
        Output of `cell_slopes` for one DOF, either or both kinds.
    terms : list of (`int`, `int`)
        (i, j) powers; the constant cancels and is not fit.
    scale : `float`, optional
        Angle scale [deg] of the scaled coefficients.
    n_iter : `int`, optional
        Floor iterations.

    Returns
    -------
    theta : `numpy.ndarray`
        Coefficients of the scaled terms (El/scale)^i (RotAng/scale)^j [DOF unit].
    cov : `numpy.ndarray`
        Their covariance.
    summary : `dict`
        Cells, terms, and per kind the floor [DOF unit per deg] and chi2/dof.
    """
    groups = list(cells.groupby('kind'))
    X = np.vstack([derivative_design(g.el, g.rot, terms, k, scale) for k, g in groups])
    y = np.concatenate([g.slope.to_numpy() for _, g in groups])
    err = np.concatenate([g.err.to_numpy() for _, g in groups])
    kinds = np.concatenate([[k] * len(g) for k, g in groups])
    floor = {k: 0.0 for k, _ in groups}
    for _ in range(n_iter):
        sig2 = err ** 2 + np.array([floor[k] ** 2 for k in kinds])
        A = X.T @ (X / sig2[:, None])
        theta = np.linalg.solve(A, X.T @ (y / sig2))
        r = y - X @ theta
        floor = {k: _floor_for_unit_chi2(r[kinds == k], err[kinds == k]) for k in floor}
    sig2 = err ** 2 + np.array([floor[k] ** 2 for k in kinds])
    summary = {'n_cells': int(len(y)), 'n_pairs': int(cells.n.sum()), 'n_terms': len(terms)}
    for k in floor:
        m = kinds == k
        summary[f'n_cells_{k}'] = int(m.sum())
        summary[f'floor_{k}'] = floor[k]
        summary[f'chi2dof_{k}'] = float(np.sum(r[m] ** 2 / sig2[m]) / m.sum())
    summary['nmad_pull'] = float(1.4826 * np.median(np.abs(r / np.sqrt(sig2))))
    return theta, np.linalg.inv(A), summary
