"""Build one ``visit_pairs_lut`` variant: pairs, the ΔLUT fit, a candidate LUT, manifest.

Run: ``python -m rubinwork.products.visit_pairs_lut.builders.build --variant v23post-el22_12-rot5_5``
"""
import argparse
import datetime
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml

from ... import catalog, manifest
from .. import reader
from ... import cwfs_science
from ... import ogk_covariance
from ... import value_added
from ...fitted_smatrix import reader as fsm_reader
from .... import aos_state
from .... import joint_state as JS
from .... import visit_pairs as VP
from ....tpoint import MAX_OFFSET
from ....common import hexapod_lut
from ....thermal_focus import lib as tf_lib

# Hexapod CSC axis -> 50-DOF index, per hexapod (value_added lut_dof order z, x, y, u, v).
AXIS_DOF = {"m2": {"z": 0, "x": 1, "y": 2, "u": 3, "v": 4},
            "camera": {"z": 5, "x": 6, "y": 7, "u": 8, "v": 9}}
SUBCONFIG = {"m2": "m2_config", "camera": "camera_config"}
# Nights near the LUT changes, dropped as in aos/rotator_pairs (cross_term.py).
EXTRA_EXCLUDE_NIGHTS = (20251214, 20251216, 20260419)


def _current(product, variant):
    return catalog.manifest(product, variant)["build"]


POINTING_COLUMNS = ["pointing_dxel_arcsec", "pointing_del_arcsec", "colloff_ca_arcsec",
                    "colloff_ce_arcsec", "hex_n_move"]


def science_visits(day_obs, pointing=False):
    """Science visits with Trim + ΔLUT in dof0..9 and ConsDB pointing [µm, deg].

    ``pointing`` also loads the RubinTV pointing offset and the collimation offset.
    """
    lo, hi = day_obs
    trim = [f"dof{k}" for k in range(50)]
    dlut = [f"dlut_dof{k}" for k in range(10)]
    extra = POINTING_COLUMNS if pointing else []
    vis = value_added.visits(day_obs_range=(lo, hi),
                             columns=["visit_id", "day_obs", "seq_num"] + trim + dlut + extra)
    vis = vis.dropna(subset=dlut)
    for k in range(10):
        vis[f"dof{k}"] = vis[f"dof{k}"] + vis[f"dlut_dof{k}"]
    vis = value_added.join_consdb(vis, groups=("meta",))
    need = ["band", "obs_start_mjd", "altitude_deg", "azimuth_deg_consdb", "rotator_angle_deg"]
    sci = vis[vis["img_type"] == "science"].dropna(subset=need).copy()
    for c in need[1:]:
        sci[c] = pd.to_numeric(sci[c]).astype(float)
    drop = set(tf_lib.LUT_EPOCH_OFFSET_NIGHTS) | set(EXTRA_EXCLUDE_NIGHTS)
    return sci[(sci.day_obs >= lo) & (sci.day_obs <= hi) & ~sci.day_obs.isin(drop)]


def fit_axis(pairs, terms, y_col):
    """Huber fit of Δneed on [1, ΔB] with night-clustered covariance; native units."""
    y = pairs[y_col].to_numpy(float)
    ok = np.isfinite(y)
    p = pairs[ok]
    dB = (hexapod_lut.poly_design(p.el_2_deg, p.rot_2_deg, terms)
          - hexapod_lut.poly_design(p.el_1_deg, p.rot_1_deg, terms))
    X = np.column_stack([np.ones(len(p)), dB])
    res = sm.RLM(y[ok], X, M=sm.robust.norms.HuberT()).fit()
    cov = VP.huber_cluster_cov(X, y[ok], p.day_obs.to_numpy(), res.params, res.scale)
    coef, cov_n = hexapod_lut.scaled_to_native(res.params[1:], cov[1:, 1:], terms)
    resid = y[ok] - X @ res.params
    summary = {"n_pairs": int(len(p)), "n_nights": int(p.day_obs.nunique()),
               "n_terms": len(terms), "intercept": float(res.params[0]),
               "huber_scale": float(res.scale),
               "nmad_resid": float(1.4826 * np.median(np.abs(resid - np.median(resid))))}
    return coef, cov_n, summary


def wavefront_metric(se, n_modes):
    """M = Gᵀ G for the hexapod DOF 0-9, G mapping a DOF change to the wavefront amplitudes
    of the kept modes (singular value times v-mode amplitude), so rᵀ M r is the squared
    wavefront of a DOF residual r in the fit's mode space [µm of wavefront per µm or deg]."""
    G = np.zeros((n_modes, 10))
    for d in range(10):
        e = np.zeros(50)
        e[d] = 1.0
        G[:, d] = se.S[:n_modes] * se.get_vmodes_from_dofs(e)[:n_modes]
    return G.T @ G


def fit_joint_wavefront(pairs, terms_by_dof, M, norm_weights, ridge=1e-6, n_iter=15):
    """One robust fit of every hexapod axis at once, weighted by the wavefront.

    Each pair's residual is the 10-DOF vector r = Δneed − ΔLUT_model, and its size is
    sqrt(rᵀ M r), the wavefront it leaves in the fit's modes. Huber weights per pair (on
    that size, cut at 2 × its median), iterated. Directions M does not see (dropped modes)
    get a small ridge on the coefficients in normalized DOF units (divided by
    ``norm_weights``, the estimator's normalization of DOF 0-9), scaled to ``ridge`` × the
    mean normalized diagonal, so the solution there is the smallest normalized motion.
    Night-clustered sandwich covariance.

    Returns ``{dof: (coef_native, cov_native, summary)}`` with the terms of
    ``terms_by_dof[dof]`` (an intercept per DOF is fit and dropped).
    """
    y = pairs[[f"d_need_dof{d}" for d in range(10)]].to_numpy(float)
    ok = np.isfinite(y).all(axis=1)
    p, y = pairs[ok], y[ok]
    e1, r1 = p.el_1_deg.to_numpy(), p.rot_1_deg.to_numpy()
    e2, r2 = e1 + p.d_el_deg.to_numpy(), r1 + p.d_rot_deg.to_numpy()
    D, idx, start = {}, {}, 0
    for d in range(10):
        terms = terms_by_dof[d]
        D[d] = np.column_stack([np.ones(len(p)),
                                hexapod_lut.poly_design(e2, r2, terms)
                                - hexapod_lut.poly_design(e1, r1, terms)])
        idx[d] = slice(start, start + D[d].shape[1])
        start += D[d].shape[1]
    n_par = start
    w = np.ones(len(p))

    def normal(w):
        A = np.zeros((n_par, n_par))
        for a in range(10):
            Dw = D[a] * w[:, None]
            for b in range(10):
                if M[a, b] != 0:
                    A[idx[a], idx[b]] = M[a, b] * (Dw.T @ D[b])
        b_vec = np.concatenate([D[a].T @ (w * (y @ M[:, a])) for a in range(10)])
        return A, b_vec

    lam = None
    for _ in range(n_iter):
        A, b_vec = normal(w)
        if lam is None:
            nw2 = np.concatenate([np.full(D[d].shape[1], norm_weights[d] ** 2)
                                  for d in range(10)])
            lam = ridge * np.mean(np.diag(A) * nw2)
            R = np.diag(lam / nw2)
            for d in range(10):  # intercepts are not penalized
                R[idx[d].start, idx[d].start] = 0.0
        theta = np.linalg.solve(A + R, b_vec)
        pred = np.column_stack([D[d] @ theta[idx[d]] for d in range(10)])
        res = y - pred
        rho = np.sqrt(np.einsum("ni,ij,nj->n", res, M, res))
        cut = 2.0 * np.median(rho)
        w_new = np.minimum(1.0, cut / np.maximum(rho, 1e-12))
        if np.max(np.abs(w_new - w)) < 1e-4:
            w = w_new
            break
        w = w_new
    A, _ = normal(w)
    Ainv = np.linalg.inv(A + R)
    Mr = res @ M
    score = np.concatenate([D[d] * (w * Mr[:, d])[:, None] for d in range(10)], axis=1)
    g = pd.DataFrame(score).groupby(p.day_obs.to_numpy()).sum().to_numpy()
    cov = Ainv @ (g.T @ g) @ Ainv
    out = {}
    for d in range(10):
        sl = slice(idx[d].start + 1, idx[d].stop)
        coef, cov_n = hexapod_lut.scaled_to_native(theta[sl], cov[sl, sl], terms_by_dof[d])
        r = res[:, d]
        out[d] = (coef, cov_n, {
            "n_pairs": int(len(p)), "n_nights": int(p.day_obs.nunique()),
            "n_terms": len(terms_by_dof[d]), "intercept": float(theta[idx[d].start]),
            "huber_scale": float(cut),
            "nmad_resid": float(1.4826 * np.median(np.abs(r - np.median(r))))})
    return out


def pointing_datum(sci, cfg):
    """Visits with a usable pointing datum, and Δp less each epoch's median [arcsec].

    Δp = Δp^RTV + Δp^coll (cross-el, el). Kept: visits inside a ``cfg["epochs"]`` range,
    with a plate solve, no hexapod move during the exposure, a total offset below
    `rubinwork.tpoint.MAX_OFFSET`, a collimation offset where the epoch has one, and
    |Δp − epoch median| within ``cfg["cut_nmad"]`` nMAD on both axes. With
    ``cfg["subtract_azimuth"]``, the azimuth terms of `rubinwork.joint_state.azimuth_terms`
    are fitted and removed.
    """
    ep = pd.Series(pd.NA, index=sci.index, dtype=object)
    for name, e in cfg["epochs"].items():
        ep[(sci.day_obs >= e["day_obs"][0]) & (sci.day_obs <= e["day_obs"][1])] = name
    has_coll = ep.map({n: bool(e["colloff"]) for n, e in cfg["epochs"].items()})
    ok = (ep.notna() & sci.pointing_dxel_arcsec.notna() & sci.pointing_del_arcsec.notna()
          & (sci.hex_n_move.fillna(0) == 0)
          & (np.hypot(sci.pointing_dxel_arcsec, sci.pointing_del_arcsec) < MAX_OFFSET)
          & (sci.colloff_ca_arcsec.notna() | ~has_coll.fillna(True).astype(bool)))
    s = sci[ok]
    dp = JS.pointing_datum(s.pointing_dxel_arcsec, s.pointing_del_arcsec,
                           s.colloff_ca_arcsec, s.colloff_ce_arcsec)
    dp, good, zero = JS.epoch_cut(dp, ep[ok].to_numpy(), float(cfg["cut_nmad"]))
    az_coeffs = None
    if cfg.get("subtract_azimuth"):
        g = s[good]
        az_part, az_coeffs = JS.azimuth_terms(
            dp[good], g.altitude_deg, g.azimuth_deg_consdb, g.rotator_angle_deg, g.day_obs,
            poly_scale_deg=hexapod_lut.POLY_SCALE_DEG)
        dp[good] -= az_part
    out = pd.DataFrame({"dp_xel": dp[:, 0], "dp_el": dp[:, 1]},
                       index=pd.Index(s.visit_id.to_numpy(), name="visit_id"))[good]
    return out, zero, az_coeffs


def joint_recovery(scheme, cfg, fsm_name, fsm_build, zk_noll, source=None):
    """`rubinwork.joint_state.JointRecovery` of a scheme with ``pointing: true``.

    ``source`` (the variant's ``trim_source``): when its DOF set is larger than the
    scheme's, the Trim on it is projected through the scheme's recovery.
    """
    S_astro = fsm_reader.load(cfg["astro_smatrix"])[0]

    def model(dof_set, n_modes):
        se = fsm_reader.state_estimator(fsm_name, fsm_build, dof_set=dof_set, n_modes=n_modes)
        A, w, V = JS.corner_model(aos_state.corner_recovery_basis(se))
        return A, w, V, JS.pointing_matrix(S_astro, n_dof=len(aos_state.DOF_SETS[dof_set]))

    A, w, V, Q = model(scheme["dof_set"], int(scheme["n_modes"]))
    src = {}
    if source is not None and source["dof_set"] != scheme["dof_set"]:
        A_s, _, _, Q_s = model(source["dof_set"], int(source["n_modes"]))
        src = dict(A_src=A_s, Q_src=Q_s, src_idx=aos_state.DOF_SETS[source["dof_set"]])
    labels, C = ogk_covariance.matrix(*cfg["covariance"])
    o = [labels.index((r, j)) for r in VP.RAFTS for j in zk_noll]
    return JS.JointRecovery(A, Q, w, V, C[np.ix_(o, o)], int(scheme["n_modes"]),
                            sigma_b=float(cfg["sigma_b_arcsec"]), modes=scheme.get("modes"), **src)


def corner_ccs_correction(sci, ccd, vc, cfg, jr, pointing, args):
    """Per-visit OCS correction R(θ) c for a camera-fixed corner term (plan 3e, Plan 1).

    ``cfg["mode"]``: ``fit`` fits c over the variant's elevation and rotator pairs with
    `rubinwork.joint_state.fit_corner_ccs`, the state eliminated per pair by the rotator
    scheme's joint recovery ``jr`` (with the pointing rows when ``cfg["pointing"]``);
    ``median`` takes c as the per-corner median CCS deviation over the sample visits.

    Returns
    -------
    corr : `pandas.DataFrame`
        R(θ) c per visit, indexed by ``visit_id``, the `corner_deviation` columns [µm].
    info : `dict`
        c per corner and Noll term [µm, CCS], the amplitude per spin pair [µm], and the fit
        diagnostics.
    """
    zk = list(vc["zk_noll"])
    max_dt, el_cuts, rot_cuts = args[0], args[1], args[2]
    z = VP.corner_deviation(ccd, sci.visit_id.to_numpy(), zk_noll=zk)
    theta = ccd[ccd.visit.isin(z.index)].groupby("visit").rot_tel_pos.median()
    z = z[z.index.isin(theta.index) & z.index.isin(pointing.index)]
    th = theta.reindex(z.index).to_numpy(float)
    info = {"mode": cfg["mode"], "n_visits": int(len(z))}
    if cfg["mode"] == "median":
        c = JS.corner_ccs_median(z.to_numpy(float), th, zk)
    else:
        pr = pd.concat([VP.find_pairs(sci, max_dt, max_daz=None, **el_cuts),
                        VP.find_pairs(sci, max_dt, max_daz=None, **rot_cuts)])
        pr = pr.drop_duplicates(["visit_id_1", "visit_id_2"])
        pos = pd.Series(np.arange(len(z)), index=z.index)
        pr = pr[pr.visit_id_1.isin(pos.index) & pr.visit_id_2.isin(pos.index)]
        ids = np.column_stack([pos[pr.visit_id_1].to_numpy(), pos[pr.visit_id_2].to_numpy()])
        dp = pointing.reindex(z.index)[["dp_xel", "dp_el"]].to_numpy(float)
        fit = JS.fit_corner_ccs(jr, z.to_numpy(float), dp, th, ids, zk,
                                use_pointing=bool(cfg.get("pointing", True)))
        c = fit["c"]
        err = np.sqrt(np.diag(fit["cov"]))
        info.update({k: fit[k] for k in ("cond", "n_pairs", "rms_before", "rms_after",
                                         "frac_down")}, pointing=bool(cfg.get("pointing", True)))
    pairs = JS.spin_pairs(zk)
    info["c_um"], info["amplitude_um"] = {}, {}
    for k, r in enumerate(VP.RAFTS):
        info["c_um"][r], info["amplitude_um"][r] = {}, {}
        for p, (ia, ib, _m) in enumerate(pairs):
            i = (k * len(pairs) + p) * 2
            for d, j in enumerate((zk[ia], zk[ib])):
                val = [float(c[i + d])] + ([float(err[i + d])] if cfg["mode"] == "fit" else [])
                info["c_um"][r][f"z{j}"] = val
            info["amplitude_um"][r][f"Z{zk[ia]}/Z{zk[ib]}"] = float(np.hypot(c[i], c[i + 1]))
    corr = pd.DataFrame(JS.corner_ccs_rotate(c, th, zk), index=z.index, columns=z.columns)
    return corr, info


def corner_z11_correction(ccd, visit_ids, zk, cfg):
    """Per-visit correction that turns the corner Z11 deviation into its extra-focal form.

    The corner deviation (`visit_pairs.corner_deviation`) is, per raft, the mean over SW0
    (extra-focal) and SW1 (intra-focal) of total minus Batoid. With ``cfg["side"] ==
    "extra"`` the Z11 deviation becomes SW0's total minus (its Batoid intrinsic + m), where
    m = MIW - Batoid(i band) at that corner for the visit's rotator angle: the MIW
    (``cfg["miw"]``, ``<variant>@<build>``) is an i-band build, so its difference from the
    i-band Batoid is added to the visit's own-band Batoid. The i-band Batoid per corner is
    the median SW0 intrinsic over the i-band visits. Every other term is left unchanged.

    Returns
    -------
    corr : `pandas.DataFrame`
        Indexed by ``visit_id``, the `corner_deviation` columns [µm, OCS], zero except
        ``z11_<raft>``; subtracted from the deviation before the recovery.
    info : `dict`
        m per corner at rotator 0 deg, the i-band Batoid per corner, the median change of
        the corner Z11 deviation [µm] and the visit count.
    """
    from rubinwork import aos_state, miw_corner

    if cfg.get("side") != "extra":
        raise ValueError(f"corner_z11 side {cfg.get('side')!r}: only 'extra' is implemented")
    name, _, bld = cfg["miw"].partition("@")
    look = miw_corner.MiwCornerLookup(
        path=catalog.path("miw", name, bld or catalog.CURRENT) / "intrinsic_split_decomp.parquet", round_deg=1)
    sub = ccd[ccd.visit.isin(np.asarray(visit_ids))].copy()
    sub["side"] = sub.detector.str[-3:]
    tot = sub.zk_OCS_median_z11
    bat = sub.zk_intrinsic_OCS_median_z11
    sw0 = sub[sub.side == "SW0"]
    b_i = sw0[sw0.band == "i"].groupby("raft").zk_intrinsic_OCS_median_z11.median()
    theta = sub.groupby("visit").rot_tel_pos.median()
    sens = list(aos_state.SENSOR_NAMES)
    j11 = look.noll.index(11)
    m_of = {}
    for t in np.unique(np.round(theta.to_numpy(float), 1)):
        f = look.field_at(float(t))
        m_of[t] = {r: f[[i for i, n in enumerate(sens) if n.startswith(r)][0], j11] - b_i[r] for r in VP.RAFTS}
    cur = (tot - bat).groupby([sub.visit, sub.raft]).mean()
    th_row = np.round(theta.reindex(sw0.visit).to_numpy(float), 1)
    m_row = np.array([m_of[t][r] for t, r in zip(th_row, sw0.raft)])
    new = pd.Series((sw0.zk_OCS_median_z11 - sw0.zk_intrinsic_OCS_median_z11).to_numpy() - m_row,
                    index=pd.MultiIndex.from_arrays([sw0.visit, sw0.raft]))
    delta = (cur - new.reindex(cur.index)).unstack("raft")
    cols = [f"z{j}_{r}" for r in VP.RAFTS for j in zk]
    corr = pd.DataFrame(0.0, index=delta.index, columns=cols)
    for r in VP.RAFTS:
        corr[f"z11_{r}"] = delta[r]
    corr.index.name = "visit_id"
    corr = corr.dropna()
    info = {"side": "extra", "miw": cfg["miw"], "n_visits": int(len(corr)),
            "m_rot0_um": {r: float(m_of[min(m_of, key=abs)][r]) for r in VP.RAFTS},
            "batoid_i_sw0_um": {r: float(b_i[r]) for r in VP.RAFTS},
            "median_change_um": {r: float(-delta[r].median()) for r in VP.RAFTS}}
    return corr, info


def compute(variant):
    vc = reader.variant_config(variant)
    fsm_name, _, fsm_build = vc["fitted_smatrix"].partition("@")
    fsm_build = fsm_build or catalog.CURRENT

    def estimator(scheme):
        return fsm_reader.state_estimator(fsm_name, fsm_build, dof_set=scheme["dof_set"],
                                          n_modes=int(scheme["n_modes"]))

    pt_cfg = vc.get("pointing")
    sci = science_visits(vc["day_obs"], pointing=bool(pt_cfg))
    pointing = None
    if pt_cfg:
        pointing, pt_zero, az_coeffs = pointing_datum(sci, pt_cfg)
        sci = sci[sci.visit_id.isin(pointing.index)]
    ccd = cwfs_science.load_table("ccd_visits", vc["cwfs_variant"])
    cuts = {k: {kk: tuple(float(x) for x in vv) for kk, vv in vc[k].items()}
            for k in ("el_cuts", "rot_cuts")}
    args = (float(vc["max_dt_min"]), cuts["el_cuts"], cuts["rot_cuts"], list(vc["zk_noll"]))
    el_s, rot_s = vc["elevation_scheme"], vc["rotator_scheme"]
    # The Trim is on the 22 DOF; a reduced scheme gets it projected into its kept DOF.
    src = vc["trim_source"]
    se_src = estimator(src)

    def pairs_for(scheme, dofs):
        if scheme.get("pointing"):
            jr = joint_recovery(scheme, pt_cfg, fsm_name, fsm_build, list(vc["zk_noll"]),
                                source=src)
            return VP.need_pairs(sci, ccd, None, int(scheme["n_modes"]), scheme["dof_set"],
                                 *args, dofs, joint=jr, pointing=pointing, z_correction=z_corr)
        same = scheme["dof_set"] == src["dof_set"]
        return VP.need_pairs(sci, ccd, se_src if same else estimator(scheme),
                             int(scheme["n_modes"]), scheme["dof_set"], *args, dofs,
                             source_estimator=None if same else se_src,
                             source_dof_set=src["dof_set"], z_correction=z_corr)

    ccs_cfg = vc.get("corner_ccs")
    z_corr = ccs_info = None
    if ccs_cfg:
        jr_rot = joint_recovery(rot_s, pt_cfg, fsm_name, fsm_build, list(vc["zk_noll"]), source=src)
        z_corr, ccs_info = corner_ccs_correction(sci, ccd, vc, ccs_cfg, jr_rot, pointing, args)
    z11_cfg = vc.get("corner_z11")
    z11_info = None
    if z11_cfg:
        z11_corr, z11_info = corner_z11_correction(ccd, sci.visit_id.to_numpy(), list(vc["zk_noll"]), z11_cfg)
        z_corr = z11_corr if z_corr is None else (z_corr + z11_corr.reindex_like(z_corr)).dropna()

    p_el = pairs_for(el_s, list(range(10)))
    p_rot = p_el if rot_s == el_s else pairs_for(rot_s, list(range(5, 10)))
    # A pair in both sets is kept once, as an elevation pair (need_pairs keeps the first).
    cells_fit = vc.get("fit_space", "dof") == "cells"
    # A pair in both sets is kept once, as an elevation pair (need_pairs keeps the first),
    # except in the cells fit, where every pair passing the rotator cut is also a rotator
    # pair, in the rotator scheme.
    rot_use = ((p_rot.kind == "rotator") | p_rot.in_both) if cells_fit \
        else p_rot.kind == "rotator"
    pairs = pd.concat([p_el[p_el.kind == "elevation"].assign(scheme=el_s["dof_set"]),
                       p_rot[rot_use].assign(kind="rotator", scheme=rot_s["dof_set"])],
                      ignore_index=True)

    base = hexapod_lut.load_config(tag=vc["base_lut_tag"])

    def axis_terms(hexa, axis, c0):
        if hexa == "camera":
            terms = hexapod_lut.poly_terms(
                c0.shape, rotation=axis not in vc["camera_elevation_only_axes"])
            extra = [tuple(t) for t in (vc.get("camera_extra_terms") or {}).get(axis, [])]
            return terms + [t for t in extra if t not in terms]
        return [(i, 0) for i in range(1, int(vc["m2_elevation_degree"]) + 1)]

    joint = None
    if vc.get("fit_space", "dof") == "wavefront":
        # Both hexapods in one fit to the wavefront of the elevation scheme's kept modes;
        # every pair is used for every axis.
        terms_by_dof = {}
        for hexa in ("camera", "m2"):
            sub = base[SUBCONFIG[hexa]]
            for ai, axis in enumerate(hexapod_lut.AXES):
                if axis in AXIS_DOF[hexa]:
                    c0 = np.asarray(sub["elevation_rotation_coeffs"][ai], float)
                    terms_by_dof[AXIS_DOF[hexa][axis]] = axis_terms(hexa, axis, c0)
        se_el = estimator(el_s)
        M = wavefront_metric(se_el, int(el_s["n_modes"]))
        nw = np.asarray(se_el.normalization_weights, float)[:10]
        joint = fit_joint_wavefront(pairs, terms_by_dof, M, nw, ridge=float(vc["ridge"]))
    cell_table = None
    if cells_fit:
        # Per cell, the slope of each DOF on ΔEl (elevation pairs, all 10 DOF) or ΔRot
        # (rotator pairs, Camera DOF); then per axis the polynomial's derivatives fit to the
        # slopes at each cell's mean (El, RotAng). M2 uses the elevation cells only.
        cc = vc["cells"]
        el_edges = [float(x) for x in cc["el_edges"]]
        rot_bands = sorted((float(k), v) for k, v in cc["rotator_rot_cells"].items())

        def edges(spec):
            if isinstance(spec, list):
                return [float(x) for x in spec]
            lo, hi = (float(x) for x in cc["rot_range"])
            return list(np.arange(lo, hi + 0.5 * float(spec), float(spec)))

        def rot_edges_rotator(el_lo):
            return edges([v for k, v in rot_bands if el_lo >= k][-1])

        n_min = int(cc["min_pairs"])
        cell_table = pd.concat([
            VP.cell_slopes(pairs[pairs.kind == "elevation"], "elevation", range(10), el_edges,
                           lambda lo: edges(cc["elevation_rot_cell_deg"]), n_min),
            VP.cell_slopes(pairs[pairs.kind == "rotator"], "rotator", range(5, 10), el_edges,
                           rot_edges_rotator, n_min)], ignore_index=True)
        fill = cc.get("fill")
        if fill:
            # Where there are few pairs: the wide rotator cells spread over narrower ones,
            # then cells with fewer than min_pairs replaced by a linear extrapolation of the
            # nearest full cells (along El for elevation cells, RotAng for rotator cells).
            wide = {float(k): float(v) for k, v in (fill.get("copy_wide") or {}).items()}
            for el_lo, width in wide.items():
                cell_table = VP.copy_wide_cells(cell_table, "rotator", el_lo, edges(width))

            def rot_edges_filled(el_lo):
                return edges(wide[el_lo]) if el_lo in wide else rot_edges_rotator(el_lo)

            n_keep = int(fill["min_pairs"])
            cell_table = VP.fill_cells(cell_table, "elevation", el_edges,
                                       lambda lo: edges(cc["elevation_rot_cell_deg"]), n_keep)
            cell_table = VP.fill_cells(cell_table, "rotator", el_edges, rot_edges_filled,
                                       n_keep)
        joint = {}

        def fit_hexapod(hexa, cells):
            out = {}
            for ai, axis in enumerate(hexapod_lut.AXES):
                if axis not in AXIS_DOF[hexa]:
                    continue
                dof = AXIS_DOF[hexa][axis]
                c0 = np.asarray(base[SUBCONFIG[hexa]]["elevation_rotation_coeffs"][ai], float)
                terms = axis_terms(hexa, axis, c0)
                theta, cov, summary = VP.fit_cell_slopes(cells[cells.dof == dof], terms,
                                                         hexapod_lut.POLY_SCALE_DEG)
                coef, cov_n = hexapod_lut.scaled_to_native(theta, cov, terms)
                out[dof] = (coef, cov_n, summary, terms, theta)
            return out

        if vc.get("m2_fixed"):
            # Camera only: M2 keeps the base LUT (ΔLUT zero).
            m2_fit = {}
            for ai, axis in enumerate(hexapod_lut.AXES):
                if axis in AXIS_DOF["m2"]:
                    c0 = np.asarray(base["m2_config"]["elevation_rotation_coeffs"][ai], float)
                    t = axis_terms("m2", axis, c0)
                    z = np.zeros(len(t))
                    m2_fit[AXIS_DOF["m2"][axis]] = (z, np.zeros((len(t), len(t))),
                                                    {"m2_fixed": True}, t, z)
        else:
            m2_fit = fit_hexapod("m2", cell_table[cell_table.kind == "elevation"])
        if vc.get("m2_to_camera"):
            # The M2 ΔLUT is elevation-only, so what the 22/12 elevation pairs put on M2
            # beyond it (its rotator dependence) is handed to the Camera: per elevation
            # pair, the Camera change plus the Camera 5/5 recovery of the corner wavefront
            # that M2's leftover makes, the same projection through which the rotator pairs
            # see M2. Camera elevation cells are refit to that sum.
            ep = pairs[pairs.kind == "elevation"]
            e1, r1 = ep.el_1_deg.to_numpy(), ep.rot_1_deg.to_numpy()
            e2, r2 = ep.el_2_deg.to_numpy(), ep.rot_2_deg.to_numpy()
            m2_left = np.zeros((len(ep), 50))
            for dof, (_, _, _, terms, theta) in m2_fit.items():
                model = (hexapod_lut.poly_design(e2, r2, terms)
                         - hexapod_lut.poly_design(e1, r1, terms)) @ theta
                m2_left[:, dof] = ep[f"d_need_dof{dof}"].to_numpy() - model
            m2_left = np.nan_to_num(m2_left)
            to_cam = VP.project_dofs(m2_left, estimator(rot_s), int(rot_s["n_modes"]),
                                     source_estimator=se_src)
            xfer = ep.assign(**{f"d_need_dof{d}": ep[f"d_need_dof{d}"].to_numpy()
                                + to_cam[:, d] for d in range(5, 10)})
            for d in range(5, 10):
                pairs.loc[pairs.kind == "elevation", f"d_m2_to_cam_dof{d}"] = to_cam[:, d]
            el_cam = VP.cell_slopes(xfer, "elevation", range(5, 10), el_edges,
                                    lambda lo: edges(cc["elevation_rot_cell_deg"]), n_min)
            raw = (cell_table.kind == "elevation") & (cell_table.dof >= 5)
            cell_table.loc[raw, "kind"] = "elevation_before_m2_to_camera"
            cell_table = pd.concat([cell_table, el_cam], ignore_index=True)
        cam_fit = fit_hexapod("camera", cell_table[cell_table.kind.isin(
            ["elevation", "rotator"])])
        joint = {dof: v[:3] for dof, v in {**cam_fit, **m2_fit}.items()}
    if vc.get("fit_space", "dof") == "two_step":
        # Step 1: the Camera axes alone, to the Camera 5/5 recovery of every pair (the
        # elevation scheme, which must be camera_hexapod_5). Step 2: the M2 axes, to the
        # M2 5/5 recovery of every pair less the M2 projection of the step-1 Camera ΔLUT
        # change, so M2 gets only the wavefront the Camera cannot make.
        joint = {}
        base_cam = base[SUBCONFIG["camera"]]["elevation_rotation_coeffs"]
        cam_change = np.zeros((len(pairs), 50))
        e1, r1 = pairs.el_1_deg.to_numpy(), pairs.rot_1_deg.to_numpy()
        e2, r2 = e1 + pairs.d_el_deg.to_numpy(), r1 + pairs.d_rot_deg.to_numpy()
        for axis, dof in AXIS_DOF["camera"].items():
            c0 = np.asarray(base_cam[hexapod_lut.AXES.index(axis)], float)
            terms = axis_terms("camera", axis, c0)
            joint[dof] = fit_axis(pairs, terms, f"d_need_dof{dof}")
            cam_change[:, dof] = np.array(
                [e2 ** i * r2 ** j - e1 ** i * r1 ** j for i, j in terms]).T @ joint[dof][0]
        m2_s = vc["m2_scheme"]
        se_m2 = estimator(m2_s)
        p_m2 = VP.need_pairs(sci, ccd, se_m2, int(m2_s["n_modes"]), m2_s["dof_set"], *args,
                             list(range(5)), source_estimator=se_src,
                             source_dof_set=src["dof_set"], z_correction=z_corr)
        keys = ["visit_id_1", "visit_id_2"]
        proj = VP.project_dofs(cam_change, se_m2, int(m2_s["n_modes"]),
                               source_estimator=se_src)
        own = pairs[keys].assign(**{f"cam_proj_dof{d}": proj[:, d] for d in range(5)})
        m2 = p_m2.merge(own, on=keys, how="inner")
        for d in range(5):
            m2[f"d_need_dof{d}"] = m2[f"d_need_dof{d}"] - m2[f"cam_proj_dof{d}"]
            pairs = pairs.drop(columns=[f"d_need_dof{d}"], errors="ignore")
        pairs = pairs.merge(m2[keys + [f"d_need_dof{d}" for d in range(5)]], on=keys,
                            how="left")
        base_m2 = base[SUBCONFIG["m2"]]["elevation_rotation_coeffs"]
        for axis, dof in AXIS_DOF["m2"].items():
            c0 = np.asarray(base_m2[hexapod_lut.AXES.index(axis)], float)
            joint[dof] = fit_axis(m2, axis_terms("m2", axis, c0), f"d_need_dof{dof}")
    coef_rows, cov_rows, summ_rows = [], [], []
    candidate = {}
    for hexa in ("camera", "m2"):
        sub = base[SUBCONFIG[hexa]]
        if hexa == "camera":
            use = pairs
        else:
            use = pairs[(pairs.kind == "elevation") | pairs.in_both]
        new_coeffs = []
        for ai, axis in enumerate(hexapod_lut.AXES):
            c0 = np.asarray(sub["elevation_rotation_coeffs"][ai], float)
            if axis not in AXIS_DOF[hexa]:  # w: not a DOF
                new_coeffs.append(c0.tolist())
                continue
            dof = AXIS_DOF[hexa][axis]
            terms = axis_terms(hexa, axis, c0)
            if joint is None:
                coef, cov, summary = fit_axis(use, terms, f"d_need_dof{dof}")
            else:
                coef, cov, summary = joint[dof]
            # Constant: Δ = 0 at the anchor (elevation, rotator), since pairs fix only
            # differences.
            e0, t0 = (float(x) for x in vc["anchor"])
            x0 = hexapod_lut.poly_design([e0], [t0], terms)[0] * np.array(
                [hexapod_lut.POLY_SCALE_DEG ** (i + j) for i, j in terms])
            const = -float(x0 @ coef)
            const_err = float(np.sqrt(x0 @ cov @ x0))
            shape = (max(c0.shape[0], max(i for i, _ in terms) + 1),
                     max(c0.shape[1], max(j for _, j in terms) + 1))
            c_new = np.zeros(shape)
            c_new[:c0.shape[0], :c0.shape[1]] = c0
            c_new[0, 0] += const
            coef_rows.append({"hexapod": hexa, "axis": axis, "dof": dof, "i": 0, "j": 0,
                              "coeff": const, "err": const_err,
                              "base_coeff": float(c0[0, 0])})
            for (i, j), c, e in zip(terms, coef, np.sqrt(np.diag(cov))):
                c_new[i, j] += c
                coef_rows.append({"hexapod": hexa, "axis": axis, "dof": dof, "i": i, "j": j,
                                  "coeff": c, "err": e, "base_coeff": float(
                                      c0[i, j]) if i < c0.shape[0] and j < c0.shape[1]
                                  else 0.0})
            for a, ta in enumerate(terms):
                for b, tb in enumerate(terms):
                    cov_rows.append({"hexapod": hexa, "axis": axis, "i_a": ta[0], "j_a": ta[1],
                                     "i_b": tb[0], "j_b": tb[1], "cov": cov[a, b]})
            summ_rows.append({"hexapod": hexa, "axis": axis, "dof": dof,
                              "constant": const, **summary})
            new_coeffs.append(c_new.tolist())
        candidate[SUBCONFIG[hexa]] = {"elevation_rotation_coeffs": new_coeffs}

    tables = {"pairs": pairs, "delta_coeffs": pd.DataFrame(coef_rows),
              "delta_cov": pd.DataFrame(cov_rows), "fit_summary": pd.DataFrame(summ_rows)}
    if cell_table is not None:
        tables["cells"] = cell_table
    inputs = {"value_added": f"v1@{_current('value_added', 'v1')}",
              "cwfs_science": f"{vc['cwfs_variant']}@"
                              f"{_current('cwfs_science', vc['cwfs_variant'])}",
              "fitted_smatrix": f"{fsm_name}@{fsm_build}"}
    config = {**vc, "n_science_visits": int(len(sci)),
              "polynomial_scale_deg": hexapod_lut.POLY_SCALE_DEG}
    if pt_cfg:
        inputs["ogk_covariance"] = (f"{pt_cfg['covariance'][0]}@"
                                    f"{_current('ogk_covariance', pt_cfg['covariance'][0])}")
        inputs["fitted_smatrix_astro"] = (f"{pt_cfg['astro_smatrix']}@"
                                          f"{_current('fitted_smatrix', pt_cfg['astro_smatrix'])}")
        config["pointing_epoch_zero_arcsec"] = {k: [float(x) for x in v]
                                                for k, v in pt_zero.items()}
        config["n_pointing_visits"] = int(len(pointing))
        if az_coeffs is not None:
            config["pointing_azimuth_coeffs_arcsec"] = az_coeffs
    if ccs_info is not None:
        config["corner_ccs_result"] = ccs_info
    if z11_info is not None:
        config["corner_z11_result"] = z11_info
        inputs["miw"] = z11_cfg["miw"]
    return tables, candidate, config, inputs


def csc_config_name(lut_label=None):
    """File name of the CSC configuration in a build: ``MTHexapod/v7/_init.yaml`` of
    ts_config_mttcs (v7 is the CSC's configuration schema), plus the LUT version if set."""
    return f"MTHexapod_v7_init_LUT{lut_label}.yaml" if lut_label else "MTHexapod_v7_init.yaml"


#: Where the code and the analysis behind a build live, for the CSC configuration comment.
REPO_URL = "https://github.com/aaronroodman/rubin-work"


def write_csc_config(path, candidate, base_tag, header):
    """The hexapod CSC's ``MTHexapod/v7/_init.yaml`` at ``base_tag``, its two
    ``elevation_rotation_coeffs`` blocks replaced by ``candidate``'s; every other line as
    in ts_config_mttcs.

    ``header`` (lines of plain text) goes at the top of the file and of each block; the
    base block's own comments follow it, marked as the base's."""
    import subprocess
    repo = str(hexapod_lut.config_repo())
    text = subprocess.run(["git", "-C", repo, "show", f"{base_tag}:{hexapod_lut.NOMINAL_FILE}"],
                          check=True, capture_output=True, text=True).stdout
    lines = text.splitlines()
    out, i = [f"# {h}" for h in header], 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        sub = line.rstrip(":").strip()
        if sub in candidate and not line.startswith(" ") and i + 1 < len(lines) \
                and lines[i + 1].strip() == "elevation_rotation_coeffs:":
            out.append(lines[i + 1])
            out += [f"    # {h}" for h in header]
            j = i + 2
            base_notes = []
            while j < len(lines) and lines[j].strip().startswith("#"):
                base_notes.append(lines[j].strip().lstrip("#").strip())
                j += 1
            if base_notes:
                out.append(f"    # Base ({base_tag}) comments:")
                out += [f"    #   {n}" for n in base_notes if n]
            for axis in candidate[sub]["elevation_rotation_coeffs"]:
                rows = [", ".join(f"{c:.9e}" for c in row) for row in axis]
                out.append("    - [" + ",\n       ".join(f"[{r}]" for r in rows) + "]")
            i += 2
            # Skip the old block: its comments and list lines, up to the next key.
            while i < len(lines) and (lines[i].startswith("    ") or not lines[i].strip()):
                i += 1
            continue
        i += 1
    new = "\n".join(out) + "\n"
    old_cfg, new_cfg = yaml.safe_load(text), yaml.safe_load(new)
    for sub in candidate:
        got = new_cfg[sub].pop("elevation_rotation_coeffs")
        want = candidate[sub]["elevation_rotation_coeffs"]
        assert all(np.allclose(np.asarray(g, float), np.asarray(w, float), rtol=1e-8,
                               atol=1e-300) for g, w in zip(got, want)), sub
        old_cfg[sub].pop("elevation_rotation_coeffs")
    assert old_cfg == new_cfg, "only elevation_rotation_coeffs may differ"
    path.write_text(new)


def write_delta_lut(path, delta_coeffs, base, candidate, header):
    """The ΔLUT alone, in the CSC's ``elevation_rotation_coeffs`` layout.

    Per hexapod, per CSC axis (x, y, z, u, v, w), ``c[i][j]`` of Σ c_ij El^i RotAng^j (El,
    RotAng in deg; µm for x, y, z, deg for u, v, w), zero where no term was fit, and the
    errors (square root of the covariance diagonal). Checked: base + ΔLUT is the candidate.
    """
    out = [f"# {h}" for h in header]
    doc = {}
    for hexa, sub in SUBCONFIG.items():
        coeffs, errs = [], []
        for axis in hexapod_lut.AXES:
            d = delta_coeffs[(delta_coeffs.hexapod == hexa) & (delta_coeffs.axis == axis)]
            shape = (int(d.i.max()) + 1, int(d.j.max()) + 1) if len(d) else (1, 1)
            c, e = np.zeros(shape), np.zeros(shape)
            for r in d.itertuples():
                c[r.i, r.j], e[r.i, r.j] = r.coeff, r.err
            coeffs.append(c)
            errs.append(e)
        doc[sub] = (coeffs, errs)
    for sub, (coeffs, errs) in doc.items():
        out.append(f"{sub}:")
        for key, arrs in (("elevation_rotation_coeffs", coeffs),
                          ("elevation_rotation_coeff_errors", errs)):
            out.append(f"  {key}:")
            for axis, a in zip(hexapod_lut.AXES, arrs):
                rows = [", ".join(f"{x:.9e}" for x in row) for row in a]
                out.append(f"    # axis {axis}")
                out.append("    - [" + ",\n       ".join(f"[{r}]" for r in rows) + "]")
    path.write_text("\n".join(out) + "\n")
    back = yaml.safe_load(path.read_text())
    for sub in SUBCONFIG.values():
        for k, axis in enumerate(hexapod_lut.AXES):
            c0 = np.asarray(base[sub]["elevation_rotation_coeffs"][k], float)
            d = np.asarray(back[sub]["elevation_rotation_coeffs"][k], float)
            want = np.asarray(candidate[sub]["elevation_rotation_coeffs"][k], float)
            shape = np.maximum.reduce([c0.shape, d.shape, want.shape])

            def pad(x):
                return np.pad(x, [(0, shape[0] - x.shape[0]), (0, shape[1] - x.shape[1])])
            assert np.allclose(pad(c0) + pad(d), pad(want), rtol=1e-8, atol=1e-12), (sub, axis)


def write_lut_override(path, candidate, header):
    """A CSC configuration override with only the two ``elevation_rotation_coeffs`` blocks,
    as ``MTHexapod/v7/laser_rotation_elevation_v23.yaml``; nothing else (no host), so it is
    safe to name at start-up on top of ``_init.yaml`` and the site file."""
    out = [f"# {h}" for h in header]
    for sub in ("camera_config", "m2_config"):  # the order of laser_rotation_elevation_v23
        out += [f"{sub}:", "  elevation_rotation_coeffs:"]
        for axis in candidate[sub]["elevation_rotation_coeffs"]:
            rows = [", ".join(f"{c:.9e}" for c in row) for row in axis]
            out.append("    - [" + ",\n       ".join(f"[{r}]" for r in rows) + "]")
    path.write_text("\n".join(out) + "\n")
    back = yaml.safe_load(path.read_text())
    assert set(back) == set(SUBCONFIG.values())
    for sub in SUBCONFIG.values():
        assert list(back[sub]) == ["elevation_rotation_coeffs"]
        for g, w in zip(back[sub]["elevation_rotation_coeffs"],
                        candidate[sub]["elevation_rotation_coeffs"]):
            assert np.allclose(np.asarray(g, float), np.asarray(w, float), rtol=1e-8,
                               atol=1e-300), sub


def build(variant, build=None, overwrite=False):
    """Compute one variant and write its build directory and manifest."""
    build = build or datetime.datetime.now(datetime.UTC).strftime("%Y%m%d")
    out = reader.build_dir(variant, build)
    if (out / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"{out} already has a manifest; pass --overwrite")
    tables, candidate, config, inputs = compute(variant)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    with open(out / "lut_candidate.yaml", "w") as f:
        f.write(f"# {reader.PRODUCT} {variant}@{build}: base LUT "
                f"(ts_config_mttcs {config['base_lut_tag']}) elevation_rotation_coeffs plus "
                f"the fitted change, which is zero at elevation, rotator = "
                f"{config['anchor']} deg.\n")
        yaml.safe_dump(candidate, f, default_flow_style=None, width=100)
    lo, hi = config["day_obs"]
    fill = (config.get("cells") or {}).get("fill")
    fill_note = [f"Cells with {int(fill['min_pairs']) - 1} pairs or fewer: linear "
                 "extrapolation of the two nearest full cells."] if fill else []
    label = config.get("lut_label")
    csc_name = csc_config_name(label)
    write_csc_config(out / csc_name, candidate, config["base_lut_tag"], [
        (f"Hexapod LUT {label}: elevation_rotation_coeffs = " if label else
         "elevation_rotation_coeffs: ") + f"ts_config_mttcs {config['base_lut_tag']} (LUT v23) "
        "plus a",
        f"Delta LUT from science-visit pairs, day_obs {lo}-{hi}: per-cell slopes in",
        "elevation and camera rotator angle (elevation pairs in 22 DOF / 12 modes, rotator",
        "pairs in Camera hexapod 5 DOF / 5 modes), the polynomial's slopes fit to them;",
        f"Delta LUT = 0 at elevation {config['anchor'][0]:g} deg, rotator "
        f"{config['anchor'][1]:g} deg. M2: elevation terms only.",
        *fill_note,
        f"Source: rubin-work visit_pairs_lut {variant}@{build},",
        f"  {REPO_URL}"])
    if label:
        write_lut_override(out / f"laser_rotation_elevation_plus_visit_pairs_{label}.yaml", candidate, [
            f"Hexapod LUT {label}: LUT v23 (laser_rotation_elevation_v23.yaml, = ts_config_mttcs "
            f"{config['base_lut_tag']} _init.yaml) plus a",
            f"Delta LUT from science-visit pairs, day_obs {lo}-{hi}: per-cell slopes in",
            "elevation and camera rotator angle (elevation pairs in 22 DOF / 12 modes, rotator",
            "pairs in Camera hexapod 5 DOF / 5 modes), the polynomial's slopes fit to them;",
            f"Delta LUT = 0 at elevation {config['anchor'][0]:g} deg, rotator "
            f"{config['anchor'][1]:g} deg. M2: elevation terms only.",
            *fill_note,
            "Override file: only elevation_rotation_coeffs, for use in place of "
            "laser_rotation_elevation_v23.yaml.",
            f"Source: rubin-work visit_pairs_lut {variant}@{build},",
            f"  {REPO_URL}"])
    write_delta_lut(out / "delta_lut.yaml", tables["delta_coeffs"],
                    hexapod_lut.load_config(tag=config["base_lut_tag"]), candidate, [
        f"Delta LUT alone (not added to any LUT): visit_pairs_lut {variant}@{build},",
        f"  {REPO_URL}",
        "Per hexapod and CSC axis (x, y, z, u, v, w): Delta(El, RotAng) = sum_ij c[i][j] "
        "El^i RotAng^j,",
        "El and RotAng in deg; x, y, z in um, u, v, w in deg (the CSC's "
        "elevation_rotation_coeffs layout).",
        f"Delta = 0 at elevation {config['anchor'][0]:g} deg, rotator "
        f"{config['anchor'][1]:g} deg (c[0][0] set for that). Zero where no term was fit.",
        f"New LUT = ts_config_mttcs {config['base_lut_tag']} elevation_rotation_coeffs + "
        f"these ({csc_name}).",
        "elevation_rotation_coeff_errors: square root of the fit covariance diagonal, "
        "same units."])
    manifest.write(out, product=reader.PRODUCT, variant=variant, build=build,
                   config=config, inputs=inputs)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m rubinwork.products.visit_pairs_lut.builders.build",
        description="Build one visit_pairs_lut variant.")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--build", default=None, help="Build name (default: today, YYYYMMDD)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    out = build(args.variant, args.build, args.overwrite)
    print(f"wrote {out}")
    print(pd.read_parquet(out / "fit_summary.parquet").to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
