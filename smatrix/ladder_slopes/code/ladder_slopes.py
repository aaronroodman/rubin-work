"""Measured S-matrix ladder slopes against the fitted S-matrices, for d14s and d13.

Reads the ``smatrix_ladders`` builds and writes, to a dated run directory, ``ladder_slopes.pdf``,
``ladder_dz_{proc}.pdf`` (DZ vs x for every ladder, outliers listed first) and the tables
``ladder_compare_{proc}``, ``term_compare_{proc}``, ``outliers_{proc}``,
``outliers_cwfs_{proc}``, ``dof_gain_{proc}`` and ``difference_d14s_d13``.

Run from the repository root::

    python smatrix/ladder_slopes/code/ladder_slopes.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products import fitted_smatrix
from rubinwork.products import ogk_covariance as oc
from rubinwork.products import smatrix_ladders as sl

BUILD = "20261206"
# Each processing against the matrix made with its own Zernike fit set.
PROCS = {"d14s": dict(ogk="d14s-T614", matrix="sparse_with22"),
         "d13": dict(ogk="d13-T614", matrix="dense21")}
OGK_BUILD = "20261209"
CUR = dict(proc="d14s", matrix="sparse_with22")
# 20250511_744 and 20250527_1000/1027 sweep the rotator over 153 deg while stepping, so a
# static wavefront fixed to the camera or to the telescope rotates with x in either frame.
ROT_SWEEP_DEG = 10.0
K_MAX = 6
GROUPS = {"M2 hexapod": "C0", "camera hexapod": "C1", "M1M3 bending": "C2",
          "M2 bending": "C3"}
DOF_NAMES = (["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry",
              "cam dz", "cam dx", "cam dy", "cam rx", "cam ry"]
             + [f"M1M3 B{i}" for i in range(1, 21)] + [f"M2 B{i}" for i in range(1, 21)])
DOF_UNIT = ["µm"] * 3 + ["deg"] * 2 + ["µm"] * 3 + ["deg"] * 2 + ["µm"] * 40
# A Trim step delta changes the wavefront by -S delta: the optical state is Trim minus
# Deviation (value_added/docs/schema.md, "the two sign conventions").
TRIM_SIGN = -1.0
# Outlier: |measured - predicted| over sqrt(err^2 + (MODEL_FRAC predicted)^2) above PULL_CUT.
# The fractional floor keeps a few-percent matrix error on a high-S/N term from flagging it.
MODEL_FRAC = 0.1
PULL_CUT = 5.0
# Median of chi2 with 1 dof: turns a median of squared unit-normal residuals into a variance.
MED_CHI2_1 = 0.4549
ERR_NOTE = ("error = sigma_t c_L / sqrt(Sxx): sigma_t the per-term nMAD of the ladders' own "
            "line-fit residuals, c_L the ladder's residual scale")


def trim_rates(tri):
    """dTrim_i/dx per ladder, (50,) per ladder_id, from a line fit over the used triplets.

    Most ladders move one DOF (rate 1 for it, 0 elsewhere); ``z11_sensitivity`` moves M2
    dz and camera dz together.
    """
    out = {}
    for lid, g in tri[tri.use].groupby("ladder_id"):
        x = g.x.to_numpy(float)
        T = g[[f"dof{i}" for i in range(50)]].to_numpy(float)
        b = np.polyfit(x, T, 1)[0]
        b[np.abs(b) < 1e-6] = 0.0
        out[lid] = b
    return out


def range_and_fwhm():
    """v13 normalization: range r_i (DOF units) and f_i (arcsec FWHM per DOF unit)."""
    from lsst.ts.intrinsic.wavefront.ofc_svd import load_normalization_weights
    from lsst.ts.ofc import OFCData
    from rubinwork.smatrix.normalization_weights import compute_f_quadrature
    w = np.asarray(load_normalization_weights(None, "range0.5_fwhm-0.15.yaml"), float)
    sens = np.asarray(OFCData("lsst").sensitivity_matrix)
    f = compute_f_quadrature(sens, rings=5, spokes=6, znmin=4, znmax=22)
    return w ** 2 * f, f, sens


def rot_dz_to_ccs(D, rot_deg):
    """DZ(k, j) array (k 0..6, j 0..28) from OCS to CCS: Rk^T D Rj, both by +rot."""
    import galsim
    a = np.deg2rad(rot_deg)
    Rk = galsim.zernike.zernikeRotMatrix(D.shape[0] - 1, a)
    Rj = galsim.zernike.zernikeRotMatrix(D.shape[1] - 1, a)
    return Rk.T @ D @ Rj


def corner_prediction(D, thx, thy):
    """Per-corner Z_j from a DZ array D[k, j]: sum over field k of D[k, j] Z_k(field)."""
    import galsim
    out = np.zeros(D.shape[1])
    for j in range(D.shape[1]):
        out[j] = galsim.zernike.Zernike(D[:, j], R_outer=1.75)(thx, thy)
    return out


def compare(sm, sp, err):
    """Weighted gain, its error, cosine, chi2 of the prediction and of gain x prediction.

    Parameters
    ----------
    sm, sp, err : `numpy.ndarray`
        Measured slope, predicted slope and measured error, one entry per term, µm of
        wavefront per DOF unit.
    """
    w = 1.0 / err ** 2
    a = np.sum(w * sp * sp)
    g = np.sum(w * sm * sp) / a
    n = len(sm)
    return dict(gain=g, gain_err=1 / np.sqrt(a), snr_pred=np.sqrt(a),
                cosine=sm @ sp / np.sqrt((sm @ sm) * (sp @ sp)),
                chi2_pred=np.sum(w * (sm - sp) ** 2) / n,
                chi2_gain=np.sum(w * (sm - g * sp) ** 2) / (n - 1),
                resid_rms=np.sqrt(np.mean((sm - sp) ** 2)), n_terms=n)


def fam_table(slopes, ladders, tri, preds, rf, emp, frame="OCS", method="direct"):
    """Per-(ladder, term) measured and predicted slopes, and per-ladder comparisons.

    ``emp`` is the `empirical_errors` of this frame and method; the comparisons weight
    each term by 1/err_emp^2.
    """
    beta = trim_rates(tri)
    s = slopes[(slopes.source == "fam") & (slopes.frame == frame) & (slopes.method == method)]
    rot = tri[tri.use].groupby("ladder_id").rotator_angle.median()
    terms, rows = [], []
    for lid, g in s.groupby("ladder_id"):
        L = ladders.set_index("ladder_id").loc[lid]
        dof = int(L.dof)
        g = g.sort_values(["k", "j"])
        k, j = g.k.to_numpy(), g.j.to_numpy()
        e = slope_errors(lid, list(zip(k, j)), emp)
        row = dict(ladder_id=lid, dof=dof, dof_group=L.dof_group, block=L.block,
                   day_obs=L.day_obs, n=int(g.n.iloc[0]))
        for name, (S, noll) in preds.items():
            D = TRIM_SIGN * S[:K_MAX + 1, :, :] @ beta[lid]
            if frame == "CCS":
                D = rot_dz_to_ccs(D, rot[lid])
            sp = D[k, j]
            ok = np.isin(j, noll)
            c = compare(g.slope.to_numpy()[ok], sp[ok], e[ok])
            row.update({f"{q}_{name}": v for q, v in c.items()})
            if name == CUR["matrix"]:
                norm = rf[dof] / np.linalg.norm(sp)
                terms.append(g[["ladder_id", "k", "j", "slope", "slope_err"]].assign(
                    err_emp=e, pred=sp, dof=dof, dof_group=L.dof_group, norm=norm))
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(terms, ignore_index=True)


def cwfs_table(slopes, cz, ladders, tri, S, rf, emp):
    """Per-(ladder, corner, j) CWFS slope and the corner prediction of matrix S."""
    beta = trim_rates(tri)
    s = slopes[(slopes.source == "cwfs") & (slopes.frame == "OCS")]
    pos = (cz[cz.frame == "OCS"].groupby(["ladder_id", "corner"])[["thx", "thy"]]
           .mean())
    out = []
    for (lid, corner), g in s.groupby(["ladder_id", "corner"]):
        dof = int(ladders.set_index("ladder_id").loc[lid].dof)
        thx, thy = pos.loc[(lid, corner)]
        p = TRIM_SIGN * corner_prediction(S @ beta[lid], thx, thy)
        out.append(g[["ladder_id", "corner", "j", "slope", "slope_err"]].assign(
            err_emp=slope_errors(lid, list(zip(g.corner, g.j)), emp), pred=p[g.j.to_numpy()],
            dof=dof, dof_group=ladders.set_index("ladder_id").loc[lid].dof_group))
    t = pd.concat(out, ignore_index=True)
    nrm = t.groupby("ladder_id").pred.apply(lambda p: np.linalg.norm(p))
    t["norm"] = rf[t.dof.to_numpy()] / nrm.reindex(t.ladder_id).to_numpy()
    return t


def baseline_chain(ladders, tri, fdz):
    """Drift from the intercepts of consecutive ladders in the same baseline state.

    Two ladders A then B on one night share a baseline when the Trim of every DOF but
    ``dof5`` at A's centre (x = 0) equals that at B's centre. Each ladder's intercept is
    its DZ at x = 0, the baseline state, at the ladder's mean time, so
    (a_B - a_A) / (t_B - t_A) is a drift rate free of the S-matrix.
    """
    trim = [f"dof{i}" for i in range(50) if i != 5]
    u = tri[tri.use]
    cen = {}
    for lid, g in u.groupby("ladder_id"):
        L = ladders.set_index("ladder_id").loc[lid]
        # Centre Trim: the stepped DOF at its median, the rest at their ladder median.
        cen[lid] = dict(t=g.mjd.mean(), day_obs=L.day_obs, seq_lo=L.seq_lo, dof=L.dof,
                        trim=g[trim].median().to_numpy(float),
                        dxdt=np.polyfit(g.mjd * 1440, g.x, 1)[0])
    order = sorted(cen, key=lambda k: cen[k]["t"])
    pairs = []
    for a, b in zip(order[:-1], order[1:]):
        A, B = cen[a], cen[b]
        if A["day_obs"] != B["day_obs"]:
            continue
        dt = (B["t"] - A["t"]) * 1440
        same = np.allclose(A["trim"], B["trim"], rtol=0, atol=1e-3)
        pairs.append(dict(a=a, b=b, dt_min=dt, same_baseline=same))
    return pd.DataFrame(pairs), cen


def residuals(d, source="fam", frame="OCS", method="direct"):
    """Line-fit residuals, one row per used triplet, one column per term, µm.

    Terms are ``(k, j)`` for fam and ``(corner, j)`` for cwfs.
    """
    s = d["slopes"]
    if source == "fam":
        f = d["fam_dz"][(d["fam_dz"].frame == frame) & (d["fam_dz"].method == method)]
        val, term = "dz_um", ["k", "j"]
        s = s[(s.source == "fam") & (s.frame == frame) & (s.method == method)]
    else:
        f = d["cwfs_z"][d["cwfs_z"].frame == frame]
        val, term = "z_um", ["corner", "j"]
        s = s[(s.source == "cwfs") & (s.frame == frame)]
    tri = d["triplets"]
    x = tri[tri.use][["ladder_id", "seq_num", "x"]]
    m = (f.merge(x, on=["ladder_id", "seq_num"])
         .merge(s[["ladder_id", *term, "slope", "intercept_um"]], on=["ladder_id", *term]))
    m["r"] = m[val] - m.intercept_um - m.slope * m.x
    W = m.pivot_table(index=["ladder_id", "seq_num"], columns=term, values="r").dropna()
    W.columns = [(int(a) if source == "fam" else a, int(j)) for a, j in W.columns]
    return W, x.set_index(["ladder_id", "seq_num"]).x


def empirical_errors(d, sweep, **kw):
    """Per-triplet noise of each term from the ladders' own line-fit residuals.

    A residual of a free line fit has variance sigma^2 (1 - h), h = 1/n + (x - xbar)^2/Sxx,
    so residuals are divided by sqrt(1 - h). Per term, sigma_t = nMAD over the ladders that
    are not rotator sweeps. Per ladder, c_L = robust rms of residual / sigma_t over all its
    terms and triplets, since some ladders (the large hexapod steps) are noisier than others.
    The slope error is sigma_t c_L / sqrt(Sxx_L).

    Returns
    -------
    sig : `pandas.Series`
        sigma_t per term, µm.
    c_l : `pandas.Series`
        c_L per ladder (dimensionless).
    s : `pandas.Series`
        Sxx per ladder, DOF units squared.
    """
    W, x = residuals(d, **kw)
    xx = x.reindex(W.index)
    g = xx.groupby(level=0)
    s_l = g.transform(lambda v: ((v - v.mean()) ** 2).sum())
    h = 1 / g.transform("size") + (xx - g.transform("mean")) ** 2 / s_l
    Z = W.div(np.sqrt(1 - h), axis=0)
    ok = ~Z.index.get_level_values(0).isin(sweep)
    zo = Z[ok].to_numpy()
    sig = pd.Series([nmad(zo[:, i]) for i in range(zo.shape[1])], index=Z.columns)
    c_l = (Z / sig).groupby(level=0).apply(
        lambda q: np.sqrt(np.nanmedian(q.to_numpy() ** 2) / MED_CHI2_1))
    return sig, c_l, sxx(x)


def slope_errors(lid, terms, emp):
    """sigma_t c_L / sqrt(Sxx_L) for the terms of one ladder, DOF-unit slope units."""
    sig, c_l, s = emp
    c = c_l.get(lid, np.median(c_l))
    return np.array([sig.get(t, np.nan) for t in terms]) * c / np.sqrt(s[lid])


def flag_outliers(t):
    """Pull (measured - predicted)/sqrt(err^2 + (MODEL_FRAC pred)^2) and its outlier flag."""
    t["pull"] = (t.slope - t.pred) / np.sqrt(t.err_emp ** 2 + (MODEL_FRAC * t.pred) ** 2)
    t["outlier"] = (np.abs(t.pull) > PULL_CUT) & ~t.rot_sweep
    return t


def pooled_cov(W):
    """Pooled residual covariance: sum r r^T over sum (n_ladder - 2), µm^2."""
    n = W.groupby(level=0).size()
    return W.to_numpy().T @ W.to_numpy() / float((n - 2).clip(lower=0).sum())


def sxx(x):
    """Sum (x - mean)^2 per ladder, DOF units squared."""
    return x.groupby(level=0).apply(lambda v: float(((v - v.mean()) ** 2).sum()))


def noise_check(W, labels, C):
    """Pooled residuals whitened by the T614 OGK matrix C: eigenvalues, scale, null spectrum."""
    idx = [labels.index(c) for c in W.columns]
    Li = np.linalg.inv(np.linalg.cholesky(C[np.ix_(idx, idx)]))
    w = np.sort(np.linalg.eigvalsh(Li @ pooled_cov(W) @ Li.T))[::-1]
    n = W.groupby(level=0).size()
    dof = int((n - 2).clip(lower=0).sum())
    rng = np.random.default_rng(0)
    null = np.mean([np.sort(np.linalg.eigvalsh(np.cov(rng.normal(size=(dof, len(w))).T,
                                                       bias=True)))[::-1]
                    for _ in range(20)], axis=0)
    return dict(eig=w, scale=np.sqrt(w.mean()), null=null, dof=dof, m=len(w))


def ladder_noise(W, labels, C, sweep):
    """Per-ladder noise model: s_L^2 (C + C_excess), µm^2 per triplet.

    C, the T614 OGK matrix, is the shape of the turbulence noise. s_L^2, the ladder's mean
    whitened residual power per dof, sets its amplitude, which changes from night to night
    (aos/ogk_covariance). C_excess holds the directions in which the pooled residuals of
    the non-sweep ladders, each whitened by s_L L (C = L L^T), exceed the white-noise
    (Marchenko-Pastur) edge (1 + sqrt(p/dof))^2: the time evolution over a ladder. A drift
    linear in x does not show in the residuals, so it is not in the model.
    """
    terms = list(W.columns)
    idx = [labels.index(t) for t in terms]
    Cw = C[np.ix_(idx, idx)]
    Lc = np.linalg.cholesky(Cw)
    Li = np.linalg.inv(Lc)
    p = len(terms)
    s2, Y, dof = {}, [], 0
    for lid, w in W.groupby(level=0):
        n = len(w)
        if n < 3:
            continue
        z = w.to_numpy() @ Li.T
        s2[lid] = (z ** 2).sum() / (p * (n - 2))
        if lid not in sweep:
            # n/(n-2): line-fit residuals carry n - 2 dof in n rows.
            Y.append(z / np.sqrt(s2[lid]) * np.sqrt(n / (n - 2)))
            dof += n - 2
    Y = np.vstack(Y)
    w, V = np.linalg.eigh(Y.T @ Y / len(Y))
    edge = (1 + np.sqrt(p / dof)) ** 2
    k = w > edge
    Ex = Lc @ (V[:, k] * (w[k] - 1)) @ V[:, k].T @ Lc.T
    return dict(terms=terms, C=Cw, Ex=Ex, s2=pd.Series(s2), eig=w[::-1], edge=edge,
                n_excess=int(k.sum()), dof=dof)


def gls(sm, sp, Ci):
    """Weighted gain, its error and chi2/dof, with the full inverse covariance Ci."""
    a = sp @ Ci @ sp
    g = sp @ Ci @ sm / a
    r = sm - g * sp
    q = sm - sp
    n = len(sm)
    return dict(gain=g, gain_err=1 / np.sqrt(a), chi2_gain=r @ Ci @ r / (n - 1),
                chi2_pred=q @ Ci @ q / n)


def gls_table(terms, x, noise, scale):
    """Per-ladder GLS comparison, slope covariance = per-triplet covariance / Sxx.

    Main columns: `ladder_noise`, s_L^2 (C + C_excess). ``*_ogk``: s_L^2 C.
    ``*_global``: scale^2 C, one noise scale per processing.
    """
    S = sxx(x)
    nt, C, Ex, s2 = noise["terms"], noise["C"], noise["Ex"], noise["s2"]
    rows = []
    for lid, t in terms.groupby("ladder_id"):
        if lid not in s2.index:
            continue
        t = t.set_index(["k", "j"])
        lab = [c for c in nt if c in t.index]
        ii = np.ix_(*[[nt.index(c) for c in lab]] * 2)
        sm, sp = t.loc[lab, "slope"].to_numpy(), t.loc[lab, "pred"].to_numpy()
        r = dict(ladder_id=lid, noise_amp=np.sqrt(s2[lid]))
        for suf, M in [("", s2[lid] * (C + Ex)), ("_ogk", s2[lid] * C), ("_global", scale ** 2 * C)]:
            g = gls(sm, sp, np.linalg.inv(M[ii] / S[lid]))
            r.update({f"{q}{suf}": v for q, v in g.items()})
        rows.append(r)
    return pd.DataFrame(rows)


def run_proc(proc, preds, rf):
    """Every per-processing table."""
    CUR.update(proc=proc, matrix=PROCS[proc]["matrix"])
    d = {t: sl.load(t, proc, BUILD) for t in sl.TABLES}
    ladders, tri, slopes = d["ladders"], d["triplets"], d["slopes"]
    rot = tri[tri.use].groupby("ladder_id").rotator_angle.agg(np.ptp)
    sweep = set(rot.index[rot > ROT_SWEEP_DEG])
    out = dict(d=d)
    for c, frame, method in [("cmp_o", "OCS", "direct"), ("cmp_c", "CCS", "direct"),
                             ("cmp_n", "OCS", "centered")]:
        emp = empirical_errors(d, sweep, frame=frame, method=method)
        out[c], terms = fam_table(slopes, ladders, tri, preds, rf, emp, frame, method)
        out[c]["rot_sweep"] = out[c].ladder_id.isin(sweep)
        if c == "cmp_o":
            out["emp"] = emp
            out["terms"] = flag_outliers(terms.assign(rot_sweep=terms.ladder_id.isin(sweep)))
    emp_c = empirical_errors(d, sweep, source="cwfs")
    cw = cwfs_table(slopes, d["cwfs_z"], ladders, tri, preds[CUR["matrix"]][0], rf, emp_c)
    out["cw"] = flag_outliers(cw.assign(rot_sweep=cw.ladder_id.isin(sweep)))
    out["pairs"], out["cen"] = baseline_chain(ladders, tri, d["fam_dz"])
    labels, C = oc.matrix(PROCS[proc]["ogk"], "fam", "d2", "OCS", build=OGK_BUILD)
    W, x = residuals(d)
    keep = ~W.index.get_level_values(0).isin(sweep)
    out.update(labels=labels, C=C, W=W[keep], x=x, sweep=sweep)
    out["noise"] = noise_check(W[keep], labels, C)
    out["noise_ladder"] = ladder_noise(W, labels, C, sweep)
    out["gls"] = gls_table(out["terms"], x, out["noise_ladder"], out["noise"]["scale"])
    return out


def difference(P14, P13, rf):
    """d14s - d13 slopes on the shared (k, j) terms, against -(sparse_with22 - dense21)."""
    t14 = P14["terms"].set_index(["ladder_id", "k", "j"])
    t13 = P13["terms"].set_index(["ladder_id", "k", "j"])
    common = t14.index.intersection(t13.index)
    labs = sorted({(k, j) for _, k, j in common})
    # Residuals of the same triplets in both processings.
    W14, W13 = P14["W"], P13["W"]
    rows = W14.index.intersection(W13.index)
    R14, R13 = W14.loc[rows, labs], W13.loc[rows, labs]
    Cd = pooled_cov(R14 - R13)
    C14, C13 = pooled_cov(R14), pooled_cov(R13)
    ratio = np.diag(Cd) / (np.diag(C14) + np.diag(C13))
    rho = (np.diag(C14) + np.diag(C13) - np.diag(Cd)) / (2 * np.sqrt(np.diag(C14) * np.diag(C13)))
    x = P14["x"].loc[rows]
    S = sxx(x)
    out, terms = [], []
    for lid in sorted({l for l, _, _ in common}):
        if lid not in S.index:
            continue
        a = t14.loc[lid].reindex(labs)
        b = t13.loc[lid].reindex(labs)
        ok = (a.slope.notna() & b.slope.notna()).to_numpy()
        lab = [l for l, o in zip(labs, ok) if o]
        idx = [labs.index(l) for l in lab]
        dm = (a.slope - b.slope).to_numpy()[ok]
        dp = (a.pred - b.pred).to_numpy()[ok]
        Cpair = Cd[np.ix_(idx, idx)] / S[lid]
        Cind = (C14 + C13)[np.ix_(idx, idx)] / S[lid]
        r = dict(ladder_id=lid, dof=int(a.dof.dropna().iloc[0]), n_terms=len(lab))
        for name, Cm in (("paired", Cpair), ("indep", Cind)):
            Ci = np.linalg.inv(Cm)
            g = gls(dm, dp, Ci)
            r.update({f"{q}_{name}": v for q, v in g.items()})
            r[f"chi2_zero_{name}"] = dm @ Ci @ dm / len(dm)
        out.append(r)
        norm = float(a.norm.dropna().iloc[0])
        terms.append(pd.DataFrame(dict(ladder_id=lid, k=[l[0] for l in lab], j=[l[1] for l in lab],
                                       dm=dm * norm, dp=dp * norm,
                                       e_pair=np.sqrt(np.diag(Cpair)) * norm,
                                       e_ind=np.sqrt(np.diag(Cind)) * norm)))
    return dict(table=pd.DataFrame(out), terms=pd.concat(terms, ignore_index=True), labs=labs,
                ratio=ratio, rho=rho, n_rows=len(rows))


def main():
    run = study_run("smatrix/ladder_slopes", "slopes_d14s_d13")
    r, f, v13 = range_and_fwhm()
    rf = r * f
    preds = {n: (m, list(nl)) for n in ("sparse_with22", "dense21")
             for m, nl in [fitted_smatrix.load(n)]}
    preds["v13"] = (v13, list(range(4, 29)))
    P = {proc: run_proc(proc, preds, rf) for proc in PROCS}
    D = difference(P["d14s"], P["d13"], rf)
    for proc, o in P.items():
        o["cmp_o"].merge(o["gls"], on="ladder_id", suffixes=("", "_gls")).to_parquet(
            run.path / f"ladder_compare_{proc}.parquet", index=False)
        o["terms"].to_parquet(run.path / f"term_compare_{proc}.parquet", index=False)
    D["table"].to_parquet(run.path / "difference_d14s_d13.parquet", index=False)

    with PdfPages(run.path / "ladder_slopes.pdf") as pdf:
        overview_page(pdf, P, D)
        difference_page(pdf, D)
        for proc, o in P.items():
            CUR.update(proc=proc, matrix=PROCS[proc]["matrix"])
            G = CUR["matrix"]
            d = o["d"]
            summary_page(pdf, d["ladders"], d["triplets"], o["cmp_o"], o["cmp_c"], o["cmp_n"],
                         o["cw"], o["pairs"], G)
            summary_scatter(pdf, o["terms"])
            dof_table_page(pdf, o["cmp_o"], G).to_parquet(run.path / f"dof_gain_{proc}.parquet",
                                                          index=False)
            gls_page(pdf, o, G)
            gain_page(pdf, o["cmp_o"], G)
            example_ladders(pdf, d["ladders"], d["triplets"], d["fam_dz"], o["terms"])
            repeat_page(pdf, o["cmp_o"], o["terms"], G)
            linearity_page(pdf, d["slopes"])
            frames_page(pdf, o["cmp_o"], o["cmp_c"], o["cmp_n"], G)
            secondary_page(pdf, o["cmp_o"])
            cwfs_page(pdf, o["cw"])
            drift_page(pdf, o["pairs"], o["cen"], d["ladders"], d["slopes"], o["terms"], rf)
    for proc, o in P.items():
        CUR.update(proc=proc, matrix=PROCS[proc]["matrix"])
        ladder_pages(run.path / f"ladder_dz_{proc}.pdf", o, CUR["matrix"]).to_parquet(
            run.path / f"outliers_{proc}.parquet", index=False)
        o["cw"][o["cw"].outlier].to_parquet(run.path / f"outliers_cwfs_{proc}.parquet",
                                            index=False)
    print(f"wrote {run.path / 'ladder_slopes.pdf'}")


def overview_page(pdf, P, D):
    lines = ["S-matrix ladder slopes: each processing against the matrix of its own Zernike fit set",
             f"smatrix_ladders d14s and d13 @{BUILD}; prediction = -S . dTrim/dx (a Trim step d "
             "changes the wavefront by -S d)", ""]
    for proc, o in P.items():
        G = PROCS[proc]["matrix"]
        c, g, nz = o["cmp_o"], o["gls"], o["noise"]
        lines += [f"{proc} vs -{G}: {len(c)} ladders, {nz['m']} DZ terms (k <= 6), FAM OCS direct",
                  f"    noise: pooled line-fit residuals vs ogk_covariance {PROCS[proc]['ogk']} d2: "
                  f"amplitude scale {nz['scale']:.2f} (dimensionless; {nz['dof']} residual dof);",
                  f"    ladder noise model s_L^2 (C_OGK + C_excess): s_L 5th/50th/95th pct "
                  + "/".join(f"{v:.2f}" for v in np.percentile(np.sqrt(o['noise_ladder']['s2']), [5, 50, 95]))
                  + f" (dimensionless); {o['noise_ladder']['n_excess']} excess modes above the "
                  f"white-noise edge {o['noise_ladder']['edge']:.2f}",
                  f"    rotator sweeps (span > {ROT_SWEEP_DEG:.0f} deg), left out of the noise estimate: "
                  f"{sorted(o['sweep'])}",
                  f"    median gain, diagonal empirical errors: {np.median(c[f'gain_{G}']):.3f}; "
                  f"full covariance (GLS): {np.median(g.gain):.3f}, median error "
                  f"{np.median(g.gain_err):.3f} (dimensionless)",
                  f"    median chi2/dof of measured - gain x predicted (dof = n_terms - 1), GLS: "
                  f"{np.median(g.chi2_gain):.2f}; s_L^2 C_OGK only: {np.median(g.chi2_gain_ogk):.2f}; "
                  f"one noise scale: {np.median(g.chi2_gain_global):.2f}",
                  "    rotator-sweep ladders, gain OCS / CCS: " + "; ".join(
                      f"{l} {c.set_index('ladder_id').loc[l, f'gain_{G}']:.3f} / "
                      f"{o['cmp_c'].set_index('ladder_id').loc[l, f'gain_{G}']:.3f}"
                      for l in sorted(o["sweep"]) if l in set(c.ladder_id)),
                  "    median GLS gain by DOF group, no sweeps: " + ", ".join(
                      f"{k} {np.median(g.merge(c, on='ladder_id').query('dof_group == @k and not rot_sweep').gain):.3f}"
                      for k in GROUPS), ""]
    t = D["table"]
    lines += [f"d14s - d13 on {len(D['labs'])} shared (k, j) terms, {len(t)} ladders, "
              f"{D['n_rows']} triplets used in both:",
              f"    noise of the difference: var(r14 - r13) / (var r14 + var r13), median over terms "
              f"{np.median(D['ratio']):.3f} (dimensionless);",
              f"    implied d14s-d13 residual correlation, median {np.median(D['rho']):.3f} "
              "(dimensionless)",
              f"    leakage gain (measured diff . predicted diff / |predicted diff|^2), paired "
              f"covariance: median {np.median(t.gain_paired):.3f}",
              f"    chi2/dof of diff vs predicted diff, paired: median {np.median(t.chi2_pred_paired):.2f}; "
              f"vs zero: {np.median(t.chi2_zero_paired):.2f}",
              f"    same, independent-noise covariance: {np.median(t.chi2_pred_indep):.2f} and "
              f"{np.median(t.chi2_zero_indep):.2f} (dof = n_terms)"]
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.04, 0.96, "\n".join(lines), va="top", family="monospace", fontsize=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def gls_page(pdf, o, G):
    nz, nl, g, c = o["noise"], o["noise_ladder"], o["gls"], o["cmp_o"]
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.4))
    k = np.arange(1, len(nz["eig"]) + 1)
    axs[0].plot(k, nz["eig"], "o", ms=3, label=f"whitened by T614 OGK (scale {nz['scale']:.2f})")
    axs[0].plot(k, nl["eig"], "o", ms=3, label="each ladder whitened by s_L x T614 OGK")
    axs[0].plot(k, nz["null"], "-", color="gray", label=f"white noise ({nz['dof']} dof)")
    axs[0].axhline(nl["edge"], color="gray", ls="--",
                   label=f"white-noise edge; {nl['n_excess']} modes above = C_excess")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("eigenvalue rank")
    axs[0].set_ylabel("eigenvalue of pooled whitened residuals\n(dimensionless; 1 = noise model)")
    axs[0].legend(fontsize=7)
    m = c.merge(g.rename(columns=lambda q: q if q == "ladder_id" else q + "_gls"), on="ladder_id")
    m = m[~m.rot_sweep]
    for grp, col in GROUPS.items():
        h = m[m.dof_group == grp]
        axs[1].errorbar(h[f"gain_{G}"], h.gain_gls, yerr=h.gain_err_gls, fmt="o", ms=3,
                        color=col, label=grp)
    lo, hi = np.nanpercentile(np.r_[m[f"gain_{G}"], m.gain_gls], [1, 99])
    axs[1].plot([lo, hi], [lo, hi], "k-", lw=0.8)
    axs[1].set_xlim(lo, hi)
    axs[1].set_ylim(lo, hi)
    axs[1].set_aspect("equal")
    axs[1].set_xlabel("weighted gain, diagonal empirical errors (dimensionless)")
    axs[1].set_ylabel("weighted gain, full covariance s_L^2 (C_OGK + C_excess)\n(dimensionless)")
    axs[1].legend(fontsize=8)
    bins = np.logspace(-1, 1, 40)
    for col, lab in [("chi2_gain_gls", "s_L^2 (C_OGK + C_excess)"), ("chi2_gain_ogk_gls", "s_L^2 C_OGK"),
                     ("chi2_gain_global_gls", "one scale x C_OGK")]:
        axs[2].hist(m[col], bins=bins, histtype="step", lw=1.5,
                    label=f"{lab}: median {np.median(m[col]):.2f}")
    axs[2].set_xscale("log")
    axs[2].set_xlabel("chi2/dof of measured - gain x predicted (dof = n_terms - 1)")
    axs[2].set_ylabel("ladders")
    axs[2].legend(fontsize=7)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle(f"{CUR['proc']}: noise model and full-covariance gain against -{G}; rotator "
                 "sweeps left out", fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def difference_page(pdf, D):
    t, tt = D["table"], D["terms"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
    sel = np.abs(tt.dp) > 2 * tt.e_pair
    axs[0].plot(tt.dp[~sel], tt.dm[~sel], "o", ms=2, color="0.7", alpha=0.5,
                label="|predicted| <= 2 err")
    axs[0].plot(tt.dp[sel], tt.dm[sel], "o", ms=3, color="C3", label="|predicted| > 2 err")
    lim = np.nanpercentile(np.abs(np.r_[tt.dm, tt.dp]), 99.5)
    axs[0].plot([-lim, lim], [-lim, lim], "k-", lw=0.8)
    for f in (axs[0].set_xscale, axs[0].set_yscale):
        f("symlog", linthresh=1e-3)
    axs[0].set_xlim(-lim, lim)
    axs[0].set_ylim(-lim, lim)
    axs[0].set_aspect("equal")
    axs[0].set_xlabel("predicted d14s - d13: -(sparse_with22 - dense21) [arcsec per full range]")
    axs[0].set_ylabel("measured d14s - d13 [arcsec per full range]")
    axs[0].legend(fontsize=7)
    axs[1].hist(D["ratio"], bins=30)
    axs[1].set_xlabel("var(r14 - r13) / (var r14 + var r13), per term (dimensionless)")
    axs[1].set_title(f"{len(D['ratio'])} shared terms; 1 = independent noise", fontsize=9)
    for name, mk in (("paired", "o"), ("indep", "s")):
        axs[2].plot(t[f"chi2_zero_{name}"],
                    t[f"chi2_pred_{name}"], mk, ms=4, mfc="none" if name == "indep" else None,
                    label=f"{name} covariance")
    hi = np.nanpercentile(np.r_[t.chi2_zero_indep, t.chi2_zero_paired], 99)
    axs[2].plot([0.1, hi], [0.1, hi], "k-", lw=0.8)
    axs[2].set_xscale("log")
    axs[2].set_yscale("log")
    axs[2].set_xlabel("chi2/dof of measured diff vs zero (dof = n_terms)")
    axs[2].set_ylabel("chi2/dof of measured diff vs predicted diff (dof = n_terms)")
    axs[2].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle("d14s - d13 ladder slopes on the shared (k, j) terms against the fit-set "
                 "difference -(sparse_with22 - dense21)")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def summary_page(pdf, ladders, tri, cmp_o, cmp_c, cmp_n, cw, pairs, G):
    fig = plt.figure(figsize=(11, 8.5))
    q = lambda c, col: np.nanpercentile(c[col], [16, 50, 84])
    lines = [
        f"S-matrix test-block ladders, {CUR['proc']} FAM and in-focus CWFS, against -{CUR['matrix']}",
        "",
        f"smatrix_ladders {CUR['proc']}@{BUILD}: {len(ladders)} ladders, {len(tri)} triplets, "
        f"{int(tri.use.sum())} used (in fam_tables, visit_quality_pass)",
        f"slope fit per term: DZ_kj = a_kj + s_kj x over a ladder, x = Trim of the stepped DOF "
        f"minus the ladder median; k <= {K_MAX}, 15 pupil Noll j",
        "",
        "Per ladder, FAM DZ, OCS, direct fit (16th / 50th / 84th percentile over ladders):",
    ]
    lines += ["    s_meas, s_pred: the ladder's measured and predicted slopes, one entry per (k, j) "
              "term; w = 1/err^2;", f"    {ERR_NOTE}"]
    for col, lab in [(f"gain_{G}", "weighted gain sum w s_meas s_pred / sum w s_pred^2 (dimensionless)"),
                     (f"cosine_{G}", "cosine s_meas.s_pred / (|s_meas| |s_pred|), unweighted (dimensionless)"),
                     (f"chi2_gain_{G}", "chi2/dof of s_meas - gain s_pred (dof = n_terms - 1)"),
                     (f"chi2_pred_{G}", "chi2/dof of s_meas - s_pred (dof = n_terms)"),
                     (f"snr_pred_{G}", "predicted signal / noise, sqrt(sum w s_pred^2) (dimensionless)")]:
        a, b, c = q(cmp_o, col)
        lines.append(f"    {lab}: {a:.3g} / {b:.3g} / {c:.3g}")
    lines += ["", "Median weighted gain by DOF group, FAM OCS direct (dimensionless):"]
    for grp, h in cmp_o.groupby("dof_group"):
        lines.append(f"    {grp}: {np.median(h[f'gain_{G}']):.3f} over {len(h)} ladders; "
                     f"median cosine {np.median(h[f'cosine_{G}']):.3f}")
    lines += ["", "Median weighted gain, other predictions and fits (dimensionless):"]
    for lab, c, col in [("OCS direct, dense21", cmp_o, "gain_dense21"),
                        ("OCS direct, v13", cmp_o, "gain_v13"),
                        (f"CCS direct, {G} rotated to CCS", cmp_c, f"gain_{G}"),
                        (f"OCS centered, {G}", cmp_n, f"gain_{G}")]:
        lines.append(f"    {lab}: {np.median(c[col]):.3f}")
    gc = cw.groupby("ladder_id").apply(
        lambda t: np.sum(t.slope * t.pred / t.err_emp ** 2) / np.sum(t.pred ** 2 / t.err_emp ** 2),
        include_groups=False)
    lines.append(f"    CWFS per-corner Z_j, OCS: {np.median(gc):.3f} over {len(gc)} ladders")
    sb = pairs[pairs.same_baseline]
    lines += ["", f"Drift: {len(sb)} pairs of consecutive same-night ladders share a baseline Trim "
              f"(of {len(pairs)} same-night pairs); see the last page."]
    fig.text(0.04, 0.96, "\n".join(lines), va="top", family="monospace", fontsize=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def scatter_pair(pdf, t, xlabel, ylabel, suptitle):
    """Measured vs predicted, normalized: all terms (linear), and |pred| > 2 err (symlog).

    ``t`` has slope, pred, err_emp, norm, dof_group, ladder_id, rot_sweep, outlier. Rotator
    sweeps are left out. Outliers are circled.
    """
    t = t[~t.rot_sweep]
    t = t.assign(m=t.slope * t.norm, p=t.pred * t.norm, e=t.err_emp * t.norm)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.6))
    lim = np.nanpercentile(np.abs(np.r_[t.m, t.p]), 99.9)
    # The cut uses only the prediction and the error, never the measured value.
    sel = np.abs(t.p) > 2 * t.e
    for ax, symlog in zip(axs, [False, True]):
        for grp, c in GROUPS.items():
            h = t[(t.dof_group == grp) & (sel if symlog else True)]
            if symlog:
                ax.errorbar(h.p, h.m, yerr=h.e, fmt="o", ms=2, elinewidth=0.4, color=c,
                            alpha=0.5, label=f"{grp} ({h.ladder_id.nunique()} ladders)")
            else:
                ax.plot(h.p, h.m, "o", ms=2, color=c, alpha=0.5,
                        label=f"{grp} ({h.ladder_id.nunique()} ladders)")
        o = t[t.outlier & (sel if symlog else True)]
        ax.plot(o.p, o.m, "o", ms=7, mfc="none", mec="k", mew=0.8,
                label=f"outlier, |pull| > {PULL_CUT:g} ({len(o)})")
        ax.plot([-lim, lim], [-lim, lim], "k-", lw=0.8)
        if symlog:
            for f in (ax.set_xscale, ax.set_yscale):
                f("symlog", linthresh=1e-3)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.set_title(f"symlog (linear within ±1e-3), the {int(sel.sum())} terms with "
                     "|predicted| > 2 x error" if symlog else
                     f"linear, all {len(t)} terms", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(suptitle, fontsize=11)
    fig.text(0.5, 0.01, f"{ERR_NOTE}. pull = (measured - predicted) / sqrt(error^2 + "
             f"({MODEL_FRAC:g} predicted)^2). Rotator sweeps left out.", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    pdf.savefig(fig)
    plt.close(fig)


def summary_scatter(pdf, terms):
    n = int((~terms.rot_sweep).sum())
    scatter_pair(pdf, terms,
                 f"predicted S̃_kj,i, -{CUR['matrix']} [arcsec FWHM per full range]",
                 "measured S̃_kj,i [arcsec FWHM per full range]",
                 f"{CUR['proc']}: measured vs predicted S-matrix terms S̃ = S_kj,i r_i f_i / "
                 f"||S_i||, FAM DZ k<={K_MAX}, OCS, {n} terms of "
                 f"{terms[~terms.rot_sweep].ladder_id.nunique()} ladders")


def dof_table_page(pdf, c, G):
    """Per-DOF median weighted gain and cosine over the ladders that step it, no sweeps."""
    c = c[~c.rot_sweep]
    g = (c.groupby("dof").agg(n=("ladder_id", "size"), gain=(f"gain_{G}", "median"),
                              gmin=(f"gain_{G}", "min"), gmax=(f"gain_{G}", "max"),
                              gerr=(f"gain_err_{G}", "median"), cos=(f"cosine_{G}", "median"),
                              snr=(f"snr_pred_{G}", "median"), g21=("gain_dense21", "median"),
                              g13=("gain_v13", "median"))
         .reset_index())
    head = (f"{'DOF':>3} {'name':<10} {'n':>2} {'gain':>6} {'min':>6} {'max':>6} {'err':>6} "
            f"{'cosine':>6} {'S/N':>6} {'dense21':>7} {'v13':>6}")
    lines = [f"{CUR['proc']}. Per DOF, over the ladders stepping it: weighted gain vs -{G} (median, "
             "min, max, median error),",
             "median cosine, median predicted S/N, and median gain vs dense21 and v13 (rotator "
             "sweeps left out); all "
             "dimensionless. FAM DZ OCS direct.",
             "s_meas, s_pred: a ladder's measured and predicted slopes, one entry per (k, j) term.",
             "gain = sum w s_meas s_pred / sum w s_pred^2, w = 1/err^2 (diagonal; the full-"
             "covariance gain is on the next page);",
             "  err = 1/sqrt(sum w s_pred^2); cosine = s_meas.s_pred / (|s_meas| |s_pred|), "
             "unweighted; S/N = sqrt(sum w s_pred^2).",
             f"{ERR_NOTE}.", "", head]
    for r in g.itertuples():
        lines.append(f"{r.dof:>3} {DOF_NAMES[r.dof]:<10} {r.n:>2} {r.gain:6.3f} {r.gmin:6.3f} "
                     f"{r.gmax:6.3f} {r.gerr:6.3f} {r.cos:6.3f} {r.snr:6.1f} {r.g21:7.3f} "
                     f"{r.g13:6.3f}")
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.05, 0.97, "\n".join(lines), va="top", family="monospace", fontsize=7.5)
    pdf.savefig(fig)
    plt.close(fig)
    return g


def gain_page(pdf, c, G):
    fig, axs = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for grp, col in GROUPS.items():
        h = c[c.dof_group == grp]
        axs[0].errorbar(h.dof, h[f"gain_{G}"], yerr=h[f"gain_err_{G}"], fmt="o", ms=3,
                        color=col, label=grp)
        axs[1].plot(h.dof, h[f"cosine_{G}"], "o", ms=3, color=col)
    axs[0].axhline(1, color="k", lw=0.8)
    axs[0].set_ylabel("weighted gain\nsum w s_meas s_pred / sum w s_pred^2\n(dimensionless)")
    lo, hi = np.nanpercentile(c[f"gain_{G}"], [1, 99])
    axs[0].set_ylim(min(lo, 0) - 0.1, max(hi, 2) + 0.1)
    axs[1].set_ylabel("cosine s_meas.s_pred/(|s_meas||s_pred|)\nover the (k, j) terms (dimensionless)")
    axs[1].set_ylim(-0.2, 1.05)
    axs[1].set_xlabel("stepped DOF index (ts_ofc order)")
    axs[1].set_xticks(range(0, 50, 2))
    axs[0].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle(f"Weighted gain and cosine of measured {CUR['proc']} vs -{G} slopes, per ladder, "
                 "FAM DZ OCS direct")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def example_ladders(pdf, ladders, tri, fdz, terms):
    """DZ vs x for the three largest predicted terms of one ladder per DOF group."""
    picks = []
    for grp in GROUPS:
        h = ladders[(ladders.dof_group == grp) & (ladders.n_used >= 5)]
        if len(h):
            picks.append(h.iloc[len(h) // 2].ladder_id)
    fig, axs = plt.subplots(len(picks), 3, figsize=(13, 2.6 * len(picks)))
    d = fdz[(fdz.frame == "OCS") & (fdz.method == "direct")]
    for row, lid in zip(np.atleast_2d(axs), picks):
        L = ladders.set_index("ladder_id").loc[lid]
        t = terms[terms.ladder_id == lid].assign(a=lambda q: np.abs(q.pred))
        t = t.sort_values("a", ascending=False).head(3)
        u = tri[(tri.ladder_id == lid) & tri.use].set_index("seq_num")
        for ax, tt in zip(row, t.itertuples()):
            y = d[(d.ladder_id == lid) & (d.k == tt.k) & (d.j == tt.j)].set_index("seq_num")
            y = y.reindex(u.index)
            x = u.x.to_numpy()
            ax.errorbar(x, y.dz_um, yerr=y.err_um, fmt="o")
            xx = np.linspace(x.min(), x.max(), 10)
            ax.plot(xx, np.mean(y.dz_um) + tt.slope * (xx - x.mean()), "k-", lw=1,
                    label=f"measured {tt.slope:.3g}")
            ax.plot(xx, np.mean(y.dz_um) + tt.pred * (xx - x.mean()), "r--", lw=1,
                    label=f"-{CUR['matrix']} {tt.pred:.3g}")
            ax.set_title(f"{lid} {DOF_NAMES[L.dof]}: DZ(k={tt.k}, j={tt.j})", fontsize=8)
            ax.set_xlabel(f"x = Trim - median [{DOF_UNIT[L.dof]}]", fontsize=8)
            ax.set_ylabel("DZ [µm]", fontsize=8)
            ax.legend(fontsize=6, title=f"slope [µm/{DOF_UNIT[L.dof]}]", title_fontsize=6)
    fig.suptitle("FAM DZ vs x for the three largest predicted terms of one ladder per DOF "
                 f"group; every ladder is in ladder_dz_{CUR['proc']}.pdf")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def ladder_pages(path, o, G):
    """One PDF: the outlier list, then one page per ladder in DOF order.

    Top row: the three largest predicted terms. Bottom row: the three largest |pull| of the
    other terms. Error bars are the per-triplet empirical noise sigma_t c_L.
    """
    d, terms, (sig, c_l, _) = o["d"], o["terms"], o["emp"]
    ladders, tri = d["ladders"].set_index("ladder_id"), d["triplets"]
    fdz = d["fam_dz"][(d["fam_dz"].frame == "OCS") & (d["fam_dz"].method == "direct")]
    gls_t = o["gls"].set_index("ladder_id")
    ids = sorted(terms.ladder_id.unique(), key=lambda l: (ladders.loc[l].dof, l))
    out = terms[terms.outlier].assign(a=lambda q: q.pull.abs()).sort_values("a", ascending=False)
    out = out.assign(dof_name=out.dof.map(lambda i: DOF_NAMES[i]))
    missing = [DOF_NAMES[i] for i in range(50) if i not in set(ladders.loc[ids].dof)]
    with PdfPages(path) as pdf:
        lines = [f"{CUR['proc']} FAM DZ vs x, every ladder, against -{G}; FAM DZ OCS direct, "
                 f"k <= {K_MAX}.",
                 f"{len(ids)} ladders, one page each in DOF order, after this list. No ladder for: "
                 f"{', '.join(missing) or 'none'}.",
                 "Top row: the 3 largest |predicted| terms. Bottom row: the 3 largest |pull| of "
                 "the rest; red title = outlier.",
                 f"{ERR_NOTE}.",
                 f"pull = (measured - predicted slope) / sqrt(error^2 + ({MODEL_FRAC:g} "
                 f"predicted)^2); outlier |pull| > {PULL_CUT:g}, rotator sweeps not flagged.",
                 "",
                 f"{len(out)} outliers of {int((~terms.rot_sweep).sum())} terms "
                 f"({out.ladder_id.nunique()} ladders):", "",
                 f"{'page':>4} {'ladder':<14} {'DOF':<10} {'k':>2} {'j':>3} {'measured':>10} "
                 f"{'predicted':>10} {'error':>9} {'pull':>6}   [µm per DOF unit; pull "
                 "dimensionless]"]
        n_list = -(-(len(lines) + len(out)) // 95)
        page = {lid: i + 1 + n_list for i, lid in enumerate(ids)}
        out["page"] = out.ladder_id.map(page)
        for r in out.itertuples():
            lines.append(f"{r.page:>4} {r.ladder_id:<14} {r.dof_name:<10} {r.k:>2} {r.j:>3} "
                         f"{r.slope:10.3g} {r.pred:10.3g} {r.err_emp:9.2g} {r.pull:6.1f}")
        for n0 in range(0, len(lines), 95):
            fig = plt.figure(figsize=(8.5, 11))
            fig.text(0.04, 0.98, "\n".join(lines[n0:n0 + 95]), va="top", family="monospace",
                     fontsize=6.5)
            pdf.savefig(fig)
            plt.close(fig)
        for lid in ids:
            L = ladders.loc[lid]
            t = terms[terms.ladder_id == lid].assign(a=lambda q: q.pred.abs(),
                                                     b=lambda q: q.pull.abs())
            top = t.sort_values("a", ascending=False).head(3)
            low = t.drop(top.index).sort_values("b", ascending=False).head(3)
            u = tri[(tri.ladder_id == lid) & tri.use].set_index("seq_num")
            x = u.x.to_numpy()
            fig, axs = plt.subplots(2, 3, figsize=(13, 7.5))
            for ax, tt in zip(axs.ravel(), list(top.itertuples()) + list(low.itertuples())):
                y = (fdz[(fdz.ladder_id == lid) & (fdz.k == tt.k) & (fdz.j == tt.j)]
                     .set_index("seq_num").reindex(u.index))
                e = sig.get((tt.k, tt.j), np.nan) * c_l.get(lid, np.nan)
                ax.errorbar(x, y.dz_um, yerr=e, fmt="o")
                xx = np.linspace(x.min(), x.max(), 10)
                ym = np.nanmean(y.dz_um)
                ax.plot(xx, ym + tt.slope * (xx - x.mean()), "k-", lw=1,
                        label=f"measured {tt.slope:.3g} ± {tt.err_emp:.2g}")
                ax.plot(xx, ym + tt.pred * (xx - x.mean()), "r--", lw=1,
                        label=f"-{G} {tt.pred:.3g}")
                ax.set_title(f"DZ(k={tt.k}, j={tt.j}), pull {tt.pull:.1f}"
                             + (" OUTLIER" if tt.outlier else ""), fontsize=9,
                             color="r" if tt.outlier else "k")
                ax.set_xlabel(f"x = Trim - median [{DOF_UNIT[L.dof]}]", fontsize=8)
                ax.set_ylabel("DZ [µm]", fontsize=8)
                ax.legend(fontsize=7, title=f"slope [µm/{DOF_UNIT[L.dof]}]", title_fontsize=7)
                ax.grid(alpha=0.3)
            g = gls_t.loc[lid] if lid in gls_t.index else None
            fig.suptitle(
                f"{CUR['proc']} ladder {lid}: {DOF_NAMES[L.dof]} (DOF {L.dof}), {L.block}, "
                f"{int(L.n_used)} triplets, ladder noise scale c_L "
                f"{c_l.get(lid, np.nan):.2f} (dimensionless)"
                + (f", full-covariance gain {g.gain:.2f} ± {g.gain_err:.2f}"
                   if g is not None else "")
                + (" — ROTATOR SWEEP, left out of the fits" if L.name in o["sweep"] else ""),
                fontsize=10)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    return out.drop(columns="a")


def repeat_page(pdf, c, terms, G):
    """Ladders measuring the same DOF: gain spread and the pairwise slope chi2."""
    rep = c.groupby("dof").filter(lambda h: len(h) > 1)
    rows = []
    for dof, h in rep.groupby("dof"):
        ids = list(h.ladder_id)
        for i in range(len(ids)):
            for k in range(i + 1, len(ids)):
                a = terms[terms.ladder_id == ids[i]].set_index(["k", "j"])
                b = terms[terms.ladder_id == ids[k]].set_index(["k", "j"]).reindex(a.index)
                z = (a.slope - b.slope) / np.hypot(a.err_emp, b.err_emp)
                rows.append(dict(dof=dof, a=ids[i], b=ids[k], chi2=np.nanmean(z ** 2)))
    pr = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for dof, h in rep.groupby("dof"):
        col = GROUPS[h.dof_group.iloc[0]]
        axs[0].errorbar(np.full(len(h), dof), h[f"gain_{G}"], yerr=h[f"gain_err_{G}"],
                        fmt="o", ms=3, color=col)
    axs[0].axhline(1, color="k", lw=0.8)
    axs[0].set_xlabel("stepped DOF index")
    axs[0].set_ylabel("weighted gain (dimensionless)")
    axs[0].set_title(f"{rep.dof.nunique()} DOF measured by more than one ladder", fontsize=9)
    if len(pr):
        axs[1].plot(pr.dof, pr.chi2, "o")
        axs[1].set_yscale("log")
    axs[1].axhline(1, color="k", lw=0.8)
    axs[1].set_xlabel("stepped DOF index")
    axs[1].set_ylabel("chi2/dof of slope_a - slope_b over the 90 terms (dof = 90)")
    axs[1].set_title(f"{len(pr)} ladder pairs; median chi2/dof {np.nanmedian(pr.chi2):.2f}",
                     fontsize=9)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle("Repeatability: ladders that step the same DOF, FAM DZ OCS direct")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def linearity_page(pdf, slopes):
    s = slopes[(slopes.source == "fam") & (slopes.frame == "OCS") & (slopes.method == "direct")]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.5))
    r = (s.chi2 / s.ndof).clip(upper=50)
    axs[0].hist(r[s.ndof > 0], bins=np.logspace(-2, np.log10(50), 60))
    axs[0].set_xscale("log")
    axs[0].set_xlabel("chi2/dof of the line fit, per term (dof = n_triplets - 2)")
    axs[0].set_title(f"median {np.nanmedian(s.chi2[s.ndof > 0] / s.ndof[s.ndof > 0]):.2f}",
                     fontsize=9)
    z = (s.quad / s.quad_err).dropna()
    axs[1].hist(z.clip(-20, 20), bins=80)
    axs[1].set_xlabel("quadratic term q / err(q) (dimensionless)")
    axs[1].set_title(f"nMAD {1.4826 * np.median(np.abs(z - np.median(z))):.2f}, n = {len(z)}",
                     fontsize=9)
    e = (s.slope_err_fit / s.slope_err).dropna()
    axs[2].hist(e.clip(0, 5), bins=80)
    axs[2].set_xlabel("slope error from residuals / from d2 covariance (dimensionless)")
    axs[2].set_title(f"median {np.median(e):.2f}", fontsize=9)
    fig.suptitle("Linearity and error model of the per-term line fits, FAM DZ OCS direct")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def frames_page(pdf, co, cc, cn, G):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, other, lab in [(axs[0], cc, "CCS direct, prediction rotated to CCS"),
                           (axs[1], cn, "OCS centered (each star's ladder mean removed)")]:
        m = co.merge(other, on="ladder_id", suffixes=("", "_o"))
        for grp, col in GROUPS.items():
            h = m[m.dof_group == grp]
            ax.plot(h[f"gain_{G}"], h[f"gain_{G}_o"], "o", ms=3, color=col, label=grp)
        lo, hi = np.nanpercentile(np.r_[m[f"gain_{G}"], m[f"gain_{G}_o"]], [1, 99])
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("weighted gain, OCS direct (dimensionless)")
        ax.set_ylabel(f"weighted gain, {lab}\n(dimensionless)")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle(f"{CUR['proc']} frame and per-donut centering: weighted gain per ladder against -{G}")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def secondary_page(pdf, c):
    G = CUR["matrix"]
    others = [n for n in ("sparse_with22", "dense21", "v13") if n != G]
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, name in zip(axs, others):
        for grp, col in GROUPS.items():
            h = c[c.dof_group == grp]
            ax.plot(h[f"gain_{G}"], h[f"gain_{name}"], "o", ms=3, color=col, label=grp)
        lo, hi = np.nanpercentile(np.r_[c[f"gain_{G}"], c[f"gain_{name}"]], [1, 99])
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"weighted gain vs -{G} (dimensionless)")
        ax.set_ylabel(f"weighted gain vs -{name} (dimensionless)")
        ax.set_title(f"median cosine: {G} {np.median(c[f'cosine_{G}']):.3f}, "
                     f"{name} {np.median(c[f'cosine_{name}']):.3f}", fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle(f"{CUR['proc']} weighted gain per ladder against three predictions, FAM DZ OCS direct")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def cwfs_page(pdf, cw):
    scatter_pair(pdf, cw,
                 f"predicted (-{CUR['matrix']}) corner Z_j slope x r_i f_i / ||pred_i|| "
                 "[arcsec per full range]",
                 "measured corner Z_j slope x r_i f_i / ||pred_i|| [arcsec per full range]",
                 f"{CUR['proc']} in-focus CWFS per-corner Z_j slopes vs -{CUR['matrix']} at "
                 "the corner, OCS")


def drift_page(pdf, pairs, cen, ladders, slopes, terms, rf):
    """Drift rate from shared-baseline intercepts, and the slope bias it implies."""
    s = slopes[(slopes.source == "fam") & (slopes.frame == "OCS") & (slopes.method == "direct")]
    a = s.set_index(["ladder_id", "k", "j"])
    rows = []
    for p in pairs[pairs.same_baseline].itertuples():
        ia, ib = a.loc[p.a], a.loc[p.b].reindex(a.loc[p.a].index)
        rate = (ib.intercept_um - ia.intercept_um) / p.dt_min          # µm per minute
        # The intercept is at the ladder's centre x, so its error is sigma / sqrt(n).
        rerr = np.hypot(ia.sigma_um / np.sqrt(ia.n), ib.sigma_um / np.sqrt(ib.n)) / p.dt_min
        for lid in (p.a, p.b):
            dof = cen[lid]["dof"]
            bias = rate / cen[lid]["dxdt"]                              # µm per DOF unit
            t = terms[terms.ladder_id == lid].set_index(["k", "j"]).reindex(bias.index)
            rows.append(pd.DataFrame(dict(ladder_id=lid, dt_min=p.dt_min,
                                          bias=(bias * t.norm).to_numpy(),
                                          bias_err=(rerr / abs(cen[lid]["dxdt"]) * t.norm).to_numpy(),
                                          resid=((t.slope - t.pred) * t.norm).to_numpy(),
                                          pred=(t.pred * t.norm).to_numpy())))
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    if rows:
        b = pd.concat(rows, ignore_index=True)
        lim = np.nanpercentile(np.abs(np.r_[b.bias, b.resid]), 99)
        axs[0].plot(b.bias, b.resid, "o", ms=2, alpha=0.5)
        axs[0].plot([-lim, lim], [-lim, lim], "k-", lw=0.8)
        axs[0].set_xlim(-lim, lim)
        axs[0].set_ylim(-lim, lim)
        axs[0].set_aspect("equal")
        axs[0].set_xlabel("slope bias from drift, rate / (dx/dt) [arcsec per full range]")
        axs[0].set_ylabel("measured - predicted S̃ [arcsec per full range]")
        axs[0].set_title(f"{b.ladder_id.nunique()} ladders in {int(pairs.same_baseline.sum())} "
                         "shared-baseline pairs", fontsize=9)
        g = b.groupby("ladder_id").apply(
            lambda h: pd.Series(dict(bias=np.sqrt(np.nanmean(h.bias ** 2)),
                                     resid=np.sqrt(np.nanmean(h.resid ** 2)),
                                     pred=np.sqrt(np.nanmean(h.pred ** 2)))),
            include_groups=False)
        axs[1].plot(g.pred, g.bias, "o", label="RMS drift bias")
        axs[1].plot(g.pred, g.resid, "s", mfc="none", label="RMS measured - predicted")
        axs[1].set_xscale("log")
        axs[1].set_yscale("log")
        axs[1].set_xlabel("RMS predicted S̃ over the terms [arcsec per full range]")
        axs[1].set_ylabel("RMS over the terms [arcsec per full range]")
        axs[1].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle("Drift: intercept difference of consecutive ladders in one baseline state, "
                 "converted to a slope bias, FAM DZ OCS")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    main()
