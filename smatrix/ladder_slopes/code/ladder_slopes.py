"""Measured S-matrix ladder slopes against fitted_smatrix ``sparse_with22``.

Reads one ``smatrix_ladders`` build and writes one PDF, ``ladder_slopes.pdf``, plus the
per-ladder comparison table ``ladder_compare.parquet``, to a dated run directory.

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
from rubinwork.products import fitted_smatrix, value_added
from rubinwork.products import smatrix_ladders as sl

VARIANT, BUILD = "d14s", "20261206"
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


def fam_table(slopes, ladders, tri, preds, rf, frame="OCS", method="direct"):
    """Per-(ladder, term) measured and predicted slopes, and per-ladder comparisons."""
    beta = trim_rates(tri)
    s = slopes[(slopes.source == "fam") & (slopes.frame == frame) & (slopes.method == method)]
    rot = tri[tri.use].groupby("ladder_id").rotator_angle.median()
    terms, rows = [], []
    for lid, g in s.groupby("ladder_id"):
        L = ladders.set_index("ladder_id").loc[lid]
        dof = int(L.dof)
        g = g.sort_values(["k", "j"])
        k, j = g.k.to_numpy(), g.j.to_numpy()
        row = dict(ladder_id=lid, dof=dof, dof_group=L.dof_group, block=L.block,
                   day_obs=L.day_obs, n=int(g.n.iloc[0]))
        for name, (S, noll) in preds.items():
            D = TRIM_SIGN * S[:K_MAX + 1, :, :] @ beta[lid]
            if frame == "CCS":
                D = rot_dz_to_ccs(D, rot[lid])
            sp = D[k, j]
            ok = np.isin(j, noll)
            c = compare(g.slope.to_numpy()[ok], sp[ok], g.slope_err.to_numpy()[ok])
            row.update({f"{q}_{name}": v for q, v in c.items()})
            if name == "sparse_with22":
                norm = rf[dof] / np.linalg.norm(sp)
                terms.append(g[["ladder_id", "k", "j", "slope", "slope_err"]].assign(
                    pred=sp, dof=dof, dof_group=L.dof_group, norm=norm))
        rows.append(row)
    return pd.DataFrame(rows), pd.concat(terms, ignore_index=True)


def cwfs_table(slopes, cz, ladders, tri, S, rf):
    """Per-(ladder, corner, j) CWFS slope and the sparse_with22 corner prediction."""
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
            pred=p[g.j.to_numpy()], dof=dof))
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


def main():
    run = study_run("smatrix/ladder_slopes", "slopes")
    ladders = sl.load("ladders", VARIANT, BUILD)
    tri = sl.load("triplets", VARIANT, BUILD)
    slopes = sl.load("slopes", VARIANT, BUILD)
    fdz = sl.load("fam_dz", VARIANT, BUILD)
    cz = sl.load("cwfs_z", VARIANT, BUILD)
    r, f, v13 = range_and_fwhm()
    rf = r * f
    S, noll = fitted_smatrix.load("sparse_with22")
    Sd, nolld = fitted_smatrix.load("dense21")
    preds = {"sparse_with22": (S, list(noll)), "dense21": (Sd, list(nolld)),
             "v13": (v13, list(range(4, 29)))}

    cmp_o, terms = fam_table(slopes, ladders, tri, preds, rf, "OCS", "direct")
    cmp_c, _ = fam_table(slopes, ladders, tri, preds, rf, "CCS", "direct")
    cmp_n, _ = fam_table(slopes, ladders, tri, preds, rf, "OCS", "centered")
    cw = cwfs_table(slopes, cz, ladders, tri, S, rf)
    cmp_o.to_parquet(run.path / "ladder_compare.parquet", index=False)
    terms.to_parquet(run.path / "term_compare.parquet", index=False)
    pairs, cen = baseline_chain(ladders, tri, fdz)

    G = "sparse_with22"
    with PdfPages(run.path / "ladder_slopes.pdf") as pdf:
        summary_page(pdf, ladders, tri, cmp_o, cmp_c, cmp_n, cw, pairs, G)
        summary_scatter(pdf, terms)
        dof_table_page(pdf, cmp_o, G).to_parquet(run.path / "dof_gain.parquet", index=False)
        gain_page(pdf, cmp_o, G)
        example_ladders(pdf, ladders, tri, fdz, terms)
        repeat_page(pdf, cmp_o, terms, G)
        linearity_page(pdf, slopes)
        frames_page(pdf, cmp_o, cmp_c, cmp_n, G)
        secondary_page(pdf, cmp_o)
        cwfs_page(pdf, cw)
        drift_page(pdf, pairs, cen, ladders, slopes, terms, rf)
    print(f"wrote {run.path / 'ladder_slopes.pdf'}")


def summary_page(pdf, ladders, tri, cmp_o, cmp_c, cmp_n, cw, pairs, G):
    fig = plt.figure(figsize=(11, 8.5))
    q = lambda c, col: np.nanpercentile(c[col], [16, 50, 84])
    lines = [
        "S-matrix test-block ladders, d14s FAM and in-focus CWFS, against fitted_smatrix sparse_with22",
        "",
        f"smatrix_ladders {VARIANT}@{BUILD}: {len(ladders)} ladders, {len(tri)} triplets, "
        f"{int(tri.use.sum())} used (in fam_tables, visit_quality_pass)",
        f"slope fit per term: DZ_kj = a_kj + s_kj x over a ladder, x = Trim of the stepped DOF "
        f"minus the ladder median; k <= {K_MAX}, 15 pupil Noll j",
        "",
        "Per ladder, FAM DZ, OCS, direct fit (16th / 50th / 84th percentile over ladders):",
    ]
    for col, lab in [(f"gain_{G}", "weighted gain s_meas.s_pred / |s_pred|^2 (dimensionless)"),
                     (f"cosine_{G}", "cosine(s_meas, s_pred) (dimensionless)"),
                     (f"chi2_gain_{G}", "chi2/dof of s_meas - gain s_pred (dof = n_terms - 1)"),
                     (f"chi2_pred_{G}", "chi2/dof of s_meas - s_pred (dof = n_terms)"),
                     (f"snr_pred_{G}", "predicted signal / noise, sqrt(sum s_pred^2/err^2) (dimensionless)")]:
        a, b, c = q(cmp_o, col)
        lines.append(f"    {lab}: {a:.3g} / {b:.3g} / {c:.3g}")
    lines += ["", "Median weighted gain by DOF group, FAM OCS direct (dimensionless):"]
    for grp, h in cmp_o.groupby("dof_group"):
        lines.append(f"    {grp}: {np.median(h[f'gain_{G}']):.3f} over {len(h)} ladders; "
                     f"median cosine {np.median(h[f'cosine_{G}']):.3f}")
    lines += ["", "Median weighted gain, other predictions and fits (dimensionless):"]
    for lab, c, col in [("OCS direct, dense21", cmp_o, "gain_dense21"),
                        ("OCS direct, v13", cmp_o, "gain_v13"),
                        ("CCS direct, sparse_with22 rotated to CCS", cmp_c, f"gain_{G}"),
                        ("OCS centered, sparse_with22", cmp_n, f"gain_{G}")]:
        lines.append(f"    {lab}: {np.median(c[col]):.3f}")
    gc = cw.groupby("ladder_id").apply(
        lambda t: np.sum(t.slope * t.pred / t.slope_err ** 2) / np.sum(t.pred ** 2 / t.slope_err ** 2),
        include_groups=False)
    lines.append(f"    CWFS per-corner Z_j, OCS: {np.median(gc):.3f} over {len(gc)} ladders")
    sb = pairs[pairs.same_baseline]
    lines += ["", f"Drift: {len(sb)} pairs of consecutive same-night ladders share a baseline Trim "
              f"(of {len(pairs)} same-night pairs); see the last page."]
    fig.text(0.04, 0.96, "\n".join(lines), va="top", family="monospace", fontsize=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def summary_scatter(pdf, terms):
    t = terms.assign(m=terms.slope * terms.norm, p=terms.pred * terms.norm,
                     e=terms.slope_err * terms.norm)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.3))
    lim = np.nanpercentile(np.abs(np.r_[t.m, t.p]), 99.9)
    # The cut uses only the prediction and the error, never the measured value.
    sel = np.abs(t.p) > 2 * t.e
    for ax, symlog in zip(axs, [False, True]):
        for grp, c in GROUPS.items():
            h = t[(t.dof_group == grp) & (sel if symlog else True)]
            ax.plot(h.p, h.m, "o", ms=2, color=c, alpha=0.5,
                    label=f"{grp} ({h.ladder_id.nunique()} ladders)")
        ax.plot([-lim, lim], [-lim, lim], "k-", lw=0.8)
        if symlog:
            for f in (ax.set_xscale, ax.set_yscale):
                f("symlog", linthresh=1e-3)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("predicted S̃_kj,i, -sparse_with22 [arcsec FWHM per full range]")
        ax.set_ylabel("measured S̃_kj,i [arcsec FWHM per full range]")
        ax.grid(alpha=0.3)
        ax.set_title(f"symlog (linear within ±1e-3 arcsec), the {int(sel.sum())} terms with "
                     "|predicted| > 2 x measured error" if symlog else
                     f"linear, all {len(t)} terms", fontsize=9)
    axs[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"Measured vs predicted S-matrix terms S̃ = S_kj,i r_i f_i / ||S_i||, FAM DZ "
                 f"k<={K_MAX}, OCS, {len(t)} terms of {t.ladder_id.nunique()} ladders")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def dof_table_page(pdf, c, G):
    """Per-DOF median weighted gain and cosine over the ladders that step it."""
    g = (c.groupby("dof").agg(n=("ladder_id", "size"), gain=(f"gain_{G}", "median"),
                              gmin=(f"gain_{G}", "min"), gmax=(f"gain_{G}", "max"),
                              gerr=(f"gain_err_{G}", "median"), cos=(f"cosine_{G}", "median"),
                              snr=(f"snr_pred_{G}", "median"), g21=("gain_dense21", "median"),
                              g13=("gain_v13", "median"))
         .reset_index())
    head = (f"{'DOF':>3} {'name':<10} {'n':>2} {'gain':>6} {'min':>6} {'max':>6} {'err':>6} "
            f"{'cosine':>6} {'S/N':>6} {'dense21':>7} {'v13':>6}")
    lines = ["Per DOF, over the ladders stepping it: weighted gain vs -sparse_with22 (median, "
             "min, max, median error),",
             "median cosine, median predicted S/N, and median gain vs dense21 and v13; all "
             "dimensionless. FAM DZ OCS direct.", "", head]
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
    axs[0].set_ylabel("weighted gain s_meas.s_pred/|s_pred|^2\n(dimensionless)")
    lo, hi = np.nanpercentile(c[f"gain_{G}"], [1, 99])
    axs[0].set_ylim(min(lo, 0) - 0.1, max(hi, 2) + 0.1)
    axs[1].set_ylabel("cosine(s_meas, s_pred)\n(dimensionless)")
    axs[1].set_ylim(-0.2, 1.05)
    axs[1].set_xlabel("stepped DOF index (ts_ofc order)")
    axs[1].set_xticks(range(0, 50, 2))
    axs[0].legend(fontsize=8)
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle("Weighted gain and cosine of measured vs sparse_with22 slopes, per ladder, "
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
                    label=f"sparse_with22 {tt.pred:.3g}")
            ax.set_title(f"{lid} {DOF_NAMES[L.dof]}: DZ(k={tt.k}, j={tt.j})", fontsize=8)
            ax.set_xlabel(f"x = Trim - median [{DOF_UNIT[L.dof]}]", fontsize=8)
            ax.set_ylabel("DZ [µm]", fontsize=8)
            ax.legend(fontsize=6, title=f"slope [µm/{DOF_UNIT[L.dof]}]", title_fontsize=6)
    fig.suptitle("FAM DZ vs x for the three largest predicted terms of one ladder per DOF group")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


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
                z = (a.slope - b.slope) / np.hypot(a.slope_err, b.slope_err)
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
    fig.suptitle("Frame and per-donut centering: weighted gain per ladder against sparse_with22")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def secondary_page(pdf, c):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, name in zip(axs, ["dense21", "v13"]):
        for grp, col in GROUPS.items():
            h = c[c.dof_group == grp]
            ax.plot(h["gain_sparse_with22"], h[f"gain_{name}"], "o", ms=3, color=col, label=grp)
        lo, hi = np.nanpercentile(np.r_[c.gain_sparse_with22, c[f"gain_{name}"]], [1, 99])
        ax.plot([lo, hi], [lo, hi], "k-", lw=0.8)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("weighted gain vs sparse_with22 (dimensionless)")
        ax.set_ylabel(f"weighted gain vs {name} (dimensionless)")
        ax.set_title(f"median cosine: sparse_with22 {np.median(c.cosine_sparse_with22):.3f}, "
                     f"{name} {np.median(c[f'cosine_{name}']):.3f}", fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=8)
    fig.suptitle("Weighted gain per ladder against three predictions, FAM DZ OCS direct")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def cwfs_page(pdf, cw):
    t = cw.assign(m=cw.slope * cw.norm, p=cw.pred * cw.norm, e=cw.slope_err * cw.norm)
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for grp_lo, grp_hi, grp in [(0, 5, "M2 hexapod"), (5, 10, "camera hexapod"),
                                (10, 30, "M1M3 bending"), (30, 50, "M2 bending")]:
        h = t[(t.dof >= grp_lo) & (t.dof < grp_hi)]
        ax.errorbar(h.p, h.m, yerr=h.e, fmt="o", ms=2, elinewidth=0.4, alpha=0.5,
                    color=GROUPS[grp], label=grp)
    lim = np.nanpercentile(np.abs(np.r_[t.m, t.p]), 99.5)
    ax.plot([-lim, lim], [-lim, lim], "k-", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("predicted (-sparse_with22) corner Z_j slope x r_i f_i / ||pred_i|| [arcsec per full range]")
    ax.set_ylabel("measured corner Z_j slope x r_i f_i / ||pred_i|| [arcsec per full range]")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("In-focus CWFS per-corner Z_j slopes vs sparse_with22 at the corner, OCS")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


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
