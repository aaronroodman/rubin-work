"""Step 3d: which frame does the rotator-dependent corner wavefront live in?

For the rotator pairs of ``visit_pairs_lut v23post-cells-10_10pt-az``, fit each corner
Zernike's dependence on camera rotator angle (piecewise linear, knots every 10 deg, zero at
0 deg) from the pair differences, in OCS and in CCS. Then fit the OCS curves with three
models, alone and together:

(a) camera-fixed: a constant per corner in CCS, rotated into OCS. This also covers any
    axisymmetric telescope term, which looks camera-fixed to a corner sensor.
(b) telescope-fixed: a non-axisymmetric OCS field pattern W_j(phi), Fourier orders 1-4 in
    field azimuth, shared by the four corners and sampled where each corner sits
    (phi_OCS = phi_CCS + rotator angle). The S-matrix and MIW convention ignores this.
(c) state: a hexapod (10 DOF) or 22 DOF state change at each knot, through the corner
    S-matrix at the fixed rotator-zero points.

Prints a table and writes ``pattern_frame.pdf``. Run from the repository root::

    python aos/astro_state/code/pattern_frame.py
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import cwfs_science, visit_pairs_lut as vpl  # noqa: E402
from rubinwork.products.visit_pairs_lut import reader as vr  # noqa: E402
from rubinwork.products.visit_pairs_lut.builders import build as B  # noqa: E402
from rubinwork.visit_pairs import RAFTS  # noqa: E402

V = "v23post-cells-10_10pt-az"
KNOTS = np.arange(-80.0, 80.1, 10.0)
FREE = KNOTS != 0.0
M_FIELD = 4
PAIRS = [(5, 6, 2), (7, 8, 1), (9, 10, 3), (14, 15, 4), (20, 21, 5), (27, 28, 6)]


def hat(theta):
    """Piecewise-linear basis on KNOTS, shape (n, n_knots)."""
    t = np.clip(theta, KNOTS[0], KNOTS[-1])
    h = np.zeros((len(t), len(KNOTS)))
    i = np.clip(np.searchsorted(KNOTS, t) - 1, 0, len(KNOTS) - 2)
    f = (t - KNOTS[i]) / (KNOTS[i + 1] - KNOTS[i])
    h[np.arange(len(t)), i] = 1 - f
    h[np.arange(len(t)), i + 1] = f
    return h


def wide(ccd, kind, zk):
    """Per visit, per corner: kind 'dev_OCS', 'dev_CCS' or 'int_CCS', µm; mean of half-chips."""
    frame = kind[-3:]
    cols = {}
    for j in zk:
        tot, intr = ccd[f"zk_{frame}_median_z{j}"], ccd[f"zk_intrinsic_{frame}_median_z{j}"]
        cols[f"z{j}"] = tot - intr if kind.startswith("dev") else intr
    d = pd.DataFrame(cols).assign(visit=ccd["visit"], raft=ccd["raft"])
    n = d.groupby(["visit", "raft"]).size()
    g = d.groupby(["visit", "raft"]).mean()[n == 2].unstack("raft")
    want = [(f"z{j}", r) for r in RAFTS for j in zk]
    g = g.reindex(columns=pd.MultiIndex.from_tuples(want))
    g.columns = [f"{z}_{r}" for z, r in want]
    return g


def curves(tab, q, th1, th2):
    """Huber fit of pair differences to the knot curve; returns (F, SE), (n_col, n_knots)."""
    a, b = q.visit_id_1.to_numpy(), q.visit_id_2.to_numpy()
    H = (hat(th2) - hat(th1))[:, FREE]
    X = np.column_stack([H, q.d_el_deg.to_numpy(), np.ones(len(q))])
    F = np.zeros((tab.shape[1], len(KNOTS)))
    E = np.zeros_like(F)
    for i, c in enumerate(tab.columns):
        y = tab[c].reindex(b).to_numpy() - tab[c].reindex(a).to_numpy()
        ok = np.isfinite(y)
        m = sm.RLM(y[ok], X[ok], M=sm.robust.norms.HuberT()).fit()
        F[i, FREE], E[i, FREE] = m.params[:FREE.sum()], m.bse[:FREE.sum()]
    return F, E


def design(cols, phi_k, A, blocks, sign):
    """Columns of the linear model for the OCS curves at the free knots, by block."""
    th = np.radians(KNOTS[FREE])
    nk = len(th)
    ncol = len(cols)
    jj = np.array([int(c.split("_")[0][1:]) for c in cols])
    kk = np.array([RAFTS.index(c.split("_")[1]) for c in cols])
    out = []
    if "a" in blocks:
        for k in range(4):
            for ja, jb, m in PAIRS:
                s = sign[(ja, jb)]
                ia = np.where((jj == ja) & (kk == k))[0][0]
                ib = np.where((jj == jb) & (kk == k))[0][0]
                ca, cb = np.zeros((ncol, nk)), np.zeros((ncol, nk))
                # OCS = R(s m theta) CCS: a' = cos a - s sin b, b' = s sin a + cos b
                ca[ia], ca[ib] = np.cos(m * th) - 1, s * np.sin(m * th)
                cb[ia], cb[ib] = -s * np.sin(m * th), np.cos(m * th) - 1
                out += [ca.ravel(), cb.ravel()]
    if "b" in blocks:
        for j in sorted(set(jj)):
            for n in range(1, M_FIELD + 1):
                cc, ss = np.zeros((ncol, nk)), np.zeros((ncol, nk))
                for i in np.where(jj == j)[0]:
                    p0 = phi_k[kk[i]]
                    cc[i] = np.cos(n * (p0 + th)) - np.cos(n * p0)
                    ss[i] = np.sin(n * (p0 + th)) - np.sin(n * p0)
                out += [cc.ravel(), ss.ravel()]
    if "c" in blocks:
        for n in range(nk):
            for d in range(A.shape[1]):
                col = np.zeros((ncol, nk))
                col[:, n] = A[:, d]
                out.append(col.ravel())
    return np.column_stack(out)


def fit(F, E, D):
    """Weighted least squares of the free-knot OCS curves; returns (model, chi2, dof)."""
    y, s = F[:, FREE].ravel(), E[:, FREE].ravel()
    p, *_ = np.linalg.lstsq(D / s[:, None], y / s, rcond=None)
    mod = np.zeros_like(F)
    mod[:, FREE] = (D @ p).reshape(F.shape[0], -1)
    chi2 = np.sum(((y - D @ p) / s) ** 2)
    return mod, chi2, y.size - np.linalg.matrix_rank(D), p


def even(F):
    """Even part in rotator angle of curves on the symmetric KNOTS grid."""
    return 0.5 * (F + F[:, ::-1])


def main():
    vc = vr.variant_config(V)
    zk = list(vc["zk_noll"])
    name, _, bld = vc["fitted_smatrix"].partition("@")
    p = vpl.load_table("pairs", V)
    q = p[p.kind == "rotator"].reset_index(drop=True)
    vis = np.unique(np.r_[q.visit_id_1, q.visit_id_2])
    ccd = cwfs_science.load_table("ccd_visits", vc["cwfs_variant"])
    ccd = ccd[ccd.visit.isin(vis)]
    rot = ccd.groupby("visit").rot_tel_pos.median()
    th1, th2 = rot.reindex(q.visit_id_1).to_numpy(), rot.reindex(q.visit_id_2).to_numpy()
    lines = [f"rotator pairs n = {len(q)}; max |rot_tel_pos - rot_1_deg| = "
             f"{np.nanmax(np.abs(th1 - q.rot_1_deg.to_numpy())):.3f} deg"]

    # Zernike rotation sign per pair, from rows with both frames: OCS = R(s m theta) CCS.
    sign = {}
    sub = ccd.sample(min(len(ccd), 20000), random_state=1)
    for ja, jb, m in PAIRS:
        res = {}
        for s in (+1, -1):
            t = np.radians(s * m * sub.rot_tel_pos.to_numpy())
            a, b = sub[f"zk_CCS_median_z{ja}"].to_numpy(), sub[f"zk_CCS_median_z{jb}"].to_numpy()
            pa = np.cos(t) * a - np.sin(t) * b
            res[s] = np.nanmedian(np.abs(pa - sub[f"zk_OCS_median_z{ja}"].to_numpy()))
        sign[(ja, jb)] = min(res, key=res.get)
        lines.append(f"Z{ja}/Z{jb} (m = {m}): OCS = R({sign[(ja, jb)]:+d} m rot) CCS, "
                     f"median |error| {res[sign[(ja, jb)]]:.2e} µm (other sign {res[-sign[(ja, jb)]]:.2e} µm)")
    phi_k = np.radians([np.nanmedian(np.degrees(np.arctan2(g.thy_CCS_median, g.thx_CCS_median)))
                        for g in (ccd[ccd.raft == r] for r in RAFTS)])
    lines.append("corner field azimuth phi_CCS [deg]: " +
                 ", ".join(f"{r} {np.degrees(f):+.1f}" for r, f in zip(RAFTS, phi_k)))

    tabs = {k: wide(ccd, k, zk) for k in ("dev_OCS", "dev_CCS", "int_CCS")}
    cols = list(tabs["dev_OCS"].columns)
    res = {k: curves(t, q, th1, th2) for k, t in tabs.items()}
    FO, EO = res["dev_OCS"]
    FC, _ = res["dev_CCS"]
    FI, _ = res["int_CCS"]
    rms = lambda x: np.sqrt(np.mean(x[:, FREE] ** 2))  # noqa: E731
    lines.append(f"rms over 60 corner terms and 16 knots of the rotator curve [µm]: deviation OCS "
                 f"{rms(FO):.4f}, deviation CCS {rms(FC):.4f}, design intrinsic CCS {rms(FI):.4f}; "
                 f"even part OCS {rms(even(FO)):.4f}, CCS {rms(even(FC)):.4f}")

    jr = B.joint_recovery(vc["rotator_scheme"], vc["pointing"], name, bld, zk,
                          source=vc["trim_source"])
    models, a_par = {}, {}
    y2 = np.sum((FO[:, FREE] / EO[:, FREE]) ** 2)
    lines.append("")
    lines.append(f"fits to the OCS curves (960 values; chi2 uses the per-knot Huber errors, "
                 f"median {np.median(EO[:, FREE]):.4f} µm, knot correlations ignored)")
    lines.append(f"{'model':<24}{'params':>7}{'chi2/dof':>16}{'signal chi2 left':>18}"
                 f"{'rms left [µm]':>15}{'even rms left [µm]':>20}")
    lines.append(f"{'none':<24}{0:>7d}{y2 / 960:>16.1f}{1.0:>18.3f}{rms(FO):>15.4f}{rms(even(FO)):>20.4f}")
    for lab, blocks, A in [("a camera-fixed", "a", jr.A), ("b telescope field", "b", jr.A),
                           ("c state 10 DOF", "c", jr.A), ("c state 22 DOF", "c", jr.A_src),
                           ("a + c10", "ac", jr.A), ("b + c10", "bc", jr.A),
                           ("a + b", "ab", jr.A), ("a + b + c10", "abc", jr.A),
                           ("a + b + c22", "abc", jr.A_src)]:
        D = design(cols, phi_k, A, blocks, sign)
        mod, chi2, dof, par = fit(FO, EO, D)
        models[lab] = mod
        if lab in ("a camera-fixed", "a + c10", "a + b + c10"):
            a_par[lab] = par[:8 * len(PAIRS)].reshape(4, len(PAIRS), 2)
        r = FO - mod
        lines.append(f"{lab:<24}{D.shape[1]:>7d}{chi2 / dof:>16.1f}{chi2 / y2:>18.3f}"
                     f"{rms(r):>15.4f}{rms(even(r)):>20.4f}")
    lines.append("(signal chi2 left: residual chi2 over the chi2 of the curves themselves, dimensionless)")
    lines.append("")
    lines.append("camera-fixed term (a): constant CCS Zernike pair per corner, amplitude "
                 "sqrt(Za^2 + Zb^2) [µm], Z5/Z6 and Z7/Z8, from three fits")
    for lab, ap in a_par.items():
        lines.append(f"  {lab:<16}" + " | ".join(
            f"{r} {np.hypot(*ap[k, 0]):.3f} {np.hypot(*ap[k, 1]):.3f}" for k, r in enumerate(RAFTS)))
    med = tabs["dev_CCS"].median()
    lines.append("camera-fixed term of the a-only fit against the median CCS deviation over the "
                 "pair visits [µm], (Za, Zb):")
    for k, r in enumerate(RAFTS):
        lines.append(f"  {r}: " + " | ".join(
            f"Z{ja}/Z{jb} fit ({a_par['a camera-fixed'][k, i, 0]:+.3f}, {a_par['a camera-fixed'][k, i, 1]:+.3f})"
            f" median ({med[f'z{ja}_{r}']:+.3f}, {med[f'z{jb}_{r}']:+.3f})"
            for i, (ja, jb, m) in enumerate(PAIRS[:2])))
    text = "\n".join(lines)
    print(text)

    run = study_run("aos/astro_state", "pattern_frame")
    (run.path / "summary.txt").write_text(text + "\n")
    np.savez(run.path / "curves.npz", knots=KNOTS, cols=np.array(cols), F_OCS=FO, E_OCS=EO, F_CCS=FC)
    make_pdf(run.path / "pattern_frame.pdf", text, cols, FO, EO, FC, models)
    print("wrote", run.path / "pattern_frame.pdf")


def make_pdf(path, text, cols, FO, EO, FC, models):
    show = [5, 6, 7, 8, 9, 10, 4, 11]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.96, "Which frame does the rotator-dependent corner wavefront live in?",
                 fontsize=14, va="top")
        desc = (__doc__.split("Prints")[0].strip() + "\n\n"
                "Pages 2-3: the OCS curves per corner (points, ±1 Huber error) with the "
                "state-only fit (c, 10 DOF) and the camera-fixed + state fit (a + c10).\n"
                "Page 4: the same Zernikes in CCS. Page 5: residual after a + b + c10.")
        fig.text(0.04, 0.90, desc, fontsize=8.5, va="top", family="monospace", wrap=True)
        fig.text(0.04, 0.42, text, fontsize=7, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        pages = [("OCS deviation vs camera rotator angle, with fits", FO, ["c state 10 DOF", "a + c10"], show[:4]),
                 ("OCS deviation vs camera rotator angle, with fits", FO, ["c state 10 DOF", "a + c10"], show[4:]),
                 ("CCS deviation vs camera rotator angle", FC, [], show[:4]),
                 ("OCS residual after a + b + c10", FO - models["a + b + c10"], [], show[:4])]
        for title, F, fits, js in pages:
            fig, ax = plt.subplots(len(js), 4, figsize=(11, 8.5), sharex=True, sharey="row")
            for r, j in enumerate(js):
                for k, raft in enumerate(RAFTS):
                    i = cols.index(f"z{j}_{raft}")
                    a = ax[r, k]
                    a.errorbar(KNOTS, F[i], EO[i], fmt="o", ms=3, color="k", lw=0.8)
                    for lab, col in zip(fits, ["tab:blue", "tab:orange"]):
                        a.plot(KNOTS, models[lab][i], color=col, lw=1.5, label=lab)
                    a.axhline(0, color="0.7", lw=0.5)
                    if r == 0:
                        a.set_title(raft)
                    if k == 0:
                        a.set_ylabel(f"Z{j} change [µm]")
                    if r == len(js) - 1:
                        a.set_xlabel("camera rotator angle [deg]")
            if fits:
                ax[0, 0].legend(fontsize=7)
            fig.suptitle(title + " (zero at 0 deg)", fontsize=13)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
