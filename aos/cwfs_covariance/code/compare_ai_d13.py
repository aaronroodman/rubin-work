"""AIDonut against Danish 1.3, both dense (Noll 4-19, 22-26), on every common FAM triplet:
how much of the FAM-measured wavefront each recovers at the corners, and their noise
covariance.

Recovery is OCS (``wfs_corner_compare``); covariance is CCS (``cwfs_covariance``), as in the
rest of the study. Zernikes in µm of wavefront.

Writes ``compare_ai_d13.pdf`` into the run directory.

Usage::

    python aos/cwfs_covariance/code/compare_ai_d13.py
"""

import os
import sys
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.stats import chi2, spearmanr  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_aidonut import corr, jticks, samples, text_page  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.covariance import ogk_cov  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import catalog  # noqa: E402
from rubinwork.products import cwfs_covariance as cc  # noqa: E402
from rubinwork.products import ogk_covariance as oc  # noqa: E402
from rubinwork.products import smatrix_ladders as sl  # noqa: E402

CORNER = {"d13": "d13-blitz_unpaired", "ai": "d13-ai_donut_t614"}
COV = {"d13": "d13-T614", "ai": "d13ai-T614"}
LABEL = {"d13": "Danish 1.3 unpaired", "ai": "AIDonut paired"}
COLOR = {"d13": "C0", "ai": "C3"}
RAFTS = ["R00", "R04", "R40", "R44"]
MARK = dict(zip(RAFTS, "o^sD"))
KEY = ["day_obs", "seq_num"]
OGK_ITER = 5
CLIP = 8.0          # nMAD; drops failed fits from the variance of x, not real signal
LADDER_SNR = 3.0    # FAM ladder slope over its error, for a term to enter the gain


def caption(fig, s):
    fig.text(0.05, 0.015, s, fontsize=8, va="bottom", wrap=True)


def corner_table(est):
    """Raft-level CWFS and FAM-at-corner values, OCS: one row per (triplet, raft, j)."""
    t = pd.read_parquet(catalog.path("wfs_corner_compare", CORNER[est])
                        / "wfs_corner_compare.parquet")
    t["raft"] = t.corner.str[:3]
    g = (t.groupby(KEY + ["raft", "j"])
          .agg(cwfs=("cwfs_median", "mean"), fam=("fam_interp", "mean"),
               program=("science_program", "first")).reset_index())
    return g


def recovery_data():
    """Wide CWFS and FAM, index (day_obs, seq_num), columns (raft, j), on triplets complete
    in both estimators."""
    out, idx = {}, None
    for e in CORNER:
        g = corner_table(e)
        cw = g.pivot_table(index=KEY, columns=["raft", "j"], values="cwfs").dropna()
        fm = g.pivot_table(index=KEY, columns=["raft", "j"], values="fam").reindex(cw.index)
        prog = g.groupby(KEY).program.first()
        out[e] = (cw, fm[cw.columns])
        idx = cw.index if idx is None else idx.intersection(cw.index)
    cols = out["d13"][0].columns.intersection(out["ai"][0].columns)
    out = {e: (cw.loc[idx, cols], fm.loc[idx, cols]) for e, (cw, fm) in out.items()}
    return out, prog.reindex(idx), list(cols)


def huber(y, x):
    r = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
    return r.params[1], r.bse[1]


def x_noise_var(cols):
    """Per-triplet FAM noise variance at each corner, OCS, from the d13 d2_fam samples (µm²)."""
    lab, x = cc.samples(COV["d13"], "d2_fam", "OCS")
    v = {lb: nmad(x[:, i]) ** 2 / 6.0 for i, lb in enumerate(lab)}
    return np.array([v[c] for c in cols])


def slopes(data, mask, cols, xn):
    """Huber slope CWFS on FAM per (raft, j), and the errors-in-variables reliability."""
    rows = []
    for e, (cw, fm) in data.items():
        for i, c in enumerate(cols):
            x, y = fm[c].to_numpy()[mask], cw[c].to_numpy()[mask]
            dev = np.abs(x - np.median(x)) / nmad(x)
            keep = dev < CLIP
            s, se = huber(y, x)
            vx = np.var(x[keep])
            lam = 1.0 - xn[i] / vx
            rows.append(dict(est=e, raft=c[0], j=c[1], slope=s, slope_err=se,
                             reliability=lam, gain=s / lam if lam > 0.2 else np.nan,
                             rho=spearmanr(x, y)[0], sd_x_um=np.sqrt(vx), n=int(mask.sum())))
    return pd.DataFrame(rows)


def slope_page(pdf, t, js, title):
    fig, axs = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for e in CORNER:
        for a in RAFTS:
            q = t[(t.est == e) & (t.raft == a)].set_index("j").reindex(js)
            x = np.arange(len(js)) + (0.15 if e == "ai" else -0.15)
            axs[0].errorbar(x, q.slope, q.slope_err, fmt=MARK[a], color=COLOR[e], ms=3.5,
                            lw=0.7, label=LABEL[e] if a == "R00" else None)
    w = t.pivot_table(index=["raft", "j"], columns="est", values="slope")
    for a in RAFTS:
        q = (w.ai / w.d13).loc[a].reindex(js)
        axs[1].plot(range(len(js)), q, MARK[a], color="k", ms=4, label=a)
        lam = t[(t.est == "d13") & (t.raft == a)].set_index("j").reliability.reindex(js)
        axs[2].plot(range(len(js)), lam, MARK[a], color="k", ms=4)
    med = (w.ai / w.d13).groupby(level="j").median().reindex(js)
    axs[1].plot(range(len(js)), med, "-", color="C3", lw=1.2, label="median over corners")
    axs[0].axhline(1, color="k", lw=0.6)
    axs[0].set_ylabel("Huber slope CWFS on FAM\n(dimensionless)")
    axs[0].set_ylim(-0.2, 1.4)
    axs[0].legend(fontsize=8)
    axs[1].axhline(1, color="k", lw=0.6)
    axs[1].set_ylim(0, 1.6)
    axs[1].set_ylabel("slope AIDonut / Danish 1.3\n(dimensionless)")
    axs[1].legend(fontsize=7, ncol=5)
    axs[2].set_ylim(0, 1.05)
    axs[2].set_ylabel("reliability of the FAM x\n1 − σ²(FAM noise) / var(FAM)")
    jticks(axs[2], js)
    n = int(t.n.iloc[0])
    fig.suptitle(f"{title}: CWFS against the FAM wavefront at each corner, OCS, "
                 f"n = {n} triplets", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    caption(fig, "Top: per-corner Huber slope of the CWFS Zernike on the FAM interpolated to the "
            "corner. Middle: AIDonut over Danish 1.3, in which the FAM-noise attenuation "
            "cancels. Bottom: the attenuation factor for the FAM noise (d2_fam per-triplet "
            "variance over the variance of the FAM across triplets).")
    pdf.savefig(fig)
    plt.close(fig)


def gain_page(pdf, tabs, js):
    fig, ax = plt.subplots(figsize=(11, 6))
    for (name, t), ls in zip(tabs.items(), ["-o", "--s"]):
        for e in CORNER:
            g = t[t.est == e].groupby("j").gain.median().reindex(js)
            ax.plot(range(len(js)), g, ls, color=COLOR[e], ms=4, label=f"{LABEL[e]}, {name}")
    ax.axhline(1, color="k", lw=0.6)
    ax.set_ylim(0, 1.5)
    jticks(ax, js)
    ax.set_ylabel("gain = slope / reliability, median over corners\n(dimensionless)")
    ax.legend(fontsize=8)
    ax.set_title("Fraction of the FAM wavefront recovered, corrected for FAM noise "
                 "(terms with reliability > 0.2)", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    caption(fig, "The correction counts only white per-triplet FAM noise; FAM errors slow on "
                 "the scale of a few triplets are not removed, so the gains are lower bounds.")
    pdf.savefig(fig)
    plt.close(fig)


def ladder_fits(data, cols):
    tr = sl.load("triplets", "d13")
    tr = tr[tr.use]
    lad = sl.load("ladders", "d13").set_index("ladder_id")
    idx = data["d13"][0].index
    tr = tr[[k in idx for k in zip(tr.day_obs, tr.seq_num)]]
    rows, pts = [], []
    for lid, g in tr.groupby("ladder_id"):
        if len(g) < 4:
            continue
        keys = list(zip(g.day_obs, g.seq_num))
        x = g.x.to_numpy()
        X = sm.add_constant(x)
        for e, (cw, fm) in data.items():
            for c in cols:
                out = {}
                for name, w in [("cwfs", cw), ("fam", fm)]:
                    r = sm.OLS(w.loc[keys, c].to_numpy(), X).fit()
                    out[name] = (r.params[1], r.bse[1])
                pts.append(dict(ladder=lid, est=e, raft=c[0], j=c[1], s_cwfs=out["cwfs"][0],
                                e_cwfs=out["cwfs"][1], s_fam=out["fam"][0],
                                e_fam=out["fam"][1]))
        for e in CORNER:
            p = pd.DataFrame([q for q in pts if q["ladder"] == lid and q["est"] == e])
            p = p[np.abs(p.s_fam) > LADDER_SNR * p.e_fam]
            if len(p) < 2:
                continue
            w = 1.0 / (p.e_cwfs ** 2 + p.e_fam ** 2)
            gain = (w * p.s_fam * p.s_cwfs).sum() / (w * p.s_fam ** 2).sum()
            res = p.s_cwfs - gain * p.s_fam
            c2 = (w * res ** 2).sum() / max(len(p) - 1, 1)
            err = np.sqrt(max(c2, 1.0) / (w * p.s_fam ** 2).sum())
            rows.append(dict(ladder=lid, dof=int(lad.loc[lid, "dof"]),
                             block=lad.loc[lid, "block"], est=e, n_terms=len(p),
                             n_triplets=len(g), gain=gain, gain_err=err, chi2_dof=c2))
    return pd.DataFrame(rows), pd.DataFrame(pts)


def ladder_page(pdf, lg, lp):
    lads = sorted(lp.ladder.unique())
    fig, axs = plt.subplots(2, 3, figsize=(11, 8.5))
    for ax, lid in zip(axs.flat, lads):
        for e in CORNER:
            p = lp[(lp.ladder == lid) & (lp.est == e)]
            sig = np.abs(p.s_fam) > LADDER_SNR * p.e_fam
            ax.errorbar(p.s_fam[sig], p.s_cwfs[sig], p.e_cwfs[sig], xerr=p.e_fam[sig], fmt="o",
                        color=COLOR[e], ms=3, lw=0.6, label=LABEL[e])
            ax.plot(p.s_fam[~sig], p.s_cwfs[~sig], ".", color=COLOR[e], alpha=0.25, ms=2)
        lim = np.nanpercentile(np.abs(lp[lp.ladder == lid][["s_fam", "s_cwfs"]]), 99.5) * 1.1
        ax.plot([-lim, lim], [-lim, lim], "k-", lw=0.6)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        r = lg[lg.ladder == lid].set_index("est")
        t = "\n".join(f"{LABEL[e]}: gain {r.gain[e]:.2f} ± {r.gain_err[e]:.2f}"
                      for e in CORNER if e in r.index)
        blk = r.block.iloc[0] if len(r) else ""
        ax.set_title(f"{lid} {blk}\n{t}", fontsize=7)
        ax.set_xlabel("FAM slope at corner [µm per DOF unit]", fontsize=7)
        ax.set_ylabel("CWFS slope [µm per DOF unit]", fontsize=7)
        ax.tick_params(labelsize=6)
    axs.flat[0].legend(fontsize=6)
    for ax in axs.flat[len(lads):]:
        ax.axis("off")
    fig.suptitle("S-matrix ladders: CWFS slope against FAM-at-corner slope per (corner, j), "
                 "OCS; solid points enter the gain", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    caption(fig, f"Gain: weighted fit through the origin over the terms whose FAM slope is above "
                 f"{LADDER_SNR:.0f} times its error; error scaled by sqrt(chi2/dof) when that is "
                 "above 1.")
    pdf.savefig(fig)
    plt.close(fig)


def cov_common():
    """CCS cf, d2 and d2_fam samples on the T614 triplets and trios both share."""
    d = {}
    for e, v in COV.items():
        z = cc.load("corner_zk", v)
        z = z[z.frame == "CCS"]
        cw = z.pivot_table(index=KEY, columns=["corner", "j"], values="cwfs_um")
        fm = z.pivot_table(index=KEY, columns=["corner", "j"], values="fam_um")[cw.columns]
        mid = z.groupby(KEY).trio_mid.first()
        order = z.groupby(KEY).order.first().sort_values()
        k = list(order.index)
        trios = {(k[i - 1], k[i], k[i + 1]) for i in range(1, len(k) - 1) if mid.loc[k[i]]}
        d[e] = (cw, fm, trios)
    idx = d["d13"][0].index.intersection(d["ai"][0].index).sort_values()
    trios = sorted(t for t in d["d13"][2] & d["ai"][2] if all(q in idx for q in t))
    labels = list(d["d13"][0].columns)
    X = {m: {} for m in ("cf", "d2", "d2_fam")}
    for e, (cw, fm, _) in d.items():
        cw, fm = cw.loc[idx, labels], fm.loc[idx, labels]
        for m in X:
            X[m][e] = samples(cw, fm, trios, m)
    return X, labels, idx, trios


def sigma_page(pdf, S, labels, js):
    fig, axs = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, m in zip(axs, ["cf", "d2", "d2_fam"]):
        for e in COV:
            sd = np.sqrt(np.diag(S[m][e]))
            for a in RAFTS:
                y = [sd[labels.index((a, j))] for j in js]
                ax.plot(np.arange(len(js)) + (0.15 if e == "ai" else -0.15), y, MARK[a],
                        color=COLOR[e], ms=3.5, label=LABEL[e] if a == "R00" else None)
        r = np.sqrt(np.diag(S[m]["ai"]) / np.diag(S[m]["d13"]))
        med = [np.median([r[labels.index((a, j))] for a in RAFTS]) for j in js]
        ax2 = ax.twinx()
        ax2.plot(range(len(js)), med, "-", color="k", lw=1)
        ax2.axhline(1, color="k", lw=0.4, ls=":")
        ax2.set_ylim(0, 3)
        ax2.set_ylabel("AIDonut / Danish 1.3\n(black line, dimensionless)", fontsize=7)
        ax.set_yscale("log")
        ax.set_ylabel(f"√var, {m} [µm]")
    axs[0].legend(fontsize=8, loc="lower left")
    jticks(axs[2], js)
    fig.suptitle("Per-triplet noise √var per corner and j, OGK on the common samples, CCS",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    caption(fig, "d2_fam is the same FAM for both, sampled on the same trios: its ratio "
                 "is 1 by construction and checks that the two sample sets match.")
    pdf.savefig(fig)
    plt.close(fig)


def corr_page(pdf, S, labels):
    order = sorted(range(len(labels)), key=lambda i: (labels[i][1], labels[i][0]))
    fig, axs = plt.subplots(2, 3, figsize=(11, 8))
    for r, m in enumerate(["d2", "cf"]):
        mats = [corr(S[m]["d13"]), corr(S[m]["ai"])]
        mats.append(mats[1] - mats[0])
        for ax, M, t in zip(axs[r], mats, [LABEL["d13"], LABEL["ai"], "AIDonut − Danish 1.3"]):
            im = ax.imshow(M[np.ix_(order, order)], vmin=-1, vmax=1, cmap="RdBu_r")
            ax.set_title(f"{m}: {t}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.colorbar(im, ax=axs, shrink=0.6, label="correlation (dimensionless)")
    fig.suptitle("OGK correlation, CCS; terms ordered by j, then corner (blocks of 4 corners)",
                 fontsize=11)
    pdf.savefig(fig)
    plt.close(fig)


def structure_page(pdf, S, X, labels, js):
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.8))
    for m, ls in [("d2", "-o"), ("cf", "--s")]:
        for e in COV:
            frac = []
            for j in js:
                ii = [labels.index((a, j)) for a in RAFTS]
                c = S[m][e][np.ix_(ii, ii)]
                frac.append((c.sum() - np.trace(c)) / 3 / np.trace(c))
            axs[0].plot(range(len(js)), frac, ls, color=COLOR[e], ms=3, label=f"{LABEL[e]}, {m}")
    jticks(axs[0], js)
    axs[0].tick_params(axis="x", labelsize=6, labelrotation=90)
    axs[0].set_ylabel("common-to-corners fraction of variance (power)")
    axs[0].legend(fontsize=7)
    for e in COV:
        axs[1].semilogy(np.sort(np.linalg.eigvalsh(corr(S["d2"][e])))[::-1], color=COLOR[e],
                        label=LABEL[e])
    axs[1].set_xlabel("rank")
    axs[1].set_ylabel("eigenvalue of the d2 correlation")
    axs[1].legend(fontsize=7)
    # generalized eigenvalues: AIDonut noise variance over Danish noise variance along each
    # direction; the reference is two random halves of the Danish samples.
    for m, c in [("d2", "k"), ("cf", "C1")]:
        L = np.linalg.cholesky(S[m]["d13"])
        Li = np.linalg.inv(L)
        g = np.sort(np.linalg.eigvalsh(Li @ S[m]["ai"] @ Li.T))[::-1]
        axs[2].semilogy(g, "-", color=c, label=f"{m}: AIDonut / Danish 1.3")
        rng = np.random.default_rng(0)
        x = X[m]["d13"]
        h = rng.permutation(len(x))
        A, B = ogk_cov(x[h[::2]], OGK_ITER), ogk_cov(x[h[1::2]], OGK_ITER)
        La = np.linalg.inv(np.linalg.cholesky(A))
        axs[2].semilogy(np.sort(np.linalg.eigvalsh(La @ B @ La.T))[::-1], ":", color=c,
                        label=f"{m}: Danish half / half (null)")
    axs[2].axhline(1, color="k", lw=0.4)
    axs[2].set_xlabel("rank")
    axs[2].set_ylabel("generalized eigenvalue (variance ratio)")
    axs[2].legend(fontsize=7)
    axs[2].set_title("noise ratio direction by direction; null = two random\nhalves of the "
                     "Danish samples (about 380 each, so wider than the full-sample ratio)",
                     fontsize=8)
    fig.suptitle("Noise structure, CCS", fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    out = {}
    for m in ("d2", "cf"):
        Li = np.linalg.inv(np.linalg.cholesky(S[m]["d13"]))
        g = np.linalg.eigvalsh(Li @ S[m]["ai"] @ Li.T)
        out[m] = (float(np.min(g)), float(np.median(g)), float(np.max(g)),
                  int((g < 1).sum()), len(g))
    return out


def cross_page(pdf, X, S):
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, m in zip(axs, ["d2", "cf"]):
        p = X[m]["d13"].shape[1]
        ref = chi2.median(p)
        M = np.zeros((2, 2))
        for i, a in enumerate(COV):
            y = X[m][a] / np.sqrt(np.diag(S[m][a]))
            for k, b in enumerate(COV):
                q = np.einsum("ij,jk,ik->i", y, np.linalg.inv(corr(S[m][b])), y)
                M[i, k] = np.median(q) / ref
        out[m] = M
        ax.imshow(M, cmap="viridis", vmin=0.8, vmax=2.2)
        for i in range(2):
            for k in range(2):
                ax.text(k, i, f"{M[i, k]:.2f}", ha="center", va="center", color="w", fontsize=12)
        ax.set_xticks(range(2))
        ax.set_xticklabels([LABEL[e] for e in COV], fontsize=8)
        ax.set_yticks(range(2))
        ax.set_yticklabels([LABEL[e] for e in COV], fontsize=8)
        ax.set_xlabel("correlation used")
        ax.set_ylabel("samples, scaled by their own √var")
        ax.set_title(f"{m}: median chi2/p over the chi2 median, p = {p}", fontsize=10)
    fig.suptitle("Cross-whitening: does one estimator's noise shape describe the other's?",
                 fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return out


def fam_k1_page(pdf, js):
    fig, ax = plt.subplots(figsize=(11, 5))
    res = {}
    for e in COV:
        fl, F = oc.matrix(COV[e], "fam", "d2", "CCS")
        cl, C = oc.matrix(COV[e], "cwfs", "d2", "CCS")
        r = [np.sqrt(F[fl.index((1, j)), fl.index((1, j))]
                     / np.mean([C[cl.index((a, j)), cl.index((a, j))] for a in RAFTS]))
             for j in js]
        res[e] = float(np.median(r))
        ax.plot(range(len(js)), r, "-o", color=COLOR[e], ms=4,
                label=f"{LABEL[e]}: median {res[e]:.2f}")
    ax.axhline(1, color="k", lw=0.6)
    jticks(ax, js)
    ax.set_ylabel("√(FAM DZ(1, j) var / CWFS per-corner mean var)\n(dimensionless)")
    ax.set_title("FAM k=1 noise against the CWFS per-corner noise, product OGK, d2 CCS",
                 fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return res


def main():
    run = study_run("aos/cwfs_covariance", "compare_ai_d13")
    data, prog, cols = recovery_data()
    js = sorted({j for _, j in cols})
    xn = x_noise_var(cols)
    t614 = (prog == "BLOCK-T614_triplets").to_numpy()
    allm = np.ones(len(prog), bool)
    s_t = slopes(data, t614, cols, xn)
    s_a = slopes(data, allm, cols, xn)
    lg, lp = ladder_fits(data, cols)

    X, labels, idx, trios = cov_common()
    S = {m: {e: ogk_cov(X[m][e], OGK_ITER) for e in COV} for m in X}

    nights = sorted({d for d, _ in prog.index})
    with PdfPages(run.path / "compare_ai_d13.pdf") as pdf:
        text_page(pdf, "AIDonut against Danish 1.3, both dense", [
            "Two in-focus corner wavefront sensor (CWFS) estimators on the same FAM triplets: "
            "Danish 1.3 blitz unpaired (cwfs_tables d13-blitz_unpaired) and AIDonut paired, model "
            "aidonut_binned_v2_20261007 (d13-ai_donut_t614). Both fit the dense Noll set 4-19, "
            "22-26, and both are compared with the same Danish 1.3 dense FAM (danish_1_3 build "
            "20261028b) interpolated to each corner (wfs_corner_compare). A corner is a raft; "
            "for Danish 1.3 it is the mean of the SW0 and SW1 halves.",
            f"Recovery uses every triplet complete in both: {len(prog)} on {len(nights)} nights, "
            f"{int(t614.sum())} of them BLOCK-T614 at fixed Trim; the rest are the T720/T724 "
            "bounces, the T710 runs and five S-matrix ladders, which widen the range of the "
            "wavefront. Covariance uses the BLOCK-T614 triplets of cwfs_covariance that both "
            f"share: {len(idx)} triplets and {len(trios)} second-difference trios.",
            "Recovery. Per (corner, j), the Huber slope of the CWFS Zernike on the FAM at the "
            "corner. Noise in the FAM pulls the slope below the true gain by the reliability "
            "1 − σ²(FAM noise)/var(FAM). σ²(FAM noise) is the per-triplet d2_fam variance; it "
            "includes the turbulence of the FAM exposures, which the in-focus exposure does not "
            "see. Both estimators share the same FAM values, so the slope ratio AIDonut / "
            "Danish 1.3 is free of this bias; the gain slope / reliability is the absolute "
            "estimate.",
            "Ladders. For each S-matrix ladder, the slope against the Trim of the stepped DOF "
            "of the CWFS and of the FAM at the corner, per (corner, j); the gain is the "
            "weighted fit through the origin of CWFS slope on FAM slope.",
            f"Covariance. OGK ({OGK_ITER} passes) of the cf (CWFS − FAM, median removed), d2 "
            "(second difference of the CWFS over √6) and d2_fam samples, CCS, on the common "
            "samples, so both are estimated from identical triplets.",
        ])
        slope_page(pdf, s_t, js, "BLOCK-T614 triplets")
        slope_page(pdf, s_a, js, "All common triplets")
        gain_page(pdf, {"T614": s_t, "all triplets": s_a}, js)
        ladder_page(pdf, lg, lp)
        sigma_page(pdf, S, labels, js)
        corr_page(pdf, S, labels)
        gev = structure_page(pdf, S, X, labels, js)
        xw = cross_page(pdf, X, S)
        k1 = fam_k1_page(pdf, js)

    def med_ratio(t):
        w = t.pivot_table(index=["raft", "j"], columns="est", values="slope")
        return (w.ai / w.d13).groupby(level="j").median()

    rt, ra = med_ratio(s_t), med_ratio(s_a)
    ga = s_a.groupby(["est", "j"]).gain.median()
    sd = {m: np.median(np.sqrt(np.diag(S[m]["ai"]) / np.diag(S[m]["d13"]))) for m in S}
    lw = lg.pivot_table(index="ladder", columns="est", values="gain")
    summary = [
        f"Data: {len(prog)} triplets in both ({int(t614.sum())} BLOCK-T614), {len(nights)} "
        f"nights; covariance on {len(idx)} T614 triplets, {len(trios)} trios; 4 corners × "
        f"{len(js)} Noll terms.",
        "Slope ratio AIDonut / Danish 1.3, CWFS on FAM, median over corners (dimensionless), "
        "all triplets: " + ", ".join(f"Z{j} {ra[j]:.2f}" for j in js) + ".",
        f"Same, T614 only: median over j {rt.median():.2f} (range {rt.min():.2f}-{rt.max():.2f}); "
        f"all triplets: median {ra.median():.2f} (range {ra.min():.2f}-{ra.max():.2f}).",
        "Gain corrected for FAM noise, all triplets, median over corners and then over j: "
        f"Danish 1.3 {ga['d13'].median():.2f}, AIDonut {ga['ai'].median():.2f} (dimensionless).",
        "Ladder gains (CWFS slope on FAM slope, dimensionless): " + "; ".join(
            f"{lid} DOF {int(lg[lg.ladder == lid].dof.iloc[0])}: Danish 1.3 {lw.loc[lid, 'd13']:.2f},"
            f" AIDonut {lw.loc[lid, 'ai']:.2f}" for lid in lw.index) + ".",
        f"Noise √var AIDonut / Danish 1.3, median over (corner, j): cf {sd['cf']:.2f}, d2 "
        f"{sd['d2']:.2f}, d2_fam {sd['d2_fam']:.2f} (dimensionless; d2_fam is the same FAM).",
        f"Direction by direction (generalized eigenvalues, variance ratio AIDonut / Danish 1.3, "
        f"d2): min {gev['d2'][0]:.2f}, median {gev['d2'][1]:.2f}, max {gev['d2'][2]:.2f}; "
        f"{gev['d2'][3]} of {gev['d2'][4]} directions below 1.",
        "Cross-whitening, median chi2/p over the chi2 median (rows samples, columns "
        f"correlation): d2 Danish {xw['d2'][0, 0]:.2f}/{xw['d2'][0, 1]:.2f}, AIDonut "
        f"{xw['d2'][1, 0]:.2f}/{xw['d2'][1, 1]:.2f}; cf Danish {xw['cf'][0, 0]:.2f}/"
        f"{xw['cf'][0, 1]:.2f}, AIDonut {xw['cf'][1, 0]:.2f}/{xw['cf'][1, 1]:.2f}.",
        "FAM k=1 against CWFS per-corner noise, √ratio median over j: "
        f"Danish 1.3 {k1['d13']:.2f}, AIDonut {k1['ai']:.2f} (dimensionless).",
    ]
    (run.path / "summary.txt").write_text("\n".join(summary) + "\n")
    s_t.assign(set="T614").pipe(lambda a: pd.concat([a, s_a.assign(set="all")])).to_parquet(
        run.path / "recovery_slopes.parquet")
    lg.to_parquet(run.path / "ladder_gains.parquet")
    _insert_summary(run.path / "compare_ai_d13.pdf", summary)
    print("\n".join(summary))
    print("wrote", run.path)


def _insert_summary(path, summary):
    import fitz
    buf = BytesIO()
    with PdfPages(buf) as p:
        text_page(p, "Summary: AIDonut against Danish 1.3, dense", summary)
    doc = fitz.open(path)
    doc.insert_pdf(fitz.open(stream=buf.getvalue(), filetype="pdf"), start_at=0)
    doc.save(str(path) + ".tmp")
    doc.close()
    os.replace(str(path) + ".tmp", path)


if __name__ == "__main__":
    main()
