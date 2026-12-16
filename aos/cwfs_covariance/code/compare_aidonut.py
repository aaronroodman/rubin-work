"""AIDonut against Danish in-focus CWFS on the common BLOCK-T614 triplets: offsets from the
FAM at each corner, their stability, and the noise covariance.

Estimators: Danish 1.3 unpaired (`d13-T614`), AIDonut paired (`d13ai-T614`), both against
the danish_1_3 FAM, and Danish 1.2 paired (`d12-T614`) against the danish_1_2 FAM. All
three are dense, Noll 4-19 and 22-26. Zernikes in µm of wavefront.

Writes ``compare_aidonut.pdf`` into the run directory.

Usage::

    python aos/cwfs_covariance/code/compare_aidonut.py
"""

import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.covariance import ogk_cov  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import catalog  # noqa: E402
from rubinwork.products import cwfs_covariance as cc  # noqa: E402
from rubinwork.products import ogk_covariance as oc  # noqa: E402

EST = {"d13": "d13-T614", "d13ai": "d13ai-T614", "d12": "d12-T614"}
LABEL = {"d13": "Danish 1.3 unpaired", "d13ai": "AIDonut paired", "d12": "Danish 1.2 paired"}
COLOR = {"d13": "C0", "d13ai": "C3", "d12": "C2"}
FAM_OF = {"d13": "danish_1_3", "d13ai": "danish_1_3", "d12": "danish_1_2"}
RAFTS = ["R00", "R04", "R40", "R44"]
MARK = dict(zip(RAFTS, "o^sD"))
OGK_ITER = 5
KEY = ["day_obs", "seq_num"]


def text_page(pdf, title, paragraphs):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.94, title, fontsize=16, weight="bold", va="top")
    y = 0.87
    for p in paragraphs:
        lines = textwrap.wrap(p, 105)
        fig.text(0.06, y, "\n".join(lines), fontsize=10.5, va="top", family="sans-serif")
        y -= 0.026 * len(lines) + 0.02
    pdf.savefig(fig)
    plt.close(fig)


def load_corner(est, frame):
    """Wide CWFS and FAM corner values, index (day_obs, seq_num), columns (corner, j)."""
    z = cc.load("corner_zk", EST[est])
    z = z[z.frame == frame]
    cw = z.pivot_table(index=KEY, columns=["corner", "j"], values="cwfs_um")
    fm = z.pivot_table(index=KEY, columns=["corner", "j"], values="fam_um")
    mid = z.groupby(KEY).trio_mid.first()
    order = z.groupby(KEY).order.first()
    return cw, fm[cw.columns], mid, order


def common(frame):
    """Per estimator, CWFS and FAM on the triplets all three share; and the shared trios."""
    d = {e: load_corner(e, frame) for e in EST}
    idx = None
    for cw, _, _, _ in d.values():
        idx = cw.index if idx is None else idx.intersection(cw.index)
    idx = idx.sort_values()
    trios = None
    for cw, _, mid, order in d.values():
        o = order.sort_values()
        keys = list(o.index)
        t = {(keys[i - 1], keys[i], keys[i + 1]) for i in range(1, len(keys) - 1)
             if mid.loc[keys[i]]}
        trios = t if trios is None else trios & t
    trios = sorted(t for t in trios if all(k in idx for k in t))
    out = {e: (cw.loc[idx], fm.loc[idx]) for e, (cw, fm, _, _) in d.items()}
    return out, idx, trios


def samples(cw, fm, trios, method):
    if method == "cf":
        x = (cw - fm).to_numpy()
    else:
        a = cw if method == "d2" else fm
        x = np.array([a.loc[t[2]].to_numpy() - 2 * a.loc[t[1]].to_numpy()
                      + a.loc[t[0]].to_numpy() for t in trios]) / np.sqrt(6)
    return x - np.median(x, axis=0)


def corr(C):
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def jticks(ax, js):
    ax.set_xticks(range(len(js)))
    ax.set_xticklabels([f"Z{j}" for j in js], fontsize=7)


def offset_page(pdf, data, frame, labels, js):
    fig, axs = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
    rows = []
    for e, (cw, fm) in data.items():
        dlt = cw - fm
        med, err = dlt.median(), 1.2533 * dlt.apply(nmad) / np.sqrt(len(dlt))
        for a in RAFTS:
            m = np.array([med[(a, j)] for j in js])
            s = np.array([err[(a, j)] for j in js])
            sc = np.array([nmad(dlt[(a, j)]) for j in js])
            x = np.arange(len(js)) + 0.22 * (list(EST).index(e) - 1)
            axs[0].errorbar(x, m, s, fmt=MARK[a], color=COLOR[e], ms=3.5, lw=0.8,
                            label=f"{LABEL[e]}" if a == "R00" else None)
            axs[1].plot(x, sc, MARK[a], color=COLOR[e], ms=3.5)
            rows += [dict(est=e, frame=frame, corner=a, j=j, offset_um=mi, err_um=si,
                          nmad_um=ci) for j, mi, si, ci in zip(js, m, s, sc)]
    axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_ylabel("median(CWFS − FAM) [µm]")
    axs[0].legend(fontsize=8, title="markers: R00 o, R04 ^, R40 s, R44 D", title_fontsize=8)
    axs[1].set_ylabel("nMAD(CWFS − FAM) [µm]")
    axs[1].set_yscale("log")
    jticks(axs[1], js)
    fig.suptitle(f"Offset CWFS − FAM at each corner, per Noll j, {frame}; "
                 f"error = 1.25 nMAD/√n, n = {len(cw)} triplets", fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return pd.DataFrame(rows)


def direct_page(pdf, data, frame, js):
    fig, axs = plt.subplots(2, 1, figsize=(11, 8.5), sharex=True)
    base = data["d13"][0]
    for k, e in enumerate(["d13ai", "d12"]):
        d = data[e][0] - base
        for a in RAFTS:
            x = np.arange(len(js)) + 0.2 * (k - 0.5)
            axs[0].plot(x, [d[(a, j)].median() for j in js], MARK[a], color=COLOR[e], ms=4,
                        label=f"{LABEL[e]} − {LABEL['d13']}" if a == "R00" else None)
            axs[1].plot(x, [nmad(d[(a, j)]) for j in js], MARK[a], color=COLOR[e], ms=4)
    axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_ylabel("median CWFS difference [µm]")
    axs[0].legend(fontsize=8)
    axs[1].set_ylabel("nMAD CWFS difference [µm]")
    axs[1].set_yscale("log")
    jticks(axs[1], js)
    fig.suptitle(f"CWFS estimator differences on the same in-focus visits, {frame}, "
                 f"n = {len(base)} triplets", fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def night_pages(pdf, data, js):
    nights = sorted({d for d, _ in data["d13"][0].index})
    rows = []
    for e, (cw, fm) in data.items():
        dlt = (cw - fm).groupby(level="day_obs").median()
        for (a, j), s in dlt.items():
            rows += [dict(est=e, corner=a, j=j, day_obs=n, offset_um=v) for n, v in s.items()]
    t = pd.DataFrame(rows)
    for jj in (js[:12], js[12:]):
        fig, axs = plt.subplots(3, 4, figsize=(11, 8.5), sharex=True)
        for ax, j in zip(axs.flat, jj):
            for e in EST:
                for a in RAFTS:
                    s = t[(t.est == e) & (t.corner == a) & (t.j == j)].set_index("day_obs")
                    ax.plot([nights.index(n) for n in s.index], s.offset_um, "-" + MARK[a],
                            color=COLOR[e], ms=2.5, lw=0.6)
            ax.set_title(f"Z{j}", fontsize=9)
            ax.tick_params(labelsize=7)
        for ax in axs.flat[len(jj):]:
            ax.axis("off")
        for ax in axs[-1]:
            ax.set_xlabel("night (ordinal)", fontsize=8)
        for ax in axs[:, 0]:
            ax.set_ylabel("night median CWFS − FAM [µm]", fontsize=7)
        h = [plt.Line2D([], [], color=COLOR[e], label=LABEL[e]) for e in EST]
        fig.legend(handles=h, loc="lower right", fontsize=8)
        fig.suptitle(f"Night median offset CWFS − FAM, OCS, per corner (markers as before); "
                     f"{len(nights)} nights {nights[0]}-{nights[-1]}", fontsize=11)
        fig.tight_layout(rect=(0, 0.03, 1, 0.96))
        pdf.savefig(fig)
        plt.close(fig)
    s = (t.groupby(["est", "corner", "j"]).offset_um.agg(nmad).rename("night_nmad_um")
         .reset_index())
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for e in EST:
        for a in RAFTS:
            q = s[(s.est == e) & (s.corner == a)].set_index("j").reindex(js)
            ax.plot(np.arange(len(js)) + 0.22 * (list(EST).index(e) - 1), q.night_nmad_um,
                    MARK[a], color=COLOR[e], ms=4, label=LABEL[e] if a == "R00" else None)
    ax.set_yscale("log")
    jticks(ax, js)
    ax.set_ylabel("nMAD over nights of the night median offset [µm]")
    ax.legend(fontsize=8)
    ax.set_title("Night-to-night stability of the CWFS − FAM offset, OCS", fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return s


def context_page(pdf, data, var, xlab, bins, js=(5, 6, 7, 8)):
    fig, axs = plt.subplots(3, len(js), figsize=(11, 8.5), sharex=True, sharey="col")
    for r, e in enumerate(EST):
        cw, fm = data[e]
        x = var.reindex(cw.index).to_numpy()
        b = np.digitize(x, bins)
        for c, j in enumerate(js):
            ax = axs[r, c]
            for a in RAFTS:
                y = (cw[(a, j)] - fm[(a, j)]).to_numpy()
                med = [np.median(y[b == i]) if (b == i).sum() >= 10 else np.nan
                       for i in range(1, len(bins))]
                ax.plot(0.5 * (bins[1:] + bins[:-1]), med, "-" + MARK[a], ms=3, lw=0.8,
                        label=a)
            ax.set_title(f"{LABEL[e]}, Z{j}", fontsize=8)
            ax.tick_params(labelsize=7)
            if r == 2:
                ax.set_xlabel(xlab, fontsize=8)
            if c == 0:
                ax.set_ylabel("median CWFS − FAM [µm]", fontsize=7)
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"Offset CWFS − FAM, OCS, against {xlab} (bins with ≥ 10 triplets)",
                 fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def cov_pages(pdf, S, labels, js):
    """S[method][est] = OGK covariance on the common samples, CCS."""
    fig, axs = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, m in zip(axs[:2], ["cf", "d2"]):
        for e in EST:
            sd = np.sqrt(np.diag(S[m][e]))
            for a in RAFTS:
                y = [sd[labels.index((a, j))] for j in js]
                ax.plot(np.arange(len(js)) + 0.22 * (list(EST).index(e) - 1), y, MARK[a],
                        color=COLOR[e], ms=3.5, label=LABEL[e] if a == "R00" else None)
        ax.set_yscale("log")
        ax.set_ylabel(f"√var, {m} [µm]")
    axs[0].legend(fontsize=8)
    for e in ["d13ai", "d12"]:
        for m, ls in [("cf", "o"), ("d2", "s")]:
            r = np.sqrt(np.diag(S[m][e]) / np.diag(S[m]["d13"]))
            med = [np.median([r[labels.index((a, j))] for a in RAFTS]) for j in js]
            axs[2].plot(range(len(js)), med, "-" + ls, color=COLOR[e], ms=4,
                        label=f"{LABEL[e]} / {LABEL['d13']}, {m}")
    axs[2].axhline(1, color="k", lw=0.6)
    axs[2].set_ylabel("√var ratio, median over corners\n(dimensionless)")
    axs[2].legend(fontsize=7, ncol=2)
    jticks(axs[2], js)
    fig.suptitle("Per-triplet noise √var per corner and j: OGK on the common samples, CCS",
                 fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    order = sorted(range(len(labels)), key=lambda i: (labels[i][1], labels[i][0]))
    fig, axs = plt.subplots(2, 2, figsize=(11, 9.5))
    for ax, e in zip(axs.flat, EST):
        im = ax.imshow(corr(S["d2"][e])[np.ix_(order, order)], vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_title(f"{LABEL[e]}", fontsize=10)
    d = corr(S["d2"]["d13ai"]) - corr(S["d2"]["d13"])
    axs[1, 1].imshow(d[np.ix_(order, order)], vmin=-1, vmax=1, cmap="RdBu_r")
    axs[1, 1].set_title("AIDonut − Danish 1.3 correlation", fontsize=10)
    for ax in axs.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axs, shrink=0.6, label="correlation (dimensionless)")
    fig.suptitle("OGK correlation of the d2 CWFS samples, CCS; terms ordered j then corner "
                 "(blocks of 4 corners)", fontsize=11)
    pdf.savefig(fig)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(11, 5.5))
    for e in EST:
        frac = []
        for j in js:
            ii = [labels.index((a, j)) for a in RAFTS]
            c = S["d2"][e][np.ix_(ii, ii)]
            frac.append((c.sum() - np.trace(c)) / (len(ii) - 1) / np.trace(c))
        axs[0].plot(range(len(js)), frac, "-o", color=COLOR[e], ms=4, label=LABEL[e])
        ev = np.sort(np.linalg.eigvalsh(corr(S["d2"][e])))[::-1]
        axs[1].semilogy(ev, color=COLOR[e], label=LABEL[e])
    jticks(axs[0], js)
    axs[0].set_ylabel("common-to-corners fraction of variance (power)")
    axs[0].set_title("mean cross-corner covariance / mean variance, d2 CCS", fontsize=10)
    axs[0].legend(fontsize=8)
    axs[1].set_xlabel("eigenvalue rank")
    axs[1].set_ylabel("eigenvalue of the correlation (dimensionless)")
    axs[1].set_title("OGK correlation spectrum, d2 CCS", fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def cross_whiten(pdf, X, S):
    """Median chi2/p of each estimator's samples under every estimator's correlation."""
    out = {}
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, m in zip(axs, ["cf", "d2"]):
        p = X[m]["d13"].shape[1]
        ref = chi2.median(p)
        M = np.zeros((3, 3))
        for i, a in enumerate(EST):
            y = X[m][a] / np.sqrt(np.diag(S[m][a]))
            for k, b in enumerate(EST):
                q = np.einsum("ij,jk,ik->i", y, np.linalg.inv(corr(S[m][b])), y)
                M[i, k] = np.median(q) / ref
        out[m] = M
        im = ax.imshow(M, cmap="viridis", vmin=0.8, vmax=max(2.0, M.max()))
        for i in range(3):
            for k in range(3):
                ax.text(k, i, f"{M[i, k]:.2f}", ha="center", va="center", color="w",
                        fontsize=11)
        ax.set_xticks(range(3))
        ax.set_xticklabels([LABEL[e] for e in EST], fontsize=8)
        ax.set_yticks(range(3))
        ax.set_yticklabels([LABEL[e] for e in EST], fontsize=8)
        ax.set_xlabel("correlation used")
        ax.set_ylabel("samples (scaled by their own √var)")
        ax.set_title(f"{m}: median chi2/p over the chi2 median, p = {p}", fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Cross-whitening: does one estimator's noise shape describe another's?",
                 fontsize=12)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return out


def mean_vs_median_page(pdf, d13ai_cw, fm, js):
    """AIDonut corner value: ts_wep mean of the used pairs against the median, OCS cf."""
    d = catalog.load("cwfs_tables", "d13-ai_donut_t614", file="donuts.parquet")
    d["corner"] = d.detector.astype(str).str[:3]
    cols = [c for c in d.columns if str(c).startswith("zk_avg_OCS")]
    if cols == ["zk_avg_OCS"]:
        avg = np.stack(d.zk_avg_OCS.to_numpy())
    else:
        avg = d[sorted(cols, key=lambda c: int(c.rsplit("_", 1)[1]))].to_numpy()
    noll = list(fm.columns.get_level_values(1).unique())
    g = pd.DataFrame(avg, columns=noll)
    g["day_obs"], g["seq_num"], g["corner"] = d.day_obs.to_numpy(), d.fam_seq_num.to_numpy(), d.corner.to_numpy()
    w = g.groupby(KEY + ["corner"]).first().unstack("corner")
    w = w.swaplevel(axis=1)
    w = w.reindex(index=d13ai_cw.index, columns=d13ai_cw.columns)
    ok = w.notna().all(axis=1)
    x_med = (d13ai_cw - fm)[ok].to_numpy()
    x_avg = (w - fm)[ok].to_numpy()
    s_med = np.sqrt(np.diag(ogk_cov(x_med - np.median(x_med, 0), OGK_ITER)))
    s_avg = np.sqrt(np.diag(ogk_cov(x_avg - np.median(x_avg, 0), OGK_ITER)))
    labels = list(d13ai_cw.columns)
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    r = s_avg / s_med
    for a in RAFTS:
        ii = [labels.index((a, j)) for j in js]
        axs[0].plot(range(len(js)), r[ii], MARK[a], ms=4, label=a)
        axs[1].plot(range(len(js)), [np.median((w - d13ai_cw)[ok][(a, j)]) for j in js],
                    MARK[a], ms=4)
    axs[0].axhline(1, color="k", lw=0.6)
    axs[0].set_ylabel("√var(mean) / √var(median)\n(dimensionless), cf OCS")
    axs[0].legend(fontsize=8)
    axs[1].axhline(0, color="k", lw=0.6)
    axs[1].set_ylabel("median(mean − median) [µm]")
    jticks(axs[1], js)
    fig.suptitle(f"AIDonut corner value: ts_wep mean of the used pairs against the median "
                 f"of the pairs; n = {ok.sum()} triplets", fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return float(np.median(r)), float(np.percentile(r, 10)), float(np.percentile(r, 90))


def fam_k1_page(pdf, js):
    """CWFS per-corner mean variance against the FAM k=1 variance, product OGK, d2 CCS."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    res = {}
    for e in EST:
        fl, F = oc.matrix(EST[e], "fam", "d2", "CCS")
        cl, C = oc.matrix(EST[e], "cwfs", "d2", "CCS")
        f = {j: F[fl.index((1, j)), fl.index((1, j))] for j in js if (1, j) in fl}
        c = {j: np.mean([C[cl.index((a, j)), cl.index((a, j))] for a in RAFTS]) for j in js}
        r = [np.sqrt(f[j] / c[j]) if j in f else np.nan for j in js]
        res[e] = np.nanmedian(r)
        ax.plot(range(len(js)), r, "-o", color=COLOR[e], ms=4,
                label=f"{LABEL[e]}: median {res[e]:.2f}")
    ax.axhline(1, color="k", lw=0.6)
    jticks(ax, js)
    ax.set_ylabel("√(FAM k=1 var / CWFS per-corner mean var)\n(dimensionless)")
    ax.set_title("FAM DZ(1, j) noise against the CWFS per-corner noise, product OGK, d2 CCS "
                 "(all triplets of each build)", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    return res


def main():
    run = study_run("aos/cwfs_covariance", "compare_aidonut")
    data = {}
    X = {m: {} for m in ["cf", "d2"]}
    S = {m: {} for m in ["cf", "d2"]}
    for frame in ["OCS", "CCS"]:
        data[frame], idx, trios = common(frame)
    labels = list(data["CCS"]["d13"][0].columns)
    js = sorted({j for _, j in labels})
    for m in ["cf", "d2"]:
        for e in EST:
            cw, fm = data["CCS"][e]
            X[m][e] = samples(cw, fm, trios, m)
            S[m][e] = ogk_cov(X[m][e], OGK_ITER)
    nights = sorted({d for d, _ in idx})
    vis = pd.read_parquet(catalog.path("fam_tables", "danish_1_3") / "visits.parquet")
    vis = vis.set_index(KEY)
    rot = vis.rotator_angle
    blur = vis.median_blur_arcsec

    sd = {m: {e: np.sqrt(np.diag(S[m][e])) for e in EST} for m in S}
    rat = {m: {e: np.median(sd[m][e] / sd[m]["d13"]) for e in ["d13ai", "d12"]} for m in S}

    with PdfPages(run.path / "compare_aidonut.pdf") as pdf:
        summary_at = pdf.get_pagecount()
        text_page(pdf, "What this compares", [
            "Three in-focus corner wavefront sensor (CWFS) estimators on the same BLOCK-T614 "
            "FAM triplets: Danish 1.3 blitz unpaired (cwfs_covariance d13-T614), AIDonut "
            "paired, model aidonut_binned_v2_20261007 (d13ai-T614), both against the Danish "
            "1.3 dense FAM (danish_1_3), and Danish 1.2 paired refitWcs (d12-T614) against the "
            "Danish 1.2 FAM. All fit the dense Noll set 4-19, 22-26.",
            f"Common triplets: {len(idx)} on {len(nights)} nights {nights[0]}-{nights[-1]}; "
            f"common second-difference trios: {len(trios)}. A corner is a raft (R00, R04, "
            "R40, R44); for Danish 1.3 it is the mean of the SW0 and SW1 halves, for the "
            "paired estimators the median of the intra/extra pairs.",
            "Offset: CWFS minus the FAM wavefront interpolated to the corner "
            "(wfs_corner_compare), per triplet, corner and j. cf is that difference with its "
            "median removed; d2 is the second difference of three consecutive triplets over "
            "√6, which removes any fixed offset and linear drift. The noise covariance is "
            f"OGK ({OGK_ITER} passes) on these common samples, so the three are compared on "
            "identical data. The FAM k=1 page uses the product matrices (ogk_covariance) "
            "on all triplets.",
            "Caveat: AIDonut and Danish 1.2 pair an intra (SW1) and an extra (SW0) donut; "
            "Danish 1.3 fits each half alone. aos/blitz_vs_danish12 found that unpairing "
            "alone shifts Z7 by +0.139 µm and Z6 by −0.112 µm (mean offsets, µm of "
            "wavefront), so AIDonut − Danish 1.3 mixes pairing with the estimator; AIDonut − "
            "Danish 1.2 does not.",
        ])
        t_off = pd.concat([offset_page(pdf, data[f], f, labels, js) for f in ["OCS", "CCS"]])
        direct_page(pdf, data["OCS"], "OCS", js)
        t_night = night_pages(pdf, data["OCS"], js)
        context_page(pdf, data["OCS"], rot, "rotator angle [deg]",
                     np.array([-75, -45, -22.5, -7.5, 7.5, 22.5, 45, 75.0]))
        context_page(pdf, data["OCS"], blur, "FAM median donut blur [arcsec]",
                     np.nanpercentile(blur.reindex(idx), np.linspace(0, 100, 7)))
        cov_pages(pdf, S, labels, js)
        xw = cross_whiten(pdf, X, S)
        mvm = mean_vs_median_page(pdf, data["OCS"]["d13ai"][0], data["OCS"]["d13ai"][1], js)
        k1 = fam_k1_page(pdf, js)

        o = t_off[t_off.frame == "OCS"].pivot_table(index=["corner", "j"], columns="est",
                                                    values="offset_um")
        dai = (o.d13ai - o.d13).abs()
        d12 = (o.d13ai - o.d12).abs()
        stab = t_night.groupby("est").night_nmad_um.median()
        top = dai.sort_values(ascending=False).head(4)
        summary = [
            f"Data: {len(idx)} common T614 triplets, {len(nights)} nights, "
            f"{len(trios)} d2 trios; 4 corners × {len(js)} Noll terms = {len(labels)} terms.",
            "Offsets (OCS, median CWFS − FAM): |AIDonut − Danish 1.3| median "
            f"{dai.median():.3f} µm, largest " + ", ".join(
                f"{a} Z{j} {v:.3f}" for (a, j), v in top.items())
            + f" µm; |AIDonut − Danish 1.2| median {d12.median():.3f} µm.",
            "Offset stability: nMAD over nights of the night median offset, median over "
            "(corner, j): " + ", ".join(f"{LABEL[e]} {stab[e]:.4f}" for e in EST) + " µm.",
            "Noise √var, median over (corner, j) of the ratio to Danish 1.3: AIDonut "
            f"{rat['cf']['d13ai']:.2f} (cf), {rat['d2']['d13ai']:.2f} (d2); Danish 1.2 "
            f"{rat['cf']['d12']:.2f} (cf), {rat['d2']['d12']:.2f} (d2) (dimensionless).",
            "Cross-whitening, d2, median chi2/p over the chi2 median (rows samples, columns "
            "correlation; diagonal = own): " + "; ".join(
                f"{LABEL[a]}: " + ", ".join(f"{xw['d2'][i, k]:.2f}" for k in range(3))
                for i, a in enumerate(EST)) + ".",
            f"AIDonut corner value, mean of the used pairs over their median, √var ratio cf "
            f"OCS: median {mvm[0]:.3f}, 10-90% {mvm[1]:.3f}-{mvm[2]:.3f} (dimensionless).",
            "FAM k=1 against CWFS per-corner noise, √ratio median over j: " + ", ".join(
                f"{LABEL[e]} {k1[e]:.2f}" for e in EST) + " (dimensionless).",
        ]
    run.path.joinpath("summary.txt").write_text("\n".join(summary) + "\n")
    t_off.to_parquet(run.path / "offsets.parquet")
    t_night.to_parquet(run.path / "night_stability.parquet")
    _insert_summary(run.path / "compare_aidonut.pdf", summary, summary_at)
    print("\n".join(summary))
    print("wrote", run.path)


def _insert_summary(path, summary, at):
    import os
    from io import BytesIO

    import fitz
    buf = BytesIO()
    with PdfPages(buf) as p:
        text_page(p, "Summary: AIDonut and Danish in-focus CWFS on BLOCK-T614", summary)
    src = fitz.open(stream=buf.getvalue(), filetype="pdf")
    doc = fitz.open(path)
    doc.insert_pdf(src, start_at=at)
    doc.save(str(path) + ".tmp")
    doc.close()
    os.replace(str(path) + ".tmp", path)


if __name__ == "__main__":
    main()
