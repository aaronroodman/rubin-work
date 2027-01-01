"""Plan 3g Q1 and Q2: image quality carried by corner mode 8, and whether mode 8 is real.

Mode 8 of the 10-DOF hexapod corner recovery (``fitted_smatrix sparse_with22``,
`rubinwork.aos_state.corner_recovery_basis`) is the M2 dz / Cam dz pair at fixed focus. Its
amplitude A8 is quoted as the M2 dz [µm] it carries; for any hexapod DOF vector x,
a = Vᵀ (x / w) in the normalized corner basis and A8 = a_8 × (w V_8)[M2 dz].

Q1. FWHM per unit of mode 8: its full-field DZ wavefront (S[k, j, :10] x8, field k 1-30,
pupil Noll 4-28, OCS) on the `rubinwork.aos_fwhm.fp_grid` focal-plane grid (to 1.75 deg),
through ts_wep ``convertZernikesToPsfWidth`` and summed in quadrature over Zernikes
[arcsec]; the median and 95th percentile over the grid, and the median over the four
corner points. FWHM scales linearly with |A8|. Mode 1 (focus) at the same DOF norm for
comparison. Then A8 as it occurs: FAM 50/34 states (301 visits), the 10/10 + pointing
per-visit need (``visit_pairs_lut v23post-cells-10_10pt-az``), the commanded Trim and the
hexapod LUT (value_added ``dof0..9``, ``lut_dof0..9``) of those science visits, and the
deviation recovered from each science visit's corners alone (cwfs_science
``d14-sparse_ext20261219``, corner = mean of SW0 and SW1 of zk_OCS - Batoid intrinsic).

Q2. (a) FAM triplets: A8 recovered from the in-focus corners alone against A8 of the
full-field 50/34 FAM state. (b) Science visits: Huber fits of the PSF FWHM field terms
(value_added ``psf_field``: the radial FWHM change from the field centre to 300 mm, from
``pf_nb_fwhm_z4`` on the notebook's mm / 1.9 normalization; ``pf_fwhm_95_05``; ``pf_fwhm_p50``)
on A8 of the corner deviation, elevation as a control, over all visits and within night;
Pearson r and Spearman rho.

Run: python aos/astro_state/code/mode8_iq.py
"""
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import pearsonr, spearmanr

from rubinwork import aos_fwhm, aos_state, joint_state as JS
from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products import catalog, value_added, visit_pairs_lut as vpl
from rubinwork.products.fitted_smatrix import reader as fsm
from rubinwork.smatrix.field_fit import field_basis

sys.path.insert(0, str(Path(__file__).parent))
import fam_corner_astig as FC  # noqa: E402
import fam_frame as FF  # noqa: E402

LUT = "v23post-cells-10_10pt-az"
CWFS = "d14-sparse_ext20261219"
DAY_OBS = (20260420, 20261219)
NOLL = list(range(4, 29))
HEX = ["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry", "Cam dz", "Cam dx", "Cam dy", "Cam rx", "Cam ry"]
SIDE = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]


def basis():
    se = fsm.state_estimator(*FF.FSM, dof_set="hexapod_10", n_modes=10)
    b = aos_state.corner_recovery_basis(se)
    A, w, V = JS.corner_model(b)
    return A, w, V, b["s"]


def amplitude(x, w, V, mode=8):
    """Mode amplitude of hexapod DOF vectors x (n, 10), as the M2 dz it carries [µm]."""
    a = (np.atleast_2d(x) / w) @ V
    return a[:, mode - 1] * (w * V[:, mode - 1])[0]


def fwhm_per_unit(S, x, conv):
    """FWHM [arcsec] of hexapod DOF vector x on the focal grid and at the corners."""
    dW = np.einsum("kjd,d->kj", S[1:31, :, :10], x)          # (30, 29)
    grid = aos_fwhm.fp_grid()
    out = {}
    for name, pts in (("grid", grid), ("corners", FC.miw_corner.corner_field_points())):
        z = field_basis(30, pts[:, 0], pts[:, 1]) @ dW[:, NOLL]
        out[name] = aos_fwhm.zj_to_fwhm(z, NOLL, conv)
    return out, dW


def huber_line(y, X):
    m = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    r = sm.RLM(y[m], sm.add_constant(X[m]), M=sm.robust.norms.HuberT()).fit()
    return r.params, r.bse, int(m.sum())


def corner_dev_science():
    p = catalog.path("cwfs_science", CWFS)
    cols = ["visit", "day_obs", "detector", "n_donuts"] + [f"zk_OCS_median_z{j}" for j in SIDE] \
        + [f"zk_intrinsic_OCS_median_z{j}" for j in SIDE]
    t = pq.read_table(p / "ccd_visits.parquet", columns=cols).to_pandas()
    t = t[(t.day_obs >= DAY_OBS[0]) & (t.day_obs <= DAY_OBS[1]) & (t.n_donuts >= 3)]
    for j in SIDE:
        t[f"z{j}"] = t[f"zk_OCS_median_z{j}"] - t[f"zk_intrinsic_OCS_median_z{j}"]
    t["raft"] = t.detector.str[:3]
    c = t.groupby(["visit", "raft"])[[f"z{j}" for j in SIDE]].mean().unstack("raft")
    Z = np.column_stack([c[(f"z{j}", r)].to_numpy() for r in FC.RAFTS for j in SIDE])
    ok = np.all(np.isfinite(Z), axis=1)
    return c.index.to_numpy()[ok], Z[ok]


def main():
    run = study_run("aos/astro_state", "mode8_iq")
    from lsst.ts.wep.utils import convertZernikesToPsfWidth as conv
    A, w, V, s = basis()
    S = fsm.load(*FF.FSM)[0]
    x8 = w * V[:, 7]
    x8 = x8 / x8[0]                                   # 1 µm of M2 dz
    x1 = w * V[:, 0]
    x1 = x1 / np.linalg.norm(x1[[0, 5]]) * np.linalg.norm(x8[[0, 5]])
    f8, dW8 = fwhm_per_unit(S, x8, conv)
    f1, _ = fwhm_per_unit(S, x1, conv)
    per100 = {k: 100 * v for k, v in f8.items()}
    L = [f"Mode 8 DOF vector per 1 µm of M2 dz: " + ", ".join(f"{n} {v:+.3f}" for n, v in zip(HEX, x8) if abs(v) > 1e-3)
         + " [µm, deg]",
         f"corner singular values [µm per normalized unit]: mode 1 {s[0]:.3f}, mode 8 {s[7]:.3f}",
         "",
         "Q1. FWHM contribution per 100 µm of mode 8 (M2 dz) [arcsec]: "
         f"focal-plane median {np.median(per100['grid']):.4f}, 95th pct {np.percentile(per100['grid'], 95):.4f}, "
         f"max {per100['grid'].max():.4f}; corners median {np.median(per100['corners']):.4f}",
         f"    mode 1 (focus) at the same M2 dz/Cam dz norm: focal-plane median {100 * np.median(f1['grid']):.4f}, "
         f"corners {100 * np.median(f1['corners']):.4f} arcsec"]
    # Largest DZ terms of mode 8
    flat = [(abs(dW8[k, j]), k + 1, j) for k in range(30) for j in NOLL]
    top = sorted(flat, reverse=True)[:6]
    L.append("    largest DZ terms of mode 8 per 100 µm [µm]: "
             + ", ".join(f"(k{k}, Z{j}) {100 * dW8[k - 1, j]:+.4f}" for _, k, j in top))

    # Amplitudes as they occur
    st = FC.load_states()
    a_fam = amplitude(st[[f"dof_{n}" for n in FC.NAMES[:10]]].to_numpy(float), w, V)
    pairs = vpl.load_table("pairs", LUT)
    need = pd.concat([pairs[["visit_id_1"] + [f"need_dof{k}_1" for k in range(10)]]
                      .set_axis(["visit_id"] + list(range(10)), axis=1),
                      pairs[["visit_id_2"] + [f"need_dof{k}_2" for k in range(10)]]
                      .set_axis(["visit_id"] + list(range(10)), axis=1)]).drop_duplicates("visit_id")
    a_need = amplitude(need[list(range(10))].to_numpy(float), w, V)
    va = value_added.visits(day_obs_range=DAY_OBS,
                            columns=["visit_id", "day_obs"] + [f"dof{k}" for k in range(10)]
                            + [f"lut_dof{k}" for k in range(10)] + ["pf_nb_fwhm_z4", "pf_fwhm_95_05", "pf_fwhm_p50"])
    va = value_added.join_consdb(va, groups=("meta",))
    va = va[va.visit_id.isin(need.visit_id) & (va.img_type == "science")]
    a_trim = amplitude(va[[f"dof{k}" for k in range(10)]].to_numpy(float), w, V)
    lut = va[[f"lut_dof{k}" for k in range(10)]].to_numpy(float)
    lut_ok = np.all(np.isfinite(lut), axis=1) & (np.abs(lut).sum(1) > 0)
    a_lut = amplitude(lut[lut_ok], w, V)
    vis, Z = corner_dev_science()
    Mwf = w[:, None] * V @ np.linalg.pinv(A @ (w[:, None] * V))
    a_dev = amplitude(Z @ Mwf.T, w, V)
    dev = pd.DataFrame({"visit_id": vis, "a8": a_dev}).merge(
        va[["visit_id", "day_obs", "altitude_deg", "pf_nb_fwhm_z4", "pf_fwhm_95_05", "pf_fwhm_p50"]], on="visit_id")
    # radial FWHM change, field centre to 300 mm (about 1.67 deg), from the notebook Z4 on mm / 1.9
    dev["rad"] = dev.pf_nb_fwhm_z4 * 2 * np.sqrt(3) * (300 / 1.9) ** 2
    dev["alt"] = pd.to_numeric(dev.altitude_deg, errors="coerce")
    night = {"10/10+pt need": None, "Trim": va.day_obs.to_numpy(), "LUT": va.day_obs.to_numpy()[lut_ok],
             "corner deviation (science)": dev.day_obs.to_numpy()}
    amps = {"FAM 50/34 state": a_fam, "10/10+pt need": a_need, "Trim": a_trim, "LUT": a_lut,
            "corner deviation (science)": dev.a8.to_numpy()}
    med_iq = np.nanmedian(dev.pf_fwhm_p50)
    u = np.median(per100["grid"]) / 100            # arcsec per µm, focal-plane median
    L += ["", f"A8 as it occurs [µm of M2 dz]; FWHM at a given |A8| = {u * 100:.4f} arcsec per 100 µm (focal-plane "
          f"median), added in quadrature to the {med_iq:.2f} arcsec median delivered FWHM (pf_fwhm_p50).",
          "    Trim and LUT are absolute hexapod positions with an arbitrary zero: only their spread means anything."]
    for k, a in amps.items():
        ok = np.isfinite(a)
        a = a[ok]
        nm = nmad(a)
        wn = ""
        if night.get(k) is not None:
            nn = night[k][ok] if len(night[k]) == len(ok) else night[k]
            wn_v = nmad(a - pd.Series(a).groupby(nn).transform("median").to_numpy())
            wn = f", within-night nMAD {wn_v:.1f}"
        L.append(f"    {k:28s} median {np.median(a):+7.1f}, nMAD {nm:6.1f}{wn}, n {len(a)}; FWHM at 1 nMAD "
                 f"{u * nm:.3f} arcsec, adding {np.hypot(med_iq, u * nm) - med_iq:.4f} arcsec to {med_iq:.2f}")
    L.append(f"    the dz trade of the 10/10 + pointing LUT (about 200 µm of M2 dz): {u * 200:.3f} arcsec, adding "
             f"{np.hypot(med_iq, u * 200) - med_iq:.4f} arcsec")

    # Q2a: corners alone against the full-field FAM state
    p = catalog.path("cwfs_tables", "d14s-fam_infocus")
    d = pd.read_parquet(p / "donuts.parquet", columns=["detector", "day_obs", "fam_seq_num", "zk_OCS", "zk_intrinsic_OCS"])
    noll = list(pd.read_parquet(p / "visits.parquet", columns=["nollIndices"]).nollIndices.iloc[0])
    dv = np.stack(d.zk_OCS.to_numpy()) - np.stack(d.zk_intrinsic_OCS.to_numpy())
    d = d[["detector", "day_obs", "fam_seq_num"]].copy()
    d["raft"] = d.detector.str[:3]
    for i, j in enumerate(noll):
        d[f"z{j}"] = dv[:, i]
    half = d.groupby(["day_obs", "fam_seq_num", "detector", "raft"])[[f"z{j}" for j in SIDE]].median().reset_index()
    cor = half.groupby(["day_obs", "fam_seq_num", "raft"])[[f"z{j}" for j in SIDE]].mean()
    keys = list(zip(st.day_obs.astype(int), st.seq_num.astype(int)))
    Zf = np.array([[cor[f"z{j}"].get((k[0], k[1], r), np.nan) for r in FC.RAFTS for j in SIDE] for k in keys])
    okf = np.all(np.isfinite(Zf), axis=1)
    a_fc = amplitude(Zf[okf] @ Mwf.T, w, V)
    pr, sr = pearsonr(a_fc, a_fam[okf])[0], spearmanr(a_fc, a_fam[okf])[0]
    pg, eg, ng = huber_line(a_fc, a_fam[okf][:, None])
    L += ["", f"Q2a. FAM triplets: A8 from the in-focus corners alone against A8 of the full-field 50/34 state: "
          f"Huber slope {pg[1]:+.2f} ± {eg[1]:.2f} (dimensionless), intercept {pg[0]:+.0f} ± {eg[0]:.0f} µm, "
          f"Pearson r {pr:+.2f}, Spearman rho {sr:+.2f}, n {ng}"]
    # Q2b: science-visit PSF field terms against A8
    L.append("Q2b. Science visits, Huber fits on A8 per 100 µm with elevation as a control, all visits and "
             "within night (both sides less the night median). Mode 8's own FWHM is field-uniform, so it predicts "
             "no radial term:")
    for col, lab in (("rad", "radial FWHM change, centre to 300 mm"), ("pf_fwhm_95_05", "FWHM p95 - p05"),
                     ("pf_fwhm_p50", "FWHM median")):
        for how in ("all", "within night"):
            dd = dev if how == "all" else dev.assign(**{c: dev[c] - dev.groupby("day_obs")[c].transform("median")
                                                        for c in (col, "a8", "alt")})
            y = dd[col].to_numpy(float)
            pp, ee, nn = huber_line(y, np.column_stack([dd.a8 / 100, dd.alt]))
            m = np.isfinite(y) & np.isfinite(dd.a8.to_numpy())
            L.append(f"    {lab:38s} {how:12s} slope {pp[1]:+.4f} ± {ee[1]:.4f} arcsec per 100 µm; Pearson r "
                     f"{pearsonr(y[m], dd.a8[m])[0]:+.3f}, Spearman rho {spearmanr(y[m], dd.a8[m])[0]:+.3f}, n {nn}")
    z11 = Z[:, [r * len(SIDE) + SIDE.index(11) for r in range(4)]].mean(1)
    L.append(f"    A8 of the corner deviation against the corner-mean Z11 deviation: Pearson r "
             f"{pearsonr(a_dev, z11)[0]:+.3f} (n {len(z11)}); mode 8 makes {100 * dW8[0, 11]:+.4f} µm of "
             "field-constant Z11 per 100 µm")
    text = "\n".join(L)
    print(text)
    (run.path / "mode8_iq.txt").write_text(text + "\n")

    with PdfPages(run.path / "mode8_iq.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.97, "Plan 3g Q1-Q2: image quality carried by corner mode 8 (M2 dz / Cam dz pair)",
                 fontsize=13, va="top")
        fig.text(0.04, 0.93, textwrap.dedent(__doc__.split("Run:")[0]), fontsize=7, va="top", family="monospace")
        fig.text(0.04, 0.52, "\n".join(textwrap.fill(l, 160, subsequent_indent="      ") for l in L),
                 fontsize=6.3, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(11, 8.5))
        amp = np.linspace(0, 1000, 51)
        for lab, f, ls in (("mode 8", f8, "-"), ("mode 1 (focus), same dz norm", f1, "--")):
            axs[0].plot(amp, amp * np.median(f["grid"]), ls, label=f"{lab}: focal-plane median")
            axs[0].plot(amp, amp * np.percentile(f["grid"], 95), ls, label=f"{lab}: focal-plane 95th pct")
            axs[0].plot(amp, amp * np.median(f["corners"]), ls, label=f"{lab}: corners")
        axs[0].set_xlabel("amplitude, as M2 dz [µm]")
        axs[0].set_ylabel("PSF FWHM contribution [arcsec]")
        axs[0].set_title("FWHM contribution against mode amplitude")
        axs[0].legend(fontsize=7)
        lim = np.nanpercentile(np.abs(np.concatenate([a[np.isfinite(a)] for a in amps.values()])), 99.5)
        bins = np.linspace(-lim, lim, 61)
        for k, a in amps.items():
            axs[1].hist(a[np.isfinite(a)], bins=bins, density=True, histtype="step", label=k)
        axs[1].set_xlabel("mode 8 amplitude A8, as M2 dz [µm]")
        axs[1].set_ylabel("density [per µm]")
        axs[1].set_title("Mode 8 amplitude as it occurs")
        axs[1].legend(fontsize=7)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(1, 2, figsize=(11, 8.5))
        axs[0].scatter(a_fam[okf], a_fc, s=8)
        lo, hi = np.percentile(np.concatenate([a_fam[okf], a_fc]), [0.5, 99.5])
        axs[0].plot([lo, hi], [lo, hi], color="0.5", lw=0.8)
        axs[0].set_xlim(lo, hi)
        axs[0].set_ylim(lo, hi)
        axs[0].set_aspect("equal")
        axs[0].set_xlabel("A8, full-field FAM 50/34 state [µm of M2 dz]")
        axs[0].set_ylabel("A8, in-focus corners alone [µm of M2 dz]")
        axs[0].set_title("Mode 8 from the corners against the full field, FAM triplets")
        m = np.isfinite(dev.rad)
        ylo, yhi = np.nanpercentile(dev.rad, [1, 99])
        xlo, xhi = np.nanpercentile(dev.a8, [1, 99])
        hb = axs[1].hexbin(dev.a8[m], dev.rad[m], gridsize=60, extent=(xlo, xhi, ylo, yhi), bins="log")
        fig.colorbar(hb, ax=axs[1], label="visits [count, log]")
        axs[1].set_xlabel("A8, science-visit corner deviation [µm of M2 dz]")
        axs[1].set_ylabel("PSF FWHM change, field centre to 300 mm [arcsec]")
        axs[1].set_title("PSF FWHM radial term against mode 8, science visits")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", run.path / "mode8_iq.pdf")


if __name__ == "__main__":
    main()
