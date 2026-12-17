"""Image-quality cost of the v23 LUT error on the first science visit after each slew.

Between consecutive science visits the closed loop carries visit 1's correction to visit
2, and the hexapods follow the v23 LUT. The LUT's error over the slew lands on visit 2:
δDOF = ΔLUT(El₂, Rot₂) − ΔLUT(El₁, Rot₁) for the 10 hexapod DOF, ΔLUT from
``visit_pairs_lut``. ΔAOS FWHM is the AOS FWHM of δDOF (`rubinwork.dof_fwhm`, arcsec).
The delivered-FWHM cost uses visit 2's measured PSF FWHM, which already includes it:
FWHM − sqrt(FWHM² − ΔAOS²).

Run from the repo root: ``python aos/slew_iq/code/slew_iq.py``; writes ``slews.parquet``,
``summary.csv``, ``validation.csv`` and ``slew_iq.pdf`` into a ``slew_iq`` run.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from rubinwork.bounce import legs  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import repo_root  # noqa: E402
from rubinwork.dof_fwhm import DofFwhm  # noqa: E402
from rubinwork.products import value_added  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402
from rubinwork.products.bounce_aba import reader as bounce_aba  # noqa: E402
from rubinwork.products.fitted_smatrix import reader as fsm_reader  # noqa: E402
from rubinwork.thermal_focus import lib as tf_lib  # noqa: E402

DLUT = ("v23post-cells-extrap140", "20261217")
# Visit pairs with the DOF correction required at both visits, 10 hexapod DOF / 8 modes.
MEASURE = "v23post-wf10_8"
FWHM_CONFIG = "d14s-batoid-22_12"  # bounce_aba variant whose DZ setup the score uses
EPOCHS = {"v23pre": (20251209, 20260418), "v23post": (20260420, 20261114)}
EPOCH_COLOR = {"v23pre": "#1B9E77", "v23post": "#D62728"}
DROP_NIGHTS = set(tf_lib.LUT_EPOCH_OFFSET_NIGHTS) | {20251214, 20251216, 20260419}
MAX_GAP_MIN = 10.0           # largest start-to-start time of consecutive visits [min]
PIXEL_ARCSEC = 0.2           # LSSTCam pixel scale [arcsec]
SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))
N_DRAWS = 100                # ΔLUT coefficient draws from the fit covariance
HEX_AXIS = {0: ("m2", "z"), 1: ("m2", "x"), 2: ("m2", "y"), 3: ("m2", "u"), 4: ("m2", "v"),
            5: ("camera", "z"), 6: ("camera", "x"), 7: ("camera", "y"), 8: ("camera", "u"),
            9: ("camera", "v")}


def fwhm_metric():
    cfg = legs.resolve_config(*bounce_aba.mi_keys(FWHM_CONFIG),
                              analysis_config=repo_root() / "aos" / "analysis_config.yaml")
    return DofFwhm(cfg["pupil_j_range"], cfg["focal_k_range"], cfg["ofc_normalization_yaml"],
                   fsm_reader.ofc_config_dir(*bounce_aba.fitted_smatrix(FWHM_CONFIG)))


def term_tables(co):
    """Per DOF: the (i, j) terms without the constant and their coefficients."""
    out = {}
    for d, (h, a) in HEX_AXIS.items():
        t = co[(co.hexapod == h) & (co.axis == a) & (co.i + co.j > 0)]
        out[d] = (list(zip(t.i, t.j)), t.coeff.to_numpy(float))
    return out


def delta_change(terms, e1, t1, e2, t2):
    """ΔLUT(e2, t2) − ΔLUT(e1, t1) per DOF, shape (n, 10) [µm, deg]."""
    out = np.zeros((len(e1), 10))
    for d, (tt, c) in terms.items():
        if not tt:
            continue
        X = np.stack([e2 ** i * t2 ** j - e1 ** i * t1 ** j for i, j in tt], -1)
        out[:, d] = X @ c
    return out


def draw_terms(co, cov, rng):
    """One draw of every DOF's coefficients from the fit covariance."""
    out = {}
    for d, (h, a) in HEX_AXIS.items():
        t = co[(co.hexapod == h) & (co.axis == a) & (co.i + co.j > 0)]
        tt = list(zip(t.i, t.j))
        cv = cov[(cov.hexapod == h) & (cov.axis == a)]
        idx = {x: k for k, x in enumerate(tt)}
        C = np.zeros((len(tt), len(tt)))
        for r in cv.itertuples():
            ka, kb = idx.get((r.i_a, r.j_a)), idx.get((r.i_b, r.j_b))
            if ka is not None and kb is not None:
                C[ka, kb] = r.cov
        # Draw in the fit's scaled basis (El/90)^i (RotAng/90)^j, where the covariance is
        # well conditioned; in native units its eigenvalues span ~30 decades.
        sc = np.array([90.0 ** (i + j) for i, j in tt])
        w, V = np.linalg.eigh(C * np.outer(sc, sc))
        z = V @ (np.sqrt(np.clip(w, 0, None)) * rng.standard_normal(len(tt)))
        out[d] = (tt, t.coeff.to_numpy(float) + z / sc)
    return out


def consecutive_visits():
    """Consecutive science visits within a night, v23 epochs, with visit 2's PSF FWHM."""
    lo = min(a for a, _ in EPOCHS.values())
    hi = max(b for _, b in EPOCHS.values())
    vis = value_added.visits(day_obs_range=(lo, hi), columns=["visit_id", "day_obs", "seq_num"])
    vis = value_added.join_consdb(vis, groups=("meta", "iq"))
    cols = ["obs_start_mjd", "altitude_deg", "rotator_angle_deg"]
    sci = vis[vis["img_type"] == "science"].dropna(subset=cols).copy()
    for c in cols + ["psf_sigma_median"]:
        sci[c] = pd.to_numeric(sci[c], errors="coerce").astype(float)
    sci = sci[~sci.day_obs.isin(DROP_NIGHTS)].sort_values(["day_obs", "obs_start_mjd"])
    sci["epoch"] = ""
    for name, (a, b) in EPOCHS.items():
        sci.loc[sci.day_obs.between(a, b), "epoch"] = name
    sci = sci[sci.epoch != ""]
    g = sci.groupby("day_obs")
    s = pd.DataFrame({
        "day_obs": sci.day_obs, "epoch": sci.epoch,
        "visit_id_1": g.visit_id.shift(1), "visit_id_2": sci.visit_id,
        "el_1_deg": g.altitude_deg.shift(1), "el_2_deg": sci.altitude_deg,
        "rot_1_deg": g.rotator_angle_deg.shift(1), "rot_2_deg": sci.rotator_angle_deg,
        "gap_min": (sci.obs_start_mjd - g.obs_start_mjd.shift(1)) * 1440.0,
        "fwhm_2_arcsec": sci.psf_sigma_median * SIGMA_TO_FWHM * PIXEL_ARCSEC})
    s = s.dropna(subset=["visit_id_1"]).reset_index(drop=True)
    s["d_el_deg"] = s.el_2_deg - s.el_1_deg
    s["d_rot_deg"] = s.rot_2_deg - s.rot_1_deg
    s["d_angle_deg"] = np.hypot(s.d_el_deg, s.d_rot_deg)
    return s


def pct(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else np.nan


def text_page(pdf, title, lines, mono=None):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.95, title, fontsize=16, weight="bold", va="top")
    fig.text(0.05, 0.89, "\n\n".join(lines), fontsize=10.5, va="top", wrap=True)
    if mono is not None:
        fig.text(0.05, 0.40, mono, fontsize=8, va="top", family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


CHECK_NOTE = (
    "Measured: the change, between the two visits of a pair, in the DOF correction required "
    "(the corner-sensor deviation recovered into DOF plus the Trim, against the v23 LUT; "
    "10 hexapod DOF / 8 modes). It holds the LUT error over the move, everything else that "
    "changed, and measurement noise (the floor near 0.09 arcsec). Predicted: δDOF from the "
    "ΔLUT, the LUT error alone. Measured − predicted: what is left after taking δDOF out "
    "pair by pair. If the prediction is right, sqrt(measured² − residual²) (dashed) equals "
    "it.")


def check_panel(ax, v, title):
    x = 0.5 * (v.d_angle_lo + v.d_angle_hi)
    ax.plot(x, v.median_fwhm_meas, "o-", color="#2A6FDB",
            label="measured change in DOF correction required")
    ax.plot(x, v.median_fwhm_resid, "s-", color="#7B3FA0", label="measured − predicted δDOF")
    ax.plot(x, v.median_fwhm_pred, "^-", color="#D62728", label="predicted δDOF (ΔLUT)")
    ax.plot(x, v.explained_quadrature, "k--", lw=1,
            label="sqrt(measured² − residual²) of the medians")
    ax.set_xlabel("Δangle = sqrt(ΔEl² + ΔRot²) (deg)")
    ax.set_ylabel("median AOS FWHM (arcsec)")
    ax.set_title(title, fontsize=10.5)
    ax.grid(color="0.92")
    ax.legend(fontsize=7.5, frameon=False)


def heat_panel(fig, ax, t, xmax, ymax, title):
    h = ax.hist2d(t.d_angle_deg, t.d_aos_fwhm, bins=[np.linspace(0, xmax, 90),
                                                     np.linspace(0, ymax, 70)],
                  norm=LogNorm(), cmap="viridis")
    mid, q = binned(t.d_angle_deg.to_numpy(), t.d_aos_fwhm.to_numpy(),
                    np.linspace(0, xmax, 40))
    ax.plot(mid, q[50], "w-", lw=1.6, label="median")
    ax.plot(mid, q[90], "w--", lw=1.2, label="90th percentile")
    ax.set_xlabel("Δangle = sqrt(ΔEl² + ΔRot²) (deg)")
    ax.set_ylabel("ΔAOS FWHM (arcsec)")
    ax.set_title(title, fontsize=10.5)
    ax.legend(fontsize=8, frameon=False, labelcolor="w")
    fig.colorbar(h[3], ax=ax).set_label("slews per cell")


def binned(x, y, edges, qs=(50, 90)):
    mid, out = 0.5 * (edges[1:] + edges[:-1]), {q: [] for q in qs}
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x < b) & np.isfinite(y)
        for q in qs:
            out[q].append(np.percentile(y[m], q) if m.sum() >= 20 else np.nan)
    return mid, {q: np.array(v) for q, v in out.items()}


def main():
    run = study_run("aos/slew_iq", "slew_iq")
    F = fwhm_metric()
    co = vpl.load_table("delta_coeffs", *DLUT)
    cov = vpl.load_table("delta_cov", *DLUT)
    terms = term_tables(co)

    s = consecutive_visits()
    a = (s.el_1_deg.to_numpy(), s.rot_1_deg.to_numpy(), s.el_2_deg.to_numpy(),
         s.rot_2_deg.to_numpy())
    dd = delta_change(terms, *a)
    for k in range(10):
        s[f"d_dof{k}"] = dd[:, k]
    s["d_aos_fwhm"] = F.fwhm(dd)
    cam, m2 = dd.copy(), dd.copy()
    cam[:, :5], m2[:, 5:] = 0.0, 0.0
    s["d_aos_fwhm_camera"] = F.fwhm(cam)
    s["d_aos_fwhm_m2"] = F.fwhm(m2)
    f2, d = s.fwhm_2_arcsec.to_numpy(), s.d_aos_fwhm.to_numpy()
    s["fwhm_cost_arcsec"] = np.where(f2 > d, f2 - np.sqrt(np.clip(f2 ** 2 - d ** 2, 0, None)),
                                     np.nan)
    s["short_gap"] = s.gap_min < MAX_GAP_MIN
    s.to_parquet(run.path / "slews.parquet", index=False)

    # ΔLUT uncertainty: the median and 90th percentile over the short-gap slews per draw.
    rng = np.random.default_rng(1)
    sg = s[s.short_gap]
    ag = tuple(sg[c].to_numpy() for c in ("el_1_deg", "rot_1_deg", "el_2_deg", "rot_2_deg"))
    draws = {e: [] for e in EPOCHS}
    for _ in range(N_DRAWS):
        f = F.fwhm(delta_change(draw_terms(co, cov, rng), *ag))
        for e in EPOCHS:
            m = (sg.epoch == e).to_numpy()
            draws[e].append((np.median(f[m]), np.percentile(f[m], 90)))
    rows = []
    for e in EPOCHS:
        for label, t in (("gap < 10 min", s[s.short_gap & (s.epoch == e)]),
                         ("all consecutive", s[s.epoch == e])):
            dr = np.array(draws[e]) if label == "gap < 10 min" else None
            rows.append({
                "epoch": e, "slews": label, "n": len(t),
                "median_d_aos_fwhm": pct(t.d_aos_fwhm, 50),
                "median_err": float(dr[:, 0].std()) if dr is not None else np.nan,
                "p90_d_aos_fwhm": pct(t.d_aos_fwhm, 90),
                "p90_err": float(dr[:, 1].std()) if dr is not None else np.nan,
                "p99_d_aos_fwhm": pct(t.d_aos_fwhm, 99),
                "frac_gt_0p05": float((t.d_aos_fwhm > 0.05).mean()),
                "frac_gt_0p1": float((t.d_aos_fwhm > 0.1).mean()),
                "frac_gt_0p2": float((t.d_aos_fwhm > 0.2).mean()),
                "median_camera": pct(t.d_aos_fwhm_camera, 50),
                "median_m2": pct(t.d_aos_fwhm_m2, 50),
                "median_fwhm_2": pct(t.fwhm_2_arcsec, 50),
                "median_cost": pct(t.fwhm_cost_arcsec, 50),
                "p90_cost": pct(t.fwhm_cost_arcsec, 90),
                "median_d_angle": pct(t.d_angle_deg, 50)})
    summ = pd.DataFrame(rows)
    summ.to_csv(run.path / "summary.csv", index=False, float_format="%.4g")

    # Check against data: the measured change in DOF correction required (10/8) over the
    # visit pairs (need_dof in the product tables), with and
    # without the predicted δDOF taken out.
    p = vpl.load_table("pairs", MEASURE)
    e1, t1 = p.el_1_deg.to_numpy(), p.rot_1_deg.to_numpy()
    e2, t2 = e1 + p.d_el_deg.to_numpy(), t1 + p.d_rot_deg.to_numpy()
    pred = delta_change(terms, e1, t1, e2, t2)
    meas = np.column_stack([p[f"d_need_dof{k}"].to_numpy(float) for k in range(10)])
    ok = np.isfinite(meas).all(axis=1)
    p = p[ok].assign(d_angle_deg=np.hypot(p.d_el_deg, p.d_rot_deg)[ok],
                     fwhm_meas=F.fwhm(meas[ok]), fwhm_resid=F.fwhm(meas[ok] - pred[ok]),
                     fwhm_pred=F.fwhm(pred[ok]))
    vrows = []
    for kind in ("elevation", "rotator", "all"):
        q = p if kind == "all" else p[p.kind == kind]
        edges = np.array([0, 2.5, 5, 7.5, 10, 15, 20, 30, 45, 90.0])
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (q.d_angle_deg >= lo) & (q.d_angle_deg < hi)
            if m.sum() < 50:
                continue
            r = q[m]
            vrows.append({"kind": kind, "d_angle_lo": lo, "d_angle_hi": hi, "n": int(m.sum()),
                          "median_fwhm_meas": r.fwhm_meas.median(),
                          "median_fwhm_resid": r.fwhm_resid.median(),
                          "median_fwhm_pred": r.fwhm_pred.median()})
    val = pd.DataFrame(vrows)
    val["explained_quadrature"] = np.sqrt(np.clip(val.median_fwhm_meas ** 2
                                                  - val.median_fwhm_resid ** 2, 0, None))
    val.to_csv(run.path / "validation.csv", index=False, float_format="%.4g")

    pd.set_option("display.width", 220)
    with PdfPages(run.path / "slew_iq.pdf") as pdf:
        text_page(pdf, "Image-quality cost of the LUT error after each slew", [
            "Question: what image-quality cost does the v23 LUT error put on the first "
            "science visit after a slew?",
            "Consecutive science visits within a night, v23pre (20251209-20260418) and v23post "
            "(20260420-20261114), LUT-offset nights dropped. The loop carries visit 1's "
            "correction to visit 2 and the hexapods follow the v23 LUT, so the LUT's error "
            "over the slew lands on visit 2: δDOF = ΔLUT(El₂, Rot₂) − ΔLUT(El₁, Rot₁), 10 "
            f"hexapod DOF, ΔLUT = visit_pairs_lut {DLUT[0]}@{DLUT[1]}.",
            "ΔAOS FWHM: the AOS FWHM of δDOF, its wavefront through the 22/12 sensitivity, "
            "quadrature over Zernikes, median over the focal-plane grid (rubinwork.dof_fwhm), "
            "arcsec; an added blur. Δangle = sqrt(ΔEl² + ΔRot²), deg. Short gap: visit "
            f"starts < {MAX_GAP_MIN:g} min apart.",
            "Delivered cost: visit 2's PSF FWHM (ConsDB psf_sigma_median × 2.355 × 0.2 "
            "arcsec) already includes the blur, so cost = FWHM − sqrt(FWHM² − ΔAOS²).",
            f"Errors: {N_DRAWS} draws of the ΔLUT coefficients from the fit covariance "
            "(short-gap slews). Check: visit pairs (visit_pairs_lut v23post-wf10_8, 10/8 "
            "DOF correction required), AOS FWHM of the measured change in DOF correction "
            "required, with and without δDOF taken out.",
        ], mono="Per epoch (AOS FWHM in arcsec; frac: fraction of slews):\n"
           + summ.round(4).to_string(index=False)
           + "\n\nCheck on visit pairs (median AOS FWHM, arcsec):\n"
           + val.round(3).to_string(index=False))

        # Summary of the effects, v23post
        g = s[s.short_gap]
        xmax, ymax = pct(g.d_angle_deg, 99.5), pct(g.d_aos_fwhm, 99.5)
        t = g[g.epoch == "v23post"]
        r = summ[(summ.epoch == "v23post") & (summ.slews == "gap < 10 min")].iloc[0]
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("Summary, v23post, consecutive science visits < 10 min apart: the LUT "
                     "error over each slew", fontsize=12)
        ax1 = fig.add_axes([0.06, 0.55, 0.40, 0.36])
        heat_panel(fig, ax1, t, xmax, ymax, "ΔAOS FWHM of the LUT error vs. Δangle")
        ax2 = fig.add_axes([0.58, 0.55, 0.38, 0.36])
        ax2.hist(t.d_angle_deg, np.linspace(0, xmax, 90), color="#D62728", alpha=0.8)
        ax2.set_yscale("log")
        ax2.set_xlabel("Δangle = sqrt(ΔEl² + ΔRot²) (deg)")
        ax2.set_ylabel("slews per bin")
        ax2.set_title(f"Δangle of the {len(t):,} slews: median {t.d_angle_deg.median():.1f} "
                      f"deg, 90% {np.percentile(t.d_angle_deg, 90):.1f} deg", fontsize=10.5)
        ax3 = fig.add_axes([0.06, 0.12, 0.40, 0.33])
        check_panel(ax3, val[val.kind == "all"], "Check: all visit pairs (elevation and "
                    "rotator), v23post")
        fig.text(0.53, 0.43, "\n".join([
            f"ΔAOS FWHM per slew: median {r.median_d_aos_fwhm:.3f} ± {r.median_err:.3f} "
            f"arcsec,",
            f"90th percentile {r.p90_d_aos_fwhm:.3f} ± {r.p90_err:.3f}, 99th "
            f"{r.p99_d_aos_fwhm:.2f} arcsec;",
            f"{100 * r.frac_gt_0p1:.1f}% of slews above 0.1 arcsec.",
            "",
            f"Delivered-FWHM cost (measured FWHM, median {r.median_fwhm_2:.2f} arcsec):",
            f"median {r.median_cost:.4f}, 90th percentile {r.p90_cost:.4f} arcsec.",
            "",
            "ΔAOS FWHM: AOS FWHM of δDOF = ΔLUT(El₂, Rot₂) − ΔLUT(El₁, Rot₁),",
            f"10 hexapod DOF, ΔLUT = {DLUT[0]}@{DLUT[1]}.",
        ]), fontsize=9.5, va="top")
        fig.text(0.53, 0.20, CHECK_NOTE, fontsize=8, va="top", wrap=True)
        pdf.savefig(fig)
        plt.close(fig)

        # Histograms
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        bins = np.linspace(0, pct(s.d_aos_fwhm, 99.5), 80)
        for ax, (lab, sel) in zip(axes, (("gap < 10 min", s.short_gap),
                                         ("all consecutive visits", s.short_gap | True))):
            for e, col in EPOCH_COLOR.items():
                x = s.d_aos_fwhm[sel & (s.epoch == e)]
                ax.hist(x, bins, histtype="step", color=col, lw=1.4,
                        label=f"{e}: n = {len(x):,}, median {x.median():.3f}, "
                              f"90% {np.percentile(x, 90):.3f} arcsec")
            ax.set_yscale("log")
            ax.set_xlabel("ΔAOS FWHM of the missed DOF change (arcsec)")
            ax.set_ylabel("slews per bin")
            ax.set_title(f"ΔAOS FWHM per slew, {lab}", fontsize=11)
            ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Heat maps vs Δangle
        g = s[s.short_gap]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
        xmax, ymax = pct(g.d_angle_deg, 99.5), pct(g.d_aos_fwhm, 99.5)
        edges = np.linspace(0, xmax, 40)
        for ax, e in zip(axes, EPOCHS):
            heat_panel(fig, ax, g[g.epoch == e], xmax, ymax,
                       f"ΔAOS FWHM vs. Δangle, {e}, gap < 10 min")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Median ΔAOS FWHM over the ΔEl × ΔRot plane
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
        lim_e, lim_r = pct(np.abs(g.d_el_deg), 99.5), pct(np.abs(g.d_rot_deg), 99.5)
        be, br = np.linspace(-lim_e, lim_e, 41), np.linspace(-lim_r, lim_r, 41)
        vmax = pct(g.d_aos_fwhm, 99)
        for ax, e in zip(axes, EPOCHS):
            t = g[g.epoch == e]
            ie = np.digitize(t.d_el_deg, be) - 1
            ir = np.digitize(t.d_rot_deg, br) - 1
            z = np.full((40, 40), np.nan)
            df = pd.DataFrame({"i": ie, "j": ir, "y": t.d_aos_fwhm.to_numpy()})
            df = df[(df.i >= 0) & (df.i < 40) & (df.j >= 0) & (df.j < 40)]
            agg = df.groupby(["i", "j"]).y.agg(["median", "size"])
            agg = agg[agg["size"] >= 5]
            z[agg.index.get_level_values(0), agg.index.get_level_values(1)] = agg["median"]
            im = ax.pcolormesh(br, be, z, cmap="viridis", vmin=0, vmax=vmax)
            ax.set_facecolor("0.85")
            ax.set_xlabel("ΔRot (deg)")
            ax.set_title(f"Median ΔAOS FWHM, {e}, gap < 10 min (≥ 5 slews)", fontsize=11)
            fig.colorbar(im, ax=ax).set_label("ΔAOS FWHM (arcsec)")
        axes[0].set_ylabel("ΔEl (deg)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Camera and M2 parts, and the delivered cost, vs Δangle
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for e, col in EPOCH_COLOR.items():
            t = g[g.epoch == e]
            for c, ls, lab in (("d_aos_fwhm", "-", "both hexapods"),
                               ("d_aos_fwhm_camera", "--", "Camera part only"),
                               ("d_aos_fwhm_m2", ":", "M2 part only")):
                mid, q = binned(t.d_angle_deg.to_numpy(), t[c].to_numpy(), edges, (50,))
                axes[0].plot(mid, q[50], ls, color=col, lw=1.4, label=f"{e}, {lab}")
            mid, q = binned(t.d_angle_deg.to_numpy(), t.fwhm_cost_arcsec.to_numpy(), edges)
            axes[1].plot(mid, q[50], "-", color=col, lw=1.4, label=f"{e}, median")
            axes[1].plot(mid, q[90], "--", color=col, lw=1.2, label=f"{e}, 90th percentile")
        axes[0].set_title("Median ΔAOS FWHM by hexapod vs. Δangle", fontsize=11)
        axes[0].set_ylabel("ΔAOS FWHM (arcsec)")
        axes[1].set_title("Delivered FWHM cost, FWHM − sqrt(FWHM² − ΔAOS²)", fontsize=11)
        axes[1].set_ylabel("delivered FWHM cost (arcsec)")
        for ax in axes:
            ax.set_xlabel("Δangle (deg)")
            ax.legend(fontsize=7.5, frameon=False)
            ax.grid(color="0.92")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Check on the visit pairs
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.8), sharey=True)
        for ax, kind in zip(axes, ("elevation", "rotator", "all")):
            check_panel(ax, val[val.kind == kind],
                        f"{'all' if kind == 'all' else kind} visit pairs, v23post")
        fig.text(0.5, 0.005, CHECK_NOTE, ha="center", va="bottom", fontsize=7.5, wrap=True)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        pdf.savefig(fig)
        plt.close(fig)
    print(summ.round(4).to_string(index=False))
    print(val.round(3).to_string(index=False))
    print(run.path)


if __name__ == "__main__":
    main()
