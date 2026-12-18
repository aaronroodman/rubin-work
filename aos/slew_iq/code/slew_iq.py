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


EXTRA_BINS = ((2.5, 5), (5, 7.5), (7.5, 10), (10, 15), (15, 30))
SCHEMES = [("elevation", "v23post-wf10_8", list(range(10)), "10/8"),
           ("elevation", DLUT[0], list(range(10)), "22/12 hexapod part"),
           ("rotator", "v23post-wf10_8", list(range(10)), "10/8"),
           ("rotator", DLUT[0], list(range(5, 10)), "Camera 5/5")]


def group_model(r, x, ang, groups, min_pairs=30):
    """Per group, the median of residual / signed angle, times the angle."""
    out = np.zeros_like(r)
    for g in np.unique(groups):
        m = (groups == g) & (ang > 2)
        if m.sum() < min_pairs:
            continue
        mm = groups == g
        out[mm] = np.median(r[m] / x[m, None], axis=0) * x[mm, None]
    return out


def pair_setup(F, terms, kind, variant, dofs, rng):
    """One pair kind and recovery: per pair the AOS FWHM of the measured change (fm), the
    prediction (fp) and prediction + matched small-angle noise (fpn), with the arrays the
    group models need."""
    p = vpl.load_table("pairs", variant)
    p = p[p.kind == kind]
    e1, t1 = p.el_1_deg.to_numpy(), p.rot_1_deg.to_numpy()
    e2, t2 = e1 + p.d_el_deg.to_numpy(), t1 + p.d_rot_deg.to_numpy()
    pred = delta_change(terms, e1, t1, e2, t2)
    keep = np.zeros(10, bool)
    keep[dofs] = True
    pred[:, ~keep] = 0.0
    meas = np.zeros_like(pred)
    for k in dofs:
        meas[:, k] = p[f"d_need_dof{k}"].to_numpy(float)
    ok = np.isfinite(meas).all(axis=1)
    p, meas, pred, e1, e2 = p[ok], meas[ok], pred[ok], e1[ok], e2[ok]
    x = (p.d_el_deg if kind == "elevation" else p.d_rot_deg).to_numpy()
    ang, r = np.abs(x), meas - pred
    elmin = np.minimum(e1, e2)
    dt = p.dt_min.to_numpy(float)
    # Noise: the measured − predicted vector of a random small-angle pair (< 5 deg) in the
    # same cell of lower elevation (5 deg) and time between the visits (0.5 min), since the
    # wavefront change grows with both; the elevation cell alone where that cell is empty.
    pool = np.flatnonzero(ang < 5)
    el_c = np.floor(elmin / 5).astype(int)
    dt_c = np.floor(dt / 0.5).astype(int)
    cell = pd.Series(pool).groupby([el_c[pool], dt_c[pool]]).apply(np.asarray).to_dict()
    elcell = pd.Series(pool).groupby(el_c[pool]).apply(np.asarray).to_dict()
    pick = np.empty(len(r), int)
    for i in range(len(r)):
        c = cell.get((el_c[i], dt_c[i]))
        if c is None:
            c = elcell.get(el_c[i], pool)
        pick[i] = c[int(rng.random() * len(c))]
    noise = r[pick]
    return {"pred": pred, "meas": meas, "r": r, "x": x, "ang": ang, "noise": noise,
            "elmin": elmin, "dt": dt, "night": p.day_obs.to_numpy(),
            "band": np.floor((0.5 * (e1 + e2) - 25) / 10).astype(int),
            "fm": F.fwhm(meas), "fp": F.fwhm(pred), "fpn": F.fwhm(pred + noise)}


def extra_table(F, terms):
    """Per pair kind, recovery and |Δangle| bin: medians of the AOS FWHM of the measured
    change, the prediction, prediction + matched small-angle noise, and that plus group
    models of the residual (see `extra_component.py`); with the missing part in quadrature
    and the share of its variance that changes from night to night."""
    rng = np.random.default_rng(4)
    rows = []
    for kind, variant, dofs, scheme in SCHEMES:
        d = pair_setup(F, terms, kind, variant, dofs, rng)
        pred, r, x, ang, noise = d["pred"], d["r"], d["x"], d["ang"], d["noise"]
        night, band = d["night"], d["band"]
        up = (x > 0).astype(int)
        models = {"El band": group_model(r, x, ang, band),
                  "El band x direction": group_model(r, x, ang, band * 2 + up),
                  "night x El band": group_model(r, x, ang, night * 10 + band),
                  "shuffled night x El band": group_model(r, x, ang,
                                                          rng.permutation(night) * 10 + band)}
        fm, fp, fn = d["fm"], d["fp"], d["fpn"]
        fx = {k: F.fwhm(pred + v + noise) for k, v in models.items()}
        for a, b in EXTRA_BINS:
            m = (ang >= a) & (ang < b)
            if m.sum() < 50:
                continue
            row = {"pairs": kind, "scheme": scheme, "angle_lo": a, "angle_hi": b,
                   "n": int(m.sum()), "angle_mean": float(ang[m].mean()),
                   "measured": np.median(fm[m]),
                   "predicted": np.median(fp[m]), "pred+noise": np.median(fn[m])}
            row.update({f"pred+noise+{k}": np.median(v[m]) for k, v in fx.items()})
            rows.append(row)
    t = pd.DataFrame(rows)
    t["extra_quadrature"] = np.sqrt(np.clip(t.measured ** 2 - t["pred+noise"] ** 2, 0, None))
    t["night_fraction_of_extra"] = ((t["pred+noise+night x El band"] ** 2
                                     - t["pred+noise+shuffled night x El band"] ** 2)
                                    / (t.measured ** 2 - t["pred+noise"] ** 2))
    # X = k |Δangle| per pair kind and scheme: least squares through the origin over the bins
    # from 5 deg, weighted by pairs.
    t["k_arcsec_per_deg"] = np.nan
    for key, g in t.groupby(["pairs", "scheme"]):
        g = g[g.angle_lo >= 5]
        k = float(np.sum(g.n * g.extra_quadrature * g.angle_mean)
                  / np.sum(g.n * g.angle_mean ** 2))
        t.loc[(t.pairs == key[0]) & (t.scheme == key[1]), "k_arcsec_per_deg"] = k
    return t


DEL_BINS = ((2.5, 5), (5, 7.5), (7.5, 10), (10, 15), (15, 30))   # |Δangle| [deg]
ELMIN_BINS = ((25, 35), (35, 45), (45, 55), (55, 65), (65, 85))  # lower El of the pair [deg]


def fudge_fits(F, terms):
    """Two fudge factors added in quadrature per pair to prediction + noise: one linear in
    |Δangle| (k |Δangle|), one linear in the pair's lower elevation (max(0, a + b El)).
    Fit to the medians of the elevation pairs (10/8) in bins of |ΔEl| × lower El; applied
    to the rotator pairs as fitted. They are fudge factors: a description, not a model."""
    from scipy.optimize import least_squares

    rng = np.random.default_rng(5)
    de = pair_setup(F, terms, "elevation", "v23post-wf10_8", list(range(10)), rng)
    dr = pair_setup(F, terms, "rotator", "v23post-wf10_8", list(range(10)), rng)
    cells = [(a, b, c, e) for a, b in DEL_BINS for c, e in ELMIN_BINS]

    def masks(d):
        return [((d["ang"] >= a) & (d["ang"] < b) & (d["elmin"] >= c) & (d["elmin"] < e))
                for a, b, c, e in cells]
    me = [m for m in masks(de)]
    use = [m.sum() >= 50 for m in me]

    def fudge(d, kind, q):
        return (q[0] * d["ang"] if kind == "angle"
                else np.clip(q[0] + q[1] * d["elmin"], 0, None))

    def resid(q, kind):
        model = np.sqrt(de["fpn"] ** 2 + fudge(de, kind, q) ** 2)
        return np.array([np.median(model[m]) - np.median(de["fm"][m])
                         for m, u in zip(me, use) if u])

    fits = {"angle": least_squares(resid, [0.008], args=("angle",)).x,
            "elevation": least_squares(resid, [0.15, -0.002], args=("elevation",)).x}
    rms = {k: float(np.sqrt(np.mean(resid(q, k) ** 2))) for k, q in fits.items()}
    rms["none"] = float(np.sqrt(np.mean(np.array(
        [np.median(de["fpn"][m]) - np.median(de["fm"][m]) for m, u in zip(me, use) if u]) ** 2)))

    def table(d, x_bins, var):
        rows = []
        for a, b in x_bins:
            m = (d[var] >= a) & (d[var] < b)
            if m.sum() < 50:
                continue
            row = {"lo": a, "hi": b, "n": int(m.sum()), "x_mean": float(d[var][m].mean()),
                   "measured": np.median(d["fm"][m]), "pred+noise": np.median(d["fpn"][m])}
            for k, q in fits.items():
                row[f"fudge {k}"] = np.median(np.sqrt(d["fpn"][m] ** 2
                                                      + fudge(d, k, q)[m] ** 2))
            rows.append(row)
        return pd.DataFrame(rows)
    grid = []
    for (a, b, c, e), m in zip(cells, me):
        if m.sum() >= 50:
            grid.append({"del_lo": a, "del_hi": b, "elmin_lo": c, "elmin_hi": e,
                         "n": int(m.sum()), "del_mean": float(de["ang"][m].mean()),
                         "X": float(np.sqrt(max(np.median(de["fm"][m]) ** 2
                                                - np.median(de["fpn"][m]) ** 2, 0)))})
    return {"fits": fits, "rms": rms, "grid": pd.DataFrame(grid),
            "el_vs_angle": table(de, DEL_BINS, "ang"),
            "el_vs_elmin": table(de, ELMIN_BINS, "elmin"),
            "rot_vs_angle": table(dr, ((2.5, 5), (5, 7.5), (7.5, 10), (10, 15)), "ang"),
            "rot_vs_elmin": table(dr, ELMIN_BINS, "elmin")}


def fudge_page(pdf, fz):
    """The fudge-factor comparison: linear in |Δangle| against linear in elevation."""
    k = fz["fits"]["angle"][0]
    a, b = fz["fits"]["elevation"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    panels = ((axes[0, 0], "el_vs_angle", "elevation pairs vs. |ΔEl|", "|Δangle| = |ΔEl| (deg)"),
              (axes[0, 1], "el_vs_elmin", "elevation pairs vs. the pair's lower elevation",
               "lower elevation of the pair (deg)"),
              (axes[1, 0], "rot_vs_angle", "rotator pairs vs. |ΔRot| (elevation-pair fudges)", "|Δangle| = |ΔRot| (deg)"))
    for ax, key, title, xlab in panels:
        t = fz[key]
        ax.plot(t.x_mean, t.measured, "o-", color="#2A6FDB", lw=1.6,
                label="measured change in DOF correction required")
        ax.plot(t.x_mean, t["pred+noise"], "x--", color="0.35", label="predicted + constant noise")
        ax.plot(t.x_mean, t["fudge angle"], "-", color="#7B3FA0",
                label=f"+ fudge factor {k:.4f} arcsec/deg × |Δangle|")
        ax.plot(t.x_mean, t["fudge elevation"], "-", color="#E07B00",
                label=f"+ fudge factor max(0, {a:.3f} {b:+.4f} × El) arcsec")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xlab)
        ax.set_ylabel("median AOS FWHM (arcsec)")
        ax.grid(color="0.92")
        ax.legend(fontsize=7, frameon=False)
    ax = axes[1, 1]
    g = fz["grid"]
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(ELMIN_BINS)))
    for (c, e), col in zip(ELMIN_BINS, cols):
        q = g[g.elmin_lo == c]
        if len(q):
            ax.plot(q.del_mean, q.X, "o-", color=col, label=f"lower El {c}-{e} deg")
    ax.set_xlabel("|ΔEl| (deg)")
    ax.set_ylabel("sqrt(measured² − (predicted + noise)²) (arcsec)")
    ax.set_title("elevation pairs: X by |ΔEl|, at fixed lower El", fontsize=10)
    ax.grid(color="0.92")
    ax.legend(fontsize=7.5, frameon=False)
    r = fz["rms"]
    fig.suptitle("Fudge factors, added in quadrature to prediction + noise: linear in the angle "
                 "or linear in elevation (descriptions, not models)", fontsize=11)
    fig.text(0.5, 0.005, f"Fit to the medians of the elevation pairs in bins of |ΔEl| × lower "
             f"El. Rms of (model − measured) over those bins: no fudge {r['none']:.4f}, angle "
             f"fudge {r['angle']:.4f}, elevation fudge {r['elevation']:.4f} arcsec. Noise: the "
             "measured − predicted vector of a random small-angle pair (< 5 deg) with the same "
             "lower elevation and time between visits. A fudge factor describes what is left; it "
             "is not a model of its cause.", ha="center", va="bottom", fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


def time_page(pdf, F, terms):
    """The measured change against the time between the visits, at fixed |Δangle|."""
    rng = np.random.default_rng(7)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    rows = []
    for ax, kind in zip(axes, ("elevation", "rotator")):
        d = pair_setup(F, terms, kind, "v23post-wf10_8", list(range(10)), rng)
        bins = DEL_BINS if kind == "elevation" else DEL_BINS[:4]
        cols = plt.cm.viridis(np.linspace(0, 0.9, len(bins)))
        for (a, b), col in zip(bins, cols):
            xs, ys = [], []
            for t0, t1 in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)):
                m = (d["ang"] >= a) & (d["ang"] < b) & (d["dt"] >= t0) & (d["dt"] < t1)
                if m.sum() < 50:
                    continue
                xs.append(float(d["dt"][m].mean()))
                ys.append(float(np.median(d["fm"][m])))
                rows.append({"pairs": kind, "angle": f"{a:g}-{b:g}", "dt": f"{t0}-{t1}",
                             "n": int(m.sum()), "measured": ys[-1]})
            ax.plot(xs, ys, "o-", color=col, label=f"|Δangle| {a:g}-{b:g} deg")
        ax.set_xlabel("time between the two visits (min)")
        ax.set_title(f"{kind} pairs, v23post, 10/8", fontsize=10.5)
        ax.grid(color="0.92")
        ax.legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("median AOS FWHM of the measured change (arcsec)")
    fig.suptitle("The measured change in DOF correction required grows with the time between "
                 "the visits, at fixed angle", fontsize=11)
    fig.text(0.5, 0.005, "Large-angle pairs are farther apart in time (median 3.7-3.9 min for "
             "|ΔEl| > 10 deg against 2.1 min for 2.5-5 deg), so the noise taken from small-angle "
             "pairs is matched in time between the visits as well as in lower elevation.",
             ha="center", va="bottom", fontsize=8, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    pdf.savefig(fig)
    plt.close(fig)
    return pd.DataFrame(rows)


def decomposition_page(pdf, ext):
    """Measured change against prediction + noise, with and without the angle fudge factor."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    for ax, (kind, scheme) in zip(axes, (("elevation", "10/8"), ("rotator", "10/8"))):
        g = ext[(ext.pairs == kind) & (ext.scheme == scheme)]
        x, k = g.angle_mean, g.k_arcsec_per_deg.iloc[0]
        ax.plot(x, g.measured, "o-", color="#2A6FDB", lw=1.6,
                label="measured change in DOF correction required")
        ax.plot(x, g.predicted, "^-", color="#D62728", label="predicted δDOF (ΔLUT)")
        ax.plot(x, g["pred+noise"], "x--", color="0.35",
                label="predicted + constant noise (small-angle pairs, same El and time)")
        ax.plot(x, np.sqrt(g["pred+noise"] ** 2 + (k * x) ** 2), "-", color="#7B3FA0",
                lw=1.2, label=f"... + fudge factor X = {k:.4f} arcsec/deg × Δangle, "
                              "in quadrature")
        ax.plot(x, g["pred+noise+night x El band"], "s:", color="#1B9E77",
                label="... + per-night slope (night × El band)")
        ax.plot(x, g["pred+noise+shuffled night x El band"], "d:", color="#B8860B",
                label="... + the same with night labels shuffled (null)")
        ax.set_xlabel("mean |Δangle| in the bin (deg)")
        ax.set_title(f"{kind} pairs, v23post, {scheme}: median AOS FWHM", fontsize=10.5)
        ax.grid(color="0.92")
        ax.legend(fontsize=7.2, frameon=False, loc="upper left")
    axes[0].set_ylabel("median AOS FWHM (arcsec)")
    fig.suptitle("Measured² ≈ N² + predicted² + X²: a constant noise N, the ΔLUT prediction, "
                 "and a fudge factor X proportional to the angle", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    pdf.savefig(fig)
    plt.close(fig)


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
    ext = extra_table(F, terms)
    ext.to_csv(run.path / "decomposition.csv", index=False, float_format="%.4g")
    fz = fudge_fits(F, terms)
    fz["grid"].to_csv(run.path / "fudge_grid.csv", index=False, float_format="%.4g")
    pd.concat([fz[k].assign(table=k) for k in ("el_vs_angle", "el_vs_elmin", "rot_vs_angle",
                                               "rot_vs_elmin")]).to_csv(
        run.path / "fudge_factors.csv", index=False, float_format="%.4g")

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
        for ax, kind in zip(axes, ("elevation", "rotator", "all")):  # check page
            check_panel(ax, val[val.kind == kind],
                        f"{'all' if kind == 'all' else kind} visit pairs, v23post")
        fig.text(0.5, 0.005, CHECK_NOTE, ha="center", va="bottom", fontsize=7.5, wrap=True)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        pdf.savefig(fig)
        plt.close(fig)

        def row(kind, scheme, lo):
            return ext[(ext.pairs == kind) & (ext.scheme == scheme) & (ext.angle_lo == lo)].iloc[0]
        e8, e22 = row("elevation", "10/8", 10.0), row("elevation", "22/12 hexapod part", 10.0)
        r8 = row("rotator", "10/8", 10.0)
        ke = ext[(ext.pairs == "elevation") & (ext.scheme == "10/8")].k_arcsec_per_deg.iloc[0]
        kr = ext[(ext.pairs == "rotator") & (ext.scheme == "10/8")].k_arcsec_per_deg.iloc[0]
        nf = ext[(ext.angle_lo >= 5) & (ext.scheme == "10/8")].night_fraction_of_extra
        text_page(pdf, "What the ΔLUT does not predict", [
            "The measured change in DOF correction required between the two visits of a pair "
            "(blue on the check pages) is more than the prediction plus a constant noise. "
            "Measured² ≈ N² + predicted² + X²: N, about 0.09 arcsec, the noise and the "
            "turbulence-induced wavefront at both visits (the measured value at the smallest "
            "angles); the ΔLUT prediction, about 0.005 arcsec per deg; and X, a fudge factor for "
            "what is left. X describes the data; it is not a model of its cause.",
            "Test: each pair's prediction plus the measured − predicted vector of a random "
            "small-angle pair (< 5 deg) with the same lower elevation (5 deg cells) and time "
            "between the visits (0.5 min cells). At 10-15 deg, "
            f"elevation pairs: measured {e8.measured:.3f}, prediction + noise "
            f"{e8['pred+noise']:.3f} arcsec, so X = {e8.extra_quadrature:.3f} arcsec in "
            f"quadrature. Over the bins X ≈ {ke:.4f} arcsec/deg (elevation pairs), "
            f"{kr:.4f} (rotator pairs).",
            "Time between visits: at fixed angle the measured change grows from 0-1 to 3-5 min "
            "(next page), so the wavefront decorrelates over minutes. Large-angle pairs are "
            "farther apart in time, which is why the noise is matched in time as well; without "
            "that match X is about a third larger.",
            "Not the cause: mirror bending leaking into the 10/8 recovery (the 22/12 hexapod "
            f"part gives {e22.measured:.3f} against {e22['pred+noise']:.3f}); a consistent "
            "El-dependent error in the ΔLUT (a median residual slope per El band adds "
            f"{e8['pred+noise+El band'] - e8['pred+noise']:.3f} arcsec); slew-direction "
            "hysteresis (per El band and direction, "
            f"{e8['pred+noise+El band x direction'] - e8['pred+noise']:.3f}).",
            "Night to night: a median residual slope per night and El band gives "
            f"{e8['pred+noise+night x El band']:.3f} arcsec, against "
            f"{e8['pred+noise+shuffled night x El band']:.3f} with the night labels shuffled; "
            f"{100 * nf.min():.0f}-{100 * nf.max():.0f}% of X's variance (bins from 5 deg) "
            "changes from night to night, the rest within a night.",
            "Why blue − red looks constant: sqrt(N² + (predicted² + X²)) against the "
            "prediction differs by about 0.075 arcsec out to 15 deg and more beyond. The ΔLUT "
            "is right on average; X may be the non-repeatable part of the slew (thermal state, "
            "TMA hysteresis), which no LUT removes and the closed loop takes out after one "
            "visit. So the first visit after a slew carries about "
            f"{np.hypot(0.005, ke):.4f} arcsec/deg (sqrt(0.005² + {ke:.4f}²)) under v23 and "
            f"about {ke:.4f} arcsec/deg after the ΔLUT (elevation pairs).",
        ], mono="Medians of AOS FWHM (arcsec) per |Δangle| bin (deg). p+N: prediction + "
                "noise; +band, +dir, +night, +shuffled: with the group models; X = "
                "sqrt(meas² − (p+N)²):\n" + ext.assign(
                    bin=ext.angle_lo.map("{:g}".format) + "-" + ext.angle_hi.map("{:g}".format),
                    scheme=ext.scheme.replace({"22/12 hexapod part": "22/12 hex"}))
                .rename(columns={"measured": "meas", "predicted": "pred", "pred+noise": "p+N",
                                 "pred+noise+El band": "+band",
                                 "pred+noise+El band x direction": "+dir",
                                 "pred+noise+night x El band": "+night",
                                 "pred+noise+shuffled night x El band": "+shuffled",
                                 "extra_quadrature": "X"})[
                    ["pairs", "scheme", "bin", "n", "meas", "pred", "p+N", "+band", "+dir",
                     "+night", "+shuffled", "X"]].round(3).to_string(index=False))
        tt = time_page(pdf, F, terms)
        tt.to_csv(run.path / "change_vs_time.csv", index=False, float_format="%.4g")
        decomposition_page(pdf, ext)
        fudge_page(pdf, fz)
    print(summ.round(4).to_string(index=False))
    print("fudge fits:", {k: np.round(v, 5).tolist() for k, v in fz["fits"].items()}, fz["rms"])
    for k in ("el_vs_angle", "el_vs_elmin", "rot_vs_angle", "rot_vs_elmin", "grid"):
        print(k); print(fz[k].round(3).to_string(index=False))
    print(val.round(3).to_string(index=False))
    print(ext.round(3).to_string(index=False))
    print(run.path)


if __name__ == "__main__":
    main()
