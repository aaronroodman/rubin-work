"""How the measured change in DOF correction required splits into prediction, noise and the rest.

For the v23post visit pairs (``visit_pairs_lut v23post-wf10_8``, 10 hexapod DOF / 8 modes),
per bin of Δangle = sqrt(ΔEl² + ΔRot²):

- mean squares of the AOS FWHM of the measured change (m), the predicted δDOF from the ΔLUT
  (p) and their difference (r = m − p), which add in quadrature where medians do not;
- in the DZ wavefront the sensitivity gives, the regression slope of the measured change on
  the predicted one (1 if the ΔLUT is right on average) and the cross term 2⟨m − p, p⟩.

A model of the difference: r² = N² + (k Δangle)², a constant N (corner-sensor noise and the
turbulence-induced wavefront at both visits) and a part proportional to the angle that the
mean ΔLUT does not predict. Run from the repo root:
``python aos/slew_iq/code/quadrature_check.py``; writes ``quadrature.csv`` and
``quadrature_check.pdf`` into a ``quadrature_check`` run.
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import slew_iq as SQ  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402

EDGES = np.array([0, 2.5, 5, 7.5, 10, 15, 20, 30, 45.0])


def main():
    run = study_run("aos/slew_iq", "quadrature_check")
    F = SQ.fwhm_metric()
    terms = SQ.term_tables(vpl.load_table("delta_coeffs", *SQ.DLUT))
    p = vpl.load_table("pairs", SQ.MEASURE)
    e1, t1 = p.el_1_deg.to_numpy(), p.rot_1_deg.to_numpy()
    e2, t2 = e1 + p.d_el_deg.to_numpy(), t1 + p.d_rot_deg.to_numpy()
    pred = SQ.delta_change(terms, e1, t1, e2, t2)
    meas = np.column_stack([p[f"d_need_dof{k}"].to_numpy(float) for k in range(10)])
    ok = np.isfinite(meas).all(axis=1)
    pred, meas = pred[ok], meas[ok]
    ang = np.hypot(p.d_el_deg, p.d_rot_deg).to_numpy()[ok]
    fm, fp, fr = F.fwhm(meas), F.fwhm(pred), F.fwhm(meas - pred)
    elmin = np.minimum(e1, e2)[ok]
    # Noise injection: each pair's prediction plus the measured − predicted vector of a
    # random small-angle pair (Δangle < 5 deg), anywhere or at the same lower elevation
    # (within 5 deg). If prediction plus a constant noise were all, this would match the
    # measured change.
    rng = np.random.default_rng(2)
    pool = np.flatnonzero(ang < 5.0)
    noise = (meas - pred)[pool]
    pick = rng.integers(0, len(pool), len(pred))
    f_inj = F.fwhm(pred + noise[pick])
    order = np.argsort(elmin[pool])
    el_sorted = elmin[pool][order]
    lo_i = np.searchsorted(el_sorted, elmin - 2.5)
    hi_i = np.searchsorted(el_sorted, elmin + 2.5)
    span = np.maximum(hi_i - lo_i, 1)
    j = order[np.minimum(lo_i + (rng.random(len(pred)) * span).astype(int), len(order) - 1)]
    f_inj_el = F.fwhm(pred + noise[j])
    wm, wp = meas @ F.S.T, pred @ F.S.T  # DZ wavefront [µm]
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (ang >= lo) & (ang < hi)
        if m.sum() < 50:
            continue
        a, b = wm[m], wp[m]
        rows.append({
            "d_angle_lo": lo, "d_angle_hi": hi, "n": int(m.sum()),
            "d_angle_mean": float(ang[m].mean()),
            "median_meas": float(np.median(fm[m])), "median_pred": float(np.median(fp[m])),
            "median_resid": float(np.median(fr[m])),
            "median_injected": float(np.median(f_inj[m])),
            "median_injected_el": float(np.median(f_inj_el[m])),
            "median_el_min": float(np.median(elmin[m])),
            "rms_meas": float(np.sqrt(np.mean(fm[m] ** 2))),
            "rms_pred": float(np.sqrt(np.mean(fp[m] ** 2))),
            "rms_resid": float(np.sqrt(np.mean(fr[m] ** 2))),
            # Slope of the measured wavefront change on the predicted one, pooled over pairs.
            "slope_meas_on_pred": float(np.sum(a * b) / np.sum(b * b)),
            # Cross term relative to the measured mean square, in the DZ wavefront.
            "cross_frac": float(2 * np.sum((a - b) * b) / np.sum(a * a))})
    t = pd.DataFrame(rows)
    # r² = N² + (k θ)²: least squares in θ², pairs-weighted.
    X = np.column_stack([np.ones(len(t)), t.d_angle_mean.to_numpy() ** 2])
    w = np.sqrt(t.n.to_numpy(float))
    (n2, k2), *_ = np.linalg.lstsq(X * w[:, None], t.rms_resid.to_numpy() ** 2 * w, rcond=None)
    N, k = np.sqrt(max(n2, 0)), np.sqrt(max(k2, 0))
    t["model_resid"] = np.sqrt(n2 + k2 * t.d_angle_mean ** 2)
    t["model_meas"] = np.sqrt(t.model_resid ** 2 + t.rms_pred ** 2)
    t["meas_minus_pred_median"] = t.median_meas - t.median_pred
    t.to_csv(run.path / "quadrature.csv", index=False, float_format="%.4g")
    pk = float(np.polyfit(t.d_angle_mean, t.rms_pred, 1)[0])

    with PdfPages(run.path / "quadrature_check.pdf") as pdf:
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        x = t.d_angle_mean
        ax = axes[0]
        ax.plot(x, t.median_meas, "o-", color="#2A6FDB", label="measured change (median)")
        ax.plot(x, t.median_pred, "^-", color="#D62728", label="predicted δDOF (median)")
        ax.plot(x, t.meas_minus_pred_median, "k:", label="measured − predicted, of the medians")
        ax.plot(x, t.median_injected, "x--", color="0.4",
                label="predicted + small-angle noise (median)")
        ax.plot(x, t.median_injected_el, "+--", color="#B8860B",
                label="predicted + small-angle noise at the same elevation (median)")
        ax.set_title("Medians, as on the summary page", fontsize=10.5)
        ax = axes[1]
        ax.plot(x, t.rms_meas, "o-", color="#2A6FDB", label="measured change, rms")
        ax.plot(x, t.rms_pred, "^-", color="#D62728", label="predicted δDOF, rms")
        ax.plot(x, t.rms_resid, "s-", color="#7B3FA0", label="measured − predicted, rms")
        ax.plot(x, t.model_resid, "--", color="#7B3FA0",
                label=f"model: sqrt(N² + (k Δangle)²), N = {N:.3f} arcsec, "
                      f"k = {k:.4f} arcsec/deg")
        ax.plot(x, t.model_meas, "--", color="#2A6FDB",
                label="model: sqrt(N² + (k Δangle)² + predicted²)")
        ax.set_title("Root mean squares, which add in quadrature", fontsize=10.5)
        for ax in axes:
            ax.set_xlabel("mean Δangle in the bin (deg)")
            ax.set_ylabel("AOS FWHM (arcsec)")
            ax.grid(color="0.92")
            ax.legend(fontsize=7.5, frameon=False)
        fig.suptitle("v23post visit pairs (10/8): measured change in DOF correction required "
                     "against the ΔLUT prediction", fontsize=11.5)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    pd.set_option("display.width", 220)
    print(t.round(4).to_string(index=False))
    print(f"N = {N:.4f} arcsec, k = {k:.5f} arcsec/deg; predicted rms slope {pk:.5f} arcsec/deg")
    print(run.path)


if __name__ == "__main__":
    main()
