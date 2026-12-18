"""The part of the measured slew change that the mean ΔLUT does not predict: what is it?

For v23post visit pairs, per bin of |Δangle| (ΔEl for elevation pairs, ΔRot for rotator
pairs), medians of the AOS FWHM of:

- the measured change in DOF correction required (``measured``);
- the ΔLUT prediction plus the measured − predicted vector of a random small-angle pair
  (< 5 deg) at the same lower elevation within ±2.5 deg (``pred+noise``): what a constant
  noise and the prediction alone would give;
- the same plus a model of the residual, per group: the median residual per degree of
  signed angle, times the pair's angle. Groups: El band, El band × slew direction, night ×
  El band, and night × El band with the night labels shuffled (the null: what group
  medians gain from fitting noise).

Schemes: 10/8 (``visit_pairs_lut v23post-wf10_8``), and the hexapod part of 22/12
(elevation pairs) or Camera 5/5 (rotator pairs) of the ΔLUT build. Run from the repo root:
``python aos/slew_iq/code/extra_component.py``; writes ``extra_component.csv`` into an
``extra_component`` run.
"""
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import slew_iq as SQ  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import visit_pairs_lut as vpl  # noqa: E402

BINS = ((2.5, 5), (5, 7.5), (7.5, 10), (10, 15), (15, 30))
SCHEMES = [("elevation", "v23post-wf10_8", list(range(10)), "10/8"),
           ("elevation", SQ.DLUT[0], list(range(10)), "22/12 hexapod part"),
           ("rotator", "v23post-wf10_8", list(range(10)), "10/8"),
           ("rotator", SQ.DLUT[0], list(range(5, 10)), "Camera 5/5")]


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


def main():
    run = study_run("aos/slew_iq", "extra_component")
    F = SQ.fwhm_metric()
    terms = SQ.term_tables(vpl.load_table("delta_coeffs", *SQ.DLUT))
    rng = np.random.default_rng(4)
    rows = []
    for kind, variant, dofs, scheme in SCHEMES:
        p = vpl.load_table("pairs", variant)
        p = p[p.kind == kind]
        e1, t1 = p.el_1_deg.to_numpy(), p.rot_1_deg.to_numpy()
        e2, t2 = e1 + p.d_el_deg.to_numpy(), t1 + p.d_rot_deg.to_numpy()
        pred = SQ.delta_change(terms, e1, t1, e2, t2)
        keep = np.zeros(10, bool)
        keep[dofs] = True
        pred[:, ~keep] = 0.0
        meas = np.zeros_like(pred)
        for k in dofs:
            meas[:, k] = p[f"d_need_dof{k}"].to_numpy(float)
        ok = np.isfinite(meas).all(axis=1)
        p, meas, pred, e1, e2 = p[ok], meas[ok], pred[ok], e1[ok], e2[ok]
        x = (p.d_el_deg if kind == "elevation" else p.d_rot_deg).to_numpy()
        ang, r, night = np.abs(x), meas - pred, p.day_obs.to_numpy()
        band = np.floor((0.5 * (e1 + e2) - 25) / 10).astype(int)
        elmin = np.minimum(e1, e2)
        pool = np.flatnonzero(ang < 5)
        order = np.argsort(elmin[pool])
        es = elmin[pool][order]
        lo = np.searchsorted(es, elmin - 2.5)
        hi = np.searchsorted(es, elmin + 2.5)
        pick = np.clip(lo + (rng.random(len(r)) * np.maximum(hi - lo, 1)).astype(int), 0,
                       len(pool) - 1)
        noise = r[pool][order][pick]
        up = (x > 0).astype(int)
        models = {"El band": group_model(r, x, ang, band),
                  "El band x direction": group_model(r, x, ang, band * 2 + up),
                  "night x El band": group_model(r, x, ang, night * 10 + band),
                  "shuffled night x El band": group_model(r, x, ang,
                                                          rng.permutation(night) * 10 + band)}
        fm, fp, fn = F.fwhm(meas), F.fwhm(pred), F.fwhm(pred + noise)
        fx = {k: F.fwhm(pred + v + noise) for k, v in models.items()}
        for a, b in BINS:
            m = (ang >= a) & (ang < b)
            if m.sum() < 50:
                continue
            row = {"pairs": kind, "scheme": scheme, "angle_lo": a, "angle_hi": b,
                   "n": int(m.sum()), "measured": np.median(fm[m]),
                   "predicted": np.median(fp[m]), "pred+noise": np.median(fn[m])}
            row.update({f"pred+noise+{k}": np.median(v[m]) for k, v in fx.items()})
            rows.append(row)
    t = pd.DataFrame(rows)
    t["extra_quadrature"] = np.sqrt(np.clip(t.measured ** 2 - t["pred+noise"] ** 2, 0, None))
    t["night_fraction_of_extra"] = ((t["pred+noise+night x El band"] ** 2
                                     - t["pred+noise+shuffled night x El band"] ** 2)
                                    / (t.measured ** 2 - t["pred+noise"] ** 2))
    t.to_csv(run.path / "extra_component.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    print(run.path)


if __name__ == "__main__":
    main()
