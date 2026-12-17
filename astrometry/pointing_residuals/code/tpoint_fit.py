"""Fit TPOINT term changes to the per-exposure pointing errors, per epoch.

The error r is encoder-derived minus plate-solved (value-added ``pointing`` group). A
change Δc of the TPOINT correction moves the mount so that r changes by +Δc, so the term
changes that zero r satisfy (TPOINT formulas; ΔA in the increasing-azimuth sense, as
measured in astrometry/lut_v24_pointing):

    r_xel = ΔCA + ΔIA cos E + ΔNPAE sin E + ΔAN sin A sin E + ΔAW cos A sin E
    r_el  = -ΔIE + ΔTF cos E + ΔAN cos A - ΔAW sin A

fit jointly to both axes (AN and AW shared) with a Huber robust fit. A second fit adds
camera-rotator shapes, (cos R, sin R, cos 2R, sin 2R) on each axis, to measure the part
no altitude-azimuth term can take up.

    python astrometry/pointing_residuals/code/tpoint_fit.py
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm

from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products.value_added import reader as va

EPOCHS = {"A1": (20260217, 20260418, "2026-02-17 model, no MTAOS collimation offset"),
          "A2": (20260420, 20260520, "as A1, after the 2026-04-19 S-matrix normalization "
                                     "change: the Trim's pointing uncorrected"),
          "B": (20260601, 20260714, "MTAOS collimation offset on, June-July"),
          "C": (20261026, 20261217, "MTAOS collimation offset on, after the shutdown")}
MODEL = {"IA": -4.6218, "IE": -171.1259, "CA": 41.2552, "NPAE": 0.0, "AN": 2.4016,
         "AW": 31.1278, "TF": -46.1338}
TERMS = ["IA", "CA", "NPAE", "AN", "AW", "IE", "TF"]
MAX_OFFSET = 300.0


def load(first, last):
    v = va.visits((first, last), columns=["pointing_dxel_arcsec", "pointing_del_arcsec"])
    v = v[v.pointing_del_arcsec.notna()]
    v = va.join_consdb(v, groups=("meta",))
    v = v[v.altitude_deg.notna() & v.azimuth_deg_consdb.notna() & v.rotator_angle_deg.notna()]
    return v[np.hypot(v.pointing_dxel_arcsec, v.pointing_del_arcsec) < MAX_OFFSET]


def design(v, rotator=False):
    E = np.deg2rad(v.altitude_deg.to_numpy(float))
    A = np.deg2rad(v.azimuth_deg_consdb.to_numpy(float))
    n = len(v)
    z = np.zeros(n)
    xel = np.column_stack([np.cos(E), np.ones(n), np.sin(E), np.sin(A) * np.sin(E),
                           np.cos(A) * np.sin(E), z, z])
    el = np.column_stack([z, z, z, np.cos(A), -np.sin(A), -np.ones(n), np.cos(E)])
    X = np.vstack([xel, el])
    names = list(TERMS)
    if rotator:
        R = np.deg2rad(v.rotator_angle_deg.to_numpy(float))
        shapes = {"cosR": np.cos(R), "sinR": np.sin(R), "cos2R": np.cos(2 * R),
                  "sin2R": np.sin(2 * R)}
        for ax in ("xel", "el"):
            for k, s in shapes.items():
                col = np.concatenate([s, z]) if ax == "xel" else np.concatenate([z, s])
                X = np.column_stack([X, col])
                names.append(f"{ax}_{k}")
    y = np.concatenate([v.pointing_dxel_arcsec.to_numpy(), v.pointing_del_arcsec.to_numpy()])
    return X, y, names


def fit(v, rotator=False):
    X, y, names = design(v, rotator)
    r = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    res = y - X @ r.params
    n = len(v)
    return dict(zip(names, r.params)), dict(zip(names, r.bse)), res[:n], res[n:]


def main():
    run = study_run("astrometry/pointing_residuals", "tpoint_fit")
    rows, lines = [], []
    for ep, (a, b, desc) in EPOCHS.items():
        v = load(a, b)
        p, e, rx, ry = fit(v)
        pr, er, rxr, ryr = fit(v, rotator=True)
        row = {"epoch": ep, "first": a, "last": b, "description": desc, "n": len(v),
               "nights": v.day_obs.nunique(),
               "nmad_xel_before": nmad(v.pointing_dxel_arcsec),
               "nmad_el_before": nmad(v.pointing_del_arcsec),
               "nmad_xel_after": nmad(rx), "nmad_el_after": nmad(ry),
               "nmad_xel_after_rot": nmad(rxr), "nmad_el_after_rot": nmad(ryr)}
        for t in TERMS:
            row[f"d{t}"] = p[t]
            row[f"d{t}_err"] = e[t]
            row[f"new{t}"] = MODEL[t] + p[t]
        row.update({f"rot_{k}": pr[k] for k in pr if k.startswith(("xel_", "el_"))})
        rows.append(row)
        lines.append(f"epoch {ep} ({desc}), {a}-{b}: {len(v)} exposures, "
                     f"{v.day_obs.nunique()} nights")
        lines.append("   " + ", ".join(f"Δ{t} {p[t]:+6.2f}±{e[t]:.2f}" for t in TERMS)
                     + " arcsec")
        lines.append(f"   nMAD cross-el {row['nmad_xel_before']:.1f} -> {row['nmad_xel_after']:.1f}"
                     f" ({row['nmad_xel_after_rot']:.1f} with rotator shapes); elevation "
                     f"{row['nmad_el_before']:.1f} -> {row['nmad_el_after']:.1f} "
                     f"({row['nmad_el_after_rot']:.1f}) arcsec")
    out = pd.DataFrame(rows)
    out.to_csv(run.path / "tpoint_fit.csv", index=False, float_format="%.4g")
    (run.path / "tpoint_fit.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    run.write()
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
