"""Fit TPOINT terms plus TCSpk rotator (R) terms to epoch C with the v24 LUT change added.

After v24 the hexapod motion that the Trim now carries moves into the LUT, which MTAOS does
not correct, so the per-exposure error becomes r_C + (ca_v24, -ce_v24), with (ca, ce) the
lut_astrometry collimation offset interpolated at each exposure's (El, Rot).

Generic terms are evaluated as Rubin's TCSpk does (lsst-ts/tcspk_source_lsst_161203,
``ptermg.c``), including its rotator scaling: R = rotator angle [deg] * (pi/2) / 180, half
the angle in radians. So HSSR2 is sin(rotator angle) and PSR1 is linear in half-radians.
TCSpk applies a result 'S' like CA, 'E' like IE and 'Z' like TF, which in the residual
convention of tpoint_fit.py gives

    S: r_xel += c f        E: r_el -= c f        Z: r_el += c f

for a term of coefficient c and basis function f.

    python astrometry/pointing_residuals/code/rotator_terms_fit.py
"""
import re

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.interpolate import RegularGridInterpolator

from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products import lut_astrometry
from tpoint_fit import MODEL, TERMS, design, load

EPOCH_C = (20261026, 20261217)
LUT = ("v24-cells-extrap140", "20261217")
SETS = {
    "TPOINT only": [],
    "polynomial R, as 2025-12-10": ["PSR1", "PSR2", "PZR1", "PZR2"],
    "polynomial R to R^3": ["PSR1", "PSR2", "PSR3", "PZR1", "PZR2", "PZR3"],
    "harmonic R (1, 2 cycles)": ["HSSR2", "HSCR2", "HSSR4", "HSCR4",
                                 "HZSR2", "HZCR2", "HZSR4", "HZCR4"],
    "harmonic R + E coupling": ["HSSR2", "HSCR2", "HSSR4", "HSCR4",
                                "HZSR2", "HZCR2", "HZSR4", "HZCR4",
                                "HSSR2CE", "HSCR2CE", "HZSR2CE", "HZCR2CE"],
}
# Harmonic sets trade CA and IE against cos R terms (the rotator spans only +-90 deg).
CHOSEN = "polynomial R, as 2025-12-10"


def variables(v):
    """TCSpk input coordinates [rad]; R carries TCSpk's half-angle scaling."""
    E = np.deg2rad(v.altitude_deg.to_numpy(float))
    return {"E": E, "Z": np.pi / 2 - E,
            "R": v.rotator_angle_deg.to_numpy(float) * (np.pi / 2) / 180.0}


def generic(name, var):
    """Residual-space basis columns (xel, el) of one P or H term with coefficient 1."""
    if name[0] == "P":
        m = re.fullmatch(r"P([SEZ])([EZR])(\d?)(?:([EZR])(\d?))?", name)
        r, c1, i1, c2, i2 = m.groups()
        f = var[c1] ** int(i1 or 1)
        if c2:
            f = f * var[c2] ** int(i2 or 1)
    else:
        m = re.fullmatch(r"H([SEZ])([SC])([EZR])(\d?)(?:([SC])([EZR])(\d?))?", name)
        r, f1, c1, i1, f2, c2, i2 = m.groups()
        fn = {"S": np.sin, "C": np.cos}
        f = fn[f1](int(i1 or 1) * var[c1])
        if c2:
            f = f * fn[f2](int(i2 or 1) * var[c2])
    z = np.zeros_like(f)
    return {"S": (f, z), "E": (z, -f), "Z": (z, f)}[r]


def fit(v, extra):
    X, y, names = design(v)
    var = variables(v)
    for t in extra:
        X = np.column_stack([X, np.concatenate(generic(t, var))])
    names = names + extra
    r = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    res = y - X @ r.params
    n = len(v)
    return dict(zip(names, r.params)), dict(zip(names, r.bse)), res[:n], res[n:]


def v24_change(v):
    s = lut_astrometry.load_table("summary", *LUT)
    el, rot = np.sort(s.el.unique()), np.sort(s.rot.unique())
    E = v.altitude_deg.to_numpy(float)
    R = v.rotator_angle_deg.to_numpy(float)
    inside = (E >= el[0]) & (E <= el[-1]) & (R >= rot[0]) & (R <= rot[-1])
    pts = np.column_stack([E[inside], R[inside]])
    out = {}
    for c in ("ca", "ce"):
        g = RegularGridInterpolator((el, rot), s.pivot(index="el", columns="rot", values=c)
                                    .to_numpy())
        out[c] = g(pts)
    return inside, out["ca"], out["ce"]


def main():
    run = study_run("astrometry/pointing_residuals", "rotator_terms_fit")
    v = load(*EPOCH_C)
    inside, ca, ce = v24_change(v)
    vc = v[inside].copy()
    cases = {"epoch C": vc,
             "epoch C + v24": vc.assign(pointing_dxel_arcsec=vc.pointing_dxel_arcsec + ca,
                                        pointing_del_arcsec=vc.pointing_del_arcsec - ce)}
    lines = [f"epoch C {EPOCH_C[0]}-{EPOCH_C[1]}: {inside.sum()} of {inside.size} exposures "
             "inside the v24 grid (El 25-80 deg, Rot -80 to +80 deg); Huber fits, arcsec",
             "R = rotator angle [deg] x pi/360 (TCSpk half-angle scaling); P coefficients per "
             "half-radian^i"]
    rows = []
    for case, d in cases.items():
        lines.append(f"\n{case}: nMAD before cross-el {nmad(d.pointing_dxel_arcsec):.1f}, "
                     f"elevation {nmad(d.pointing_del_arcsec):.1f} arcsec")
        for label, extra in SETS.items():
            p, e, rx, ry = fit(d, extra)
            row = {"case": case, "set": label, "n": len(d), "nmad_xel": nmad(rx),
                   "nmad_el": nmad(ry), "rms_xel": np.sqrt(np.mean(rx ** 2)),
                   "rms_el": np.sqrt(np.mean(ry ** 2))}
            row.update({f"d{t}" if t in TERMS else t: p[t] for t in p})
            row.update({f"{'d' if t in TERMS else ''}{t}_err": e[t] for t in e})
            rows.append(row)
            lines.append(f"  {label:28s} nMAD after cross-el {row['nmad_xel']:5.1f}, el "
                         f"{row['nmad_el']:5.1f}; rms {row['rms_xel']:5.1f}, {row['rms_el']:5.1f}")
            lines.append("      " + ", ".join(f"{'Δ' if t in TERMS else ''}{t} {p[t]:+.2f}"
                                              for t in p))
    out = pd.DataFrame(rows)
    out.to_csv(run.path / "rotator_terms_fit.csv", index=False, float_format="%.5g")

    best = out[(out.case == "epoch C + v24") & (out.set == CHOSEN)].iloc[0]
    model = [f"TPOINT model for epoch C + v24, TPOINT plus {CHOSEN} [arcsec]",
             "(standard terms are the 2026-02-17 values plus the fitted change)"]
    for t in TERMS:
        model.append(f"  {t:8s} {MODEL[t] + best['d' + t]:+10.4f}")
    for t in SETS[CHOSEN]:
        model.append(f"  {t:8s} {best[t]:+10.4f}  +- {best[t + '_err']:.2f}")
    (run.path / "model_epochC_v24_polyR.txt").write_text("\n".join(model) + "\n")
    (run.path / "rotator_terms_fit.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("\n".join(model))
    run.write()
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
