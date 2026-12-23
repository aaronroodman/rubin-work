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

from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork import tpoint
from rubinwork.products.value_added import reader as va
from rubinwork.tpoint import EPOCHS, MODEL, TERMS, fit


def load(first, last):
    v = va.visits((first, last), columns=["pointing_dxel_arcsec", "pointing_del_arcsec"])
    v = v[v.pointing_del_arcsec.notna()]
    v = va.join_consdb(v, groups=("meta",))
    v = v[v.altitude_deg.notna() & v.azimuth_deg_consdb.notna() & v.rotator_angle_deg.notna()]
    return v[np.hypot(v.pointing_dxel_arcsec, v.pointing_del_arcsec) < tpoint.MAX_OFFSET]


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
