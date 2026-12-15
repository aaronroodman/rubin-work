"""Check our evaluation of the v23 hexapod LUT against what the hexapods applied.

Three comparisons, per hexapod DOF (M2 and Camera: z, x, y, u, v), on science visits
from 2025-12-19 (v23 the default) with an applied LUT in value_added:

A. ``rubinwork.common.hexapod_lut.nominal_lut_dof`` at the hexapod's own compensation
   inputs (``lut_elevation_deg``, ``lut_rotation_deg``, ``lut_azimuth_deg``) against the
   applied ``lut_dof0..9``.
B. The same at the ConsDB elevation and camera rotator angle, the inputs the visit pairs
   use.
C. ts_mthexapod's own ``Compensation`` class at the hexapod inputs, against our
   evaluation, on a sample of visits.

Run from the repo root: ``python aos/hexapod_lut_check/code/lut_check.py``.
Writes ``lut_check.pdf`` and ``lut_check_summary.csv`` into the run directory.
"""

import importlib.util
import os
import pathlib
import sys
import types

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork.common import hexapod_lut, study_run
from rubinwork.common.utils import nmad
from rubinwork.products.value_added import reader

FIRST_NIGHT = 20251219
DOF_LABELS = ["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry",
              "Cam dz", "Cam dx", "Cam dy", "Cam rx", "Cam ry"]
DOF_UNITS = ["µm", "µm", "µm", "deg", "deg"] * 2
TS_MTHEXAPOD = pathlib.Path(os.environ.get(
    "TS_MTHEXAPOD_DIR", "/sdf/group/rubin/u/roodman/LSST/packages/ts_mthexapod"))


def load_ts_compensation():
    """ts_mthexapod's Compensation class, from the cloned package.

    ts_mthexapod is not installed in the stack, so its three pure-numpy modules are
    loaded by path as a stand-in package; nothing else of the CSC is imported.
    """
    root = TS_MTHEXAPOD / "python" / "lsst" / "ts" / "mthexapod"
    pkg = types.ModuleType("_mthexapod")
    pkg.__path__ = [str(root)]
    sys.modules["_mthexapod"] = pkg
    for name in ("base", "ranged_polynomial", "compensation"):
        spec = importlib.util.spec_from_file_location(f"_mthexapod.{name}",
                                                      root / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"_mthexapod.{name}"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["_mthexapod.compensation"], sys.modules["_mthexapod.base"]


def evaluate(v, elevation, rotation):
    n = len(v)
    inputs = {}
    for hexa in ("m2", "camera"):
        inputs[f"{hexa}_elevation"] = elevation
        inputs[f"{hexa}_rotation"] = rotation
        inputs[f"{hexa}_azimuth"] = v.lut_azimuth_deg.to_numpy()
        inputs[f"{hexa}_temperature"] = np.zeros(n)
    return hexapod_lut.nominal_lut_dof(inputs, v.lut_physical_filter.to_numpy())


def main():
    run = study_run("aos/hexapod_lut_check", "v23")
    cols = (["day_obs", "seq_num", "visit_id", "lut_elevation_deg", "lut_rotation_deg",
             "lut_azimuth_deg", "lut_physical_filter"]
            + [f"lut_dof{i}" for i in range(10)] + [f"dlut_dof{i}" for i in range(10)])
    v = reader.visits(columns=cols)
    v = v[(v.day_obs >= FIRST_NIGHT) & v.lut_dof0.notna() & v.lut_physical_filter.notna()]
    v = reader.join_consdb(v, groups=("meta",))
    for c in ("altitude_deg", "rotator_angle_deg"):
        v[c] = pd.to_numeric(v[c], errors="coerce")
    # Science visits only, as in the visit pairs. Darks, biases and flats are taken parked,
    # with LUT inputs at a fixed elevation far from the ConsDB one.
    v = v[(v.img_type == "science") & v.altitude_deg.notna()
          & v.rotator_angle_deg.notna()].reset_index(drop=True)
    applied = v[[f"lut_dof{i}" for i in range(10)]].to_numpy()

    ours_hex = evaluate(v, v.lut_elevation_deg.to_numpy(), v.lut_rotation_deg.to_numpy())
    ours_cdb = evaluate(v, v.altitude_deg.to_numpy(), v.rotator_angle_deg.to_numpy())
    res_a = applied - ours_hex
    res_b = applied - ours_cdb
    d_el = v.altitude_deg.to_numpy() - v.lut_elevation_deg.to_numpy()
    d_rot = reader.wrap180(v.rotator_angle_deg.to_numpy() - v.lut_rotation_deg.to_numpy())

    # C: ts_mthexapod's Compensation on a sample, at the hexapod inputs.
    comp_mod, base = load_ts_compensation()
    cfg = hexapod_lut.load_config()
    rng = np.random.default_rng(1)
    sample = rng.choice(len(v), size=min(2000, len(v)), replace=False)
    res_c = np.full((len(sample), 10), np.nan)
    for k, (hexa, sub) in enumerate((("m2", "m2_config"), ("camera", "camera_config"))):
        c = cfg[sub]
        comp = comp_mod.Compensation(
            elevation_rotation_coeffs=c["elevation_rotation_coeffs"],
            azimuth_coeffs=c["azimuth_coeffs"], temperature_coeffs=c["temperature_coeffs"],
            min_temperature=c["min_temperature"], max_temperature=c["max_temperature"])
        for row, i in enumerate(sample):
            off = comp.get_offset(base.CompensationInputs(
                elevation=float(v.lut_elevation_deg[i]), azimuth=float(v.lut_azimuth_deg[i]),
                rotation=float(v.lut_rotation_deg[i]), temperature=0.0))
            vals = dict(zip(hexapod_lut.AXES, (off.x, off.y, off.z, off.u, off.v, off.w)))
            z_off = c.get("filter_offsets", {}).get(v.lut_physical_filter[i], {}).get(
                "z_offset", 0.0)
            vals["z"] += z_off
            ts = np.array([vals[a] for a in hexapod_lut.DOF_AXES])
            res_c[row, 5 * k:5 * k + 5] = ts - ours_hex[i, 5 * k:5 * k + 5]

    rows = []
    for i, (lab, unit) in enumerate(zip(DOF_LABELS, DOF_UNITS)):
        a, b, c = res_a[:, i], res_b[:, i], res_c[:, i]
        rows.append({"dof": i, "label": lab, "unit": unit, "n": int(np.isfinite(a).sum()),
                     "A_median": np.nanmedian(a), "A_nmad": nmad(a[np.isfinite(a)]),
                     "A_frac_exact": float(np.mean(np.abs(a[np.isfinite(a)]) <
                                                   (1e-3 if unit == "µm" else 1e-7))),
                     "B_median": np.nanmedian(b), "B_nmad": nmad(b[np.isfinite(b)]),
                     "B_p99_abs": np.nanpercentile(np.abs(b), 99),
                     "C_max_abs": np.nanmax(np.abs(c))})
    summary = pd.DataFrame(rows)
    per_visit = v[["day_obs", "seq_num", "visit_id", "lut_elevation_deg", "lut_rotation_deg",
                   "altitude_deg", "rotator_angle_deg"]].assign(d_el_deg=d_el, d_rot_deg=d_rot)
    for i in range(10):
        per_visit[f"res_b_dof{i}"] = res_b[:, i]
    per_visit.to_parquet(run.path / "per_visit.parquet", index=False)
    for name, d in (("elevation", d_el), ("rotator", d_rot)):
        ok = np.isfinite(d)
        for cut in (0.1, 1.0):
            print(f"|ConsDB - hexapod {name}| > {cut} deg: "
                  f"{np.mean(np.abs(d[ok]) > cut):.4f} of {ok.sum()} visits")
    summary.to_csv(run.path / "lut_check_summary.csv", index=False)

    with PdfPages(run.path / "lut_check.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.05, 0.95, "v23 hexapod LUT: our evaluation against the applied LUT",
                 fontsize=15, weight="bold", va="top")
        text = (
            f"{len(v):,} science visits from {FIRST_NIGHT} to {v.day_obs.max()} with an applied LUT "
            "in value_added (MTHexapod compensationOffset) and ConsDB pointing.\n"
            "A: rubinwork.common.hexapod_lut at the hexapod's own inputs, minus applied "
            "(nonzero where a non-nominal LUT ran).\n"
            "B: the same at the ConsDB elevation and physical rotator angle (the visit-pair "
            "inputs).\n"
            f"C: ts_mthexapod Compensation (commit of {TS_MTHEXAPOD}) minus ours, "
            f"{len(sample)} visits, hexapod inputs.\n"
            "Azimuth and temperature terms: zero in v23. Units µm and deg.\n\n"
            f"Input differences ConsDB - hexapod: elevation median {np.nanmedian(d_el):+.4f}, "
            f"nMAD {nmad(d_el[np.isfinite(d_el)]):.4f} deg; rotator median "
            f"{np.nanmedian(d_rot):+.4f}, nMAD {nmad(d_rot[np.isfinite(d_rot)]):.4f} deg.\n")
        fig.text(0.05, 0.88, text, fontsize=10, va="top", family="monospace", wrap=True)
        fig.text(0.05, 0.55, summary.to_string(index=False, float_format=lambda x: f"{x:.3g}"),
                 fontsize=8, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        for res, name in ((res_a, "A: hexapod inputs"), (res_b, "B: ConsDB inputs")):
            fig, axes = plt.subplots(2, 5, figsize=(11, 6))
            for i, ax in enumerate(axes.ravel()):
                r = res[:, i][np.isfinite(res[:, i])]
                lo, hi = np.percentile(r, [0.5, 99.5])
                if hi - lo == 0:
                    lo, hi = lo - 1e-6, hi + 1e-6
                ax.hist(r, bins=80, range=(lo, hi), color="#0097A7")
                ax.set_yscale("log")
                ax.set_title(f"{DOF_LABELS[i]} ({DOF_UNITS[i]})", fontsize=10)
                ax.tick_params(labelsize=7)
            fig.suptitle(f"Applied LUT minus our evaluation, {name}; 0.5-99.5 pct range",
                         fontsize=11)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        fig, axes = plt.subplots(2, 5, figsize=(11, 6))
        for i, ax in enumerate(axes.ravel()):
            x = d_rot if i >= 5 else d_el
            ok = np.isfinite(x) & np.isfinite(res_b[:, i])
            xl = np.percentile(np.abs(x[ok]), 99.5)
            yl = np.percentile(np.abs(res_b[ok, i]), 99.5)
            ax.hexbin(x[ok], res_b[ok, i], gridsize=40, bins="log", cmap="Blues", mincnt=1,
                      extent=(-xl, xl, -yl, yl))
            ax.set_title(DOF_LABELS[i], fontsize=10)
            ax.set_xlabel("ConsDB - hexapod " + ("rotator" if i >= 5 else "elevation")
                          + " (deg)", fontsize=7)
            ax.tick_params(labelsize=7)
        fig.suptitle("B residual (applied minus ours at ConsDB inputs) against the input "
                     "difference", fontsize=11)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print(summary.to_string(index=False))
    print("wrote", run.path)


if __name__ == "__main__":
    main()
