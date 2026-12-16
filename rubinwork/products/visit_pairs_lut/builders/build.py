"""Build one ``visit_pairs_lut`` variant: pairs, the ΔLUT fit, a candidate LUT, manifest.

Run: ``python -m rubinwork.products.visit_pairs_lut.builders.build --variant v23post-el22_12-rot5_5``
"""
import argparse
import datetime
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml

from ... import catalog, manifest
from .. import reader
from ... import cwfs_science
from ... import value_added
from ...fitted_smatrix import reader as fsm_reader
from .... import visit_pairs as VP
from ....common import hexapod_lut
from ....thermal_focus import lib as tf_lib

# Hexapod CSC axis -> 50-DOF index, per hexapod (value_added lut_dof order z, x, y, u, v).
AXIS_DOF = {"m2": {"z": 0, "x": 1, "y": 2, "u": 3, "v": 4},
            "camera": {"z": 5, "x": 6, "y": 7, "u": 8, "v": 9}}
SUBCONFIG = {"m2": "m2_config", "camera": "camera_config"}
# Nights near the LUT changes, dropped as in aos/rotator_pairs (cross_term.py).
EXTRA_EXCLUDE_NIGHTS = (20251214, 20251216, 20260419)


def _current(product, variant):
    return catalog.manifest(product, variant)["build"]


def science_visits(day_obs):
    """Science visits with Trim + ΔLUT in dof0..9 and ConsDB pointing [µm, deg]."""
    lo, hi = day_obs
    trim = [f"dof{k}" for k in range(50)]
    dlut = [f"dlut_dof{k}" for k in range(10)]
    vis = value_added.visits(day_obs_range=(lo, hi),
                             columns=["visit_id", "day_obs", "seq_num"] + trim + dlut)
    vis = vis.dropna(subset=dlut)
    for k in range(10):
        vis[f"dof{k}"] = vis[f"dof{k}"] + vis[f"dlut_dof{k}"]
    vis = value_added.join_consdb(vis, groups=("meta",))
    need = ["band", "obs_start_mjd", "altitude_deg", "azimuth_deg_consdb", "rotator_angle_deg"]
    sci = vis[vis["img_type"] == "science"].dropna(subset=need).copy()
    for c in need[1:]:
        sci[c] = pd.to_numeric(sci[c]).astype(float)
    drop = set(tf_lib.LUT_EPOCH_OFFSET_NIGHTS) | set(EXTRA_EXCLUDE_NIGHTS)
    return sci[(sci.day_obs >= lo) & (sci.day_obs <= hi) & ~sci.day_obs.isin(drop)]


def fit_axis(pairs, terms, y_col):
    """Huber fit of Δneed on [1, ΔB] with night-clustered covariance; native units."""
    y = pairs[y_col].to_numpy(float)
    ok = np.isfinite(y)
    p = pairs[ok]
    dB = (hexapod_lut.poly_design(p.el_2_deg, p.rot_2_deg, terms)
          - hexapod_lut.poly_design(p.el_1_deg, p.rot_1_deg, terms))
    X = np.column_stack([np.ones(len(p)), dB])
    res = sm.RLM(y[ok], X, M=sm.robust.norms.HuberT()).fit()
    cov = VP.huber_cluster_cov(X, y[ok], p.day_obs.to_numpy(), res.params, res.scale)
    coef, cov_n = hexapod_lut.scaled_to_native(res.params[1:], cov[1:, 1:], terms)
    resid = y[ok] - X @ res.params
    summary = {"n_pairs": int(len(p)), "n_nights": int(p.day_obs.nunique()),
               "n_terms": len(terms), "intercept": float(res.params[0]),
               "huber_scale": float(res.scale),
               "nmad_resid": float(1.4826 * np.median(np.abs(resid - np.median(resid))))}
    return coef, cov_n, summary


def compute(variant):
    vc = reader.variant_config(variant)
    fsm_name, _, fsm_build = vc["fitted_smatrix"].partition("@")
    fsm_build = fsm_build or catalog.CURRENT

    def estimator(scheme):
        return fsm_reader.state_estimator(fsm_name, fsm_build, dof_set=scheme["dof_set"],
                                          n_modes=int(scheme["n_modes"]))

    sci = science_visits(vc["day_obs"])
    ccd = cwfs_science.load_table("ccd_visits", vc["cwfs_variant"])
    cuts = {k: {kk: tuple(float(x) for x in vv) for kk, vv in vc[k].items()}
            for k in ("el_cuts", "rot_cuts")}
    args = (float(vc["max_dt_min"]), cuts["el_cuts"], cuts["rot_cuts"], list(vc["zk_noll"]))
    el_s, rot_s = vc["elevation_scheme"], vc["rotator_scheme"]
    # The Trim is on the 22 DOF; a reduced scheme gets it projected into its kept DOF.
    src = vc["trim_source"]
    se_src = estimator(src)

    def pairs_for(scheme, dofs):
        same = scheme["dof_set"] == src["dof_set"]
        return VP.need_pairs(sci, ccd, se_src if same else estimator(scheme),
                             int(scheme["n_modes"]), scheme["dof_set"], *args, dofs,
                             source_estimator=None if same else se_src,
                             source_dof_set=src["dof_set"])

    p_el = pairs_for(el_s, list(range(10)))
    p_rot = p_el if rot_s == el_s else pairs_for(rot_s, list(range(5, 10)))
    # A pair in both sets is kept once, as an elevation pair (need_pairs keeps the first).
    pairs = pd.concat([p_el[p_el.kind == "elevation"].assign(scheme=el_s["dof_set"]),
                       p_rot[p_rot.kind == "rotator"].assign(scheme=rot_s["dof_set"])],
                      ignore_index=True)

    base = hexapod_lut.load_config(tag=vc["base_lut_tag"])
    coef_rows, cov_rows, summ_rows = [], [], []
    candidate = {}
    for hexa in ("camera", "m2"):
        sub = base[SUBCONFIG[hexa]]
        if hexa == "camera":
            use = pairs
        else:
            use = pairs[(pairs.kind == "elevation") | pairs.in_both]
        new_coeffs = []
        for ai, axis in enumerate(hexapod_lut.AXES):
            c0 = np.asarray(sub["elevation_rotation_coeffs"][ai], float)
            if axis not in AXIS_DOF[hexa]:  # w: not a DOF
                new_coeffs.append(c0.tolist())
                continue
            dof = AXIS_DOF[hexa][axis]
            if hexa == "camera":
                terms = hexapod_lut.poly_terms(
                    c0.shape, rotation=axis not in vc["camera_elevation_only_axes"])
            else:
                terms = [(i, 0) for i in range(1, int(vc["m2_elevation_degree"]) + 1)]
            coef, cov, summary = fit_axis(use, terms, f"d_need_dof{dof}")
            # Constant: Δ = 0 at the anchor (elevation, rotator), since pairs fix only
            # differences.
            e0, t0 = (float(x) for x in vc["anchor"])
            x0 = hexapod_lut.poly_design([e0], [t0], terms)[0] * np.array(
                [hexapod_lut.POLY_SCALE_DEG ** (i + j) for i, j in terms])
            const = -float(x0 @ coef)
            const_err = float(np.sqrt(x0 @ cov @ x0))
            shape = (max(c0.shape[0], max(i for i, _ in terms) + 1),
                     max(c0.shape[1], max(j for _, j in terms) + 1))
            c_new = np.zeros(shape)
            c_new[:c0.shape[0], :c0.shape[1]] = c0
            c_new[0, 0] += const
            coef_rows.append({"hexapod": hexa, "axis": axis, "dof": dof, "i": 0, "j": 0,
                              "coeff": const, "err": const_err,
                              "base_coeff": float(c0[0, 0])})
            for (i, j), c, e in zip(terms, coef, np.sqrt(np.diag(cov))):
                c_new[i, j] += c
                coef_rows.append({"hexapod": hexa, "axis": axis, "dof": dof, "i": i, "j": j,
                                  "coeff": c, "err": e, "base_coeff": float(
                                      c0[i, j]) if i < c0.shape[0] and j < c0.shape[1]
                                  else 0.0})
            for a, ta in enumerate(terms):
                for b, tb in enumerate(terms):
                    cov_rows.append({"hexapod": hexa, "axis": axis, "i_a": ta[0], "j_a": ta[1],
                                     "i_b": tb[0], "j_b": tb[1], "cov": cov[a, b]})
            summ_rows.append({"hexapod": hexa, "axis": axis, "dof": dof,
                              "constant": const, **summary})
            new_coeffs.append(c_new.tolist())
        candidate[SUBCONFIG[hexa]] = {"elevation_rotation_coeffs": new_coeffs}

    tables = {"pairs": pairs, "delta_coeffs": pd.DataFrame(coef_rows),
              "delta_cov": pd.DataFrame(cov_rows), "fit_summary": pd.DataFrame(summ_rows)}
    inputs = {"value_added": f"v1@{_current('value_added', 'v1')}",
              "cwfs_science": f"{vc['cwfs_variant']}@"
                              f"{_current('cwfs_science', vc['cwfs_variant'])}",
              "fitted_smatrix": f"{fsm_name}@{fsm_build}"}
    config = {**vc, "n_science_visits": int(len(sci)),
              "polynomial_scale_deg": hexapod_lut.POLY_SCALE_DEG}
    return tables, candidate, config, inputs


def build(variant, build=None, overwrite=False):
    """Compute one variant and write its build directory and manifest."""
    build = build or datetime.datetime.now(datetime.UTC).strftime("%Y%m%d")
    out = reader.build_dir(variant, build)
    if (out / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"{out} already has a manifest; pass --overwrite")
    tables, candidate, config, inputs = compute(variant)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    with open(out / "lut_candidate.yaml", "w") as f:
        f.write(f"# {reader.PRODUCT} {variant}@{build}: base LUT "
                f"(ts_config_mttcs {config['base_lut_tag']}) elevation_rotation_coeffs plus "
                f"the fitted change, which is zero at elevation, rotator = "
                f"{config['anchor']} deg.\n")
        yaml.safe_dump(candidate, f, default_flow_style=None, width=100)
    manifest.write(out, product=reader.PRODUCT, variant=variant, build=build,
                   config=config, inputs=inputs)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m rubinwork.products.visit_pairs_lut.builders.build",
        description="Build one visit_pairs_lut variant.")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--build", default=None, help="Build name (default: today, YYYYMMDD)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    out = build(args.variant, args.build, args.overwrite)
    print(f"wrote {out}")
    print(pd.read_parquet(out / "fit_summary.parquet").to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
