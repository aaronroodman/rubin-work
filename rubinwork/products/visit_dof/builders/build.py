"""Build one ``visit_dof`` variant: per science visit, need = R(Dev) + Π(Trim + ΔLUT).

    python -m rubinwork.products.visit_dof.builders.build --variant d14s-22_12
"""
import argparse
import datetime
import sys

import numpy as np
import pandas as pd

from ... import catalog, cwfs_science, manifest, value_added
from .. import reader
from ...fitted_smatrix import reader as fsm_reader
from .... import visit_pairs as VP
from ....thermal_focus import lib as tf_lib
from ....thermal_focus import thermal_lut

# Nights the v23 pair sets drop: an offset LUT, the M2 LUT dz of about +1,300 µm
# (20251214, 20251216), and the night of the normalization switch (20260419).
LUT_OFFSET_NIGHTS = tuple(sorted(set(tf_lib.LUT_EPOCH_OFFSET_NIGHTS)
                                 | {20251214, 20251216, 20260419}))


def science_visits(day_obs):
    """Science visits with Trim + ΔLUT in dof0..9, pointing and thermal inputs [µm, deg]."""
    lo, hi = day_obs
    dlut = [f"dlut_dof{k}" for k in range(10)]
    vis = value_added.visits(
        day_obs_range=(lo, hi),
        columns=(["visit_id", "day_obs", "seq_num"] + [f"dof{k}" for k in range(50)] + dlut
                 + list(thermal_lut.VALUE_ADDED_COLUMNS[1:])))
    vis = vis.dropna(subset=dlut)
    for k in range(10):
        vis[f"dof{k}"] = vis[f"dof{k}"] + vis[f"dlut_dof{k}"]
    vis = value_added.join_consdb(vis, groups=("meta", "thermal"))
    need = ["band", "obs_start_mjd", "altitude_deg", "azimuth_deg_consdb", "rotator_angle_deg"]
    sci = vis[vis["img_type"] == "science"].dropna(subset=need).copy()
    for c in need[1:]:
        sci[c] = pd.to_numeric(sci[c]).astype(float)
    return sci[(sci.day_obs >= lo) & (sci.day_obs <= hi)].reset_index(drop=True)


def compute(variant):
    vc = reader.variant_config(variant)
    fsm_name, _, fsm_build = vc["fitted_smatrix"].partition("@")
    fsm_build = fsm_build or catalog.CURRENT
    sch, src = vc["scheme"], vc["trim_source"]
    se = fsm_reader.state_estimator(fsm_name, fsm_build, dof_set=sch["dof_set"],
                                    n_modes=int(sch["n_modes"]))
    same = sch["dof_set"] == src["dof_set"]
    se_src = None if same else fsm_reader.state_estimator(
        fsm_name, fsm_build, dof_set=src["dof_set"], n_modes=int(src["n_modes"]))
    dofs = [int(k) for k in vc["dofs"]]
    sci = science_visits(vc["day_obs"])
    ccd = cwfs_science.load_table("ccd_visits", vc["cwfs_variant"])
    per = VP.need_visits(sci, ccd, se, int(sch["n_modes"]), sch["dof_set"],
                         list(vc["zk_noll"]), dofs, source_estimator=se_src,
                         source_dof_set=src["dof_set"])
    s = sci.set_index("visit_id").loc[per.index]
    lut = thermal_lut.ThermalLUT()
    th50 = lut.dofs_from_value_added(s)
    truss = s[thermal_lut.VALUE_ADDED_COLUMNS[0]].to_numpy(float)
    ok = np.isfinite(th50).all(axis=1) & (truss <= tf_lib.TRUSS_TEMP_MAX_C)
    th_p = VP.project_dofs(np.where(ok[:, None], th50, 0.0), se, int(sch["n_modes"]),
                           source_estimator=se_src)
    epoch = np.full(len(s), "", dtype=object)
    for name, (lo, hi) in vc["epochs"].items():
        epoch[(s.day_obs >= lo).to_numpy() & (s.day_obs <= hi).to_numpy()] = name
    out = pd.DataFrame({
        "visit_id": per.index.to_numpy(), "day_obs": s.day_obs.to_numpy(),
        "seq_num": s.seq_num.to_numpy(), "band": s.band.to_numpy(),
        "obs_start_mjd": s.obs_start_mjd.to_numpy(), "el_deg": s.altitude_deg.to_numpy(),
        "az_deg": s.azimuth_deg_consdb.to_numpy(), "rot_deg": s.rotator_angle_deg.to_numpy(),
        "epoch": epoch.astype(str), "lut_offset_night": s.day_obs.isin(LUT_OFFSET_NIGHTS).to_numpy(),
        "thermal_ok": ok, "truss_temp_c": truss,
        "thermal_v1": lut.v1(*(s[c].to_numpy(float) for c in thermal_lut.VALUE_ADDED_COLUMNS))})
    for k in dofs:
        for name in ("dev", "trim", "need"):
            out[f"{name}_dof{k}"] = per[f"{name}_dof{k}"].to_numpy()
        out[f"thermal_dof{k}"] = np.where(ok, th_p[:, k], np.nan)
    out["resid_rms_um"] = per["resid_rms_um"].to_numpy()
    inputs = {"value_added": f"v1@{catalog.manifest('value_added', 'v1')['build']}",
              "cwfs_science": f"{vc['cwfs_variant']}@"
                              f"{catalog.manifest('cwfs_science', vc['cwfs_variant'])['build']}",
              "fitted_smatrix": f"{fsm_name}@{fsm_build}"}
    config = {**vc, "lut_offset_nights": list(LUT_OFFSET_NIGHTS),
              "truss_temp_max_c": tf_lib.TRUSS_TEMP_MAX_C,
              "n_science_visits": int(len(sci)), "n_visits": int(len(out))}
    return out, config, inputs


def build(variant, build=None, overwrite=False):
    """Compute one variant and write its build directory and manifest."""
    build = build or datetime.datetime.now(datetime.UTC).strftime("%Y%m%d")
    out = reader.build_dir(variant, build)
    if (out / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"{out} already has a manifest; pass --overwrite")
    visits, config, inputs = compute(variant)
    out.mkdir(parents=True, exist_ok=True)
    visits.to_parquet(out / "visits.parquet", index=False)
    manifest.write(out, product=reader.PRODUCT, variant=variant, build=build,
                   config=config, inputs=inputs)
    return out, visits


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rubinwork.products.visit_dof.builders.build",
                                 description="Build one visit_dof variant.")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--build", default=None, help="Build name (default: today, YYYYMMDD)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    out, v = build(args.variant, args.build, args.overwrite)
    print(f"wrote {out}")
    print(v.groupby("epoch").agg(visits=("visit_id", "size"), nights=("day_obs", "nunique"),
                                 lut_offset=("lut_offset_night", "sum"),
                                 thermal_ok=("thermal_ok", "mean")).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
