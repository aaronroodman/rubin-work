"""Build one ``dlut_maps`` variant: median need per (El, RotAng) bin, anchored at (70, 0).

    python -m rubinwork.products.dlut_maps.builders.build --variant v23post-22_12
"""
import argparse
import datetime
import sys

import numpy as np
import pandas as pd

from ... import catalog, manifest
from ... import visit_dof
from .. import reader


def _wmedian(x_sorted, w_sorted):
    """Weighted medians, one per row of ``w_sorted``; ``x_sorted`` ascending."""
    c = np.cumsum(w_sorted, axis=1)
    i = (c < 0.5 * c[:, -1:]).sum(axis=1)
    # A resample that draws none of the bin's nights has no median.
    return np.where(c[:, -1] > 0, x_sorted[np.minimum(i, len(x_sorted) - 1)], np.nan)


def compute(variant):
    vc = reader.variant_config(variant)
    vd_build = catalog.manifest("visit_dof", vc["visit_dof"])["build"]
    v = visit_dof.load_table("visits", vc["visit_dof"], vd_build)
    v = v[v.epoch == vc["epoch"]]
    if vc["drop_lut_offset_nights"]:
        v = v[~v.lut_offset_night]
    v = v.reset_index(drop=True)
    el_e, rot_e = np.asarray(vc["el_edges"], float), np.asarray(vc["rot_edges"], float)
    ie = np.digitize(v.el_deg, el_e) - 1
    ir = np.digitize(v.rot_deg, rot_e) - 1
    inside = (ie >= 0) & (ie < len(el_e) - 1) & (ir >= 0) & (ir < len(rot_e) - 1)
    a_el, a_rot = (float(x) for x in vc["anchor"])
    anchor = (int(np.digitize(a_el, el_e) - 1), int(np.digitize(a_rot, rot_e) - 1))
    nights, night_i = np.unique(v.day_obs, return_inverse=True)
    rng = np.random.default_rng(int(vc["seed"]))
    n_boot = int(vc["n_boot"])
    # Night weights per resample: how often each night is drawn.
    W = np.stack([np.bincount(rng.integers(0, len(nights), len(nights)), minlength=len(nights))
                  for _ in range(n_boot)]).astype(float)
    dofs = sorted(int(c[len("need_dof"):]) for c in v.columns if c.startswith("need_dof"))
    thermal = set(int(k) for k in vc["thermal_dofs"])
    rows = []
    for k in dofs:
        corr = k in thermal
        y = v[f"need_dof{k}"].to_numpy(float)
        use = inside & np.isfinite(y)
        if corr:
            use &= v.thermal_ok.to_numpy()
            t = v[f"thermal_dof{k}"].to_numpy(float)
            y_c = y - t
        else:
            y_c = y
        cells = {}
        keys = pd.Series(list(zip(ie[use], ir[use])), index=np.nonzero(use)[0])
        for key, idx in keys.groupby(keys).groups.items():
            idx = np.asarray(idx)
            if len(idx) < int(vc["min_visits"]) and key != anchor:
                continue
            o = np.argsort(y_c[idx])
            xs, ws = y_c[idx][o], W[:, night_i[idx][o]]
            cells[key] = (idx, np.median(y_c[idx]), _wmedian(xs, ws))
        if anchor not in cells:
            raise ValueError(f"{variant} DOF {k}: no visits in the anchor bin")
        _, a_med, a_boot = cells[anchor]
        for (i, j), (idx, med, boot) in cells.items():
            if len(idx) < int(vc["min_visits"]):
                continue
            ok = np.isfinite(boot)
            r = {"dof": k, "el_lo": el_e[i], "el_hi": el_e[i + 1], "rot_lo": rot_e[j],
                 "rot_hi": rot_e[j + 1], "n": len(idx),
                 "n_nights": int(len(np.unique(night_i[idx]))),
                 "el_mean": float(v.el_deg.to_numpy()[idx].mean()),
                 "rot_mean": float(v.rot_deg.to_numpy()[idx].mean()),
                 "median": float(med), "median_err": float(np.std(boot[ok])),
                 "dlut": float(med - a_med), "dlut_err": float(np.std((boot - a_boot)[ok])),
                 "anchor": (i, j) == anchor, "thermal_corrected": corr}
            if corr:
                r["median_uncorrected"] = float(np.median(y[idx]))
                r["thermal_median"] = float(np.median(t[idx]))
            rows.append(r)
    maps = pd.DataFrame(rows)
    inputs = {"visit_dof": f"{vc['visit_dof']}@{vd_build}"}
    config = {**vc, "n_visits": int(len(v)), "n_nights": int(len(nights)),
              "anchor_bin": [float(el_e[anchor[0]]), float(el_e[anchor[0] + 1]),
                             float(rot_e[anchor[1]]), float(rot_e[anchor[1] + 1])]}
    return maps, config, inputs


def build(variant, build=None, overwrite=False):
    """Compute one variant and write its build directory and manifest."""
    build = build or datetime.datetime.now(datetime.UTC).strftime("%Y%m%d")
    out = reader.build_dir(variant, build)
    if (out / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"{out} already has a manifest; pass --overwrite")
    maps, config, inputs = compute(variant)
    out.mkdir(parents=True, exist_ok=True)
    maps.to_parquet(out / "maps.parquet", index=False)
    manifest.write(out, product=reader.PRODUCT, variant=variant, build=build,
                   config=config, inputs=inputs)
    return out, maps, config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rubinwork.products.dlut_maps.builders.build",
                                 description="Build dlut_maps variants.")
    ap.add_argument("--variant", nargs="+", required=True)
    ap.add_argument("--build", default=None, help="Build name (default: today, YYYYMMDD)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    for variant in args.variant:
        out, maps, config = build(variant, args.build, args.overwrite)
        a = maps[maps.anchor]
        print(f"wrote {out}: {config['n_visits']} visits, {config['n_nights']} nights, "
              f"{maps.groupby('dof').size().min()}-{maps.groupby('dof').size().max()} bins "
              f"per DOF, anchor bin {config['anchor_bin']} deg with "
              f"{a.n.min()}-{a.n.max()} visits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
