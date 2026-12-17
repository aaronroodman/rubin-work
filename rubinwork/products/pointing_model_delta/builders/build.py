"""Build one ``pointing_model_delta`` variant: TPOINT term changes for a LUT pointing change.

    python -m rubinwork.products.pointing_model_delta.builders.build --variant v24-el4-visits
"""
import argparse
import datetime
import sys

import numpy as np
import pandas as pd

from ... import catalog, manifest
from ... import lut_astrometry
from ... import value_added
from .. import reader

# Each term's effect as an equivalent collOffset, per unit term value [arcsec per arcsec].
SHAPES = {
    "CA": ("ca", lambda e: np.ones_like(e)),
    "IA": ("ca", np.cos),
    "NPAE": ("ca", np.sin),
    "IE": ("ce", lambda e: np.ones_like(e)),
    "TF": ("ce", lambda e: -np.cos(e)),
}
TERM_ORDER = ["IA", "IE", "CA", "NPAE", "AN", "AW", "TF"]


def visit_weights(grid, vc):
    v = value_added.reader.visits(tuple(vc["visit_day_obs"]),
                                  columns=[f"dlut_dof{i}" for i in range(10)])
    v = value_added.reader.join_consdb(v, groups=("meta",))
    v = v[(v.img_type == "science") & v.altitude_deg.notna() & v.rotator_angle_deg.notna()]
    dl = v[[f"dlut_dof{i}" for i in range(10)]].abs().max(axis=1).fillna(0)
    v = v[dl < 1e-6]                       # the v23 LUT only
    hw = vc["cell_half_width"]
    n = np.zeros(len(grid))
    el, rot = v.altitude_deg.to_numpy(), v.rotator_angle_deg.to_numpy()
    for k, (e, r) in enumerate(zip(grid.el, grid.rot)):
        n[k] = np.sum((np.abs(el - e) <= hw["el"]) & (np.abs(rot - r) <= hw["rot"]))
    return n, len(v)


def write_mod(path, model, caption):
    lines = [caption, "T    0   0.0000    0.000   0.0000"]
    lines += [f"  {t:<10s} {model[t]:+.4f}" for t in TERM_ORDER if t in model]
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def compute(variant):
    vc = reader.variant_config(variant)
    la = vc["lut_astrometry"]
    s = lut_astrometry.load_table("summary", la["variant"], la["build"])
    n_visits = None
    if vc["weight"] == "visits":
        w, n_visits = visit_weights(s, vc)
    else:
        w = np.ones(len(s))
    e = np.deg2rad(s.el.to_numpy())

    delta = {}
    fit = {"ca": np.zeros(len(s)), "ce": np.zeros(len(s))}
    sw = np.sqrt(w)
    for comp in ("ca", "ce"):
        terms = [t for t in vc["terms"] if SHAPES[t][0] == comp]
        X = np.column_stack([SHAPES[t][1](e) for t in terms])
        coef, *_ = np.linalg.lstsq(X * sw[:, None], s[comp].to_numpy() * sw, rcond=None)
        delta.update(dict(zip(terms, coef)))
        fit[comp] = X @ coef

    cur = vc["current_model"]
    names = [t for t in TERM_ORDER if t in cur or t in delta]
    terms = pd.DataFrame({"term": names,
                          "current": [cur.get(t, 0.0) for t in names],
                          "delta": [delta.get(t, 0.0) for t in names]})
    terms["new"] = terms.current + terms.delta
    resid = s[["el", "rot", "ca", "ce"]].assign(
        weight=w, ca_fit=fit["ca"], ce_fit=fit["ce"],
        ca_resid=s.ca - fit["ca"], ce_resid=s.ce - fit["ce"])

    def wrms(x):
        return float(np.sqrt(np.sum(w * x ** 2) / np.sum(w)))
    config = {**vc, "n_visits": n_visits,
              "wrms_before": {c: wrms(s[c].to_numpy()) for c in ("ca", "ce")},
              "wrms_after": {c: wrms(resid[f"{c}_resid"].to_numpy()) for c in ("ca", "ce")}}
    inputs = {"lut_astrometry": f"{la['variant']}@{la['build']}"}
    if n_visits is not None:
        inputs["value_added"] = f"{value_added.reader.PRODUCT_VARIANT}@current (weights)"
    return terms, resid, config, inputs


def build(variant, build=None, overwrite=False):
    """Compute one variant and write its build directory and manifest."""
    build = build or datetime.datetime.now(datetime.UTC).strftime("%Y%m%d")
    out = reader.build_dir(variant, build)
    if (out / "manifest.json").exists() and not overwrite:
        raise FileExistsError(f"{out} already has a manifest; pass --overwrite")
    terms, resid, config, inputs = compute(variant)
    out.mkdir(parents=True, exist_ok=True)
    terms.to_parquet(out / "terms.parquet", index=False)
    resid.to_parquet(out / "residual.parquet", index=False)
    write_mod(out / "pointing_model.mod", dict(zip(terms.term, terms.new)),
              f"pointing_model_delta {variant}@{build}: {config['current_model_source']} "
              f"plus the {config['lut_astrometry']['variant']} LUT change")
    manifest.write(out, product=reader.PRODUCT, variant=variant, build=build,
                   config=config, inputs=inputs)
    return out, terms, config


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m rubinwork.products.pointing_model_delta.builders.build",
        description="Build pointing_model_delta variants.")
    ap.add_argument("--variant", nargs="+", required=True)
    ap.add_argument("--build", default=None, help="Build name (default: today, YYYYMMDD)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    for variant in args.variant:
        out, terms, config = build(variant, args.build, args.overwrite)
        print(f"wrote {out}")
        print(terms.to_string(index=False, float_format="%+.3f"))
        print(f"weighted rms [arcsec] before {config['wrms_before']}, after {config['wrms_after']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
