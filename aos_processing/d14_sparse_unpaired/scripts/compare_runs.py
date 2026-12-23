#!/usr/bin/env python
"""Compare the outputs of two CWFS blitz runs dataset by dataset.

For ``donutBlitzCornerResults`` (per visit), ``zernikes`` (per visit and detector) and
``aggregateAOSVisitTableAvg`` (per visit): pairs the datasets of the two collections by
data ID, then compares every numeric column row by row. Reports, per dataset type, the
data IDs in only one run, rows that differ in count, the fraction of values bit-identical
(NaN matching NaN), and the largest absolute difference per column, in the column's units.
Row order is not guaranteed, so the per-row numbers are only a first look. The decisive
check is `zk_summary`: the aggregate table matched by detector, percentiles of
|Δ zk_deviation_OCS| [µm of wavefront] over all visits and detectors, and the worst visits.

Usage (in the d14_sparse_unpaired environment)::

    scripts/run_in_env.sh python scripts/compare_runs.py --day-obs 20261110 \\
        --ref LSSTCam/runs/aos/cwfs/danish_1_4_0_31efff2/wep_blitz_866b49cd/dv_blitz_9793073c/bin_x2/unpaired/sparse/donutBlitz/all \\
        --new u/roodman/LSSTCam/runs/aos/cwfs/d14_sparse_unpaired/validation_20261110
"""
import argparse

import numpy as np
from lsst.daf.butler import Butler

DATASETS = ("donutBlitzCornerResults", "zernikes", "aggregateAOSVisitTableAvg")


def _numeric(t, name):
    col = t[name]
    v = np.asarray(getattr(col, "value", col))
    if v.dtype.kind not in "fiub":
        return None
    return v.reshape(len(t), -1).astype(float)


def compare_type(b, dt, ref, new, where):
    rr = {r.dataId.required_values: r for r in
          b.registry.queryDatasets(dt, collections=ref, where=where, findFirst=True)}
    nn = {r.dataId.required_values: r for r in
          b.registry.queryDatasets(dt, collections=new, where=where, findFirst=True)}
    both = sorted(set(rr) & set(nn))
    out = dict(n_ref=len(rr), n_new=len(nn), only_ref=len(set(rr) - set(nn)),
               only_new=len(set(nn) - set(rr)), row_mismatch=0, values=0, identical=0,
               cols={})
    for k in both:
        a, c = b.get(rr[k]), b.get(nn[k])
        if len(a) != len(c):
            out["row_mismatch"] += 1
            continue
        for name in a.colnames:
            if name not in c.colnames:
                continue
            x, y = _numeric(a, name), _numeric(c, name)
            if x is None or y is None or x.shape != y.shape:
                continue
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            out["values"] += same.size
            out["identical"] += int(same.sum())
            d = np.abs(x - y)
            d = d[np.isfinite(d)]
            nan_mismatch = int((np.isnan(x) != np.isnan(y)).sum())
            m, nm = out["cols"].get(name, (0.0, 0))
            out["cols"][name] = (max(m, d.max() if d.size else 0.0), nm + nan_mismatch)
    return out


def zk_summary(b, ref, new, where, column="zk_deviation_OCS"):
    """Percentiles of |new − ref| of `column` in aggregateAOSVisitTableAvg, matched by
    visit and detector, µm of wavefront; and the five worst visits."""
    rr = {r.dataId["visit"]: r for r in b.registry.queryDatasets(
        "aggregateAOSVisitTableAvg", collections=ref, where=where, findFirst=True)}
    nn = {r.dataId["visit"]: r for r in b.registry.queryDatasets(
        "aggregateAOSVisitTableAvg", collections=new, where=where, findFirst=True)}
    diffs, worst = [], []
    for v in sorted(set(rr) & set(nn)):
        a, c = b.get(rr[v]), b.get(nn[v])
        a.sort("detector")
        c.sort("detector")
        if list(a["detector"]) != list(c["detector"]):
            continue
        d = np.abs(np.asarray(a[column], float) - np.asarray(c[column], float))
        diffs.append(d.ravel())
        if np.isfinite(d).any():
            worst.append((float(np.nanmax(d)), v))
    d = np.concatenate(diffs)
    d = d[np.isfinite(d)]
    pct = {q: float(np.percentile(d, q)) for q in (50, 90, 99, 99.9)}
    return pct, float((d < 0.01).mean()), d.size, sorted(worst, reverse=True)[:5]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--day-obs", type=int, required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--repo", default="/repo/main")
    a = ap.parse_args(argv)
    b = Butler(a.repo)
    where = f"instrument='LSSTCam' and day_obs={a.day_obs}"
    pct, frac, n, worst = zk_summary(b, a.ref, a.new, where)
    print(f"zk_deviation_OCS |new − ref| (µm of wavefront), {n} values: " + ", ".join(
        f"{q} pct {v:.2e}" for q, v in pct.items())
        + f"; fraction < 0.01 µm {frac:.4f} (dimensionless)")
    print("    worst visits (max |Δ| µm, visit):", [(round(m, 3), v) for m, v in worst])
    for dt in DATASETS:
        o = compare_type(b, dt, a.ref, a.new, where)
        frac = o["identical"] / o["values"] if o["values"] else float("nan")
        print(f"{dt}: {o['n_ref']} in ref, {o['n_new']} in new, {o['only_ref']} only in ref, "
              f"{o['only_new']} only in new, {o['row_mismatch']} with a different row count; "
              f"{o['identical']} of {o['values']} numeric values bit-identical "
              f"({frac:.6f}, dimensionless)")
        worst = sorted(((m, nm, c) for c, (m, nm) in o["cols"].items()), reverse=True)
        for m, nm, c in worst[:8]:
            if m > 0 or nm:
                print(f"    {c}: max |difference| {m:.3g} (column units), NaN mismatches {nm}")


if __name__ == "__main__":
    main()
