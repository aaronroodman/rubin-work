#!/usr/bin/env python
"""Check the per-sensor WCS offsets in the ``zernikes`` metadata against RubinTV.

Reads ``meta["intra"]["wcs"]`` and ``meta["extra"]["wcs"]`` of every ``zernikes``
dataset of a run (ts_wep branch ``d14_sparse_unpaired_wcs``) and reports:

- how many sensors carry the offsets, by ``wcs_status``;
- per visit, the mean sky offset of the sensors with ``wcs_status == "ok"`` against the
  RubinTV pointing offset of the same exposure (value_added ``pointing``; both raw minus
  refit, east and north [arcsec]): Huber line, Pearson r, Spearman rho, n, and the nMAD
  of the difference;
- per sensor, the field-angle offset in CCS less its visit's sensor mean [arcsec]: a
  sensor whose true position differs from the camera model shows a constant term.

Writes ``wcs_meta.parquet`` (one row per sensor and visit), ``wcs_meta_check.txt`` and
``wcs_meta_check.pdf`` to ``--out``.

Usage (in the d14_sparse_unpaired environment)::

    scripts/run_in_env.sh python scripts/wcs_meta_check.py --day-obs 20261110 \\
        --collection u/roodman/LSSTCam/runs/aos/cwfs/d14_sparse_unpaired/validation_wcs_20261110 \\
        --out /sdf/group/rubin/u/roodman/LSST/aos_processing/d14_sparse_unpaired/runs/validation_wcs_20261110
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from lsst.daf.butler import Butler
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

from rubinwork.common.utils import nmad
from rubinwork.products.value_added import reader as va

OFFSET_KEYS = ("wcs_dx_pix", "wcs_dy_pix", "wcs_dthx_ccs_arcsec", "wcs_dthy_ccs_arcsec",
               "wcs_dra_cosdec_arcsec", "wcs_ddec_arcsec", "wcs_rot_arcsec", "wcs_scale_ppm")


def read_meta(butler, collection, day_obs):
    rows = []
    refs = butler.query_datasets("zernikes", collections=collection,
                                 where=f"instrument = 'LSSTCam' and day_obs = {day_obs}", find_first=True, limit=None)
    for ref in refs:
        meta = butler.get(ref).meta
        for side in ("intra", "extra"):
            entry = meta.get(side) or {}
            row = dict(visit=ref.dataId["visit"], detector=ref.dataId["detector"], side=side,
                       det_name=entry.get("det_name"), has_side=bool(entry),
                       has_wcs="wcs" in entry)
            row.update(entry.get("wcs", {}))
            rows.append(row)
    return len(refs), pd.DataFrame(rows)


def rubintv_pointing(visits):
    con = va.open_db()
    ids = ",".join(str(int(v)) for v in visits)
    return con.execute(
        "SELECT visit_id AS visit, pointing_dra_cosdec_arcsec, rtv_delta_dec_arcsec "
        f"FROM visit_telemetry WHERE visit_id IN ({ids})").df()


def huber(x, y):
    fit = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
    return fit.params, fit.bse


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--day-obs", type=int, required=True)
    ap.add_argument("--collection", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    n_tables, df = read_meta(Butler("/repo/main"), a.collection, a.day_obs)
    df.to_parquet(a.out / "wcs_meta.parquet")
    lines = [f"collection {a.collection}, day_obs {a.day_obs}",
             f"zernikes datasets: {n_tables}; sides with donuts: {int(df.has_side.sum())}; "
             f"sides with wcs meta: {int(df.has_wcs.sum())}"]
    if "wcs_status" in df:
        lines.append("wcs_status counts (sensors):")
        lines += [f"  {k}: {v}" for k, v in df.wcs_status.value_counts(dropna=False).items()]
    ok = df[df.get("wcs_status") == "ok"].copy()
    if len(ok):
        lines.append(f"wcs_n_match over ok sensors: median {ok.wcs_n_match.median():.0f}, "
                     f"5-95% {ok.wcs_n_match.quantile(.05):.0f}-{ok.wcs_n_match.quantile(.95):.0f}")
        for k in OFFSET_KEYS:
            q = ok[k].quantile([.05, .5, .95]).values
            lines.append(f"  {k}: median {q[1]:+.3f}, 5-95% {q[0]:+.3f} to {q[2]:+.3f}")

    # Visit mean of the ok sensors against RubinTV (both raw minus refit).
    vm = ok.groupby("visit").agg(n_sensor=("wcs_status", "size"),
                                 east=("wcs_dra_cosdec_arcsec", "mean"),
                                 north=("wcs_ddec_arcsec", "mean")).reset_index()
    rtv = rubintv_pointing(vm.visit)
    m = vm.merge(rtv, on="visit").dropna()
    m = m[m.n_sensor >= 6]
    lines.append(f"\nvisit mean of >= 6 ok sensors vs RubinTV: n = {len(m)} visits "
                 f"(of {len(vm)} with any ok sensor; {rtv.dropna().shape[0]} with RubinTV)")
    pairs = (("east", "pointing_dra_cosdec_arcsec", "east, RA cos Dec"),
             ("north", "rtv_delta_dec_arcsec", "north, Dec"))
    for col, rcol, label in pairs:
        if len(m) < 5:
            break
        (b0, b1), (e0, e1) = huber(m[rcol].values, m[col].values)
        r, _ = stats.pearsonr(m[rcol], m[col])
        rho, _ = stats.spearmanr(m[rcol], m[col])
        d = m[col] - m[rcol]
        lines.append(f"  {label}: CWFS = {b0:+.3f} ± {e0:.3f} arcsec + ({b1:.4f} ± {e1:.4f}) x RubinTV "
                     f"(Huber); Pearson r = {r:.4f}, Spearman rho = {rho:.4f}, n = {len(m)}; "
                     f"CWFS - RubinTV median {d.median():+.3f} arcsec, nMAD {nmad(d.values):.3f} arcsec")

    # Per sensor, the CCS field-angle offset less its visit's sensor mean.
    for k in ("wcs_dthx_ccs_arcsec", "wcs_dthy_ccs_arcsec"):
        ok[k + "_res"] = ok[k] - ok.groupby("visit")[k].transform("mean")
    lines.append("\nper sensor, CCS field-angle offset less the visit sensor mean [arcsec]:")
    lines.append("  det_name   n    x median  x nMAD   y median  y nMAD")
    for name, g in ok.groupby("det_name"):
        x, y = g.wcs_dthx_ccs_arcsec_res, g.wcs_dthy_ccs_arcsec_res
        lines.append(f"  {name:8s} {len(g):4d}  {x.median():+8.3f} {nmad(x.values):7.3f}  "
                     f"{y.median():+8.3f} {nmad(y.values):7.3f}")

    text = "\n".join(lines)
    (a.out / "wcs_meta_check.txt").write_text(text + "\n")
    print(text)

    with PdfPages(a.out / "wcs_meta_check.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.96, text, va="top", family="monospace", fontsize=7)
        pdf.savefig(fig)
        plt.close(fig)
        if len(m) >= 5:
            fig, axs = plt.subplots(1, 2, figsize=(11, 5.5))
            lo, hi = np.percentile(np.r_[m.east, m.north, m.pointing_dra_cosdec_arcsec,
                                         m.rtv_delta_dec_arcsec], [0.5, 99.5])
            pad = 0.05 * (hi - lo)
            for ax, (col, rcol, label) in zip(axs, pairs):
                ax.scatter(m[rcol], m[col], s=8)
                ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.5", lw=1)
                ax.set(xlim=(lo - pad, hi + pad), ylim=(lo - pad, hi + pad), aspect="equal",
                       xlabel=f"RubinTV pointing offset, {label} [arcsec]",
                       ylabel=f"CWFS sensor-mean WCS offset, {label} [arcsec]")
            fig.suptitle(f"Raw minus refit WCS offset: CWFS sensor mean vs RubinTV, {a.day_obs}")
            pdf.savefig(fig)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 7))
        for name, g in ok.groupby("det_name"):
            ax.scatter(g.wcs_dthx_ccs_arcsec_res, g.wcs_dthy_ccs_arcsec_res, s=4, label=name)
        lim = np.nanpercentile(np.abs(np.r_[ok.wcs_dthx_ccs_arcsec_res,
                                            ok.wcs_dthy_ccs_arcsec_res]), 99.5) if len(ok) else 1
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal",
               xlabel="field-angle offset less visit mean, CCS x [arcsec]",
               ylabel="field-angle offset less visit mean, CCS y [arcsec]",
               title=f"Per-sensor WCS offset less the visit mean of the CWFS sensors, {a.day_obs}")
        ax.legend(markerscale=3, fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
