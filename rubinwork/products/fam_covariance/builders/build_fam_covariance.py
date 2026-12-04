"""Build one ``fam_covariance`` variant: per-side DZ fits, then the two covariances.

Steps, all inside the build directory's ``_work/``:

1. The program's FAM triplets that pass ``visit_quality_pass``, from the fam_tables
   visits table.
2. Three donut tables with one row group per triplet, the layout the external fitter
   streams: ``both`` (the donut table as built), ``intra`` and ``extra`` (each side's
   Zernikes, intrinsic and field position relabelled to the unsuffixed column names).
3. ``lsst.ts.intrinsic.wavefront.dz_fitting.run_double_zernike_fits`` on each table in
   OCS and CCS, in parallel.
4. ``side_dz``, then the ``ie`` and ``d2`` covariances (see the package docstring).

Usage::

    python -m rubinwork.products.fam_covariance.builders.build_fam_covariance \\
        --variant d14s-T614 --build 20261204 --workers 6
"""

import argparse
import datetime
import multiprocessing
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from rubinwork.common.utils import nmad
from rubinwork.products import catalog, manifest, value_added
from rubinwork.products import fam_covariance as fc

SIDES = ("both", "intra", "extra")
FRAMES = ("OCS", "CCS")


def side_table(src, keep, out, side):
    """Write the donut table of one side, one row group per kept triplet."""
    pf = pq.ParquetFile(src)
    base = ["day_obs", "seq_num", "detector", "blur", "used"]
    per = [f"{q}_{f}" for f in FRAMES for q in ("zk", "zk_intrinsic", "thx", "thy")]
    cols = base + (per if side == "both" else [f"{c}_{side}" for c in per]
                   + [f"blur_{side}"])
    writer = None
    for i in range(pf.num_row_groups):
        rg = pf.read_row_group(i, columns=["day_obs", "seq_num"])
        key = (int(rg.column(0)[0].as_py()), int(rg.column(1)[0].as_py()))
        if key not in keep:
            continue
        t = pf.read_row_group(i, columns=[c for c in cols if c in pf.schema_arrow.names])
        if side != "both":
            t = t.drop_columns(["blur"])
            t = t.rename_columns([c[:-len(side) - 1] if c.endswith(f"_{side}") else c
                                  for c in t.column_names])
        if writer is None:
            writer = pq.ParquetWriter(out, t.schema)
        writer.write_table(t, row_group_size=len(t) + 1)
    writer.close()


def _fit(job):
    from lsst.ts.intrinsic.wavefront.dz_fitting import run_double_zernike_fits
    table, visits, frame, out = job
    run_double_zernike_fits(input_file=table, coord_sys=frame, output_file=out,
                            visits_file=visits)
    return out


def second_differences(side_dz, vis, trim, frame, cols, max_gap_min):
    """x[i+1] - 2 x[i] + x[i-1] of the combined DZ over trios of consecutive triplets.

    A trio is kept when its three triplets are on one night, t(i+1) - t(i-1) is at most
    `max_gap_min` minutes, and the Trim of all 50 DoF is the same for the three, so they
    sit in one FAM block.

    Parameters
    ----------
    side_dz : `pandas.DataFrame`
        The ``side_dz`` table.
    vis : `pandas.DataFrame`
        FAM visits table rows of the triplets, with ``mjd``.
    trim : `pandas.DataFrame`
        Value-added ``visits`` rows with ``dof0`` to ``dof49``.
    frame : {'OCS', 'CCS'}
    cols : `list` [`str`]
        The ``dz_z{j}_c{k}`` columns.
    max_gap_min : `float`
        Largest t(i+1) - t(i-1), minutes.

    Returns
    -------
    d2 : `pandas.DataFrame`
        One row per trio: ``day_obs`` and ``seq_num`` of the middle triplet, and the
        second difference of every column, µm of wavefront.
    """
    key = ["day_obs", "seq_num"]
    x = (side_dz[(side_dz.side == "both") & (side_dz.frame == frame)]
         .merge(vis[key + ["mjd"]], on=key).merge(trim, on=key, how="left")
         .sort_values(["day_obs", "mjd"]).reset_index(drop=True))
    tr = x[[f"dof{i}" for i in range(50)]].to_numpy(float)
    X = x[cols].to_numpy(float)
    i = np.arange(1, len(x) - 1)
    ok = ((x.day_obs.values[i - 1] == x.day_obs.values[i + 1])
          & ((x.mjd.values[i + 1] - x.mjd.values[i - 1]) * 1440 <= max_gap_min)
          & np.all(tr[i - 1] == tr[i], axis=1) & np.all(tr[i + 1] == tr[i], axis=1))
    i = i[ok]
    out = pd.DataFrame(X[i + 1] - 2 * X[i] + X[i - 1], columns=cols)
    return pd.concat([x.loc[i, key].reset_index(drop=True), out], axis=1)


def robust_cov(Z):
    """Robust covariance of the columns of Z: nMAD^2 diagonal, sum/difference off-diagonal."""
    p = Z.shape[1]
    s = np.array([nmad(Z[:, a]) for a in range(p)])
    C = np.diag(s ** 2)
    for a in range(p):
        for b in range(a + 1, p):
            C[a, b] = C[b, a] = (nmad(Z[:, a] + Z[:, b]) ** 2
                                 - nmad(Z[:, a] - Z[:, b]) ** 2) / 4
    return C


def long_tables(method, frame, labels, C, n, offsets=None):
    """terms and covariance rows for one (method, frame)."""
    s = np.sqrt(np.diag(C))
    terms = pd.DataFrame(dict(method=method, frame=frame, k=[k for k, _ in labels],
                              j=[j for _, j in labels], sigma_um=s, n=n,
                              offset_um=np.nan if offsets is None else offsets))
    ia, ib = np.triu_indices(len(labels))
    cov = pd.DataFrame(dict(method=method, frame=frame,
                            k_a=[labels[i][0] for i in ia], j_a=[labels[i][1] for i in ia],
                            k_b=[labels[i][0] for i in ib], j_b=[labels[i][1] for i in ib],
                            cov_um2=C[ia, ib], corr=C[ia, ib] / (s[ia] * s[ib])))
    return terms, cov


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", default="d14s-T614")
    ap.add_argument("--build", default=datetime.datetime.now(datetime.UTC).strftime("%Y%m%d"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None,
                    help="use only the first N triplets (a test run; needs --out-dir)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None,
                    help="write here instead of the product tree, with no manifest")
    args = ap.parse_args()
    if args.limit and not args.out_dir:
        raise SystemExit("--limit is for test runs; give --out-dir too")
    cfg = fc.variant_config(args.variant)
    build_dir = args.out_dir or catalog.products_root() / fc.PRODUCT / args.variant / args.build
    work = build_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)

    fam = catalog.path("fam_tables", cfg["fam_variant"], cfg["fam_build"])
    vis = pd.read_parquet(fam / "visits.parquet")
    vis = vis[(vis.science_program == cfg["program"]) & vis.visit_quality_pass]
    if args.limit:
        vis = vis.sort_values(["day_obs", "seq_num"]).head(args.limit)
    vis.to_parquet(work / "visits.parquet", index=False)
    keep = set(zip(vis.day_obs.astype(int), vis.seq_num.astype(int)))
    print(f"[fam_covariance] {len(keep)} {cfg['program']} triplets", flush=True)

    # A paired Danish table has one Zernike set per donut pair: no per-side fits, no ie.
    sides = SIDES if "zk_OCS_intra" in pq.read_schema(fam / "donuts.parquet").names else ("both",)
    jobs = []
    for side in sides:
        tab = work / f"donuts_{side}.parquet"
        if not tab.exists():
            side_table(fam / "donuts.parquet", keep, tab, side)
            print(f"  wrote {tab.name}", flush=True)
        for frame in FRAMES:
            out = work / f"fits_{side}_{frame}.parquet"
            if not out.exists():
                jobs.append((tab, work / "visits.parquet", frame, out))
    with multiprocessing.get_context("spawn").Pool(max(1, min(args.workers, len(jobs) or 1))) as pool:
        for out in pool.imap_unordered(_fit, jobs):
            print(f"  fitted {pathlib.Path(out).name}", flush=True)

    k_max = int(cfg["k_max"])
    noll = [int(j) for j in vis.nollIndices.iloc[0]]
    labels = [(k, j) for k in range(1, k_max + 1) for j in noll]
    dz = [f"z1toz6_z{j}_c{k}" for k, j in labels]
    rows = []
    for side in sides:
        for frame in FRAMES:
            f = pd.read_parquet(work / f"fits_{side}_{frame}.parquet")
            f = f[~f.z1toz6_bad_fit.astype(bool)]
            rows.append(f[["day_obs", "seq_num"] + dz]
                        .rename(columns={c: "dz_" + c[len("z1toz6_"):] for c in dz})
                        .assign(side=side, frame=frame))
    side_dz = pd.concat(rows, ignore_index=True)
    side_dz.to_parquet(build_dir / "side_dz.parquet", index=False)
    cols = [f"dz_z{j}_c{k}" for k, j in labels]

    trim = value_added.visits((int(vis.day_obs.min()), int(vis.day_obs.max())),
                              columns=[f"dof{i}" for i in range(50)])
    terms, covs = [], []
    for frame in FRAMES:
        key = ["day_obs", "seq_num"]
        n_ie = 0
        if "intra" in sides:
            a = side_dz[(side_dz.side == "intra") & (side_dz.frame == frame)].set_index(key)[cols]
            b = side_dz[(side_dz.side == "extra") & (side_dz.frame == frame)].set_index(key)[cols]
            d = (a - b).dropna()
            off = d.median().to_numpy()
            C = robust_cov(d.to_numpy() - off) / 4
            t_, c_ = long_tables("ie", frame, labels, C, len(d), off)
            terms.append(t_)
            covs.append(c_)
            n_ie = len(d)

        D2 = second_differences(side_dz, vis, trim, frame, cols, cfg["d2_max_gap_min"])
        C = robust_cov(D2[cols].to_numpy() - D2[cols].median().to_numpy()) / 6
        t_, c_ = long_tables("d2", frame, labels, C, len(D2))
        terms.append(t_)
        covs.append(c_)
        print(f"  {frame}: ie {n_ie} triplets, d2 {len(D2)} trios", flush=True)
    pd.concat(terms, ignore_index=True).to_parquet(build_dir / "terms.parquet", index=False)
    pd.concat(covs, ignore_index=True).to_parquet(build_dir / "covariance.parquet", index=False)

    if args.out_dir:
        print(f"[fam_covariance] test run written to {build_dir}, no manifest", flush=True)
        return
    manifest.write(build_dir, product=fc.PRODUCT, variant=args.variant, build=args.build,
                   config=cfg, files=[f"{t}.parquet" for t in fc.TABLES],
                   inputs={"fam_tables": f"{cfg['fam_variant']}@{cfg['fam_build']}",
                           "value_added": value_added.PRODUCT_VARIANT})
    print(f"[fam_covariance] wrote {build_dir}", flush=True)


if __name__ == "__main__":
    main()
