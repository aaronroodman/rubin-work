"""Build one ``smatrix_ladders`` variant.

Steps:

1. Test-block exposures from ConsDB, Trim and LUT from the value-added database; FAM
   triplets and ladders (`find_ladders`).
2. The FAM key, time, pointing and quality of each triplet from the fam_tables visits.
   A triplet is used when it is in fam_tables and passes ``visit_quality_pass``.
3. Huber DZ fits, k <= ``k_max``, of every triplet's donuts in OCS and CCS, ``direct``
   and ``centered`` (see the package docstring).
4. Per-corner in-focus CWFS Zernikes from wfs_corner_compare.
5. The line and quadratic fits of each term against x over the used triplets.

Usage::

    python -m rubinwork.products.smatrix_ladders.builders.build_smatrix_ladders \\
        --variant d14s --build 20261206
"""

import argparse
import datetime
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

from rubinwork.common import frames
from rubinwork.common.telemetry_clients import make_consdb_client
from rubinwork.products import catalog, manifest, value_added
from rubinwork.products import cwfs_covariance, fam_covariance, wfs_corner_compare
from rubinwork.products import smatrix_ladders as sl
from rubinwork.products.smatrix_ladders.builders import find_ladders as fl

FRAMES = ("OCS", "CCS")
METHODS = ("direct", "centered")
FP_RADIUS_DEG = 1.75
MIN_DONUTS = 60


def ladder_triplets(cfg):
    """`find_ladders` on ConsDB and the value-added Trim and LUT."""
    exp = fl.fetch_exposures(make_consdb_client(), cfg["day_obs_ranges"], cfg["block_re"])
    va = pd.concat([value_added.visits(tuple(r), columns=fl.TRIM + fl.LUT)
                    for r in cfg["day_obs_ranges"]], ignore_index=True)
    exp = exp.merge(va[["visit_id"] + fl.TRIM + fl.LUT], on="visit_id", how="inner")
    return fl.identify_ladders(fl.find_triplets(exp))


def attach_fam(tri, fam):
    """FAM key ``seq_num``, time, pointing and quality, matched on the cwfs pair."""
    v = pd.read_parquet(fam / "visits.parquet")
    v = v.assign(intra_seq=(v.intra_visit % 100000).astype(int),
                 extra_seq=(v.extra_visit % 100000).astype(int),
                 alt_deg=np.degrees(v.alt), az_deg=np.degrees(v.az))
    f = pd.read_parquet(fam / "fits.parquet", columns=["day_obs", "seq_num", "bad_fit"])
    v = v.merge(f, on=["day_obs", "seq_num"], how="left")
    cols = ["day_obs", "intra_seq", "extra_seq", "seq_num", "mjd", "alt_deg", "az_deg",
            "rotator_angle", "band", "n_donuts", "median_blur_arcsec",
            "visit_quality_pass", "bad_fit"]
    t = tri.merge(v[cols], on=["day_obs", "intra_seq", "extra_seq"], how="left")
    t["in_fam"] = t.seq_num.notna()
    t["seq_num"] = t.seq_num.fillna(-1).astype(int)
    t["use"] = t.in_fam & t.visit_quality_pass.fillna(False).astype(bool)
    return t


def row_group_index(pf):
    """``(day_obs, seq_num)`` -> row group of a one-visit-per-row-group donut table."""
    idx = {}
    for i in range(pf.num_row_groups):
        m = pf.metadata.row_group(i)
        st = {m.column(c).path_in_schema: m.column(c).statistics.min
              for c in range(m.num_columns)
              if m.column(c).path_in_schema in ("day_obs", "seq_num")}
        idx[(int(st["day_obs"]), int(st["seq_num"]))] = i
    return idx


def huber_dz(thx, thy, Z, noll, k_max):
    """Huber fit of each pupil Zernike against the focal Zernikes Z1..Z``k_max``.

    Parameters
    ----------
    thx, thy : `numpy.ndarray`
        Donut field angle, rad (as the donut tables store it).
    Z : `numpy.ndarray`, shape (n_donuts, len(noll))
        Wavefront, µm.
    noll : `list` [`int`]
    k_max : `int`

    Returns
    -------
    coef, err : `numpy.ndarray`, shape (k_max, len(noll))
        DZ(k, j) and its RLM standard error, µm.
    """
    from lsst.ts.intrinsic.wavefront.dz_fitting import focal_plane_zernike_basis
    A, _ = focal_plane_zernike_basis(np.degrees(thx), np.degrees(thy), k_max, FP_RADIUS_DEG)
    coef = np.full((k_max, len(noll)), np.nan)
    err = np.full_like(coef, np.nan)
    if len(A) < MIN_DONUTS:
        return coef, err
    for jj in range(len(noll)):
        try:
            r = sm.RLM(Z[:, jj], A, M=sm.robust.norms.HuberT()).fit()
            coef[:, jj], err[:, jj] = r.params, r.bse
        except (ZeroDivisionError, np.linalg.LinAlgError):
            coef[:, jj] = np.linalg.lstsq(A, Z[:, jj], rcond=None)[0]
    return coef, err


def fam_dz(tri, fam, noll, k_max):
    """``fam_dz`` rows: direct and centered Huber DZ of every triplet in fam_tables."""
    pf = pq.ParquetFile(fam / "donuts.parquet")
    rg = row_group_index(pf)
    cols = ["coord_ra", "coord_dec"] + [f"{q}_{f}" for f in FRAMES
                                        for q in ("zk", "zk_intrinsic", "thx", "thy")]
    rows = []

    def emit(t, frame, method, coef, err, n):
        k, j = np.meshgrid(np.arange(1, k_max + 1), noll, indexing="ij")
        rows.append(pd.DataFrame(dict(
            ladder_id=t.ladder_id, day_obs=t.day_obs, seq_num=t.seq_num, frame=frame,
            method=method, k=k.ravel(), j=j.ravel(), dz_um=coef.ravel(),
            err_um=err.ravel(), n_donuts=n)))

    for n_lad, (lid, g) in enumerate(tri[tri.in_fam].groupby("ladder_id", sort=False)):
        D = {}
        for t in g.itertuples():
            d = pf.read_row_group(rg[(t.day_obs, t.seq_num)], columns=cols).to_pandas()
            # Donuts with no reference-catalogue match get a key no other triplet has.
            ra = np.round(d.coord_ra.to_numpy() * 1e6)
            dec = np.round(d.coord_dec.to_numpy() * 1e6)
            bad = ~(np.isfinite(ra) & np.isfinite(dec))
            ra[bad], dec[bad] = -1 - np.arange(bad.sum()) - 1e6 * t.seq_num, 0
            d["star"] = list(zip(ra.astype(np.int64), dec.astype(np.int64)))
            D[t.seq_num] = (t, d.drop_duplicates("star").set_index("star"))
        used = [s for s, (t, _) in D.items() if t.use]
        common = None
        for s in used:
            ix = D[s][1].index
            common = ix if common is None else common.intersection(ix)
        for frame in FRAMES:
            W = {}
            for s, (t, d) in D.items():
                Z = (np.stack(d[f"zk_{frame}"].to_numpy())
                     - np.stack(d[f"zk_intrinsic_{frame}"].to_numpy()))
                W[s] = pd.DataFrame(Z, index=d.index)
                c, e = huber_dz(d[f"thx_{frame}"].to_numpy(), d[f"thy_{frame}"].to_numpy(),
                                Z, noll, k_max)
                emit(t, frame, "direct", c, e, len(d))
            if len(used) < 2:
                continue
            mean = sum(W[s].loc[common].to_numpy() for s in used) / len(used)
            for s in used:
                t, d = D[s]
                dc = d.loc[common]
                c, e = huber_dz(dc[f"thx_{frame}"].to_numpy(), dc[f"thy_{frame}"].to_numpy(),
                                W[s].loc[common].to_numpy() - mean, noll, k_max)
                emit(t, frame, "centered", c, e, len(common))
        print(f"  fam_dz {n_lad + 1}: {lid}, {len(D)} triplets, "
              f"{0 if common is None else len(common)} stars in all used", flush=True)
    return pd.concat(rows, ignore_index=True)


def cwfs_z(tri, cfg):
    """``cwfs_z`` rows: per-raft in-focus CWFS Zernikes and donut field position."""
    key = ["day_obs", "seq_num"]
    t, _ = wfs_corner_compare.load(cfg["corner_variant"], cfg["corner_build"])
    t = t.merge(tri.loc[tri.in_fam, key], on=key)
    t["corner"] = t.corner.str[:3]
    g = (t.groupby(key + ["corner", "j"])
         .agg(z_um=("cwfs_median", "mean"), n_sensor=("cwfs_median", "size"),
              rotator_angle=("rotator_angle", "first")).reset_index())
    g = g[g.n_sensor == g.n_sensor.max()].drop(columns="n_sensor")

    dn = pd.read_parquet(catalog.path("cwfs_tables", cfg["cwfs_variant"], cfg["cwfs_build"])
                         / "donuts.parquet",
                         columns=["day_obs", "fam_seq_num", "detector", "thx_OCS", "thy_OCS",
                                  "thx_CCS", "thy_CCS"])
    dn = dn.rename(columns={"fam_seq_num": "seq_num"}).merge(tri.loc[tri.in_fam, key], on=key)
    pos = (dn.groupby(key + ["detector"]).median().reset_index()
           .assign(corner=lambda d: d.detector.str[:3])
           .groupby(key + ["corner"])[["thx_OCS", "thy_OCS", "thx_CCS", "thy_CCS"]]
           .mean().reset_index())
    g = g.merge(pos, on=key + ["corner"], how="left")
    g[["thx_OCS", "thy_OCS", "thx_CCS", "thy_CCS"]] = np.degrees(
        g[["thx_OCS", "thy_OCS", "thx_CCS", "thy_CCS"]])

    out = [g.assign(frame="OCS", thx=g.thx_OCS, thy=g.thy_OCS)]
    ccs = g.copy()
    jmax = int(g.j.max())
    for (_, _, _), h in g.groupby(key + ["corner"]):
        z = np.zeros(jmax + 1)
        z[h.j.to_numpy()] = h.z_um.to_numpy()
        ccs.loc[h.index, "z_um"] = frames.ocs_to_ccs_zk(z, h.rotator_angle.iloc[0])[h.j]
    out.append(ccs.assign(frame="CCS", thx=ccs.thx_CCS, thy=ccs.thy_CCS))
    cols = key + ["frame", "corner", "j", "z_um", "thx", "thy"]
    return (pd.concat(out, ignore_index=True)[cols]
            .merge(tri[key + ["ladder_id"]], on=key))


def line_fits(x, Y, sigma):
    """z = a + s x, and z = a + s x + q x^2 for 4 or more points, for every column of Y.

    Parameters
    ----------
    x : `numpy.ndarray`, shape (n,)
        DOF, DOF units.
    Y : `numpy.ndarray`, shape (n, m)
        One column per term, µm.
    sigma : `numpy.ndarray`, shape (m,)
        Per-point error of each term, µm.

    Returns
    -------
    fit : `dict` [`str`, `numpy.ndarray`]
        ``slope``, ``slope_err``, ``slope_err_fit``, ``intercept_um``, ``chi2``,
        ``ndof``, ``quad``, ``quad_err``; each shape (m,).
    """
    n = len(x)
    X = np.c_[np.ones(n), x]
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    rss = ((Y - X @ coef) ** 2).sum(0)
    sxx = ((x - x.mean()) ** 2).sum()
    out = dict(slope=coef[1], intercept_um=coef[0], slope_err=sigma / np.sqrt(sxx),
               slope_err_fit=np.sqrt(rss / max(n - 2, 1) / sxx) if n > 2 else np.nan * sigma,
               chi2=rss / sigma ** 2, ndof=np.full(Y.shape[1], n - 2))
    out["quad"] = out["quad_err"] = np.full(Y.shape[1], np.nan)
    if n >= 4:
        X2 = np.c_[X, x ** 2]
        out["quad"] = np.linalg.lstsq(X2, Y, rcond=None)[0][2]
        out["quad_err"] = sigma * np.sqrt(np.linalg.inv(X2.T @ X2)[2, 2])
    return out


def slopes(tri, fdz, cz, cfg):
    """``slopes`` rows over the used triplets of each ladder."""
    ft = fam_covariance.load("terms", cfg["fam_cov_variant"], cfg["fam_cov_build"])
    ct = cwfs_covariance.load("terms", cfg["cwfs_cov_variant"], cfg["cwfs_cov_build"])
    ft = ft[ft.method == cfg["cov_method"]].set_index(["frame", "k", "j"]).sigma_um
    ct = ct[ct.method == cfg["cov_method"]].set_index(["frame", "corner", "j"]).sigma_um
    xs = tri[tri.use].set_index(["ladder_id", "seq_num"]).x
    rows = []
    sources = [("fam", fdz.rename(columns={"dz_um": "val"}), ["k", "j"], ["frame", "method"]),
               ("cwfs", cz.assign(method="direct").rename(columns={"z_um": "val"}),
                ["corner", "j"], ["frame", "method"])]
    for source, df, term, grp in sources:
        df = df.merge(xs.reset_index(), on=["ladder_id", "seq_num"])
        for (lid, frame, method), g in df.groupby(["ladder_id"] + grp):
            W = g.pivot_table(index="seq_num", columns=term, values="val").dropna()
            if len(W) < 3:
                continue
            x = xs.loc[lid].reindex(W.index).to_numpy(float)
            labels = list(W.columns)
            sig_tab = ft if source == "fam" else ct
            sigma = np.array([sig_tab.loc[(frame, *lab)] for lab in labels])
            f = line_fits(x, W.to_numpy(float), sigma)
            r = pd.DataFrame(dict(ladder_id=lid, source=source, frame=frame, method=method,
                                  k=[lab[0] if source == "fam" else -1 for lab in labels],
                                  corner=[lab[0] if source == "cwfs" else "" for lab in labels],
                                  j=[int(lab[1]) for lab in labels], n=len(W),
                                  sigma_um=sigma, **f))
            rows.append(r)
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", default="d14s")
    ap.add_argument("--build", default=datetime.datetime.now(datetime.UTC).strftime("%Y%m%d"))
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N ladders (a test run; needs --out-dir)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None,
                    help="write here instead of the product tree, with no manifest")
    args = ap.parse_args()
    if args.limit and not args.out_dir:
        raise SystemExit("--limit is for test runs; give --out-dir too")
    cfg = sl.variant_config(args.variant)
    build_dir = args.out_dir or catalog.products_root() / sl.PRODUCT / args.variant / args.build
    build_dir.mkdir(parents=True, exist_ok=True)
    fam = catalog.path("fam_tables", cfg["fam_variant"], cfg["fam_build"])

    ladders, tri = ladder_triplets(cfg)
    if args.limit:
        ladders = ladders.head(args.limit)
        tri = tri[tri.ladder_id.isin(ladders.ladder_id)]
    tri = attach_fam(tri, fam)
    ladders = ladders.merge(tri.groupby("ladder_id").agg(n_in_fam=("in_fam", "sum"),
                                                         n_used=("use", "sum")).reset_index(),
                            on="ladder_id")
    print(f"[smatrix_ladders] {len(ladders)} ladders, {len(tri)} triplets, "
          f"{int(tri.in_fam.sum())} in fam_tables, {int(tri.use.sum())} used", flush=True)
    ladders.to_parquet(build_dir / "ladders.parquet", index=False)
    tri.to_parquet(build_dir / "triplets.parquet", index=False)

    noll = [int(j) for j in pd.read_parquet(fam / "visits.parquet",
                                            columns=["nollIndices"]).nollIndices.iloc[0]]
    fdz = fam_dz(tri, fam, noll, int(cfg["k_max"]))
    fdz.to_parquet(build_dir / "fam_dz.parquet", index=False)
    cz = cwfs_z(tri, cfg)
    cz.to_parquet(build_dir / "cwfs_z.parquet", index=False)
    slopes(tri, fdz, cz, cfg).to_parquet(build_dir / "slopes.parquet", index=False)

    if args.out_dir:
        print(f"[smatrix_ladders] test run written to {build_dir}, no manifest", flush=True)
        return
    manifest.write(build_dir, product=sl.PRODUCT, variant=args.variant, build=args.build,
                   config=cfg, files=[f"{t}.parquet" for t in sl.TABLES],
                   inputs={"fam_tables": f"{cfg['fam_variant']}@{cfg['fam_build']}",
                           "wfs_corner_compare": f"{cfg['corner_variant']}@{cfg['corner_build']}",
                           "cwfs_tables": f"{cfg['cwfs_variant']}@{cfg['cwfs_build']}",
                           "fam_covariance": f"{cfg['fam_cov_variant']}@{cfg['fam_cov_build']}",
                           "cwfs_covariance": f"{cfg['cwfs_cov_variant']}@{cfg['cwfs_cov_build']}",
                           "value_added": value_added.PRODUCT_VARIANT})
    print(f"[smatrix_ladders] wrote {build_dir}", flush=True)


if __name__ == "__main__":
    main()
