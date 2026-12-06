"""Build one ``cwfs_covariance`` variant from a ``wfs_corner_compare`` build.

Steps:

1. The program's FAM triplets that pass ``visit_quality_pass``, from the visits table of
   the fam_tables build the corner comparison used.
2. Per (triplet, corner, j): the mean over the corner's sensors (SW0 and SW1 when
   unpaired) of the in-focus CWFS median and of the FAM interpolated to that sensor.
   Triplets missing any (corner, j) are dropped. CCS by rotating each corner's OCS
   Zernikes by the rotator angle.
3. The ``cf``, ``d2`` and ``d2_fam`` covariances (see the package docstring).

Usage::

    python -m rubinwork.products.cwfs_covariance.builders.build_cwfs_covariance \\
        --variant d14s-T614 --build 20261206
"""

import argparse
import datetime

import numpy as np
import pandas as pd

from rubinwork.common import frames
from rubinwork.common.covariance import robust_cov, trio_index
from rubinwork.products import catalog, manifest, value_added
from rubinwork.products import cwfs_covariance as cc
from rubinwork.products import wfs_corner_compare as wcc

FRAMES = ("OCS", "CCS")
KEY = ["day_obs", "seq_num"]


def corner_values(table):
    """Wide CWFS and FAM arrays, one row per triplet, columns (corner, j).

    Parameters
    ----------
    table : `pandas.DataFrame`
        ``wfs_corner_compare`` rows, OCS, µm of wavefront.

    Returns
    -------
    trip : `pandas.DataFrame`
        ``day_obs``, ``seq_num``, ``rotator_angle`` (deg) of each kept triplet.
    labels : `list` [`tuple`]
        ``(corner, j)`` of each column, corner then j.
    cwfs, fam : `numpy.ndarray`, shape (n_triplets, n_labels)
        µm of wavefront, OCS.
    """
    t = table.assign(raft=table.corner.str[:3])
    n_sensor = t.groupby(KEY + ["raft", "j"]).corner.nunique().max()
    g = (t.groupby(KEY + ["raft", "j"])
         .agg(cwfs=("cwfs_median", "mean"), fam=("fam_interp", "mean"),
              n=("corner", "nunique"), rot=("rotator_angle", "first")).reset_index())
    g = g[g.n == n_sensor]
    cw = g.pivot_table(index=KEY, columns=["raft", "j"], values="cwfs").dropna()
    fm = g.pivot_table(index=KEY, columns=["raft", "j"], values="fam").reindex(cw.index)
    ok = fm.notna().all(axis=1).to_numpy()
    cw, fm = cw[ok], fm[ok]
    rot = g.groupby(KEY).rot.first().reindex(cw.index)
    labels = [(a, int(j)) for a, j in cw.columns]
    trip = cw.index.to_frame(index=False).assign(rotator_angle=rot.to_numpy())
    return trip, labels, cw.to_numpy(float), fm.to_numpy(float)


def to_ccs(X, labels, rot_deg):
    """Rotate each corner's OCS Zernikes into CCS, triplet by triplet."""
    out = np.empty_like(X)
    jmax = max(j for _, j in labels)
    for a in sorted({a for a, _ in labels}):
        cols = [i for i, q in enumerate(labels) if q[0] == a]
        js = [labels[i][1] for i in cols]
        z = np.zeros((len(X), jmax + 1))
        z[:, js] = X[:, cols]
        for n in range(len(X)):
            z[n] = frames.ocs_to_ccs_zk(z[n], rot_deg[n])
        out[:, cols] = z[:, js]
    return out


def long_tables(method, frame, labels, C, n, offsets=None):
    """terms and covariance rows for one (method, frame)."""
    s = np.sqrt(np.diag(C))
    terms = pd.DataFrame(dict(method=method, frame=frame, corner=[a for a, _ in labels],
                              j=[j for _, j in labels], sigma_um=s, n=n,
                              offset_um=np.nan if offsets is None else offsets))
    ia, ib = np.triu_indices(len(labels))
    cov = pd.DataFrame(dict(method=method, frame=frame,
                            corner_a=[labels[i][0] for i in ia], j_a=[labels[i][1] for i in ia],
                            corner_b=[labels[i][0] for i in ib], j_b=[labels[i][1] for i in ib],
                            cov_um2=C[ia, ib], corr=C[ia, ib] / (s[ia] * s[ib])))
    return terms, cov


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", default="d14s-T614")
    ap.add_argument("--build", default=datetime.datetime.now(datetime.UTC).strftime("%Y%m%d"))
    args = ap.parse_args()
    cfg = cc.variant_config(args.variant)
    if wcc.settings(cfg["corner_variant"])["coord"] != "OCS":
        raise SystemExit("the corner comparison must be in OCS")
    fam_ref = catalog.manifest("wfs_corner_compare", cfg["corner_variant"],
                               cfg["corner_build"])["inputs"]["fam_tables"]
    fam_variant, fam_build = fam_ref.split("@")
    build_dir = catalog.products_root() / cc.PRODUCT / args.variant / args.build
    build_dir.mkdir(parents=True, exist_ok=True)

    vis = pd.read_parquet(catalog.path("fam_tables", fam_variant, fam_build) / "visits.parquet")
    vis = vis[(vis.science_program == cfg["program"]) & vis.visit_quality_pass]
    table, _ = wcc.load(cfg["corner_variant"], cfg["corner_build"])
    table = table.merge(vis[KEY], on=KEY)
    trip, labels, cw, fm = corner_values(table)
    print(f"[cwfs_covariance] {len(trip)} {cfg['program']} triplets with all "
          f"{len(labels)} (corner, j) terms", flush=True)

    x = (trip.merge(vis[KEY + ["mjd"]], on=KEY)
         .merge(value_added.visits((int(trip.day_obs.min()), int(trip.day_obs.max())),
                                   columns=[f"dof{i}" for i in range(50)]), on=KEY, how="left"))
    order = np.lexsort((x.mjd.values, x.day_obs.values))
    x = x.iloc[order].reset_index(drop=True)
    cw, fm = cw[order], fm[order]
    i = trio_index(x.day_obs.values, x.mjd.values,
                   x[[f"dof{k}" for k in range(50)]].to_numpy(float), cfg["d2_max_gap_min"])

    rows, terms, covs = [], [], []
    for frame in FRAMES:
        c, f = ((cw, fm) if frame == "OCS" else
                (to_ccs(cw, labels, x.rotator_angle.values),
                 to_ccs(fm, labels, x.rotator_angle.values)))
        n_t, n_l = c.shape
        mid = np.zeros(n_t, bool)
        mid[i] = True
        rows.append(pd.DataFrame(dict(
            day_obs=np.repeat(x.day_obs.values, n_l), seq_num=np.repeat(x.seq_num.values, n_l),
            order=np.repeat(np.arange(n_t), n_l), trio_mid=np.repeat(mid, n_l),
            frame=frame, corner=[a for a, _ in labels] * n_t, j=[j for _, j in labels] * n_t,
            cwfs_um=c.ravel(), fam_um=f.ravel())))
        r = c - f
        off = np.median(r, axis=0)
        for method, Z, scale, o in (("cf", r - off, 1, off),
                                    ("d2", c[i + 1] - 2 * c[i] + c[i - 1], 6, None),
                                    ("d2_fam", f[i + 1] - 2 * f[i] + f[i - 1], 6, None)):
            if o is None:
                Z = Z - np.median(Z, axis=0)
            t_, c_ = long_tables(method, frame, labels, robust_cov(Z) / scale, len(Z), o)
            terms.append(t_)
            covs.append(c_)
        print(f"  {frame}: cf {n_t} triplets, d2 {len(i)} trios", flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(build_dir / "corner_zk.parquet", index=False)
    pd.concat(terms, ignore_index=True).to_parquet(build_dir / "terms.parquet", index=False)
    pd.concat(covs, ignore_index=True).to_parquet(build_dir / "covariance.parquet", index=False)
    manifest.write(build_dir, product=cc.PRODUCT, variant=args.variant, build=args.build,
                   config=cfg, files=[f"{t}.parquet" for t in cc.TABLES],
                   inputs={"wfs_corner_compare": f"{cfg['corner_variant']}@{cfg['corner_build']}",
                           "fam_tables": fam_ref, "value_added": value_added.PRODUCT_VARIANT})
    print(f"[cwfs_covariance] wrote {build_dir}", flush=True)


if __name__ == "__main__":
    main()
