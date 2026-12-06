"""Build one ``psd_covariance`` variant from a fam_covariance and a cwfs_covariance build.

For every (source, method, frame), two positive-definite estimates:

- ``ogk``: `rubinwork.common.covariance.ogk_cov` of the samples the source product's
  covariance is made from (fam: intra minus extra over 2, second differences over
  sqrt(6); cwfs: the source's `samples`, d2 and d2_fam over sqrt(6)).
- ``higham``: the source product's matrix repaired by `nearest_psd_cov`.

Usage::

    python -m rubinwork.products.psd_covariance.builders.build_psd_covariance \\
        --variant d14s-T614 --build 20261206
"""

import argparse
import datetime

import numpy as np
import pandas as pd

from rubinwork.common.covariance import nearest_psd_cov, ogk_cov
from rubinwork.products import catalog, cwfs_covariance, fam_covariance, manifest, value_added
from rubinwork.products import psd_covariance as pc
from rubinwork.products.fam_covariance.builders.build_fam_covariance import second_differences

FRAMES = ("OCS", "CCS")


def fam_samples(variant, build, method, frame):
    """Samples of one fam_covariance (method, frame), centred and scaled, µm.

    Returns
    -------
    labels : `list` [`tuple`]
        ``(k, j)``, in the order of ``fam_covariance.matrix``.
    x : `numpy.ndarray`, shape (n, len(labels))
    """
    cfg = fam_covariance.variant_config(variant)
    labels, _ = fam_covariance.matrix(variant, method, frame, "cov", build)
    cols = [f"dz_z{j}_c{k}" for k, j in labels]
    sd = fam_covariance.load("side_dz", variant, build)
    key = ["day_obs", "seq_num"]
    if method == "ie":
        a = sd[(sd.side == "intra") & (sd.frame == frame)].set_index(key)[cols]
        b = sd[(sd.side == "extra") & (sd.frame == frame)].set_index(key)[cols]
        x = (a - b).dropna().to_numpy() / 2
    else:
        fam = catalog.path("fam_tables", cfg["fam_variant"], cfg["fam_build"])
        vis = pd.read_parquet(fam / "visits.parquet")
        vis = vis[(vis.science_program == cfg["program"]) & vis.visit_quality_pass]
        trim = value_added.visits((int(vis.day_obs.min()), int(vis.day_obs.max())),
                                  columns=[f"dof{i}" for i in range(50)])
        x = (second_differences(sd, vis, trim, frame, cols, cfg["d2_max_gap_min"])[cols]
             .to_numpy() / np.sqrt(6))
    return labels, x - np.median(x, axis=0)


def cwfs_samples(variant, build, method, frame):
    """Samples of one cwfs_covariance (method, frame), centred and scaled, µm."""
    labels, x = cwfs_covariance.samples(variant, method, frame, build)
    return labels, x / (1.0 if method == "cf" else np.sqrt(6))


def long_rows(source, method, frame, estimator, labels, C):
    """Upper-triangle rows of one matrix."""
    s = np.sqrt(np.diag(C))
    ia, ib = np.triu_indices(len(labels))
    fam = source == "fam"
    pa = [labels[i][0] for i in ia]
    pb = [labels[i][0] for i in ib]
    return pd.DataFrame(dict(
        source=source, method=method, frame=frame, estimator=estimator,
        k_a=pa if fam else -1, corner_a="" if fam else pa, j_a=[labels[i][1] for i in ia],
        k_b=pb if fam else -1, corner_b="" if fam else pb, j_b=[labels[i][1] for i in ib],
        cov_um2=C[ia, ib], corr=C[ia, ib] / (s[ia] * s[ib])))


def corr_eigs(C):
    s = np.sqrt(np.diag(C))
    return np.linalg.eigvalsh((C + C.T) / 2 / np.outer(s, s))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", default="d14s-T614")
    ap.add_argument("--build", default=datetime.datetime.now(datetime.UTC).strftime("%Y%m%d"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    cfg = pc.variant_config(args.variant)
    build_dir = catalog.products_root() / pc.PRODUCT / args.variant / args.build
    if (build_dir / "manifest.json").exists() and not args.overwrite:
        raise SystemExit(f"{build_dir} exists; --overwrite to replace it")
    build_dir.mkdir(parents=True, exist_ok=True)

    sources = [("fam", fam_covariance, fam_samples, cfg["fam_variant"], cfg["fam_build"]),
               ("cwfs", cwfs_covariance, cwfs_samples, cfg["cwfs_variant"], cfg["cwfs_build"])]
    rows, rep = [], []
    for source, mod, sampler, var, build in sources:
        for method in mod.load("terms", var, build).method.unique():
            for frame in FRAMES:
                labels, G = mod.matrix(var, method, frame, "cov", build)
                lab_x, X = sampler(var, build, method, frame)
                assert lab_x == labels, (source, method, frame)
                H, n_iter = nearest_psd_cov(G, eig_floor=cfg["eig_floor"])
                O = ogk_cov(X)
                s = np.sqrt(np.diag(G))
                off = ~np.eye(len(G), dtype=bool)
                RO = O / np.outer(np.sqrt(np.diag(O)), np.sqrt(np.diag(O)))
                w_in = corr_eigs(G)
                rep.append(dict(
                    source=source, method=method, frame=frame, n_terms=len(G),
                    n_samples=len(X), min_eig_in=w_in.min(), n_negative_in=int((w_in < 0).sum()),
                    higham_max_dcorr=(np.abs(H - G) / np.outer(s, s))[off].max(),
                    higham_iter=n_iter, ogk_min_eig=corr_eigs(O).min(),
                    ogk_var_over_nmad2=np.median(np.diag(O) / s ** 2),
                    sample_var_over_nmad2=np.median(np.var(X, axis=0) / s ** 2),
                    ogk_vs_higham_median_dcorr=np.median(np.abs(RO - H / np.outer(s, s))[off])))
                rows += [long_rows(source, method, frame, "ogk", labels, O),
                         long_rows(source, method, frame, "higham", labels, H)]
                print(f"  {source} {method} {frame}: {len(G)} terms, {len(X)} samples, "
                      f"input min corr eigenvalue {w_in.min():.2f}, OGK {corr_eigs(O).min():.3f}",
                      flush=True)
    pd.concat(rows, ignore_index=True).to_parquet(build_dir / "covariance.parquet", index=False)
    pd.DataFrame(rep).to_parquet(build_dir / "repair.parquet", index=False)
    manifest.write(build_dir, product=pc.PRODUCT, variant=args.variant, build=args.build,
                   config=cfg, files=[f"{t}.parquet" for t in pc.TABLES],
                   inputs={"fam_covariance": f"{cfg['fam_variant']}@{cfg['fam_build']}",
                           "cwfs_covariance": f"{cfg['cwfs_variant']}@{cfg['cwfs_build']}",
                           "fam_tables": "{fam_variant}@{fam_build}".format(
                               **fam_covariance.variant_config(cfg["fam_variant"])),
                           "value_added": value_added.PRODUCT_VARIANT})
    print(f"[psd_covariance] wrote {build_dir}", flush=True)


if __name__ == "__main__":
    main()
