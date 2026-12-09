"""Build one ``fam_state`` variant from an MIW build's all-triplet DZ refit.

Steps:

1. The DZ fits (``z1toz6``, k = 1-6) of every triplet in the MIW build's ``fits.parquet``.
2. The noise covariance N: the ``ogk_covariance`` fam d2 matrix in the FAM frame,
   reordered to the estimator's (k, j) grid.
3. s^2 per night from consecutive same-Trim pairs (`rubinwork.map_state`).
4. MAP per triplet (``DoubleZernikeStateEstimator.dof_map``), v-modes, posteriors.

Usage::

    python -m rubinwork.products.fam_state.builders.build_fam_state \\
        --variant d14s-map_c05 --build 20261209
"""

import argparse
import datetime

import numpy as np
import pandas as pd

from rubinwork import map_state as ms
from rubinwork.products import catalog, manifest, miw, value_added
from rubinwork.products import fam_state as fs
from rubinwork.products import fam_tables
from rubinwork.products import ogk_covariance as oc

KEY = ["day_obs", "seq_num"]
META = ["science_program", "visit_quality_pass", "mjd", "rotator_angle", "alt", "az"]


def night_scales(W, day_obs, mjd, trim, N, max_gap_min, min_pairs, pointing=None,
                 max_move_deg=0.2):
    """s^2 and its pair count per triplet, from each night's same-state pairs."""
    a, b = ms.same_state_pairs(day_obs, mjd, trim, max_gap_min, pointing, max_move_deg)
    by = {}
    for d in np.unique(day_obs):
        m = day_obs[a] == d
        by[d] = ms.pair_noise_scale(W, a[m], b[m], N)
    good = [s for s, n in by.values() if n >= min_pairs and np.isfinite(s)]
    fill = float(np.median(good)) if good else 1.0
    s2 = np.array([by[d][0] if by[d][1] >= min_pairs else fill for d in day_obs])
    npair = np.array([by[d][1] if by[d][1] >= min_pairs else 0 for d in day_obs])
    return s2, npair


def dedupe(keys, *arrays):
    """Distinct posterior per key: (id per row, stacked arrays per distinct key)."""
    ids, first = {}, []
    out = np.empty(len(keys), dtype=int)
    for i, k in enumerate(keys):
        if k is None:
            out[i] = -1
            continue
        if k not in ids:
            ids[k] = len(first)
            first.append(i)
        out[i] = ids[k]
    return out, [a[first] for a in arrays]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", default="d14s-map_c05")
    ap.add_argument("--build", default=datetime.datetime.now(datetime.UTC).strftime("%Y%m%d"))
    args = ap.parse_args()
    cfg = fs.variant_config(args.variant)
    miw_v, _, miw_b = cfg["miw"].partition("@")
    oc_v, _, oc_b = cfg["noise_covariance"].partition("@")
    build_dir = catalog.products_root() / fs.PRODUCT / args.variant / args.build
    build_dir.mkdir(parents=True, exist_ok=True)

    from lsst.ts.intrinsic.wavefront import ofc_svd
    from rubinwork.products.fitted_smatrix import reader as fsm
    fits = pd.read_parquet(catalog.path("miw", miw_v, miw_b) / "fits.parquet")
    js = sorted({int(c.split("_z")[1].split("_")[0]) for c in fits.columns
                 if c.startswith("z1toz6_z") and c.endswith("_c1")})
    smatrix = miw.fitted_smatrix(miw_v)
    est = ofc_svd.build_ofc_svd(
        js, 1, 6, 50, n_dof=50,
        ofc_config_dir=fsm.ofc_config_dir(*smatrix) if smatrix else None).estimator
    kj = est.kj_grid
    W = np.column_stack([fits[f"z1toz6_z{j}_c{k}"].to_numpy(float) for k, j in kj])
    frame = fam_tables.variant_config(miw.fam_variant(miw_v)).get("coord_sys", "OCS")
    labels, m = oc.matrix(oc_v, "fam", "d2", frame, build=oc_b)
    N = ms.noise_in_grid(labels, m, kj)
    ranges = est.dof_ranges()
    sigma = ms.prior_sigma(ranges, ms.group_values(cfg["prior_c"]))

    day = fits.day_obs.to_numpy()
    trim = (fits[KEY].merge(value_added.visits((int(day.min()), int(day.max())),
                                               columns=[f"dof{i}" for i in range(50)]),
                            on=KEY, how="left")[[f"dof{i}" for i in range(50)]]
            .to_numpy(float))
    pointing = np.column_stack([np.rad2deg(fits.alt.to_numpy(float)),
                                np.rad2deg(fits.az.to_numpy(float)),
                                fits.rotator_angle.to_numpy(float)])
    s2, npair = night_scales(W, day, fits.mjd.to_numpy(float), trim, N,
                             cfg["max_gap_min"], cfg["min_pairs"], pointing,
                             cfg["max_move_deg"])

    ok = np.any(np.isfinite(W), axis=1)
    res = est.dof_map(W[ok], N, sigma, s2[ok])
    amp, cov_v = est.vmode_map(res)
    names, _ = est.dof_labels()
    vlab = [f"v{i + 1}" for i in range(50)]

    n = len(fits)
    dof = np.full((n, 50), np.nan)
    err = np.full((n, 50), np.nan)
    vm = np.full((n, 50), np.nan)
    verr = np.full((n, 50), np.nan)
    dof[ok], vm[ok] = res.dof, amp
    err[ok] = np.sqrt(np.diagonal(res.cov, axis1=1, axis2=2))
    verr[ok] = np.sqrt(np.diagonal(cov_v, axis1=1, axis2=2))
    resid = W - np.nan_to_num(dof) @ est.sensitivity().T
    scal = {k: np.full(n, np.nan) for k in ("n_terms", "chi2", "n_eff")}
    scal["n_terms"][ok], scal["chi2"][ok], scal["n_eff"][ok] = res.n_terms, res.chi2, res.n_eff

    fin = np.isfinite(W)
    keys = [None] * n
    for i in np.flatnonzero(ok):
        keys[i] = (round(float(s2[i]), 12), fin[i].tobytes())
    full = {"cov_dof": np.full((n, 50, 50), np.nan), "cov_vmode": np.full((n, 50, 50), np.nan),
            "resolution": np.full((n, 50, 50), np.nan)}
    full["cov_dof"][ok], full["cov_vmode"][ok], full["resolution"][ok] = res.cov, cov_v, res.resolution
    post_id, (cd, cv, rr) = dedupe(keys, full["cov_dof"], full["cov_vmode"], full["resolution"])

    cols = {**{f"dof_{a}": dof[:, i] for i, a in enumerate(names)},
            **{f"dof_err_{a}": err[:, i] for i, a in enumerate(names)},
            **{f"vmode_{a}": vm[:, i] for i, a in enumerate(vlab)},
            **{f"vmode_err_{a}": verr[:, i] for i, a in enumerate(vlab)},
            **{f"resid_z{j}_c{k}": resid[:, i] for i, (k, j) in enumerate(kj)}}
    states = pd.concat([fits[KEY + META].reset_index(drop=True), pd.DataFrame(cols)], axis=1)
    states = states.assign(
        noise_scale=s2, noise_scale_pairs=npair, n_terms=scal["n_terms"], chi2=scal["chi2"],
        chi2_over_expected=scal["chi2"] / s2 / (scal["n_terms"] - scal["n_eff"]),
        n_eff=scal["n_eff"], posterior_id=post_id)
    states.to_parquet(build_dir / "states.parquet", index=False)
    np.savez(build_dir / "posterior.npz", cov_dof=cd, cov_vmode=cv, resolution=rr,
             dof_labels=np.array(names), vmode_labels=np.array(vlab))
    fam_ref = catalog.manifest("miw", miw_v, miw_b)["inputs"]["fam_tables"]
    manifest.write(build_dir, product=fs.PRODUCT, variant=args.variant, build=args.build,
                   config=cfg, files=list(fs.FILES),
                   inputs={"miw": cfg["miw"], "ogk_covariance": cfg["noise_covariance"],
                           "fam_tables": fam_ref, "value_added": value_added.PRODUCT_VARIANT,
                           **({"fitted_smatrix": "@".join(smatrix)} if smatrix else {})})
    nn = np.unique(day[npair == 0])
    print(f"[fam_state] {n} triplets ({int(ok.sum())} solved), {len(cd)} distinct posteriors; "
          f"s^2 10th-90th percentile {np.nanpercentile(s2, 10):.2f}-"
          f"{np.nanpercentile(s2, 90):.2f} (dimensionless); "
          f"{len(nn)} nights on the fallback s^2", flush=True)
    print(f"[fam_state] wrote {build_dir}", flush=True)


if __name__ == "__main__":
    main()
