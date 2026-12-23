#!/usr/bin/env python3
"""Build one night of ``guider_adjacent_moments`` (run on the USDF: Butler).

For each science visit of a night, and each guider's adjacent science CCD
(``guider_adjacent_ccds.yaml``), select clean PSF stars from the night's processed
collection (``guider_science_collections.yaml``) and measure, from
``preliminary_visit_image`` star stamps with `rubinwork.hsm_moments`, the median AND RMS
over that CCD's stars of:
  - 2nd moments: Q1/Q2/T (arcsec**2, directly comparable to the guider HSM
    hsm_Q1/hsm_Q2/hsm_T) and the normalized e1/e2; and
  - 3rd moments: coma (M21/M12) and trefoil (M30/M03), arcsec**3.

The SAME HSM estimator is applied to the guider coadd (guiderMoments hsm_*),
so the guider-vs-CCD comparison is matched-algorithm (no unweighted-vs-weighted
confound). n_stars = snr-passing single_visit_star count; n_hsm = stars actually
HSM-measured. Each stat has a companion ``*_rms`` column; ``pixscale_ccd``
records the arcsec/pixel scale used. Writes guider_psfmoments_<dayObs>.parquet,
one row per (expId, guider, adjacent_ccd), for joining to the guider moments on
(expId, detector). The selection and stamp settings come from the variant in
``variants.yaml``.

NOTE: moments are HSM-weighted, in the science-CCD pixel (DVCS) frame; ``rot_deg``
is recorded so the comparison notebook can rotate both sides to a common (OCS)
frame. T and magnitudes are frame-invariant; Q1/Q2/coma/trefoil components need
that rotation.

The catalog partition gets a manifest at the end; any other ``--night-root`` is a
scratch build and gets none::

    python -m rubinwork.products.guider_adjacent_moments.builders.build_night \
        --night 20260709 [--limit 20] [--night-root DIR] [--overwrite]
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

from .. import reader, write_manifest


def medRms(a):
    """Median and RMS (std) of a 1-D array, as plain floats."""
    a = np.asarray(a, dtype=float)
    return float(np.nanmedian(a)), float(np.nanstd(a))


def parseArgs(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--night", type=int, required=True, help="day_obs YYYYMMDD")
    p.add_argument("--variant", default=reader.PRODUCT_VARIANT)
    p.add_argument("--night-root", default=None, help="output directory (default: catalog)")
    p.add_argument("--collection", default=None,
                   help="read this collection instead of the night's entry in the "
                        "collections file; recorded in the manifest")
    p.add_argument("--limit", type=int, default=0,
                   help="first N science visits only (0 = all); for quick tests")
    p.add_argument("--overwrite", action="store_true",
                   help="rebuild a night that already has a complete manifest")
    return p.parse_args(argv)


def cleanStars(st):
    snr = st.psfFlux / st.psfFluxErr
    return st[st.detect_isPrimary & (st.extendedness < 0.5) & (snr > 0)
             & (~st.pixelFlags_saturated) & (~st.pixelFlags_edge)
             & (~st.pixelFlags_interpolatedCenter) & (~st.pixelFlags_bad)
             & np.isfinite(st.psfFlux) & (st.psfFlux > 0)]


def visitRotDeg(butler, collection, visit, ccds):
    """Physical camera rotator angle (deg), wrapped to (-180, 180].

    This is the mechanical rotator (rotTelPos, == ConsDB physical_rotator_angle),
    NOT visitInfo.boresightRotAngle (which is the sky position angle). It is
    derived from the two boresight angles (cf. aos/code/run_wfs_fam_compare.py):

        rotTelPos = parallacticAngle - boresightRotAngle - 90 deg

    verified against ConsDB physical_rotator_angle to ~0.3 deg. Read from the
    image's visitInfo (a component get, no pixels); try each adjacent CCD in
    turn in case one is missing; nan if none resolve.
    """
    for ccd in ccds:
        try:
            vi = butler.get("preliminary_visit_image.visitInfo", collections=collection,
                            instrument="LSSTCam", visit=visit, detector=ccd)
            rtp = (vi.boresightParAngle.asDegrees()
                   - vi.boresightRotAngle.asDegrees() - 90.0)
            return (rtp + 180.0) % 360.0 - 180.0
        except Exception:
            continue
    return float("nan")


def main(argv=None):
    args = parseArgs(argv)
    cfg = reader.variant_config(args.variant)
    half = int(cfg["stamp_half_px"])
    pixscale = float(cfg["pixscale_arcsec"])   # HSM image scale -> moments in arcsec**n
    third = bool(cfg["third_order"])
    root = (pathlib.Path(args.night_root) if args.night_root
            else reader.night_dir(args.night, args.variant))
    catalog_build = write_manifest.is_catalog_build(root, args.variant)
    manifest_file = root / "manifest.json"
    if catalog_build and manifest_file.exists():
        if not args.overwrite:
            print(f"{root} already has a manifest; use --overwrite to rebuild",
                  file=sys.stderr)
            return 0
        manifest_file.unlink()
    root.mkdir(parents=True, exist_ok=True)
    out = root / reader.night_file(args.night)
    options = {k: v for k, v in (("limit", args.limit),
                                 ("collection_override", bool(args.collection))) if v}

    adj = yaml.safe_load(open(reader.config_path("adjacent_ccds", args.variant)))
    guiderToCcd = {g: int(v["adjacent_ccd"]) for g, v in adj.items()}

    collection = args.collection
    if collection is None:
        coll_map = yaml.safe_load(open(reader.config_path("collections", args.variant)))
        entry = coll_map.get(args.night) or coll_map.get(str(args.night))
        if not entry or not entry.get("n_visits"):
            print(f"{args.night}: no processed science collection; writing empty.", file=sys.stderr)
            pd.DataFrame(columns=["expId", "guider", "adjacent_ccd"]).to_parquet(out, index=False)
            if catalog_build:
                write_manifest.write(args.night, root, args.variant, collection=None,
                                     build_options=options or None)
            return 0
        # prefer a concrete run for reproducibility
        runs = entry.get("runs") or [entry["collection"]]
        collection = runs[0]

    import galsim
    from lsst.daf.butler import Butler
    from lsst.obs.lsst import LsstCam
    from lsst.afw.cameraGeom import PIXELS, FIELD_ANGLE
    import lsst.geom as geom
    from rubinwork.hsm_moments import measure_hsm_moments

    butler = Butler(cfg["repo"])
    cam = LsstCam.getCamera()
    ccds = sorted(set(guiderToCcd.values()))

    visits = sorted({r.dataId["visit"] for r in butler.registry.queryDatasets(
        cfg["star_dataset"], collections=collection,
        where="instrument='LSSTCam' AND visit.day_obs = d", bind={"d": args.night},
        findFirst=True)})

    # Restrict to the wanted observation_types (default science). Acq/eng visits
    # can have single_visit_star on only a stray CCD (no science-CCD photometry),
    # so they would contribute all-zero rows -- drop them (matches the guider side).
    wanted = {t.lower() for t in cfg["image_types"]}
    sci = {r.id for r in butler.registry.queryDimensionRecords(
        "exposure", where="instrument='LSSTCam' AND exposure.day_obs = d",
        bind={"d": args.night})
        if (r.observation_type or "").lower() in wanted}
    nRaw = len(visits)
    visits = [v for v in visits if v in sci]
    print(f"{args.night}: {len(visits)}/{nRaw} visits are {sorted(wanted)} "
          f"(dropped {nRaw - len(visits)} acq/eng).")
    if args.limit > 0:
        visits = visits[:args.limit]
        print(f"{args.night}: limited to first {len(visits)} science visits (--limit).")
    print(f"{args.night}: {len(visits)} visits in {collection}")

    rows = []
    for visit in visits:
        try:
            st = butler.get(cfg["star_dataset"], collections=collection,
                            instrument="LSSTCam", visit=visit).to_pandas()
        except Exception:
            continue
        ps = cleanStars(st)
        ps = ps[ps.detector.isin(ccds)]
        rot_deg = visitRotDeg(butler, collection, int(visit), ccds)

        for guider, ccd in guiderToCcd.items():
            sub = ps[ps.detector == ccd]
            sub = sub[(sub.psfFlux / sub.psfFluxErr) > float(cfg["snr_min"])]
            row = {"expId": int(visit), "dayObs": args.night, "guider": guider,
                   "adjacent_ccd": ccd, "rot_deg": rot_deg, "n_stars": int(len(sub)),
                   "pixscale_ccd": pixscale}
            if len(sub):
                # Measure 2nd AND 3rd moments with the SAME galsim-HSM estimator
                # used on the guider coadd -- matched algorithm, no weighting
                # confound. Q1/Q2/T in arcsec**2, coma/trefoil in arcsec**3
                # (scale=pixscale). Median + RMS over the CCD's stars.
                try:
                    exp = butler.get(cfg["image_dataset"], collections=collection,
                                     instrument="LSSTCam", visit=visit, detector=ccd)
                    img = exp.image.array
                    ny, nx = img.shape
                    acc = {k: [] for k in ("Q1", "Q2", "T", "e1", "e2",
                                           "coma1", "coma2", "tref1", "tref2")}
                    for _, r in sub.sort_values("psfFlux", ascending=False).head(int(cfg["max_per_ccd"])).iterrows():
                        xi, yi = int(round(r.x)), int(round(r.y))
                        if xi < half or yi < half or xi >= nx - half or yi >= ny - half:
                            continue
                        stamp = np.ascontiguousarray(
                            img[yi - half:yi + half + 1, xi - half:xi + half + 1].astype(float))
                        mom, _ = measure_hsm_moments(
                            galsim.Image(stamp, scale=pixscale),
                            third_order=third, fourth_order=False, radial=False)
                        if mom is None:
                            continue
                        # moments_hsm PIFF naming: e0=M11=T, e1=M20=Q1, e2=M02=Q2
                        acc["Q1"].append(mom["e1"]); acc["Q2"].append(mom["e2"])
                        acc["T"].append(mom["e0"])
                        acc["e1"].append(mom["e1n"]); acc["e2"].append(mom["e2n"])
                        if third:
                            acc["coma1"].append(mom["M21"]); acc["coma2"].append(mom["M12"])
                            acc["tref1"].append(mom["M30"]); acc["tref2"].append(mom["M03"])
                    row["n_hsm"] = len(acc["T"])
                    for base, arr in acc.items():
                        if arr:
                            med, rms = medRms(arr)
                            row[f"{base}_ccd"] = med
                            row[f"{base}_ccd_rms"] = rms
                except Exception as exc:  # noqa: BLE001
                    print(f"  visit {visit} ccd {ccd}: HSM moments failed: {exc}", file=sys.stderr)
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    print(f"{args.night}: wrote {len(df)} rows ({df.expId.nunique()} visits) -> {out}")
    if catalog_build:
        write_manifest.write(args.night, root, args.variant, collection=collection,
                             build_options=options or None)
        print(f"manifest written: {manifest_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
