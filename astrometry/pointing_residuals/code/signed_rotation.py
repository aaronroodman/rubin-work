"""Signed pointing rotation per exposure, from the Butler, as RubinTV computes it.

RubinTV stores the rotation offset unsigned. This recomputes RubinTV's three offsets on
detector 94 (R22_S11) from each visit's ``visit_summary`` in the embargo repository: the raw
WCS rebuilt from the visit info and camera geometry, as obs_lsst builds ``raw.wcs``
(``createInitialSkyWcs``, flipX False), against the plate-solved WCS. ΔRA and ΔDec match
RubinTV's definitions (raw minus fitted at the raw WCS reference pixel; ΔRA without
cos Dec), so they check the reconstruction; ΔRot keeps its sign (raw relative to fitted,
wrapped to ±180 deg).

    python astrometry/pointing_residuals/code/signed_rotation.py --nights 20261215,20261216

Batch workers pass ``--out`` (the ``nights/`` directory of a run made once beforehand):
parallel ``study_run`` calls race on ``run.json``.
"""
import argparse
import time

import numpy as np
import pandas as pd

from rubinwork.common import study_run

DETECTOR = 94
REPO = "embargo"


def collections_for(butler, day):
    from lsst.daf.butler import MissingCollectionError
    d = str(day)
    for c in (f"LSSTCam/runs/prompt-{d}", f"LSSTCam/runs/daytimeAP/{d}/chained",
              f"LSSTCam/prompt/output-{d[:4]}-{d[4:6]}-{d[6:]}"):
        try:
            if list(butler.registry.queryCollections(c)):
                return c
        except MissingCollectionError:
            continue
    return None


def night(butler, camera, day):
    from lsst.obs.base import createInitialSkyWcs
    coll = collections_for(butler, day)
    if coll is None:
        return pd.DataFrame()
    refs = list(butler.registry.queryDatasets(
        "visit_summary", collections=coll, findFirst=True,
        where=f"instrument='LSSTCam' and visit.day_obs={day}"))
    rows = []
    for ref in refs:
        try:
            vs = butler.get(ref)
        except Exception:
            continue
        r = vs.find(DETECTOR)
        if r is None or r.getWcs() is None or r.getVisitInfo() is None:
            continue
        fit = r.getWcs()
        raw = createInitialSkyWcs(r.getVisitInfo(), camera[DETECTOR], flipX=False)
        sky0 = raw.getSkyOrigin()
        sky1 = fit.pixelToSky(raw.getPixelOrigin())
        rot = raw.getRelativeRotationToWcs(fit).asDegrees()
        rot = (rot + 180.0) % 360.0 - 180.0
        visit = int(ref.dataId["visit"])
        rows.append({"visit_id": visit, "day_obs": day, "seq_num": visit % 100000,
                     "bt_delta_ra_arcsec": sky0.getRa().asArcseconds() - sky1.getRa().asArcseconds(),
                     "bt_delta_dec_arcsec": sky0.getDec().asArcseconds() - sky1.getDec().asArcseconds(),
                     "bt_delta_rot_signed_arcsec": rot * 3600.0})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", required=True, help="comma list of day_obs")
    ap.add_argument("--out", default=None, help="nights/ directory of an existing run")
    a = ap.parse_args()
    from lsst.daf.butler import Butler
    butler = Butler(REPO)
    camera = butler.get("camera", instrument="LSSTCam", collections="LSSTCam/calib")
    import pathlib
    run = None if a.out else study_run("astrometry/pointing_residuals", "signed_rotation")
    out = pathlib.Path(a.out) if a.out else run.path / "nights"
    out.mkdir(exist_ok=True)
    for day in [int(x) for x in a.nights.split(",")]:
        t0 = time.time()
        df = night(butler, camera, day)
        df.to_parquet(out / f"signed_rotation_{day}.parquet", index=False)
        print(f"{day}: {len(df)} visits, {time.time() - t0:.0f} s", flush=True)
    if run is not None:
        run.write()


if __name__ == "__main__":
    main()
