"""Corner-sensor donut positions against the initial (boresight) WCS, in OCS, for one night.

For each in-focus FAM-triplet corner visit of ``cwfs_tables d14s-fam_infocus`` (the
Danish 1.4 blitz corner run) on ``--day-obs``, per donut with a reference star:

- measured position: the blitz ``x_det``, ``y_det`` (detector pixels) plus the Danish fit
  shift ``fit_dx``, ``fit_dy`` (arcsec, CCS stamp axes), times ``--fit-sign``;
- predicted position: the reference star through the raw exposure's WCS, the initial WCS
  made from the telescope boresight, before blitz refits it;
- Δ = measured − predicted, through cameraGeom PIXELS → FOCAL_PLANE (DVCS mm), DVCS → CCS
  (swap x and y) and CCS → OCS (rotate by the rotator angle, from the table's own
  ``thx_ccs`` → ``thx_ocs``), in µm on the focal plane and as ΔZ2, ΔZ3 (µm of wavefront,
  `PositionTracer.z2_calibration`, 4.2075 µm of image per µm).

Writes ``donuts.parquet`` and ``corners.parquet`` (median per visit and corner) into run
``<date>_corner_offsets_<day_obs>``. Run from the repository root::

    python smatrix/tilt_rows/code/corner_offsets.py --day-obs 20260713
"""
import argparse

import numpy as np
import pandas as pd

from rubinwork.common import study_run
from rubinwork.common.frames import ccs_to_ocs_field

COLL = ("LSSTCam/runs/aos/cwfs/danish_1_4_0_31efff2/wep_blitz_866b49cd/dv_blitz_9793073c/"
        "bin_x2/unpaired/sparse/donutBlitz/fam_infocus")
RAW = "LSSTCam/raw/all"
UM_PER_ARCSEC = 50.0          # 10 µm pixels of 0.2 arcsec
Z2_UM_PER_UM = 4.20751591     # image µm per µm of Noll 2 or 3 (tilt_sensitivity)


def _v(x):
    return float(getattr(x, "value", x))


def rotation_deg(t):
    """Rotator angle the table's OCS columns were rotated by, deg."""
    a = np.asarray(t["thx_ccs"], float), np.asarray(t["thy_ccs"], float)
    b = np.asarray(t["thx_ocs"], float), np.asarray(t["thy_ocs"], float)
    return float(np.rad2deg(np.arctan2(np.nansum(a[0] * b[1] - a[1] * b[0]),
                                       np.nansum(a[0] * b[0] + a[1] * b[1]))))


def main(argv=None):
    from lsst.afw.cameraGeom import FOCAL_PLANE, PIXELS
    from lsst.daf.butler import Butler
    import lsst.geom as geom

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--day-obs", type=int, required=True)
    ap.add_argument("--fit-sign", type=float, default=1.0)
    ap.add_argument("--max-visits", type=int, default=None)
    a = ap.parse_args(argv)

    tag = {1.0: "", -1.0: "_fitneg", 0.0: "_nofit"}[a.fit_sign]
    run = study_run("smatrix/tilt_rows", f"corner_offsets_{a.day_obs}{tag}")
    b = Butler("/repo/main")
    camera = b.get("camera", instrument="LSSTCam", collections="LSSTCam/calib/unbounded")
    refs = sorted(b.registry.queryDatasets(
        "donutBlitzCornerResults", collections=COLL, findFirst=True,
        where=f"instrument='LSSTCam' and day_obs={a.day_obs}"), key=lambda r: r.dataId["visit"])
    refs = refs[:a.max_visits] if a.max_visits else refs
    rows = []
    for ref in refs:
        t = b.get(ref)
        visit = ref.dataId["visit"]
        rot = rotation_deg(t)
        ok = np.isfinite(np.asarray(t["coord_ra"], float)) & np.asarray(t["group_fit_success"])
        for det_name in sorted(set(t["det_name"][ok])):
            m = ok & (np.asarray(t["det_name"]) == det_name)
            det = camera[det_name]
            try:
                wcs = b.get("raw.wcs", instrument="LSSTCam", exposure=visit,
                            detector=det.getId(), collections=RAW)
            except Exception as exc:          # no raw for this detector
                print(visit, det_name, type(exc).__name__)
                continue
            to_fp = det.getTransform(PIXELS, FOCAL_PLANE)
            for r in t[m]:
                sp = geom.SpherePoint(_v(r["coord_ra"]), _v(r["coord_dec"]),
                                      geom.degrees)
                pred = wcs.skyToPixel(sp)
                fp_m = to_fp.applyForward(geom.Point2D(_v(r["x_det"]), _v(r["y_det"])))
                fp_p = to_fp.applyForward(pred)
                # DVCS mm -> CCS µm: swap x and y.
                m_ccs = np.array([fp_m.getY(), fp_m.getX()]) * 1e3
                p_ccs = np.array([fp_p.getY(), fp_p.getX()]) * 1e3
                fit = a.fit_sign * UM_PER_ARCSEC * np.array([_v(r["fit_dx"]), _v(r["fit_dy"])])
                d_ccs = m_ccs + fit - p_ccs
                d_ocs = np.array(ccs_to_ocs_field(*d_ccs, rot))
                rows.append({"visit": visit, "det_name": det_name, "donut_id": int(r["donut_id"]),
                             "rot_deg": rot, "x_ccs_um": m_ccs[0], "y_ccs_um": m_ccs[1],
                             "fit_dx_arcsec": _v(r["fit_dx"]), "fit_dy_arcsec": _v(r["fit_dy"]),
                             "dx_ccs_um": d_ccs[0], "dy_ccs_um": d_ccs[1],
                             "dx_ocs_um": d_ocs[0], "dy_ocs_um": d_ocs[1]})
        print(visit, len(rows), flush=True)
    d = pd.DataFrame(rows)
    d["dz2_ocs_um"] = d.dx_ocs_um / Z2_UM_PER_UM
    d["dz3_ocs_um"] = d.dy_ocs_um / Z2_UM_PER_UM
    d.to_parquet(run.path / "donuts.parquet")
    g = d.groupby(["visit", "det_name"])
    c = g[["dx_ocs_um", "dy_ocs_um", "dx_ccs_um", "dy_ccs_um", "rot_deg"]].median()
    c["n"] = g.size()
    c["nmad_dx_um"] = g.dx_ccs_um.apply(lambda s: 1.4826 * np.median(np.abs(s - s.median())))
    c.reset_index().to_parquet(run.path / "corners.parquet")
    pd.set_option("display.width", 200)
    print(c.round(2).head(16).to_string())
    print(run.path)


if __name__ == "__main__":
    main()
