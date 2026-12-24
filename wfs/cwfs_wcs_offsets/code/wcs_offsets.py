#!/usr/bin/env python
"""Corner-sensor WCS offsets against RubinTV, and the optics that shape them.

Data: the per-sensor raw-minus-refit WCS offsets in the ``zernikes`` metadata of the
d14_sparse_unpaired runs (ts_wep branch ``d14_sparse_unpaired_wcs``), and the RubinTV
central-CCD pointing offsets in value_added ``pointing``. Both are raw minus refit.

1. Visit mean of the ok sensors against RubinTV, in sky (east, north) and in
   (cross-elevation, elevation); the frame rotation uses the boresight parallactic angle,
   its sign fixed against RubinTV's own two frames. Huber fits, scalar per axis and a
   2x2 matrix, overall and by elevation, band and sensor.
2. Per sensor, the CCS field-angle offset less the visit mean, split into radial and
   tangential parts about the focal-plane centre.
3. Batoid (design ``LSST_r.yaml``): the shift of the donut centroid on a sensor 1.5 mm
   beyond or before focus, from the cone's centroid ray, and the radial and tangential
   plate scale at the centre and at the corner sensors, against the camera model
   (obs_lsst cameraGeom FIELD_ANGLE).

Usage::

    python wfs/cwfs_wcs_offsets/code/wcs_offsets.py            # reads the Butler
    python wfs/cwfs_wcs_offsets/code/wcs_offsets.py --cache PATH/sensors.parquet
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import batoid
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats

from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products.value_added import reader as va

PREFIX = "u/roodman/LSSTCam/runs/aos/cwfs/d14_sparse_unpaired"
RUNS = {
    f"{PREFIX}/validation_wcs_20261110": [20261110],
    f"{PREFIX}/wcs_20261126_20261130": [20261126, 20261127, 20261128, 20261129, 20261130],
    f"{PREFIX}/wcs_20261201_20261214": [20261201, 20261204, 20261205, 20261206, 20261207,
                                        20261208, 20261213, 20261214],
    f"{PREFIX}/wcs_20261215_20261221": [20261215, 20261216, 20261217, 20261218, 20261219],
}
CWFS = ["R00_SW0", "R00_SW1", "R04_SW0", "R04_SW1", "R40_SW0", "R40_SW1", "R44_SW0", "R44_SW1"]
DEFOCUS_MM = 1.5          # sensor offset from focus; SW0 extra-focal, SW1 intra-focal
WAVELENGTH = 622e-9       # m, r band
RAD2AS = 180.0 / np.pi * 3600.0


# --------------------------------------------------------------------------- data
def read_night(args):
    from lsst.daf.butler import Butler
    collection, day_obs = args
    butler = Butler("/repo/main")
    refs = butler.query_datasets("zernikes", collections=collection, find_first=True,
                                 where=f"instrument = 'LSSTCam' and day_obs = {day_obs}",
                                 limit=None, explain=False)
    rows = []
    for ref in refs:
        meta = butler.get(ref).meta
        for side in ("intra", "extra"):
            e = meta.get(side) or {}
            if "wcs" not in e:
                continue
            row = dict(day_obs=day_obs, visit=ref.dataId["visit"], side=side,
                       det_name=e["det_name"], band=e.get("band"),
                       par_rad=e.get("boresight_par_angle_rad"),
                       rot_rad=e.get("boresight_rot_angle_rad"),
                       alt_rad=e.get("boresight_alt_rad"), az_rad=e.get("boresight_az_rad"))
            row.update(e["wcs"])
            rows.append(row)
    return pd.DataFrame(rows)


def read_sensors(jobs):
    tasks = [(c, d) for c, days in RUNS.items() for d in days]
    with ProcessPoolExecutor(jobs) as ex:
        return pd.concat(list(ex.map(read_night, tasks)), ignore_index=True)


def rubintv(visits):
    ids = ",".join(str(int(v)) for v in visits)
    return va.open_db().execute(
        "SELECT visit_id AS visit, pointing_dra_cosdec_arcsec AS rtv_e, "
        "rtv_delta_dec_arcsec AS rtv_n, pointing_dxel_arcsec AS rtv_xel, "
        "pointing_del_arcsec AS rtv_el FROM visit_telemetry "
        f"WHERE visit_id IN ({ids})").df()


def to_azel(e, n, q, s, f):
    """(east, north) -> (cross-elevation, elevation) with parallactic angle q."""
    el = n * np.cos(q) + s * e * np.sin(q)
    xel = f * (e * np.cos(q) - s * n * np.sin(q))
    return xel, el


def fix_azel_convention(m):
    """The (s, f) whose rotation of RubinTV (east, north) best gives RubinTV (xel, el)."""
    best = None
    for s in (1, -1):
        for f in (1, -1):
            xel, el = to_azel(m.rtv_e, m.rtv_n, m.par_rad, s, f)
            r = np.nanmedian(np.hypot(xel - m.rtv_xel, el - m.rtv_el))
            if best is None or r < best[0]:
                best = (r, s, f)
    return best


# --------------------------------------------------------------------------- fits
def huber(x, y):
    fit = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
    return fit.params, fit.bse


def matrix_fit(x2, y2):
    """y = c + A x for 2-vectors, Huber per output row; returns A, its errors, c."""
    A, E, c = np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(2)
    for i in range(2):
        p, e = huber(x2, y2[:, i])
        c[i], A[i], E[i] = p[0], p[1:], e[1:]
    return A, E, c


def fit_line(label, x, y):
    (b0, b1), (e0, e1) = huber(x, y)
    r, _ = stats.pearsonr(x, y)
    rho, _ = stats.spearmanr(x, y)
    d = y - x
    return (f"  {label}: CWFS = {b0:+.3f} ± {e0:.3f} arcsec + ({b1:.4f} ± {e1:.4f}) x RubinTV; "
            f"Pearson r = {r:.4f}, Spearman rho = {rho:.4f}, n = {len(x)}; "
            f"CWFS - RubinTV median {np.median(d):+.3f} arcsec, nMAD {nmad(np.asarray(d)):.3f} arcsec")


# --------------------------------------------------------------------------- optics
def sensor_geometry():
    """CCS field-angle centre of each corner sensor [deg] and the cameraGeom plate scale."""
    from lsst.afw.cameraGeom import FIELD_ANGLE, FOCAL_PLANE
    from lsst.obs.lsst import LsstCam
    import lsst.geom
    cam = LsstCam.getCamera()
    out = {}
    for name in CWFS:
        det = cam[name]
        fa = det.getCenter(FIELD_ANGLE)
        fp = det.getCenter(FOCAL_PLANE)
        tr = det.getTransform(FOCAL_PLANE, FIELD_ANGLE)
        # cameraGeom FIELD_ANGLE and FOCAL_PLANE are DVCS; CCS swaps x and y.
        x_ccs, y_ccs = np.degrees(fa.getY()), np.degrees(fa.getX())
        r_mm = np.hypot(fp.getX(), fp.getY())
        u = np.array([fp.getX(), fp.getY()]) / r_mm
        h = 1.0
        p_r = tr.applyForward(lsst.geom.Point2D(*(np.array([fp.getX(), fp.getY()]) + h * u)))
        m_r = tr.applyForward(lsst.geom.Point2D(*(np.array([fp.getX(), fp.getY()]) - h * u)))
        rad_scale = np.hypot(p_r.getX() - m_r.getX(), p_r.getY() - m_r.getY()) / (2 * h) * RAD2AS
        tan_scale = np.hypot(fa.getX(), fa.getY()) / r_mm * RAD2AS
        out[name] = dict(x_ccs_deg=x_ccs, y_ccs_deg=y_ccs, r_mm=r_mm,
                         cg_radial_scale=rad_scale, cg_tangential_scale=tan_scale)
    centre = cam["R22_S11"].getTransform(FOCAL_PLANE, FIELD_ANGLE)
    c0 = centre.applyForward(lsst.geom.Point2D(1.0, 0.0))
    return pd.DataFrame(out).T, abs(c0.getX()) * RAD2AS


def batoid_trace(field_deg_list):
    """Per field radius: chief-ray and centroid positions at focus and +-1.5 mm [mm]."""
    telescope = batoid.Optic.fromYaml("LSST_r.yaml")
    res = []
    for th_deg in field_deg_list:
        th = np.radians(th_deg)
        rv = batoid.RayVector.asPolar(optic=telescope, wavelength=WAVELENGTH, theta_x=th,
                                      theta_y=0.0, nrad=60, naz=240)
        out = telescope.trace(rv)
        ok = ~out.vignetted
        x, y, vx, vy, vz = out.x[ok], out.y[ok], out.vx[ok], out.vy[ok], out.vz[ok]
        chief = telescope.trace(batoid.RayVector.fromStop(
            0.0, 0.0, optic=telescope, wavelength=WAVELENGTH, theta_x=th, theta_y=0.0))
        # Radial is along the image of +theta_x, whichever sign batoid gives it.
        sgn = np.sign(x.mean()) if th_deg > 0 else 1.0
        row = dict(field_deg=th_deg, x_chief_mm=sgn * chief.x[0] * 1e3,
                   x_cent0_mm=sgn * x.mean() * 1e3,
                   chief_tan=sgn * chief.vx[0] / abs(chief.vz[0]))
        for name, s_mm in (("extra", DEFOCUS_MM), ("intra", -DEFOCUS_MM)):
            # Propagate s_mm further along the beam (extra) or back (intra).
            dz = s_mm * 1e-3
            xs = x + vx / np.abs(vz) * dz
            row[f"x_cent_{name}_mm"] = sgn * xs.mean() * 1e3
            row[f"y_cent_{name}_mm"] = (y + vy / np.abs(vz) * dz).mean() * 1e3
        res.append(row)
    return pd.DataFrame(res)


def batoid_plate_scale(r_deg):
    """Radial and tangential plate scale [arcsec/mm] from batoid chief rays at r_deg."""
    telescope = batoid.Optic.fromYaml("LSST_r.yaml")

    def pos(thx, thy):
        c = telescope.trace(batoid.RayVector.fromStop(
            0.0, 0.0, optic=telescope, wavelength=WAVELENGTH, theta_x=thx, theta_y=thy))
        return np.array([c.x[0], c.y[0]]) * 1e3

    h = np.radians(0.01)
    th = np.radians(r_deg)
    dr = np.linalg.norm(pos(th + h, 0) - pos(th - h, 0)) / (2 * h)
    dt = np.linalg.norm(pos(th, h) - pos(th, -h)) / (2 * h)
    return RAD2AS / dr, RAD2AS / dt


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cache", help="sensors.parquet of an earlier run")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    run = study_run("wfs/cwfs_wcs_offsets", "wcs_vs_rubintv")
    df = pd.read_parquet(a.cache) if a.cache else read_sensors(a.jobs)
    df.to_parquet(run.path / "sensors.parquet")
    lines = [f"{df.visit.nunique()} visits, {df.day_obs.nunique()} nights "
             f"({df.day_obs.min()}-{df.day_obs.max()}), {len(df)} sensors with WCS metadata; "
             f"ok {int((df.wcs_status == 'ok').sum())}"]

    ok = df[df.wcs_status == "ok"].copy()
    vm = ok.groupby("visit").agg(n=("det_name", "size"), e=("wcs_dra_cosdec_arcsec", "mean"),
                                 nn=("wcs_ddec_arcsec", "mean"), par_rad=("par_rad", "first"),
                                 alt_rad=("alt_rad", "first"), band=("band", "first"),
                                 rot_rad=("rot_rad", "first"),
                                 thx=("wcs_dthx_ccs_arcsec", "mean"),
                                 thy=("wcs_dthy_ccs_arcsec", "mean"),
                                 day_obs=("day_obs", "first")).reset_index()
    m = vm[vm.n >= 6].merge(rubintv(vm.visit), on="visit").dropna()
    best, s, f = fix_azel_convention(m)
    lines.append(f"parallactic rotation: sign s = {s:+d}, cross-elevation sign f = {f:+d}; "
                 f"RubinTV (east, north) rotated vs RubinTV (xel, el): median |difference| "
                 f"{best:.3f} arcsec")
    m["xel"], m["el"] = to_azel(m.e, m.nn, m.par_rad, s, f)
    m["elev_deg"] = np.degrees(m.alt_rad)

    lines.append(f"\nvisit mean of >= 6 ok sensors vs RubinTV central CCD, n = {len(m)} visits")
    for lab, c, rc in (("east", "e", "rtv_e"), ("north", "nn", "rtv_n"),
                       ("cross-elevation", "xel", "rtv_xel"), ("elevation", "el", "rtv_el")):
        lines.append(fit_line(lab, m[rc].values, m[c].values))
    for frame, cols, rcols in (("east/north", ("e", "nn"), ("rtv_e", "rtv_n")),
                               ("xel/el", ("xel", "el"), ("rtv_xel", "rtv_el"))):
        A, E, c = matrix_fit(m[list(rcols)].values, m[list(cols)].values)
        sym = 0.5 * (A[0, 0] + A[1, 1])
        rot = 0.5 * (A[1, 0] - A[0, 1])
        lines.append(f"  2x2 fit in {frame}: A = [[{A[0,0]:.4f}, {A[0,1]:+.4f}], [{A[1,0]:+.4f}, "
                     f"{A[1,1]:.4f}]] (± ~{E.max():.4f}); isotropic scale {sym:.4f}, "
                     f"rotation {np.degrees(rot) * 3600:+.0f} arcsec (dimensionless matrix)")

    # CWFS - RubinTV in the camera frame. Each visit's sky -> CCS map comes from its own
    # sensors, which carry the same offsets in both (sky raw minus refit, CCS refit minus
    # raw), so RubinTV goes to CCS without assuming a rotator convention.
    sky2ccs = {}
    for v, g in ok[ok.visit.isin(m.visit)].groupby("visit"):
        X = g[["wcs_dra_cosdec_arcsec", "wcs_ddec_arcsec"]].values
        Y = g[["wcs_dthx_ccs_arcsec", "wcs_dthy_ccs_arcsec"]].values
        sky2ccs[v] = np.linalg.lstsq(X - X.mean(0), Y - Y.mean(0), rcond=None)[0].T
    M = np.stack([sky2ccs[v] for v in m.visit])
    # East/north rotated by boresightRotAngle is camera-fixed (the tightest of the
    # candidate angles); K maps that frame to CCS, from the per-visit fits.
    a = m.rot_rad.values
    Ra = np.stack([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).transpose(2, 0, 1)
    dE, dN = (m.e - m.rtv_e).values, (m.nn - m.rtv_n).values
    d_rot = np.einsum("nij,nj->ni", Ra, np.c_[dE, dN])
    c_rot = np.median(d_rot, axis=0)
    K = np.median(np.einsum("nij,nkj->nik", M, Ra), axis=0)
    c_ccs = K @ c_rot
    m["d_ccs_x"], m["d_ccs_y"] = np.einsum("ij,nj->ni", K, d_rot).T
    lines.append(f"\nCWFS - RubinTV, east/north rotated by boresightRotAngle (camera-fixed): "
                 f"{c_rot[0]:+.3f} (nMAD {nmad(d_rot[:, 0]):.3f}), {c_rot[1]:+.3f} "
                 f"(nMAD {nmad(d_rot[:, 1]):.3f}) arcsec; in CCS (frame map K = "
                 f"[[{K[0,0]:+.3f}, {K[0,1]:+.3f}], [{K[1,0]:+.3f}, {K[1,1]:+.3f}]], dimensionless, "
                 f"from each visit's sky -> CCS fit): x {c_ccs[0]:+.3f}, y {c_ccs[1]:+.3f} arcsec "
                 f"field-angle offset (refit minus raw); |offset| {np.hypot(*c_rot):.3f} arcsec = "
                 f"{np.hypot(*c_rot) * 50:.0f} um at 20 arcsec/mm")
    back = np.einsum("nji,j->ni", Ra, c_rot)          # R(a)^T c_rot, east/north
    m["e_c"], m["nn_c"] = m.e - back[:, 0], m.nn - back[:, 1]
    m["xel_c"], m["el_c"] = to_azel(m.e_c, m.nn_c, m.par_rad, s, f)
    lines.append("after removing the CCS-fixed offset:")
    for lab, c, rc in (("east", "e_c", "rtv_e"), ("north", "nn_c", "rtv_n"),
                       ("cross-elevation", "xel_c", "rtv_xel"), ("elevation", "el_c", "rtv_el")):
        lines.append(fit_line(lab, m[rc].values, m[c].values))

    lines.append("\nisotropic slope (2x2 fit in xel/el, mean of diagonal) by elevation and band:")
    for lab, g in list(m.groupby(pd.cut(m.elev_deg, [0, 40, 50, 60, 70, 90]), observed=True)) + \
            list(m.groupby("band")):
        if len(g) < 50:
            continue
        A, E, _ = matrix_fit(g[["rtv_xel", "rtv_el"]].values, g[["xel", "el"]].values)
        lines.append(f"  {str(lab):14s} n = {len(g):5d}: xel {A[0,0]:.4f}, el {A[1,1]:.4f} "
                     f"(± {E[0,0]:.4f}, {E[1,1]:.4f})")

    # Each sensor's own sky offset against RubinTV.
    one = ok.merge(m[["visit", "rtv_e", "rtv_n"]], on="visit")
    lines.append("\nper-sensor Huber slope, its own sky offset vs RubinTV (dimensionless; each "
                 "sensor's CCS-fixed offset rotates with the sky angle, which biases these):")
    for name, g in one.groupby("det_name"):
        (_, be), (_, ee) = huber(g.rtv_e.values, g.wcs_dra_cosdec_arcsec.values)
        (_, bn), (_, en) = huber(g.rtv_n.values, g.wcs_ddec_arcsec.values)
        lines.append(f"  {name}: east {be:.4f} ± {ee:.4f}, north {bn:.4f} ± {en:.4f}, n = {len(g)}")

    # Per-sensor offset less the visit mean, radial / tangential about the centre.
    geom, cg_centre_scale = sensor_geometry()
    for k in ("wcs_dthx_ccs_arcsec", "wcs_dthy_ccs_arcsec"):
        ok[k + "_res"] = ok[k] - ok.groupby("visit")[k].transform("mean")
    per = []
    for name, g in ok.groupby("det_name"):
        x0, y0 = geom.loc[name, "x_ccs_deg"], geom.loc[name, "y_ccs_deg"]
        u = np.array([x0, y0]) / np.hypot(x0, y0)
        rad = g.wcs_dthx_ccs_arcsec_res * u[0] + g.wcs_dthy_ccs_arcsec_res * u[1]
        tan = -g.wcs_dthx_ccs_arcsec_res * u[1] + g.wcs_dthy_ccs_arcsec_res * u[0]
        per.append(dict(det_name=name, side="extra" if name.endswith("SW0") else "intra",
                        n=len(g), field_deg=np.hypot(x0, y0), radial=rad.median(),
                        radial_nmad=nmad(rad.values), tangential=tan.median(),
                        tangential_nmad=nmad(tan.values),
                        scale_ppm=g.wcs_scale_ppm.median()))
    per = pd.DataFrame(per)

    pred, dshift = {}, {}
    lines.append("\nBatoid LSST_r.yaml, 622 nm (radial + outward):")
    for side in ("extra", "intra"):
        r_field = float(per[per.side == side].field_deg.mean())
        bt = batoid_trace([r_field - 0.01, r_field, r_field + 0.01])
        b = bt.iloc[1]
        ps_r, ps_t = batoid_plate_scale(r_field)
        d_mm = b[f"x_cent_{side}_mm"] - b.x_cent0_mm
        pred[side] = d_mm * ps_r
        cent_tan = abs(d_mm) / DEFOCUS_MM * np.sign(d_mm) * (1 if side == "extra" else -1)
        # Defocused-centroid radial scale: d(shift)/d(in-focus position).
        dshift[side] = np.gradient(bt[f"x_cent_{side}_mm"] - bt.x_cent0_mm, bt.x_cent0_mm)[1]
        lines.append(f"  {side} sensors at {r_field:.3f} deg ({b.x_cent0_mm:.1f} mm): chief-ray "
                     f"tan {b.chief_tan:+.4f} ({np.degrees(np.arctan(b.chief_tan)):+.2f} deg, + outward "
                     f"along propagation); centroid ray {np.degrees(np.arctan(cent_tan)):+.2f} deg; "
                     f"donut-centroid shift {d_mm * 1e3:+.1f} um = {pred[side]:+.2f} arcsec; "
                     f"defocused-centroid scale change {dshift[side] * 1e6:+.0f} ppm; plate scale "
                     f"radial {ps_r:.4f}, tangential {ps_t:.4f} arcsec/mm")
    ps0, _ = batoid_plate_scale(0.01)
    lines.append(f"  plate scale at the centre {ps0:.4f} arcsec/mm; cameraGeom: centre "
                 f"{cg_centre_scale:.4f}, corner sensors radial "
                 f"{geom.cg_radial_scale.astype(float).min():.4f}-{geom.cg_radial_scale.astype(float).max():.4f}, "
                 f"tangential {geom.cg_tangential_scale.astype(float).min():.4f}-"
                 f"{geom.cg_tangential_scale.astype(float).max():.4f} arcsec/mm")

    lines.append("\nper sensor, CCS offset less the visit mean, about the focal-plane centre [arcsec] "
                 "(radial + outward), with the Batoid defocus prediction:")
    lines.append("  det_name  side      n  radial  nMAD   tangential  nMAD   predicted radial  "
                 "WCS scale median [ppm]")
    for _, p in per.iterrows():
        lines.append(f"  {p.det_name}  {p.side:5s} {p.n:6d}  {p.radial:+6.2f}  {p.radial_nmad:4.2f}   "
                     f"{p.tangential:+6.2f}    {p.tangential_nmad:4.2f}   {pred[p.side]:+6.2f}"
                     f"            {p.scale_ppm:+6.0f}")
    for side in ("extra", "intra"):
        g = per[per.side == side]
        lines.append(f"  mean {side}: radial {g.radial.mean():+.2f}, predicted {pred[side]:+.2f}; "
                     f"WCS scale {g.scale_ppm.mean():+.0f} ppm, predicted {dshift[side] * 1e6:+.0f} ppm")
    lines.append(f"  extra minus intra radial: measured {per[per.side == 'extra'].radial.mean() - per[per.side == 'intra'].radial.mean():+.2f}, "
                 f"predicted {pred['extra'] - pred['intra']:+.2f} arcsec")

    text = "\n".join(lines)
    (run.path / "summary.txt").write_text(text + "\n")
    m.to_parquet(run.path / "visits.parquet")
    per.to_csv(run.path / "per_sensor.csv", index=False)
    print(text)
    make_pdf(run.path / "wcs_offsets.pdf", text, m, per, pred)


def _desc(pdf, title, body):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.92, title, fontsize=16, weight="bold")
    fig.text(0.06, 0.86, body, va="top", fontsize=11, wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


def _lim(*arrs, lo=0.5, hi=99.5):
    v = np.concatenate([np.asarray(x) for x in arrs])
    a, b = np.nanpercentile(v, [lo, hi])
    pad = 0.05 * (b - a)
    return a - pad, b + pad


def make_pdf(path, text, m, per, pred):
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.03, 0.97, text, va="top", family="monospace", fontsize=5.6)
        pdf.savefig(fig)
        plt.close(fig)

        _desc(pdf, "CWFS sensor-mean WCS offset against RubinTV",
              "For each visit, the raw-minus-refit WCS offset at the centre of each corner\n"
              "wavefront sensor with a good refit (scatter < 1 arcsec), averaged over the\n"
              "6 to 8 such sensors, against the RubinTV pointing offset of the central CCD\n"
              "(raw minus plate-solved). Sky offsets are rotated into cross-elevation and\n"
              "elevation with the boresight parallactic angle. The next pages show the two\n"
              "against each other, their difference as a 2-D histogram, and the difference\n"
              "against the RubinTV offset. The arc in the difference is a constant offset fixed\n"
              "in the camera frame (CCS), turning with the camera's angle on the sky; the page\n"
              "after shows it in CCS and the Az/El difference once it is removed.")
        fig, axs = plt.subplots(1, 2, figsize=(11, 5.6))
        for ax, (c, rc, lab) in zip(axs, (("xel", "rtv_xel", "cross-elevation"),
                                          ("el", "rtv_el", "elevation"))):
            lim = _lim(m[c], m[rc])
            hb = ax.hexbin(m[rc], m[c], gridsize=80, extent=(*lim, *lim), mincnt=1, bins="log",
                           cmap="viridis")
            ax.plot(lim, lim, color="0.5", lw=1)
            ax.set(xlim=lim, ylim=lim, aspect="equal",
                   xlabel=f"RubinTV central-CCD offset, {lab} [arcsec]",
                   ylabel=f"CWFS sensor-mean offset, {lab} [arcsec]")
            fig.colorbar(hb, ax=ax, label="visits")
        fig.suptitle("CWFS sensor-mean vs RubinTV central-CCD pointing offset (raw minus refit)")
        pdf.savefig(fig)
        plt.close(fig)

        dx, dy = m.xel - m.rtv_xel, m.el - m.rtv_el
        fig, ax = plt.subplots(figsize=(7.5, 7))
        lim = _lim(dx, dy, lo=1, hi=99)
        hb = ax.hist2d(dx, dy, bins=100, range=(lim, lim), cmin=1, cmap="viridis",
                       norm=matplotlib.colors.LogNorm())
        ax.axhline(0, color="0.5", lw=0.8)
        ax.axvline(0, color="0.5", lw=0.8)
        ax.set(aspect="equal", xlabel="Δ cross-elevation, CWFS − RubinTV [arcsec]",
               ylabel="Δ elevation, CWFS − RubinTV [arcsec]",
               title=f"Δ elevation vs Δ cross-elevation, CWFS − RubinTV, n = {len(m)} visits")
        fig.colorbar(hb[3], ax=ax, label="visits")
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(11, 5.6))
        for ax, (d, rc, lab) in zip(axs, ((dx, "rtv_xel", "cross-elevation"),
                                          (dy, "rtv_el", "elevation"))):
            xl, yl = _lim(m[rc]), _lim(d, lo=1, hi=99)
            hb = ax.hexbin(m[rc], d, gridsize=80, extent=(*xl, *yl), mincnt=1, bins="log",
                           cmap="viridis")
            ax.axhline(0, color="0.5", lw=0.8)
            ax.set(xlim=xl, ylim=yl, xlabel=f"RubinTV central-CCD offset, {lab} [arcsec]",
                   ylabel=f"CWFS − RubinTV, {lab} [arcsec]")
            fig.colorbar(hb, ax=ax, label="visits")
        fig.suptitle("Difference CWFS − RubinTV against the RubinTV offset")
        pdf.savefig(fig)
        plt.close(fig)

        fig, axs = plt.subplots(1, 2, figsize=(11, 5.6))
        for ax, (xx, yy, xl, yl, ttl) in zip(axs, (
                (m.d_ccs_x, m.d_ccs_y, "CCS x", "CCS y", "in CCS"),
                (m.xel_c - m.rtv_xel, m.el_c - m.rtv_el, "cross-elevation", "elevation",
                 "in Az/El, CCS offset removed"))):
            lim = _lim(xx, yy, lo=1, hi=99)
            hb = ax.hist2d(xx, yy, bins=100, range=(lim, lim), cmin=1, cmap="viridis",
                           norm=matplotlib.colors.LogNorm())
            ax.axhline(0, color="0.5", lw=0.8)
            ax.axvline(0, color="0.5", lw=0.8)
            ax.set(aspect="equal", xlabel=f"Δ {xl}, CWFS − RubinTV [arcsec]",
                   ylabel=f"Δ {yl}, CWFS − RubinTV [arcsec]", title=f"CWFS − RubinTV {ttl}")
            fig.colorbar(hb[3], ax=ax, label="visits")
        fig.suptitle("CWFS sensor-mean minus RubinTV central-CCD offset: the camera-fixed term")
        pdf.savefig(fig)
        plt.close(fig)

        _desc(pdf, "Per-sensor offsets and the non-telecentric beam",
              "Each sensor's CCS field-angle offset less its visit's sensor mean, split into\n"
              "radial (+ outward from the focal-plane centre) and tangential parts, median\n"
              "over visits. The Batoid prediction is the radial shift of the donut centroid\n"
              "1.5 mm beyond focus (extra-focal, SW0) or before it (intra-focal, SW1), from the\n"
              "unvignetted cone traced through LSST_r.yaml at 622 nm, at the corner-sensor\n"
              "field radius. The camera model places each star at its in-focus position.")
        fig, ax = plt.subplots(figsize=(10, 5.5))
        xs = np.arange(len(per))
        ax.bar(xs - 0.2, per.radial, 0.4, label="measured radial")
        ax.bar(xs + 0.2, per.tangential, 0.4, label="measured tangential")
        ax.scatter(xs - 0.2, [pred[s] for s in per.side], color="k", marker="_", s=400, zorder=3,
                   label="Batoid radial, defocused centroid")
        ax.axhline(0, color="0.5", lw=0.8)
        ax.set_xticks(xs, per.det_name)
        ax.set(ylabel="offset less visit mean [arcsec]",
               title="Per-sensor CCS offset less the visit mean: measured radial and tangential, "
                     "Batoid radial")
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)


if __name__ == "__main__":
    main()
