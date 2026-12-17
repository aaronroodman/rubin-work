"""Signs of the TPOINT terms and collOffset in mount coordinates, from MTPtg.mountStatus.

TCSpk publishes the mount encoder position (``mountAz``, ``mountEl``) and the sky position
it implies through the inverse pointing model (``mountRA`` [h], ``mountDec`` [deg], FK5
J2000). Transforming that sky position to the observed place (astropy AltAz with
refraction) and differencing gives what the model and the collimation offsets add:

    dS = (mountAz − A_obs)·cos E,   dE = mountEl − E_obs   [arcsec].

Fit dS and dE with the term shapes plus the collOffset (ca, ce) in force, and compare the
fitted coefficients with the loaded term values: their ratio is each term's sign in mount
coordinates. The refraction model is approximate, so dE also gets a free cot E term; the
constant terms also take up handset and guider offsets not recorded here.

    python astrometry/lut_v24_pointing/code/sign_from_mountstatus.py
"""
import asyncio
import os

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import FK5, AltAz, EarthLocation, SkyCoord
from astropy.time import Time, TimeDelta

from rubinwork.common import study_run
from rubinwork.common.utils import nmad

LOCATION = EarthLocation(lat=-30.2446 * u.deg, lon=-70.7494 * u.deg, height=2663 * u.m)
NIGHTS = ["2026-12-15", "2026-12-16", "2026-12-17"]   # UTC dates of the night's 00h-09h
STEP_MIN = 3.0
MAX_VEL = 0.02           # deg/s
# Model in force (MTPtg.logevent_pointingModel, loaded 2026-06-12 00:52 UTC; the 2026-02-17 fit) [arcsec].
MODEL = {"IA": -4.6218, "IE": -171.1259, "CA": 41.2552, "AN": 2.4016, "AW": 31.1278, "TF": -46.1338}


async def fetch():
    from lsst_efd_client import EfdClient
    c = EfdClient("usdf_efd")
    rows = []
    for night in NIGHTS:
        t = Time(f"{night}T00:30:00", scale="utc")
        for k in range(int(8.5 * 60 / STEP_MIN)):
            t0 = t + TimeDelta(k * STEP_MIN * 60, format="sec")
            t1 = t0 + TimeDelta(1, format="sec")
            try:
                ms = await c.select_time_series("lsst.sal.MTPtg.mountStatus",
                                                ["mountAz", "mountEl", "mountRA", "mountDec"],
                                                t0, t1)
                ts = await c.select_time_series("lsst.sal.MTPtg.currentTargetStatus",
                                                ["demandAzVelocity", "demandElVelocity"], t0, t1)
            except Exception:
                continue
            if len(ms) == 0 or len(ts) == 0:
                continue
            r = ms.iloc[0]
            v = max(abs(ts.demandAzVelocity).max(), abs(ts.demandElVelocity).max())
            rows.append({"time": ms.index[0], **r.to_dict(), "vel": v})
        co = await c.select_time_series("lsst.sal.MTPtg.command_collOffset", ["ca", "ce", "num"],
                                        t - TimeDelta(1, format="jd"), t + TimeDelta(0.5, format="jd"))
        rows_co = co[co.num == 0][["ca", "ce"]]
        if night == NIGHTS[0]:
            coll = rows_co
        else:
            coll = pd.concat([coll, rows_co])
    return pd.DataFrame(rows), coll.sort_index()


def main():
    os.environ.setdefault("EFDAUTH", os.path.expanduser("~/.lsst/efdauth.json"))
    run = study_run("astrometry/lut_v24_pointing", "sign_from_mountstatus")
    d, coll = asyncio.run(fetch())
    d = d[(d.vel < MAX_VEL) & (d.mountEl > 20)].sort_values("time")
    d = pd.merge_asof(d, coll[~coll.index.duplicated()], left_on="time", right_index=True,
                      direction="backward")
    t = Time(d.time.dt.tz_convert(None).to_numpy().astype("datetime64[ns]"), scale="utc")
    sky = SkyCoord(ra=d.mountRA.to_numpy() * 15 * u.deg, dec=d.mountDec.to_numpy() * u.deg,
                   frame=FK5(equinox="J2000"))
    aa = sky.transform_to(AltAz(obstime=t, location=LOCATION, pressure=744 * u.hPa,
                                temperature=10 * u.deg_C, relative_humidity=0.2,
                                obswl=0.62 * u.um))
    a_obs, e_obs = aa.az.deg, aa.alt.deg
    da = ((d.mountAz.to_numpy() - a_obs + 180) % 360 - 180) * 3600
    E = np.deg2rad(d.mountEl.to_numpy())
    A = np.deg2rad(a_obs)
    dS = da * np.cos(E)
    dE = (d.mountEl.to_numpy() - e_obs) * 3600
    d = d.assign(a_obs=a_obs, dS=dS, dE=dE)

    # Drop samples TCSpk was not tracking (stale RA/Dec): beyond 5 nMAD of the median.
    ok = ((np.abs(d.dS - d.dS.median()) < 5 * nmad(d.dS))
          & (np.abs(d.dE - d.dE.median()) < 5 * nmad(d.dE)))
    n_all = len(d)
    d = d[ok]
    E = np.deg2rad(d.mountEl.to_numpy())
    A = np.deg2rad(d.a_obs.to_numpy())
    # Free fit of the mount offset on the term shapes and the collOffset in force.
    # Prediction if mount offset = -(TPOINT correction), TPOINT ΔA in the increasing-azimuth
    # sense: dS = CA + IA cos E + AN sin A sin E + AW cos A sin E + ca;
    # dE = -IE + TF cos E + AN cos A - AW sin A - ce.
    cols_s = {"CA (1)": np.ones_like(E), "IA (cos E)": np.cos(E),
              "AN (sin A sin E)": np.sin(A) * np.sin(E), "AW (cos A sin E)": np.cos(A) * np.sin(E),
              "ca gain": d.ca.to_numpy()}
    pred_s = [MODEL["CA"], MODEL["IA"], MODEL["AN"], MODEL["AW"], 1.0]
    cols_e = {"-IE (1)": np.ones_like(E), "TF (cos E)": np.cos(E), "AN (cos A)": np.cos(A),
              "-AW (sin A)": np.sin(A), "ce gain": d.ce.to_numpy(), "refraction (cot E)": 1 / np.tan(E)}
    pred_e = [-MODEL["IE"], MODEL["TF"], MODEL["AN"], -MODEL["AW"], -1.0, np.nan]
    lines = [f"samples {len(d)} of {n_all} (tracking, El > 20 deg, within 5 nMAD), nights {NIGHTS}",
             "mount offset = encoder - observed place [arcsec]; fitted vs predicted coefficient "
             "(arcsec, gains dimensionless)"]
    for name, cols, pred, y in (("cross-elevation dS", cols_s, pred_s, d.dS.to_numpy()),
                                ("elevation dE", cols_e, pred_e, d.dE.to_numpy())):
        X = np.column_stack(list(cols.values()))
        g, *_ = np.linalg.lstsq(X, y, rcond=None)
        lines.append(f"{name}: residual nMAD {nmad(y - X @ g):.2f} arcsec")
        lines += [f"    {k:20s} fitted {gi:+8.2f}   predicted {pi:+8.2f}"
                  for k, gi, pi in zip(cols, g, pred)]
    print("\n".join(lines))
    (run.path / "gains.txt").write_text("\n".join(lines) + "\n")
    d.to_csv(run.path / "mountstatus.csv", index=False, float_format="%.7g")
    run.write()
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
