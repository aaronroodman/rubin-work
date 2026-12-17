"""Sign calibration on sky: how collOffset (ca, ce) and the TPOINT IA, IE terms move the mount.

For each event during smooth tracking, fit the TMA demand position over ±WINDOW s as a
quadratic in time plus a step at the event, in azimuth (× cos E, arcsec on sky) and
elevation (arcsec). Events: MTAOS collOffset commands (step against Δca, Δce) and
pointing-model reloads that change IA or IE (step against ΔIA, ΔIE). The fitted gains
(demand step per unit change) fix the signs relating collOffset to the TPOINT terms.

    python astrometry/lut_v24_pointing/code/sign_calibration.py
"""
import asyncio
import os

import numpy as np
import pandas as pd
from astropy.time import Time, TimeDelta

from rubinwork.common import study_run

WINDOW = 15.0              # s either side of the event
GAP = 1.5                  # s excluded after the event (settling)
MAX_VEL = 0.02             # deg/s: tracking, not slewing
MAX_RMS = 0.3              # arcsec: fit residual rms for a clean event
MIN_STEP = 1.0             # arcsec: smallest commanded change used
COLL_RANGE = ("2026-12-10T22:00:00", "2026-12-17T10:00:00")
MODEL_RANGE = ("2025-11-01T00:00:00", "2026-12-17T00:00:00")
MAX_COLL_EVENTS = 250


def parse_model(names, values):
    vals = [float(v.split()[0]) if v.strip() else np.nan for v in values.split(",")]
    return dict(zip(names.split(","), vals))


async def fetch_events(c):
    t = lambda s: Time(s, scale="utc")  # noqa: E731
    co = await c.select_time_series("lsst.sal.MTPtg.command_collOffset", ["ca", "ce", "num"],
                                    t(COLL_RANGE[0]), t(COLL_RANGE[1]))
    co = co[co.num == 0].sort_index()
    co = co.assign(d1=co.ca.diff(), d2=co.ce.diff()).dropna()
    co = co[(co.d1.abs() > MIN_STEP) | (co.d2.abs() > MIN_STEP)].iloc[:MAX_COLL_EVENTS]
    co["kind"] = "collOffset"
    pm = await c.select_time_series("lsst.sal.MTPtg.logevent_pointingModel",
                                    ["pointingModelTermNames", "pointingModelTermValues"],
                                    t(MODEL_RANGE[0]), t(MODEL_RANGE[1]))
    rows, prev = [], None
    for ts, r in pm.sort_index().iterrows():
        m = parse_model(r.pointingModelTermNames, r.pointingModelTermValues)
        if prev is not None and "IA" in m and "IA" in prev and "IE" in m and "IE" in prev:
            d1, d2 = m["IA"] - prev["IA"], m["IE"] - prev["IE"]
            others = {k for k in set(m) | set(prev) if k not in ("IA", "IE")
                      and m.get(k) != prev.get(k)}
            if (abs(d1) > MIN_STEP or abs(d2) > MIN_STEP) and not others:
                rows.append({"time": ts, "d1": d1, "d2": d2, "kind": "model_IA_IE"})
        prev = m
    ev = pd.concat([co[["d1", "d2", "kind"]].rename_axis("time").reset_index(),
                    pd.DataFrame(rows)], ignore_index=True)
    return ev


def step_fit(df, t_event):
    tt = (df.index - t_event).total_seconds().to_numpy()
    keep = (tt < 0) | (tt > GAP)
    tt, y = tt[keep], df.demandPosition.to_numpy()[keep] * 3600.0
    X = np.column_stack([np.ones_like(tt), tt, tt ** 2, (tt > 0).astype(float)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    rms = float(np.std(y - X @ coef))
    return coef[3], rms, float(np.abs(df.actualVelocity).max())


async def measure(c, ev):
    out = []
    for _, e in ev.iterrows():
        t0 = Time(e.time.tz_convert(None).to_pydatetime(), scale="utc")
        lo, hi = t0 - TimeDelta(WINDOW, format="sec"), t0 + TimeDelta(WINDOW, format="sec")
        try:
            el = await c.select_time_series("lsst.sal.MTMount.elevation",
                                            ["demandPosition", "actualVelocity"], lo, hi)
            az = await c.select_time_series("lsst.sal.MTMount.azimuth",
                                            ["demandPosition", "actualVelocity"], lo, hi)
        except Exception:
            continue
        if len(el) < 50 or len(az) < 50:
            continue
        s_el, rms_el, v_el = step_fit(el, e.time)
        s_az, rms_az, v_az = step_fit(az, e.time)
        cos_e = np.cos(np.deg2rad(el.demandPosition.mean()))
        out.append({**e.to_dict(), "el_deg": el.demandPosition.mean(),
                    "az_deg": az.demandPosition.mean(), "step_el": s_el,
                    "step_az_cosE": s_az * cos_e, "rms_el": rms_el, "rms_az_cosE": rms_az * cos_e,
                    "vmax": max(v_el, v_az)})
    return pd.DataFrame(out)


def gains(m):
    lines = []
    for kind, (n1, n2) in (("collOffset", ("ca", "ce")), ("model_IA_IE", ("IA", "IE"))):
        k = m[(m.kind == kind) & m.clean]
        for comp, dcol, scol in ((n1, "d1", "step_az_cosE"), (n2, "d2", "step_el")):
            kk = k[k[dcol].abs() > MIN_STEP]
            if len(kk) < 2:
                lines.append(f"{kind}: {comp}: too few clean events ({len(kk)})")
                continue
            g = kk[scol] / kk[dcol]
            lines.append(f"{kind}: demand step / Δ{comp}: median {g.median():+.3f} (dimensionless; "
                         f"{'Az·cosE' if scol.startswith('step_az') else 'El'} arcsec per arcsec), "
                         f"16-84 pct {g.quantile(.16):+.3f} to {g.quantile(.84):+.3f}, n = {len(kk)}")
    return lines


def main():
    from lsst_efd_client import EfdClient
    os.environ.setdefault("EFDAUTH", os.path.expanduser("~/.lsst/efdauth.json"))
    run = study_run("astrometry/lut_v24_pointing", "sign_calibration")

    async def go():
        c = EfdClient("usdf_efd")
        ev = await fetch_events(c)
        print(f"events: {ev.kind.value_counts().to_dict()}")
        return await measure(c, ev)
    m = asyncio.run(go())
    m["clean"] = (m.vmax < MAX_VEL) & (m.rms_el < MAX_RMS) & (m.rms_az_cosE < MAX_RMS)
    m.to_csv(run.path / "sign_calibration.csv", index=False, float_format="%.6g")
    lines = [f"measured {len(m)} events, clean {int(m.clean.sum())}: "
             f"{m[m.clean].kind.value_counts().to_dict()}"] + gains(m)
    (run.path / "gains.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    run.write()
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
