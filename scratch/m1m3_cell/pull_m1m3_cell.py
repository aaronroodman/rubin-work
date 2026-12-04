"""Pull 1-minute means of M1M3 mirror-position telemetry, one parquet per night.

Topics: MTM1M3 imsData (IMS pose and 8 raw sensors), hardpointActuatorData (pose, forces,
encoders, net force and moment), appliedBalanceForces and appliedForces (net force and
moment), and MTMount elevation. Night of day_obs D: 22:00 UTC on D to 11:00 UTC on D+1.
Resumable: nights already written are skipped. Units are EFD units (m, deg, N, N m).

    python pull_m1m3_cell.py 20250415 20261203 OUTDIR
"""
import asyncio, sys, pathlib, datetime as dt
import pandas as pd
from rubinwork.common.telemetry_clients import make_efd_client

P = ["xPosition", "yPosition", "zPosition", "xRotation", "yRotation", "zRotation"]
FM = ["fx", "fy", "fz", "mx", "my", "mz"]
TOPICS = {
    "ims": ("lsst.sal.MTM1M3.imsData", P + [f"rawSensorData{i}" for i in range(8)]),
    "hp": ("lsst.sal.MTM1M3.hardpointActuatorData",
           P + [f"measuredForce{i}" for i in range(6)] + [f"encoder{i}" for i in range(6)] + FM),
    "bal": ("lsst.sal.MTM1M3.appliedBalanceForces", FM),
    "app": ("lsst.sal.MTM1M3.appliedForces", FM),
    "el": ("lsst.sal.MTMount.elevation", ["actualPosition"]),
}
CHUNKS = [(22, 0, 255), (2, 15, 255), (6, 30, 270)]  # (hour, minute, length in min), 22:00-11:00 UTC


async def query(client, sem, topic, fields, t0, t1):
    sel = ", ".join(f'mean("{f}") AS "{f}"' for f in fields)
    s = (f'SELECT {sel} FROM "efd"."autogen"."{topic}" WHERE time >= \'{t0}\' '
         f'AND time < \'{t1}\' GROUP BY time(60s) fill(none)')
    async with sem:
        for attempt in range(3):
            try:
                r = await client.influx_client.query(s)
                return r if isinstance(r, pd.DataFrame) else pd.DataFrame()
            except Exception as e:  # transient server errors
                err = e
                await asyncio.sleep(5)
        print(f"FAILED {topic} {t0}: {err}", flush=True)
        return None


async def night(client, sem, day, outdir):
    out = outdir / f"m1m3_cell_{day:%Y%m%d}.parquet"
    if out.exists():
        return
    parts, failed = {k: [] for k in TOPICS}, False
    start = dt.datetime.combine(day, dt.time(22, 0), dt.timezone.utc)
    windows = []
    t = start
    for _, _, length in CHUNKS:
        windows.append((t, t + dt.timedelta(minutes=length)))
        t += dt.timedelta(minutes=length)
    tasks = []
    for k, (topic, fields) in TOPICS.items():
        for a, b in windows:
            tasks.append((k, query(client, sem, topic, fields,
                                   a.strftime("%Y-%m-%dT%H:%M:%SZ"), b.strftime("%Y-%m-%dT%H:%M:%SZ"))))
    res = await asyncio.gather(*(t for _, t in tasks))
    for (k, _), r in zip(tasks, res):
        if r is None:
            failed = True
        elif len(r):
            parts[k].append(r)
    if failed:
        return
    frames = [pd.concat(v).add_prefix(f"{k}_") for k, v in parts.items() if v]
    d = pd.concat(frames, axis=1).sort_index() if frames else pd.DataFrame()
    d.to_parquet(out)
    print(f"{day:%Y%m%d} {len(d)} rows", flush=True)


async def main(d0, d1, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    client = make_efd_client()
    sem = asyncio.Semaphore(4)
    days = pd.date_range(d0, d1, freq="D").date
    for i in range(0, len(days), 4):
        await asyncio.gather(*(night(client, sem, d, outdir) for d in days[i:i + 4]))
    print("DONE", flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])))
