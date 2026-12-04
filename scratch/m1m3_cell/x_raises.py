import pandas as pd, numpy as np, asyncio
from efd_q import client
P = ["xPosition","yPosition","zPosition","xRotation","yRotation","zRotation"]
F = P+[f"rawSensorData{i}" for i in range(8)]
s = pd.read_parquet("detailedState.parquet").detailedState
ev=[]
for (t0,a),(t1,b) in zip(s.items(), list(s.items())[1:]):
    if a in (6,10) and b in (7,11): ev.append((t0,t1,a))
ev = pd.DataFrame(ev, columns=["t_raise","t_active","state"]); print(len(ev))
def fmt(t): return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
async def one(sem, t0, t1):
    sel=", ".join(f'mean("{f}") AS "{f}"' for f in F)
    out=[]
    async with sem:
        for topic,ff,a,b in [("lsst.sal.MTM1M3.imsData",sel,t0-pd.Timedelta("70s"),t0-pd.Timedelta("10s")),("lsst.sal.MTM1M3.imsData",sel,t1+pd.Timedelta("60s"),t1+pd.Timedelta("120s")),
                             ("lsst.sal.MTMount.elevation",'mean("actualPosition") AS el',t0-pd.Timedelta("70s"),t1+pd.Timedelta("120s"))]:
            r = await client().influx_client.query(f'SELECT {ff} FROM "efd"."autogen"."{topic}" WHERE time >= \'{fmt(a)}\' AND time < \'{fmt(b)}\'')
            out.append(r.iloc[0] if isinstance(r,pd.DataFrame) and len(r) else None)
    return out
async def main():
    sem=asyncio.Semaphore(6)
    return await asyncio.gather(*(one(sem,a,b) for a,b in zip(ev.t_raise,ev.t_active)))
res = asyncio.get_event_loop().run_until_complete(main())
rows=[]
for (i,e),(pk,ac,el) in zip(ev.iterrows(),res):
    r=dict(e)
    if pk is not None: r.update({f"parked_{k}":v for k,v in pk.items()})
    if ac is not None: r.update({f"active_{k}":v for k,v in ac.items()})
    if el is not None: r["el"]=el["el"]
    rows.append(r)
out=pd.DataFrame(rows); out.to_parquet("raise_events.parquet"); print(out.notna().sum().head(10))
