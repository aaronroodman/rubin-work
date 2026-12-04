import pandas as pd
from efd_q import q
pd.set_option("display.width",250)
for t in ["logevent_appliedActiveOpticForces","logevent_appliedOffsetForces","logevent_appliedStaticForces"]:
    d=q(f'SELECT "fz","mx","my","forceMagnitude" FROM "efd"."autogen"."lsst.sal.MTM1M3.{t}" WHERE time >= \'2025-04-14T00:00:00Z\' AND time < \'2026-12-04T00:00:00Z\'')
    d.to_parquet(f"{t}.parquet")
    print("==",t,len(d))
    if len(d):
        g=d.resample("D").agg(["median","max"]).dropna(how="all")
        print(g.loc["2025-04-14":"2025-05-28"].round(1).to_string()[:6000])
