import pandas as pd
from efd_q import means
P = ["xPosition","yPosition","zPosition","xRotation","yRotation","zRotation"]
for tag,t0,t1 in [("1104","2026-11-04T21:40:00Z","2026-11-04T23:05:00Z"),("1107","2026-11-07T13:30:00Z","2026-11-07T14:05:00Z"),("1112","2026-11-12T00:00:00Z","2026-11-13T00:00:00Z")]:
    ev = "1s" if tag!="1112" else "30s"
    ims = means("lsst.sal.MTM1M3.imsData", P+[f"rawSensorData{i}" for i in range(8)], t0,t1, ev)
    hp = means("lsst.sal.MTM1M3.hardpointActuatorData", P+[f"measuredForce{i}" for i in range(6)]+[f"encoder{i}" for i in range(6)]+["fx","fy","fz","mx","my","mz"], t0,t1, ev)
    el = means("lsst.sal.MTMount.elevation", ["actualPosition"], t0,t1, ev)
    bal = means("lsst.sal.MTM1M3.appliedBalanceForces", ["fx","fy","fz","mx","my","mz"], t0,t1, ev)
    d = ims.add_prefix("ims_").join(hp.add_prefix("hp_")).join(el.rename(columns={"actualPosition":"el"})).join(bal.add_prefix("bal_"))
    d.to_parquet(f"ptest_{tag}.parquet"); print(tag, len(d), d.el.describe()[["min","max"]].values)
