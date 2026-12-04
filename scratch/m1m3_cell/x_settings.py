import pandas as pd
from efd_q import q
pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
T0,T1="2025-01-01T00:00:00Z","2026-12-04T00:00:00Z"
for t,cols in [("logevent_displacementSensorSettings",["xPositionOffset","yPositionOffset","zPositionOffset","xRotationOffset","yRotationOffset","zRotationOffset"]),
               ("logevent_positionControllerSettings",[f"referencePosition{i}" for i in range(6)]+["lowerPositionOffset"])]:
    sel=", ".join(f'"{c}"' for c in cols)
    d=q(f'SELECT {sel} FROM "efd"."autogen"."lsst.sal.MTM1M3.{t}" WHERE time >= \'{T0}\' AND time < \'{T1}\'')
    print("==",t,len(d))
    ch = d[(d.diff().abs().sum(axis=1)>0) | (pd.Series(range(len(d)),index=d.index)==0)]
    print(ch.to_string())
