import pandas as pd
from efd_q import q
pd.set_option("display.width",250); pd.set_option("display.max_rows",400)
T0,T1="2025-01-01T00:00:00Z","2026-12-04T12:00:00Z"
for t in ["command_positionM1M3","command_translateM1M3","command_moveHardpointActuators","command_testHardpoint","command_enableHardpointCorrections","command_disableHardpointCorrections"]:
    d=q(f'SELECT * FROM "efd"."autogen"."lsst.sal.MTM1M3.{t}" WHERE time >= \'{T0}\' AND time < \'{T1}\'')
    d = d[[c for c in d.columns if not c.startswith("private")]] if len(d) else d
    print("==",t,len(d))
    if len(d):
        g = d.groupby(d.index.strftime("%Y-%m-%d")).size()
        print(g.to_string())
