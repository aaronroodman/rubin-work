import pandas as pd
from efd_q import q
pd.set_option("display.width",250); pd.set_option("display.max_rows",400)
d=q('SELECT * FROM "efd"."autogen"."lsst.sal.MTM1M3.command_positionM1M3" WHERE time >= \'2026-11-01T00:00:00Z\' AND time < \'2026-11-20T00:00:00Z\'')
d=d[[c for c in d.columns if not c.startswith("private")]]
d.to_parquet("positionM1M3_cmds.parquet")
d2=d.copy(); 
for c in ["xPosition","yPosition","zPosition"]: d2[c]=(d2[c]*1e3).round(3)
for c in ["xRotation","yRotation","zRotation"]: d2[c]=(d2[c]*3600).round(1)
print("positions mm, rotations arcsec (assuming deg)")
print(d2.iloc[::4].to_string())
