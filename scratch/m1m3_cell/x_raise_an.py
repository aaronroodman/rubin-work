import pandas as pd, numpy as np
pd.set_option("display.width",250)
e = pd.read_parquet("raise_events.parquet").dropna(subset=["parked_zPosition","active_zPosition","el"])
e["elbin"] = pd.cut(e.el,[-1,5,30,50,70,85,91])
for i in range(8): e[f"d{i}"] = (e[f"active_rawSensorData{i}"]-e[f"parked_rawSensorData{i}"])*1e3
for p in "xyz": e[f"dpos_{p}"] = (e[f"active_{p}Position"]-e[f"parked_{p}Position"])*1e3
for p in "xyz": e[f"drot_{p}"] = (e[f"active_{p}Rotation"]-e[f"parked_{p}Rotation"])*3600
for p in "xyz": e[f"act_rot_{p}"] = e[f"active_{p}Rotation"]*3600
for p in "xyz": e[f"act_pos_{p}"] = e[f"active_{p}Position"]*1e3
# keep events where the mirror really rose: z change > 3 mm
ok = e[e.dpos_z>3]
print(len(e), "events;", len(ok), "with z rise > 3 mm")
cols=[f"d{i}" for i in (0,2,4,6)]+[f"d{i}" for i in (1,3,5,7)]+["dpos_x","dpos_y","dpos_z","drot_x","drot_y","drot_z"]
print("raise change active-minus-parked, median by elevation bin: raw sensors and positions in mm, rotations in arcsec")
print(ok.groupby("elbin",observed=True)[cols].median().round(2).assign(n=ok.groupby("elbin",observed=True).size()).to_string())
print("\nactive-state IMS pose right after raise, median and nMAD by elevation bin (mm, arcsec)")
a=["act_pos_x","act_pos_y","act_pos_z","act_rot_x","act_rot_y","act_rot_z"]
print(ok.groupby("elbin",observed=True)[a].median().round(3).to_string())
nm=lambda x: 1.4826*np.median(np.abs(x-np.median(x)))
print(ok.groupby("elbin",observed=True)[a].agg(nm).round(3).to_string())
ok.drop(columns="elbin").to_parquet("raise_ok.parquet")
