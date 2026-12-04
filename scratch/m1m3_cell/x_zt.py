import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_parquet("ptest_1104.parquet").loc["2026-11-04T22:45":"2026-11-04T23:05"]
c = pd.read_parquet("positionM1M3_cmds.parquet").loc["2026-11-04T22:45":"2026-11-04T23:05"]
fig, ax = plt.subplots(4,1,figsize=(12,12),sharex=True)
ax[0].step(c.index, c.zPosition*1e3, "k", where="post", label="commanded z")
ax[0].plot(d.index, d.hp_zPosition*1e3, "b--", label="HP z"); ax[0].plot(d.index, d.ims_zPosition*1e3, "b", label="IMS z"); ax[0].legend(); ax[0].set_ylabel("z (mm)")
for i in (0,2,4,6): ax[1].plot(d.index, (d[f"ims_rawSensorData{i}"]-d[f"ims_rawSensorData{i}"].iloc[:60].median())*1e3, label=f"axial raw{i}")
ax[1].legend(); ax[1].set_ylabel("axial IMS sensor change (mm)")
for i in range(6): ax[2].plot(d.index, d[f"hp_measuredForce{i}"], label=f"HP{i}")
ax[2].set_ylim(-1500,1500); ax[2].legend(ncol=6); ax[2].set_ylabel("HP force (N)")
for p in ["fz","mx","my"]: ax[3].plot(d.index, d[f"bal_{p}"], label=f"balance {p} (N or N m)")
ax[3].legend(); ax[3].set_ylim(-3000,3000)
fig.tight_layout(); fig.savefig("ztest_1104.png",dpi=70)
print(c.zPosition.mul(1e3).round(2).tolist())
