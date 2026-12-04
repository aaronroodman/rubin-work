import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for tag in ["1104","1107"]:
    d = pd.read_parquet(f"ptest_{tag}.parquet")
    fig, ax = plt.subplots(5,1,figsize=(13,15),sharex=True)
    for p,c in zip("xyz","rgb"):
        ax[0].plot(d.index, d[f"hp_{p}Position"]*1e3, c+"--", label=f"HP {p}"); ax[0].plot(d.index, d[f"ims_{p}Position"]*1e3, c, label=f"IMS {p}")
    ax[0].set_ylabel("mirror position (mm)"); ax[0].legend(ncol=6)
    for p,c in zip("xyz","rgb"):
        ax[1].plot(d.index, d[f"hp_{p}Rotation"]*3600, c+"--", label=f"HP R{p}"); ax[1].plot(d.index, d[f"ims_{p}Rotation"]*3600, c, label=f"IMS R{p}")
    ax[1].set_ylabel("rotation (arcsec)"); ax[1].legend(ncol=6); ax[1].set_ylim(-60,60)
    for i in range(6): ax[2].plot(d.index, d[f"hp_measuredForce{i}"], label=f"HP{i}")
    ax[2].set_ylabel("HP force (N)"); ax[2].legend(ncol=6); ax[2].set_ylim(-3000,3000)
    for p in ["fx","fy","fz"]: ax[3].plot(d.index, d[f"hp_{p}"], label=f"HP {p}"); ax[3].plot(d.index, d[f"bal_{p}"], ":", label=f"bal {p}")
    ax[3].set_ylabel("force (N)"); ax[3].legend(ncol=6); ax[3].set_ylim(-5000,5000)
    for i in range(8): ax[4].plot(d.index, d[f"ims_rawSensorData{i}"]*1e3, label=f"raw{i}")
    ax[4].set_ylabel("IMS raw (mm)"); ax[4].legend(ncol=8)
    fig.suptitle(f"M1M3 positionM1M3 test 2026{tag}, elevation {d.el.median():.1f} deg"); fig.tight_layout(); fig.savefig(f"ptest_{tag}.png",dpi=70)
