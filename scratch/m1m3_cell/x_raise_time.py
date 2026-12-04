import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
e = pd.read_parquet("raise_events.parquet").dropna(subset=["parked_zPosition","active_zPosition","el"])
e = e[(e.active_zPosition-e.parked_zPosition)>3e-3]
s = pd.read_parquet("detailedState.parquet").detailedState
lf = s[s==13].index
fig, ax = plt.subplots(4,1,figsize=(13,12),sharex=True)
for a,(col,sc,lab) in zip(ax,[("active_zPosition",1e3,"IMS z (mm)"),("active_xRotation",3600,"IMS Rx (arcsec)"),("active_yRotation",3600,"IMS Ry (arcsec)"),("active_zRotation",3600,"IMS Rz (arcsec)")]):
    sc_=a.scatter(e.t_active, e[col]*sc, c=e.el, s=10, cmap="viridis", vmin=0, vmax=90)
    a.set_ylabel(lab)
    lo,hi=np.nanpercentile(e[col]*sc,[1,99]); pad=0.2*(hi-lo); a.set_ylim(lo-pad,hi+pad)
for t in lf: ax[0].axvline(t, color="r", lw=0.3, alpha=0.3)
fig.colorbar(sc_, ax=ax, label="TMA elevation at raise (deg)")
ax[0].set_title("M1M3 IMS pose 60-120 s after each raise (n = %d); red lines: LOWERINGFAULT events (n = %d)"%(len(e),len(lf)))
fig.savefig("raise_pose_vs_time.png",dpi=70)
print(pd.Series(1,index=lf).resample("MS").sum().to_string())
