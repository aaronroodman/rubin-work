"""Per raise-session summary of M1M3 balance moments and IMS pose.

A session runs from ACTIVE (detailedState 7 or 11) to the next state change. Reads the
nightly 1-minute files from pull_m1m3_cell.py and the detailedState history; writes one row
per session with the elevation at raise and the median balance forces and moments, HP net
force and moments, IMS pose, and their slopes against elevation.

    python sessions.py NIGHTLY_DIR detailedState.parquet raise_events.parquet OUT.parquet
"""
import sys, glob
import numpy as np, pandas as pd

nightly, states, raises, out = sys.argv[1:5]
d = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{nightly}/*.parquet"))]).sort_index()
d = d[~d.index.duplicated()]
s = pd.read_parquet(states).detailedState
r = pd.read_parquet(raises).set_index("t_active")
starts = s[s.isin([7, 11])].index
ends = [s.index[s.index > t][0] if (s.index > t).any() else d.index[-1] for t in starts]
rows = []
for t0, t1 in zip(starts, ends):
    w = d.loc[t0 + pd.Timedelta("3min"):t1 - pd.Timedelta("1min")]
    w = w[w.ims_zPosition.abs() < 1e-3].dropna(subset=["el_actualPosition", "bal_mx"])
    if len(w) < 30:
        continue
    row = dict(t_active=t0, t_end=t1, n_min=len(w),
               el_at_raise=r.el.get(t0, np.nan),
               el_med=w.el_actualPosition.median(), el_min=w.el_actualPosition.min(), el_max=w.el_actualPosition.max())
    for c in ["bal_fx", "bal_fy", "bal_fz", "bal_mx", "bal_my", "bal_mz", "hp_fz", "hp_mx", "hp_my",
              "ims_xPosition", "ims_yPosition", "ims_zPosition", "ims_xRotation", "ims_yRotation", "ims_zRotation"]:
        row[c] = w[c].median()
        if w.el_actualPosition.max() - w.el_actualPosition.min() > 15:
            row[c + "_slope_per_deg"] = np.polyfit(w.el_actualPosition, w[c], 1)[0]
    rows.append(row)
pd.DataFrame(rows).to_parquet(out)
print(len(rows), "sessions")
