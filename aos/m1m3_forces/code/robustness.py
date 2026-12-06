"""Robustness of the leading open-loop pairs to the control set and the session grouping.

For each pair, the within-session partial rank correlation (as in `scan.py`) with three
control sets: base (elevation, elevation^2, sin and cos rotator, vertical gradient);
ctrl (base plus minutes since raise, M1M3, camera and outside air temperature, inside
and outside wind); ctrl + truss (plus mean TMA truss temperature). t over 10 session
groups, for 5 different random groupings. Zernikes are the corner mean of the open loop.

    python aos/m1m3_forces/code/robustness.py SESSIONS_RUN_DIR OPEN_LOOP_PARQUET
"""
import sys
import pathlib
import numpy as np
import pandas as pd

from rubinwork.common import study_run
from rubinwork.products.value_added import reader as va

PAIRS = [("m1m3_bal_fx", "z7"), ("m1m3_bal_fx", "olv5"), ("m1m3_bal_fx", "oldof3"),
         ("m1m3_bal_fx", "oldof9"), ("m1m3_ims_rz_arcsec", "z7"), ("m1m3_ims_rz_arcsec", "olv5"),
         ("m1m3_bal_fz", "z4"), ("m1m3_bal_fz", "olv1"), ("m1m3_ims_z_um", "z22"),
         ("m1m3_ims_rx_arcsec", "olv5")]
BASE = ["el", "el2", "srot", "crot", "zgrad"]
CTRL = ["m1m3_min_since_raise", "m1m3_air_temp", "cam_air_temp", "outside_temp",
        "wind_speed_inside", "wind_speed_outside"]
TRUSS = ["truss_temp_mean_c"]
N_GROUP, SEEDS = 10, (20261206, 0, 1, 2, 3)

run = study_run("aos/m1m3_forces", "robustness")
v = pd.read_parquet(pathlib.Path(sys.argv[1]) / "visits.parquet")
v = v[v.on_sky]
ol = pd.read_parquet(sys.argv[2])
zs = sorted({y for _, y in PAIRS if y.startswith("z")})
for z in zs:
    ol[z] = ol[[c for c in ol.columns if c.startswith("olz_") and c.endswith(f"_{z}")]].mean(axis=1)
d = v.merge(ol[["visit_id"] + sorted({y for _, y in PAIRS})], on="visit_id")
d = va.join_consdb(d, groups=["thermal", "wind"])
d = d.rename(columns={"m1m3_raise_utc": "sess", "m1m3_z_gradient_c_per_m": "zgrad"})
d["el"] = d.altitude_deg - 60.0
d["el2"] = d.el ** 2
d["srot"] = np.sin(np.radians(d.rotator_angle_deg))
d["crot"] = np.cos(np.radians(d.rotator_angle_deg))
for c in CTRL + TRUSS:
    d[c] = d[c].fillna(d.groupby("sess")[c].transform("median"))
d = d.dropna(subset=BASE + CTRL + TRUSS + ["sess"])
d = d[d.groupby("sess").visit_id.transform("size") >= 20].reset_index(drop=True)
sess = d.sess.unique()


def partial(x, y, nuis, seed):
    """Partial rank rho over all visits, and t over session groups."""
    m = d[[x, y]].notna().all(axis=1).values
    dd = d[m]
    gid = dd.sess.map(dict(zip(sess, np.random.default_rng(seed).integers(0, N_GROUP, len(sess))))).values
    N = (dd[nuis] - dd.groupby("sess")[nuis].transform("mean")).values

    def res(c):
        z = dd[c].rank(pct=True)
        z = (z - z.groupby(dd.sess).transform("mean")).values
        return z - N @ np.linalg.lstsq(N, z, rcond=None)[0]
    a, b = res(x), res(y)
    g = np.array([np.corrcoef(a[gid == k], b[gid == k])[0, 1] for k in range(N_GROUP)])
    return np.corrcoef(a, b)[0, 1], g.mean() / (g.std(ddof=1) / np.sqrt(N_GROUP))


rows = []
for x, y in PAIRS:
    r = {"tel": x, "wf": y}
    for lab, nu in (("base", BASE), ("ctrl", BASE + CTRL), ("ctrl_truss", BASE + CTRL + TRUSS)):
        r[f"rho_{lab}"], r[f"t_{lab}"] = partial(x, y, nu, SEEDS[0])
    ts = [partial(x, y, BASE + CTRL + TRUSS, s)[1] for s in SEEDS]
    r["t_min"], r["t_max"] = min(ts), max(ts)
    rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(run.path / "robustness.csv", index=False)
out = [f"{len(d)} visits, {len(sess)} sessions; partial rank rho (dimensionless), t over {N_GROUP} session groups"]
for _, r in t.iterrows():
    out.append(f"{r.tel:20s} {r.wf:7s} base {r.rho_base:+.3f} (t {r.t_base:+5.1f})  ctrl {r.rho_ctrl:+.3f} "
               f"(t {r.t_ctrl:+5.1f})  ctrl+truss {r.rho_ctrl_truss:+.3f} (t {r.t_ctrl_truss:+5.1f}); "
               f"t over {len(SEEDS)} groupings {r.t_min:+.1f} to {r.t_max:+.1f}")
print("\n".join(out))
(run.path / "summary.txt").write_text("\n".join(out) + "\n")
