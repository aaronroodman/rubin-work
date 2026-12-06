"""Physical size of the CWFS correlations that survive the controls in `scan.py ctrl`.

For each pair, the corner-mean OCS Zernike deviation (zk_OCS_mtaos minus intrinsic,
mean over the four corner rafts, um) is fit on the telemetry quantity, both demeaned
per raise session, with the ctrl nuisance terms (elevation, elevation^2, sin and cos
rotator, vertical gradient, minutes since raise, M1M3, camera and outside air
temperature, inside and outside wind speed, mean TMA truss temperature). Huber; errors from a 10-group jackknife
over sessions. The implied wavefront change is the slope times the median
within-session standard deviation of the telemetry quantity left after the nuisance terms.

With OPEN_LOOP_PARQUET (from `build_open_loop.py`), the wavefront is the open loop,
deviation - Trim: corner-mean ``olz`` Zernikes [um], ``oldof`` [um, deg] or ``olv``
[dimensionless].

    python aos/m1m3_forces/code/key_pairs.py SESSIONS_RUN_DIR [OPEN_LOOP_PARQUET]
"""
import sys
import pathlib
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

from rubinwork.common import study_run
from rubinwork.products.value_added import reader as va
from rubinwork.products.cwfs_science import reader as cs

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
PAIRS = [("m1m3_ims_z_um", "um", 22), ("m1m3_ims_rz_arcsec", "arcsec", 7),
         ("m1m3_bal_fx", "N", 7), ("m1m3_ims_x_um", "um", 20), ("m1m3_ims_y_um", "um", 20)]
CTRL = ["m1m3_min_since_raise", "m1m3_air_temp", "cam_air_temp", "outside_temp",
        "wind_speed_inside", "wind_speed_outside", "truss_temp_mean_c"]
NUIS = ["el", "el2", "srot", "crot", "zgrad"] + CTRL
N_GROUP = 10
OPEN = len(sys.argv) > 2
if OPEN:
    PAIRS = [("m1m3_bal_fz", "N", "z4"), ("m1m3_bal_fz", "N", "olv1"), ("m1m3_bal_fx", "N", "z7"),
             ("m1m3_bal_fx", "N", "olv5"), ("m1m3_bal_fx", "N", "oldof3"), ("m1m3_bal_fx", "N", "oldof9"),
             ("m1m3_ims_rz_arcsec", "arcsec", "z7"), ("m1m3_ims_z_um", "um", "z22"),
             ("m1m3_ims_rx_arcsec", "arcsec", "olv5"), ("m1m3_ims_rx_arcsec", "arcsec", "z4")]

run = study_run("aos/m1m3_forces", "key_pairs_open_loop" if OPEN else "key_pairs")
v = pd.read_parquet(pathlib.Path(sys.argv[1]) / "visits.parquet")
v = v[v.on_sky]
tel = sorted({p[0] for p in PAIRS})
extra = va.visits(columns=[c for c in tel + ["m1m3_min_since_raise"] if c not in v.columns])
v = v.merge(extra[["visit_id"] + [c for c in extra.columns if c not in v.columns]], on="visit_id")
if OPEN:
    ol = pd.read_parquet(sys.argv[2])
    WQ = sorted({p[2] for p in PAIRS})
    for q in WQ:
        if q.startswith("z"):
            ol[q] = ol[[c for c in ol.columns if c.startswith("olz_") and c.endswith(f"_{q}")]].mean(axis=1)
    d = v.merge(ol[["visit_id"] + WQ], on="visit_id")
    src = "open loop (deviation - Trim), corner mean for Zernikes"
else:
    r = cs.load_table("raft_visits", "d14-sparse_rso1224", build="20261202")
    js = sorted({p[2] for p in PAIRS})
    for j in js:
        r[f"d{j}"] = r[f"zk_OCS_mtaos_z{j}"] - r[f"zk_intrinsic_OCS_mtaos_z{j}"]
    w = r.groupby(["day_obs", "seq_num"])[[f"d{j}" for j in js]].mean().reset_index()
    d = v.merge(w, on=["day_obs", "seq_num"])
    PAIRS = [(a, u, f"d{j}") for a, u, j in PAIRS]
    WQ = sorted({p[2] for p in PAIRS})
    src = "corner-mean CWFS deviation, OCS, d14-sparse_rso1224@20261202"
d = va.join_consdb(d, groups=["thermal", "wind"])
d = d.rename(columns={"m1m3_raise_utc": "sess", "m1m3_z_gradient_c_per_m": "zgrad"})
d["el"] = d.altitude_deg - 60.0
d["el2"] = d.el ** 2
d["srot"] = np.sin(np.radians(d.rotator_angle_deg))
d["crot"] = np.cos(np.radians(d.rotator_angle_deg))
for c in CTRL:
    d[c] = d[c].fillna(d.groupby("sess")[c].transform("median"))
d = d.dropna(subset=NUIS + ["sess"])
d = d[d.groupby("sess").visit_id.transform("size") >= 20].reset_index(drop=True)
cols = NUIS + tel + WQ
dm = d[cols] - d.groupby("sess")[cols].transform("mean")
sess = d.sess.unique()
gid = d.sess.map(dict(zip(sess, np.random.default_rng(20261206).integers(0, N_GROUP, len(sess))))).values

out = [f"{len(d)} visits, {len(sess)} sessions; {src}"]
def wunit(q):
    return "dimensionless" if q.startswith("olv") else "deg" if q in ("oldof3", "oldof4", "oldof8", "oldof9") else "um"


for t, u, q in PAIRS:
    m = dm[[t, q]].notna().all(axis=1).values
    X = sm.add_constant(dm.loc[m, [t] + NUIS].values, has_constant="add")
    y = dm.loc[m, q].values
    fit = lambda k: sm.RLM(y[k], X[k], M=sm.robust.norms.HuberT()).fit().params[1]
    b = fit(np.ones(m.sum(), bool))
    jk = np.array([fit(gid[m] != k) for k in range(N_GROUP)])
    se = np.sqrt((N_GROUP - 1) / N_GROUP * ((jk - jk.mean()) ** 2).sum())
    Xn = sm.add_constant(dm.loc[m, NUIS].values, has_constant="add")
    tres = dm.loc[m, t].values - Xn @ np.linalg.lstsq(Xn, dm.loc[m, t].values, rcond=None)[0]
    sd = pd.Series(tres).groupby(d.sess.values[m]).std().median()
    ysd = d[m].groupby("sess")[q].std().median()
    wu = wunit(q)
    out.append(f"{q} on {t}: {b:+.3e} +- {se:.1e} {wu} per {u}; median within-session std of {t} "
               f"after nuisance {sd:.3g} {u} -> {b * sd:+.4f} {wu} of {q}, against within-session std of {q} {ysd:.4f} {wu}")
print("\n".join(out))
(run.path / "summary.txt").write_text("\n".join(out) + "\n")
