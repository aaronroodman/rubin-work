"""Step 3d: is the anticorrelated M2 dz / Cam dz of the joint ΔLUT a spherical (Z11) fix?

For ``visit_pairs_lut v23post-cells-10_10pt-az`` pairs: the double-Zernike signature of an
M2 dz −1 µm / Cam dz +1 µm despace (fitted_smatrix, true sign); the even rotator term
(RotAng 0 to ±70 deg) of the corner-mean Z11, Z4 and the Trim dz; the attribution of the
recovered dz trade to the 60 corner inputs through the 10/10 + pointing recovery map; and
the measured even corner pattern against the despace signature. Prints only.

Run from the repository root::

    python aos/astro_state/code/dz_trade.py
"""
import numpy as np, pandas as pd, statsmodels.api as sm
from rubinwork import aos_state, joint_state as JS, visit_pairs as VP
from rubinwork.products import cwfs_science, visit_pairs_lut as vpl
from rubinwork.products.fitted_smatrix import reader as fsm
from rubinwork.products.visit_pairs_lut import reader as vr
from rubinwork.products.visit_pairs_lut.builders import build as B
V = "v23post-cells-10_10pt-az"
vc = vr.variant_config(V); name, _, bld = vc["fitted_smatrix"].partition("@")
S, _ = fsm.load(name)   # stored sign = -(true); S[k, j, dof]
print("S shape", S.shape)
St = -S
for k in (1,):
    for j in (4, 11, 22):
        print(f"true DZ(k={k}, j={j}) per µm: M2 dz {St[k,j,0]:+.5f}, Cam dz {St[k,j,5]:+.5f} µm of wavefront")
r = -St[1,4,0]/St[1,4,5]   # Cam dz per µm of M2 dz that keeps DZ(1,4) zero
print(f"focus-free trade: M2 dz -1 µm with Cam dz {(-1)*r:+.3f}... i.e. Cam dz/M2 dz = {r:+.3f}")
d = np.zeros(S.shape[2]); d[0], d[5] = -1.0, +1.0
dz = np.einsum("kjd,d->kj", St, d)
top = sorted(((abs(dz[k,j]), k, j) for k in range(1, dz.shape[0]) for j in range(4, dz.shape[1])), reverse=True)[:6]
print("M2 dz -1, Cam dz +1 µm: largest true DZ terms:", ", ".join(f"({k},{j}) {dz[k,j]:+.4f}" for _, k, j in top), "µm")

p = vpl.load_table("pairs", V)
vis = np.unique(np.r_[p.visit_id_1, p.visit_id_2])
zd = VP.corner_deviation(cwfs_science.load_table("ccd_visits", vc["cwfs_variant"]), vis, zk_noll=list(vc["zk_noll"]))
z11 = zd[[c for c in zd.columns if c.startswith("z11_")]].mean(axis=1)
z4 = zd[[c for c in zd.columns if c.startswith("z4_")]].mean(axis=1)
sci = B.science_visits(vc["day_obs"]).set_index("visit_id")
trim = sci[["dof0", "dof5"]]
def even_term(q, y, lab, unit):
    r1, r2 = q.rot_1_deg.to_numpy(), q.rot_2_deg.to_numpy()
    X = np.column_stack([np.ones(len(q)), r2 - r1, (r2**2 - r1**2) / 100.0, q.d_el_deg])
    ok = np.isfinite(y)
    m = sm.RLM(y[ok], X[ok], M=sm.robust.norms.HuberT()).fit()
    return f"{lab} {m.params[2]*49:+.4f}±{m.bse[2]*49:.4f} {unit}"
for kind in ["rotator", "elevation"]:
    q = p[p.kind == kind]
    a, b = q.visit_id_1.to_numpy(), q.visit_id_2.to_numpy()
    dz11 = z11.reindex(b).to_numpy() - z11.reindex(a).to_numpy()
    dz4 = z4.reindex(b).to_numpy() - z4.reindex(a).to_numpy()
    dtm2 = trim.dof0.reindex(b).to_numpy() - trim.dof0.reindex(a).to_numpy()
    dtc = trim.dof5.reindex(b).to_numpy() - trim.dof5.reindex(a).to_numpy()
    print(f"{kind} pairs n {len(q)}, even rotator term RotAng 0 -> ±70 deg: " + " | ".join([
        even_term(q, dz11, "corner-mean Z11", "µm"), even_term(q, dz4, "corner-mean Z4", "µm"),
        even_term(q, dtm2, "Trim M2 dz", "µm"), even_term(q, dtc, "Trim Cam dz", "µm")]))

jr = B.joint_recovery(vc["rotator_scheme"], vc["pointing"], name, bld, list(vc["zk_noll"]), source=vc["trim_source"])
cols = list(zd.columns)
pt, _, _ = B.pointing_datum(B.science_visits(vc["day_obs"], pointing=True), vc["pointing"])
for kind in ["rotator", "elevation"]:
    q = p[p.kind == kind]
    a, b = q.visit_id_1.to_numpy(), q.visit_id_2.to_numpy()
    r1, r2 = q.rot_1_deg.to_numpy(), q.rot_2_deg.to_numpy()
    X = np.column_stack([np.ones(len(q)), r2 - r1, (r2**2 - r1**2) / 100.0, q.d_el_deg])
    e = []
    for c in cols + ["dp_xel", "dp_el"]:
        src = zd[c] if c in zd else pt[c]
        y = src.reindex(b).to_numpy() - src.reindex(a).to_numpy()
        ok = np.isfinite(y)
        e.append(sm.RLM(y[ok], X[ok], M=sm.robust.norms.HuberT()).fit().params[2] * 49)
    e = np.array(e)
    dev = jr.M @ e            # even term of dev = -x' per DOF
    contrib = {}
    for idx, c in enumerate(cols + ["dp_xel", "dp_el"]):
        key = c.split("_")[0] if c.startswith("z") else "pointing"
        contrib[key] = contrib.get(key, 0.0) + (jr.M[0, idx] - jr.M[5, idx]) * e[idx] / 2
    top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:6]
    print(f"{kind}: even dev M2 dz {dev[0]:+.1f}, Cam dz {dev[5]:+.1f} µm; (M2 dz − Cam dz)/2 {(dev[0]-dev[5])/2:+.1f} µm from: " +
          ", ".join(f"{k} {v:+.1f}" for k, v in top))
    print("   even corner terms of the leading inputs [µm]:", ", ".join(f"{c} {e[cols.index(c)]:+.4f}" for c in cols if c.split('_')[0] in [t[0] for t in top[:2]]))

def even(series, q):
    a, b = q.visit_id_1.to_numpy(), q.visit_id_2.to_numpy()
    r1, r2 = q.rot_1_deg.to_numpy(), q.rot_2_deg.to_numpy()
    X = np.column_stack([np.ones(len(q)), r2 - r1, (r2**2 - r1**2) / 100.0, q.d_el_deg])
    y = series.reindex(b).to_numpy() - series.reindex(a).to_numpy()
    ok = np.isfinite(y)
    return sm.RLM(y[ok], X[ok], M=sm.robust.norms.HuberT()).fit().params[2] * 49
qr = p[p.kind == "rotator"]
e = np.array([even(zd[c], qr) for c in cols])
d = np.zeros(10); d[0], d[5] = +182.0, -182.0     # x' = -dev for the even trade
trade = -(jr.A @ d)                                 # Z = -A x'
for j in (4, 5, 7, 8, 11):
    idx = [i for i, c in enumerate(cols) if c.startswith(f"z{j}_")]
    print(f"Z{j:<2d} per corner [µm]: measured even {np.round(e[idx], 3)} | despace x'=(M2 dz +182, Cam dz -182) makes {np.round(trade[idx], 3)}")
print(f"rms over 60 inputs: measured even {np.sqrt(np.mean(e**2)):.3f} µm; despace signature {np.sqrt(np.mean(trade**2)):.3f} µm; "
      f"cosine {e @ trade / np.linalg.norm(e) / np.linalg.norm(trade):+.2f}")
print("corners:", [c.split("_")[1] for c in cols if c.startswith("z4_")])
