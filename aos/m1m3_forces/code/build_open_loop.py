"""Per-visit open-loop wavefront and DOF, deviation - Trim, for science visits since the
last hexapod LUT change.

Nights: day_obs 20251209 to 20261114, less the `thermal_focus` LUT-offset nights,
20251214 and 20251216, and any night whose median hexapod LUT departs from a reference
model (cos, sin of elevation and 2 x elevation, cos and sin of rotator, band offsets,
fit on 20251209-20260713 less those nights) by more than 100 um in M2 or camera dz, or
300 um in camera dx or dy.

Deviation: per corner raft, the mean of the SW0 and SW1 quality-cut medians of
`cwfs_science` d14-sparse_rso1224 (total minus intrinsic, OCS, um), at the 15 Noll j
the sparse fit carries. 22/12 recovery on the fitted `sparse_with22@20261114` matrix.
Trim: `value_added` dof0..dof49. Writes, per visit:

- ``olz_{raft}_z{j}``: deviation minus the Trim's corner wavefront, S x Trim, with S the
  corner-evaluated matrix the recovery inverts [um];
- ``oldof{k}``: deviation - Trim for the 22 DOF [um, deg];
- ``olv{m}``: its 12 v-modes [dimensionless].

    python aos/m1m3_forces/code/build_open_loop.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork import aos_state
from rubinwork.common import study_run
from rubinwork.products.value_added import reader as va
from rubinwork.products.cwfs_science import reader as cs
from rubinwork.products.fitted_smatrix import reader as fsm
from rubinwork.thermal_focus import lib as tf

DAY_MIN, DAY_MAX, REF_MAX = 20251209, 20261114, 20260713
EXTRA_LUT_NIGHTS = {20251214, 20251216}
LUT_LIMIT = {0: 100.0, 5: 100.0, 6: 300.0, 7: 300.0}  # um, night-median departure
CWFS = ("d14-sparse_rso1224", "20261202")
FSM = ("sparse_with22", "20261114")
NOLL = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]
RAFTS = ["R00", "R04", "R40", "R44"]
DOF_SET, N_MODES = "standard_22", 12

run = study_run("aos/m1m3_forces", "open_loop")
trim = [f"dof{k}" for k in range(50)]
lut = [f"lut_dof{k}" for k in range(10)]
v = va.visits(day_obs_range=(DAY_MIN, DAY_MAX), columns=trim + lut)
v = va.join_consdb(v, groups=["meta"])
v = v[v.img_type == "science"].dropna(subset=["altitude_deg", "rotator_angle_deg", "band"]).reset_index(drop=True)

# LUT night check
known = {n for n in tf.LUT_EPOCH_OFFSET_NIGHTS if n >= DAY_MIN} | EXTRA_LUT_NIGHTS
lv = v.dropna(subset=lut).reset_index(drop=True)
ref = ((lv.day_obs <= REF_MAX) & ~lv.day_obs.isin(known)).values
el = np.radians(lv.altitude_deg.astype(float).values)
rot = np.radians(lv.rotator_angle_deg.astype(float).values)
X = np.column_stack([np.cos(el), np.sin(el), np.cos(2 * el), np.sin(2 * el), np.cos(rot), np.sin(rot),
                     pd.get_dummies(lv.band, dtype=float).values])
night = {}
for k in LUT_LIMIT:
    y = lv[f"lut_dof{k}"].astype(float).values
    b = np.linalg.lstsq(X[ref], y[ref], rcond=None)[0]
    night[k] = pd.Series(y - X @ b).groupby(lv.day_obs.values).median()
night = pd.DataFrame(night)
flagged = set(night.index[(night.abs() > pd.Series(LUT_LIMIT)).any(axis=1)])
drop = sorted(known | flagged)
v = v[~v.day_obs.isin(drop)]

# deviation, Trim, recovery
ccd = cs.load_table("ccd_visits", *CWFS)
ccd = ccd[ccd.visit.isin(v.visit_id)]
dev = pd.DataFrame({f"z{j}": ccd[f"zk_OCS_median_z{j}"] - ccd[f"zk_intrinsic_OCS_median_z{j}"] for j in NOLL})
dev[["visit", "raft"]] = ccd[["visit", "raft"]].values
n_half = dev.groupby(["visit", "raft"]).size()
raft = dev.groupby(["visit", "raft"]).mean()[n_half == 2].unstack("raft")
want = [(f"z{j}", r) for r in RAFTS for j in NOLL]
raft = raft.reindex(columns=pd.MultiIndex.from_tuples(want))
raft.columns = [f"{r}_{z}" for z, r in want]
raft = raft[np.isfinite(raft.to_numpy()).all(axis=1)]
v = v.set_index("visit_id")
vids = [i for i in raft.index if i in v.index and np.isfinite(v.loc[i, trim].to_numpy(float)).all()]
Z = raft.loc[vids].to_numpy(float)
T = v.loc[vids, trim].to_numpy(float)

se = fsm.state_estimator(*FSM, dof_set=DOF_SET, n_modes=N_MODES)
basis = aos_state.corner_recovery_basis(se)
idx = basis["dof_indices"]
S = basis["U"] @ np.diag(basis["s"]) @ basis["V"].T @ np.diag(1.0 / basis["norm_vector"])
D = np.array([aos_state.recover_optical_state(z, se, n_modes=N_MODES)[0] for z in Z])
ol_dof = D - T  # deviation - Trim, the bounce-test sign
ol_z = Z - T[:, idx] @ S.T
ol_v = aos_state.vmodes_from_dofs(ol_dof, se, n_modes=N_MODES)
off_idx = [k for k in range(50) if k not in idx]
trim_off = np.abs(T[:, off_idx]).max()

out = pd.DataFrame(index=pd.Index(vids, name="visit_id"))
out["day_obs"] = v.loc[vids, "day_obs"].values
out["seq_num"] = v.loc[vids, "seq_num"].values
for c, (r, z) in enumerate([(r, j) for r in RAFTS for j in NOLL]):
    out[f"olz_{r}_z{z}"] = ol_z[:, c]
for k in idx:
    out[f"oldof{k}"] = ol_dof[:, k]
for m in range(N_MODES):
    out[f"olv{m + 1}"] = ol_v[:, m]
out.reset_index().to_parquet(run.path / "open_loop.parquet")

lines = [f"science visits day_obs {DAY_MIN}-{DAY_MAX}; nights dropped for the LUT: {drop}",
         f"  of which flagged by the night-median check (> {LUT_LIMIT} um): {sorted(flagged)}",
         f"visits with four corners and a Trim: {len(out)} on {out.day_obs.nunique()} nights",
         f"largest |Trim| outside the 22 DOF: {trim_off:.3g} (um or deg)",
         f"S-matrix {FSM[0]}@{FSM[1]}, {DOF_SET}/{N_MODES}; corner rows {S.shape[0]}, DOF {S.shape[1]}",
         f"median |S x Trim| over corner Zernikes: {np.median(np.abs(T[:, idx] @ S.T)):.4f} um; "
         f"median |deviation|: {np.median(np.abs(Z)):.4f} um"]
print("\n".join(lines))
(run.path / "summary.txt").write_text("\n".join(lines) + "\n")
with PdfPages(run.path / "open_loop.pdf") as pdf:
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.04, 0.95, "Open-loop wavefront and DOF (deviation - Trim): sample", fontsize=13, va="top")
    fig.text(0.04, 0.88, "\n".join(lines), fontsize=8, va="top", family="monospace", wrap=True)
    pdf.savefig(fig); plt.close(fig)
    fig, ax = plt.subplots(len(LUT_LIMIT), 1, figsize=(11, 8.5), sharex=True)
    t = pd.to_datetime(night.index.astype(str))
    for a, k in zip(ax, LUT_LIMIT):
        bad = night.index.isin(drop)
        a.plot(t[~bad], night[k][~bad], "o", ms=3, c="C0", label="kept")
        a.plot(t[bad], night[k][bad], "o", ms=3, c="C3", label="dropped")
        a.set_ylabel(f"lut_dof{k} night median\nminus model [um]", fontsize=8)
    ax[0].legend(fontsize=7)
    ax[0].set_title("Hexapod LUT, night median minus the reference model (dof0 M2 dz, dof5-7 camera dz, dx, dy)")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
print(run.path)
