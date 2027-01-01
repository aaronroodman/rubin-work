"""Is the corner offset relative to Batoid the optical state the FAM 50/34 fit recovers?

For the 301 FAM visits of the d14s MIW build (25 rotator blocks) the build's per-visit 50-DOF
state x (``dof_*`` in ``dz_fits.parquet``, 34 v-modes) is evaluated at the four corner field
points through the fitted DZ sensitivity (``fitted_smatrix sparse_with22``):
W[c, j] = sum_k Zf_k(corner c) S[k, j, :] x, OCS, µm. It is set against the in-focus
triplet member's corner deviation (``cwfs_tables d14s-fam_infocus``: per half-chip median
of zk_OCS - zk_intrinsic_OCS, the Batoid design; corner = mean of SW0 and SW1).

Per corner and Zernike: the median deviation, the Huber gain g of deviation on W (the state
sign is fixed by the fit; |g| near 1 if the state describes the corners), and the median of
deviation - g W, for the full state and for its 10 hexapod DOF alone (what a hexapod-only
recovery can represent).

Run: python aos/astro_state/code/fam_corner_astig.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork import miw_corner
from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products import catalog
from rubinwork.products.fitted_smatrix import reader as fsm
from rubinwork.smatrix.field_fit import field_basis

sys.path.insert(0, str(Path(__file__).parent))
import fam_frame as FF  # noqa: E402

RAFTS = ["R00", "R04", "R40", "R44"]
ZK = [4, 5, 6, 7, 8, 9, 10, 11]
NAMES = (["M2_dz", "M2_dx", "M2_dy", "M2_rx", "M2_ry", "Cam_dz", "Cam_dx", "Cam_dy", "Cam_rx", "Cam_ry"]
         + [f"B1_{i}" for i in range(1, 21)] + [f"B2_{i}" for i in range(1, 21)])


def load_states():
    b = catalog.path("miw", *FF.MIW) / "build"
    cols = ["day_obs", "seq_num", "bad_fit"] + [f"dof_{n}" for n in NAMES]
    s = pd.concat([pd.read_parquet(p / "dz_fits.parquet", columns=cols) for p in sorted(b.glob("rot_*"))])
    return s[~s.bad_fit.astype(bool)].drop(columns="bad_fit")


def load_corners():
    p = catalog.path("cwfs_tables", "d14s-fam_infocus")
    d = pd.read_parquet(p / "donuts.parquet", columns=["detector", "day_obs", "fam_seq_num", "rotator_angle",
                                                       "zk_OCS", "zk_intrinsic_OCS"])
    noll = list(pd.read_parquet(p / "visits.parquet", columns=["nollIndices"]).nollIndices.iloc[0])
    dev = np.stack(d.zk_OCS.to_numpy()) - np.stack(d.zk_intrinsic_OCS.to_numpy())
    for j in ZK:
        d[f"z{j}"] = dev[:, noll.index(j)]
    d["raft"] = d.detector.str[:3]
    half = d.groupby(["day_obs", "fam_seq_num", "detector", "raft"])[[f"z{j}" for j in ZK]].median().reset_index()
    corner = half.groupby(["day_obs", "fam_seq_num", "raft"])[[f"z{j}" for j in ZK]].mean()
    rot = d.groupby(["day_obs", "fam_seq_num"]).rotator_angle.first()
    return corner, rot


def huber(y, x):
    X = sm.add_constant(x)
    r = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    return r.params, r.bse


def main():
    run = study_run("aos/astro_state", "fam_corner_astig")
    st = load_states()
    corner, rot = load_corners()
    S = fsm.load(*FF.FSM)[0]
    pts = miw_corner.corner_field_points()                     # CCS = OCS at rotator 0, deg
    rows, lines = [], []
    keys = [(int(r.day_obs), int(r.seq_num)) for r in st.itertuples()]
    x = st[[f"dof_{n}" for n in NAMES]].to_numpy(float)
    th = np.array([rot.get(k, np.nan) for k in keys], float)
    ok = np.isfinite(th)
    for ci, raft in enumerate(RAFTS):
        # corner point in OCS for each visit: rotate the CCS point by the rotator angle
        c, s_ = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))
        tx = c * pts[ci, 0] - s_ * pts[ci, 1]
        ty = s_ * pts[ci, 0] + c * pts[ci, 1]
        for j in ZK:
            dev = np.array([corner[f"z{j}"].get((k[0], k[1], raft), np.nan) for k in keys])
            m = ok & np.isfinite(dev)
            Bf = field_basis(30, tx[m], ty[m])                 # (n, 30), k = 1..30
            Sk = S[1:31, j, :]                                  # (30, 50)
            W_full = np.einsum("vk,kd,vd->v", Bf, Sk, x[m])
            xh = x[m].copy()
            xh[:, 10:] = 0
            W_hex = np.einsum("vk,kd,vd->v", Bf, Sk, xh)
            r = dict(raft=raft, j=j, n=int(m.sum()), med_dev=np.median(dev[m]))
            for lab, W in (("full", W_full), ("hex", W_hex)):
                p, e = huber(dev[m], W)
                r[f"g_{lab}"], r[f"eg_{lab}"] = p[1], e[1]
                r[f"med_W_{lab}"] = np.median(W)
                # residual with the nominal unit gain of the sign the fit picked
                sg = np.sign(p[1]) if p[1] != 0 else 1.0
                r[f"med_res_{lab}"] = np.median(dev[m] - sg * W)
                r[f"nmad_res_{lab}"] = nmad(dev[m] - sg * W)
            r["nmad_dev"] = nmad(dev[m])
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(run.path / "fam_corner_astig.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["raft", "j", "n", "med_dev", "nmad_dev", "g_full", "eg_full", "med_W_full", "med_res_full",
            "nmad_res_full", "g_hex", "med_W_hex", "med_res_hex", "nmad_res_hex"]
    txt = t[cols].round(3).to_string(index=False)
    print(txt)
    with PdfPages(run.path / "fam_corner_astig.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.97, "Corner deviation (in-focus CWFS minus Batoid) against the FAM 50/34 state at the corners",
                 fontsize=13, va="top")
        fig.text(0.04, 0.92, __doc__.split("Run:")[0], fontsize=7.5, va="top", family="monospace")
        fig.text(0.04, 0.60, "Columns [µm of wavefront, OCS]: med_dev median deviation; g Huber gain of deviation on "
                 "the state wavefront W (dimensionless); med_res median of deviation - sign(g) W; full = 50 DOF, "
                 "hex = hexapod DOF only.\n\n" + txt, fontsize=6, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", run.path / "fam_corner_astig.pdf")


if __name__ == "__main__":
    main()
