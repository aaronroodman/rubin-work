"""Plan 3f Stage A: does pointing in the per-visit state fit keep the camera-fixed coma?

Data: the 301 FAM visits of the d14s MIW build in 25 rotator blocks (as ``fam_frame.py``),
their full-field DZ D[k, j] (field Noll k 1-6, pupil Noll j, OCS, µm), the Trim of the
in-focus triplet member, and that member's RubinTV pointing offset (cross-el, el) [arcsec].

Model, per visit v at rotator angle θ_v and night n_v:

    D_v + S Trim_v      = O + Mf(θ)ᵀ C Mp(θ) − S B a_v
    p_v − Q Trim_v      = d_n + P(θ_v) + Q B a_v

with S the stored DZ sensitivity (``fitted_smatrix sparse_with22``; a DOF offset x changes the
wavefront by −S x), Q the pointing per DOF from its Noll 2, 3 rows
(``sparse_with22_astro``, `rubinwork.joint_state.pointing_matrix`), B the v-mode basis
(normalization × Vh, first n modes), a_v the per-visit state beyond the Trim, O telescope-
fixed, C camera-fixed, d_n a pointing datum per night and P(θ) = (cos θ, sin θ) terms per
axis: a pointing shift that turns with the rotator. a_v is eliminated per visit by
projection; O, C, d, P are fitted over all visits (Huber IRLS).

Configurations: state 50/34 or 22/12, with or without the pointing rows; plus "no state"
(B empty) as the reference. A simulation plants C and P into synthetic visits made from
the fitted states and checks recovery.

Run: python aos/astro_state/code/fam_pointing.py
"""
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork import joint_state as JSt
from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products import value_added
from rubinwork.products.fitted_smatrix import reader as fsm

sys.path.insert(0, str(Path(__file__).parent))
import fam_frame as FF  # noqa: E402

FSM = ("sparse_with22", "20261114")
ASTRO = "sparse_with22_astro"
COMP = [(k, j) for k in FF.KS for j in FF.JS]          # 90 DZ components
REPORT = {"k1 Z7/Z8": [(1, 7), (1, 8)], "k1 Z5/Z6": [(1, 5), (1, 6)],
          "k2,k3 Z5/Z6": [(2, 5), (2, 6), (3, 5), (3, 6)], "k1 Z9/Z10": [(1, 9), (1, 10)]}
CONFIGS = [("no state", None, 0, False), ("50/34", "all_50", 34, False),
           ("50/34 + pointing", "all_50", 34, True), ("22/12", "standard_22", 12, False),
           ("22/12 + pointing", "standard_22", 12, True)]


def load():
    d = FF.load()
    pc = ["pointing_dxel_arcsec", "pointing_del_arcsec"]
    v = value_added.visits(day_obs_range=(int(d.day_obs.min()), int(d.day_obs.max())),
                           columns=["day_obs", "seq_num"] + pc)
    d = d.merge(v.assign(seq_num=v.seq_num - 1), on=["day_obs", "seq_num"], how="left")
    d = d.dropna(subset=pc).reset_index(drop=True)
    D, Dc = FF.dz_arrays(d)
    y_wf = np.stack([Dc[:, k, j] for k, j in COMP], axis=1)
    S = fsm.load(*FSM)[0]
    Q = JSt.pointing_matrix(fsm.load(ASTRO)[0], n_dof=50)
    trim = d[[f"dof{k}" for k in range(50)]].to_numpy(float)
    p = d[pc].to_numpy(float)
    return d, y_wf, p, trim, S, Q


def rot_rows(theta):
    """(n_visit, 90, 90): C (CCS components) -> D_OCS components."""
    out = np.zeros((len(theta), len(COMP), len(COMP)))
    for v, t in enumerate(theta):
        Mf, Mp = FF.rot(t)
        for r, (k, j) in enumerate(COMP):
            for c, (kk, jj) in enumerate(COMP):
                out[v, r, c] = Mf[kk, k] * Mp[jj, j]
    return out


def global_design(theta, night, with_pt, R):
    """Per-visit design (n_visit, rows, n_par) for O, C, d_n, P; pointing rows if `with_pt`."""
    nv, nc = len(theta), len(COMP)
    nights = sorted(set(night))
    npar = 2 * nc + (2 * len(nights) + 4 if with_pt else 0)
    rows = nc + (2 if with_pt else 0)
    X = np.zeros((nv, rows, npar))
    X[:, :nc, :nc] = np.eye(nc)
    X[:, :nc, nc:2 * nc] = R
    if with_pt:
        th = np.deg2rad(theta)
        for v in range(nv):
            i = nights.index(night[v])
            X[v, nc:, 2 * nc + 2 * i:2 * nc + 2 * i + 2] = np.eye(2)
            o = 2 * nc + 2 * len(nights)
            X[v, nc, o:o + 2] = np.cos(th[v]), np.sin(th[v])
            X[v, nc + 1, o + 2:o + 4] = np.cos(th[v]), np.sin(th[v])
    return X


def state_block(S, Q, dof_set, n_modes, with_pt, sig_z, sig_p):
    """Whitened per-visit state design G (rows, n_modes)."""
    nc = len(COMP)
    if dof_set is None:
        return np.zeros((nc + (2 if with_pt else 0), 0))
    se = fsm.state_estimator(*FSM, dof_set=dof_set, n_modes=n_modes)
    idx = [int(i) for i in se.ofc_data.dof_idx]
    B = np.diag(np.asarray(se.normalization_matrix).diagonal()) @ np.asarray(se.Vh).T[:, :n_modes]
    Swf = np.stack([S[k, j, idx] for k, j in COMP])          # (90, n_dof)
    G = -Swf @ B / sig_z[:, None]
    if with_pt:
        G = np.vstack([G, Q[:, idx] @ B / sig_p[:, None]])
    return G


def solve(y, X, G, huber_k=2.0, n_iter=8):
    """Eliminate the per-visit state, then IRLS Huber over all visits; params, cov, resid."""
    P = np.eye(G.shape[0])
    if G.shape[1]:
        P -= G @ np.linalg.solve(G.T @ G, G.T)
    Py = np.einsum("rs,vs->vr", P, y).reshape(-1)
    PX = np.einsum("rs,vsp->vrp", P, X).reshape(-1, X.shape[2])
    w = np.ones_like(Py)
    for _ in range(n_iter):
        beta = np.linalg.lstsq(PX * w[:, None] ** 0.5, Py * w ** 0.5, rcond=1e-10)[0]
        r = Py - PX @ beta
        s = 1.4826 * np.median(np.abs(r)) + 1e-12
        u = np.abs(r) / (huber_k * s)
        w = np.where(u <= 1, 1.0, 1.0 / u)
    dof = len(Py) - np.linalg.matrix_rank(PX) - G.shape[1] * len(y)
    s2 = np.sum(w * r ** 2) / max(dof, 1)
    cov = np.linalg.pinv((PX * w[:, None]).T @ PX) * s2
    return beta, cov, s2, P


def report(beta, cov, nc):
    out = {}
    for name, comps in REPORT.items():
        i = [nc + COMP.index(c) for c in comps]
        out[name] = (beta[i], np.sqrt(np.diag(cov)[i]))
    return out


def main():
    run = study_run("aos/astro_state", "fam_pointing")
    d, y_wf, p, trim, S, Q = load()
    theta = d.rotator_angle_deg.to_numpy(float)
    night = d.day_obs.to_numpy()
    nc = len(COMP)
    R = rot_rows(theta)
    # Per-component noise: within-block scatter of the Trim-corrected DZ.
    blk = d.block.to_numpy()
    sig_z = np.array([np.nanmedian([nmad(y_wf[blk == b, c]) for b in np.unique(blk) if (blk == b).sum() >= 5])
                      for c in range(nc)])
    sig_z = np.maximum(sig_z, 0.003)
    sig_p = np.array([np.nanmedian([nmad(p[blk == b, i]) for b in np.unique(blk) if (blk == b).sum() >= 5])
                      for i in range(2)])
    p_c = p - trim @ Q.T
    # Q sign check: block-to-block pointing against Q Trim.
    bm = pd.DataFrame({"b": blk, "n": night, "px": p[:, 0], "py": p[:, 1],
                       "qx": (trim @ Q.T)[:, 0], "qy": (trim @ Q.T)[:, 1]}).groupby("b").median()
    for c in ("px", "py", "qx", "qy"):
        bm[c] -= bm.groupby("n")[c].transform("mean")
    slope = [np.polyfit(bm[q], bm[pp], 1)[0] for pp, q in (("px", "qx"), ("py", "qy"))]
    lines = [f"{len(d)} FAM visits (count) with in-focus pointing, {len(np.unique(blk))} blocks (count), "
             f"{len(set(night))} nights (count)",
             f"pointing noise sigma_p (within-block nMAD) = {sig_p[0]:.2f}, {sig_p[1]:.2f} arcsec (cross-el, el)",
             f"DZ noise sigma_z (within-block nMAD) median {np.median(sig_z):.3f} um, range "
             f"{sig_z.min():.3f}-{sig_z.max():.3f} um",
             f"Q sign check: slope of block pointing on Q Trim (night means removed) = {slope[0]:.2f} (cross-el), "
             f"{slope[1]:.2f} (el), dimensionless; +1 expected",
             "", "camera-fixed C from each configuration [um, CCS], value +- error:"]
    results = {}
    o = 2 * nc + 2 * len(set(night))
    for sp_scale in (1.0, 3.0):
        for name, ds, n, with_pt in CONFIGS:
            for rotp in ((True, False) if with_pt else (False,)):
                if with_pt is False and sp_scale != 1.0:
                    continue
                sp = sig_p * sp_scale
                yv = np.hstack([y_wf / sig_z, p_c / sp]) if with_pt else y_wf / sig_z
                X = global_design(theta, night, with_pt, R)
                if with_pt and not rotp:
                    X = X[:, :, :o]
                W = np.concatenate([1 / sig_z, 1 / sp]) if with_pt else 1 / sig_z
                X = X * W[None, :, None]
                G = state_block(S, Q, ds, n, with_pt, sig_z, sp)
                beta, cov, s2, P = solve(yv, X, G)
                rep = report(beta, cov, nc)
                label = name + (f", sigma_p x{sp_scale:.0f}" + ("" if rotp else ", no rot. pt") if with_pt else "")
                results[label] = rep
                txt = "; ".join(f"{k}: ({', '.join(f'{x:+.3f}' for x in v)}) +- {np.max(e):.3f}"
                                for k, (v, e) in rep.items())
                extra = ""
                if rotp:
                    extra = (f"; rotating pointing (xel cos, sin; el cos, sin) = "
                             f"({', '.join(f'{x:+.2f}' for x in beta[o:o + 4])}) +- "
                             f"{np.max(np.sqrt(np.diag(cov)[o:o + 4])):.2f} arcsec")
                lines.append(f"{label:40s} chi2/dof {s2:.2f}; {txt}{extra}")
                print(lines[-1], flush=True)
    # Simulation: plant C(k1 Z7/Z8) = (0.24, 0.04) um and P = 2 arcsec, recover.
    lines += ["", "simulation: planted C(k1 Z7/Z8) = (+0.240, +0.040) um, all other C = 0, "
              "rotating pointing 2 arcsec in cross-el cos and el sin; state = 50/34 fit, noise = 1 sigma"]
    rng = np.random.default_rng(3)
    for name, ds, n, with_pt in CONFIGS[1:]:
        sp = sig_p
        X = global_design(theta, night, True, R) * np.concatenate([1 / sig_z, 1 / sp])[None, :, None]
        Gt = state_block(S, Q, "all_50", 34, True, sig_z, sp)
        yv = np.hstack([y_wf / sig_z, p_c / sp])
        beta, *_ = solve(yv, X, Gt)
        a = np.linalg.lstsq(Gt, (yv - np.einsum("vrp,p->vr", X, beta)).T, rcond=None)[0].T
        bt = beta.copy()
        bt[nc:2 * nc] = 0
        bt[nc + COMP.index((1, 7))], bt[nc + COMP.index((1, 8))] = 0.24, 0.04
        bt[o:o + 4] = [2.0, 0.0, 0.0, 2.0]
        ysim = np.einsum("vrp,p->vr", X, bt) + a @ Gt.T + rng.normal(size=yv.shape)
        if not with_pt:
            ysim, Xs = ysim[:, :nc], X[:, :nc, :2 * nc]
        else:
            Xs = X
        G = state_block(S, Q, ds, n, with_pt, sig_z, sp)
        b2, c2, *_ = solve(ysim, Xs, G)
        r = report(b2, c2, nc)["k1 Z7/Z8"]
        lines.append(f"{name:28s} recovered C(k1 Z7/Z8) = ({r[0][0]:+.3f}, {r[0][1]:+.3f}) +- {np.max(r[1]):.3f} um"
                     + (f"; rotating pointing ({', '.join(f'{x:+.2f}' for x in b2[o:o + 4])}) arcsec" if with_pt else ""))
        print(lines[-1], flush=True)
    text = "\n".join(lines)
    (run.path / "fam_pointing.txt").write_text(text + "\n")
    with PdfPages(run.path / "fam_pointing.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.97, "Plan 3f Stage A: pointing in the per-visit state fit", fontsize=14, va="top")
        fig.text(0.04, 0.93, textwrap.dedent(__doc__.split("Run:")[0]), fontsize=7.5, va="top", family="monospace")
        fig.text(0.04, 0.45, "\n".join(textwrap.fill(l, 150, subsequent_indent="    ") for l in lines),
                 fontsize=6.5, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 8.5))
        names = list(results)
        for i, (lab, comp) in enumerate((("Z7", 0), ("Z8", 1))):
            v = [results[nm]["k1 Z7/Z8"][0][comp] for nm in names]
            e = [results[nm]["k1 Z7/Z8"][1][comp] for nm in names]
            ax.errorbar(np.arange(len(names)) + 0.1 * (2 * i - 1), v, yerr=e, fmt="os"[i], ms=7, label=lab)
        ax.axhline(0, color="0.7", lw=0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=25, ha="right")
        ax.set_ylabel("camera-fixed field-constant coma C(k1) [µm, CCS]")
        ax.set_title("Camera-fixed field-constant coma C(k1, Z7/Z8) by state configuration")
        ax.legend()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", run.path / "fam_pointing.pdf")


if __name__ == "__main__":
    main()
