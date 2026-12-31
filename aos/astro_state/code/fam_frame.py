"""Is the full-field wavefront camera-fixed? FAM double Zernikes across the rotator blocks.

The 301 FAM visits of the d14s MIW build (``miw d14s-A_50_34_i_fsm_sparse_with22``) fall
in 25 blocks at elevation 70 deg, one rotator angle and one Trim per block, -60 to +60 deg.
Per visit the build's DZ fit D[k, j] (field Noll k 1-6 over the whole focal plane, pupil
Noll j, OCS, µm) is taken before any state is removed, and the commanded Trim's wavefront
is subtracted: D_c = D + S Trim (stored S = -true S, fitted_smatrix ``sparse_with22``).

Block medians of D_c are then compared with three models over the 25 blocks:

- telescope-fixed: D_c = O, constant in OCS;
- camera-fixed:    D_c = Mf(θ)ᵀ C Mp(θ), constant C in CCS;
- both:            O + Mf(θ)ᵀ C Mp(θ).

Mf and Mp are galsim ``zernikeRotMatrix(·, -θ)`` for the field and pupil Zernikes, θ =
rotTelPos. Components that rotation leaves unchanged (field and pupil spin equal) cannot
be split and are left out of the chi2. Drift of the optical state between blocks is the
noise; its size is the scatter of the blocks repeated at one angle.

Run: python aos/astro_state/code/fam_frame.py
"""
import textwrap

import galsim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork.common import study_run
from rubinwork.products import catalog, value_added
from rubinwork.products.fitted_smatrix import reader as fsm

MIW = ("d14s-A_50_34_i_fsm_sparse_with22", "20261203")
FSM = ("sparse_with22", "20261114")
JS = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]
KS = [1, 2, 3, 4, 5, 6]
PAIRS = [(5, 6), (7, 8), (9, 10), (14, 15)]
KMAX, JMAX = 6, 28


def load():
    b = catalog.path("miw", *MIW) / "build"
    cols = ["day_obs", "seq_num", "bad_fit"] + [f"dz_z{j}_c{k}" for j in JS for k in KS]
    d = pd.concat([pd.read_parquet(p / "dz_fits.parquet", columns=cols) for p in sorted(b.glob("rot_*"))])
    d = d[~d.bad_fit.astype(bool)]
    v = value_added.visits(day_obs_range=(int(d.day_obs.min()), int(d.day_obs.max())),
                           columns=["visit_id", "day_obs", "seq_num"] + [f"dof{k}" for k in range(50)])
    v = value_added.join_consdb(v, groups=("meta",))
    d = d.merge(v[["day_obs", "seq_num", "rotator_angle_deg", "altitude_deg"]],
                on=["day_obs", "seq_num"])
    # Trim from the in-focus member (FAM seq + 1): the extra-focal exposure's Trim carries the
    # +1500 µm Cam dz defocus offset.
    trim = v[["day_obs", "seq_num"] + [f"dof{k}" for k in range(50)]].assign(seq_num=v.seq_num - 1)
    d = d.merge(trim, on=["day_obs", "seq_num"])
    d["rotator_angle_deg"] = pd.to_numeric(d.rotator_angle_deg).astype(float)
    d = d.sort_values(["day_obs", "seq_num"])
    d["block"] = (d.groupby("day_obs").seq_num.diff().fillna(99) > 6).cumsum()
    return d


def dz_arrays(d):
    D = np.zeros((len(d), KMAX + 1, JMAX + 1))
    for j in JS:
        for k in KS:
            D[:, k, j] = d[f"dz_z{j}_c{k}"].to_numpy(float)
    S, _ = fsm.load(*FSM)
    trim = d[[f"dof{k}" for k in range(50)]].to_numpy(float)
    D_trim = -np.einsum("kjd,vd->vkj", S[:KMAX + 1, :JMAX + 1], trim)
    return D, D - D_trim


def rot(theta_deg):
    t = -np.deg2rad(theta_deg)
    return galsim.zernike.zernikeRotMatrix(KMAX, t), galsim.zernike.zernikeRotMatrix(JMAX, t)


def design(theta, k_idx, j_idx):
    """Linear map (O, C) -> D_OCS restricted to rows (k_idx, j_idx), for each block."""
    n = len(k_idx)
    rows = []
    for th in theta:
        Mf, Mp = rot(th)
        A = np.zeros((n, 2 * n))
        for r, (k, j) in enumerate(zip(k_idx, j_idx)):
            A[r, r] = 1.0
            for c, (kk, jj) in enumerate(zip(k_idx, j_idx)):
                A[r, n + c] = Mf[kk, k] * Mp[jj, j]
        rows.append(A)
    return np.vstack(rows)


def fit_group(Y, theta, k_idx, j_idx, sig):
    """chi2 of O-only, C-only, O+C for one (pupil pair, field spin) group of components."""
    y = Y.ravel()
    A = design(theta, k_idx, j_idx)
    n = len(k_idx)
    w = 1.0 / sig
    out = {}
    for name, cols in (("O", slice(0, n)), ("C", slice(n, 2 * n)), ("O+C", slice(0, 2 * n))):
        Am = A[:, cols]
        p, *_ = np.linalg.lstsq(Am * w[:, None], y * w, rcond=None)
        r = y - Am @ p
        dof = len(y) - np.linalg.matrix_rank(Am)
        out[name] = (np.sum((r * w) ** 2), dof, p)
    return out


def main():
    run = study_run("aos/astro_state", "fam_frame")
    d = load()
    D, Dc = dz_arrays(d)
    blocks = d.groupby("block")
    theta = pd.to_numeric(blocks.rotator_angle_deg.median()).to_numpy(float)
    Yb = np.stack([np.median(Dc[d.block.to_numpy() == b], axis=0) for b in blocks.groups])
    Yraw = np.stack([np.median(D[d.block.to_numpy() == b], axis=0) for b in blocks.groups])
    # CCS view of each block
    Yccs = np.stack([rot(t)[0] @ y @ rot(t)[1].T for t, y in zip(theta, Yb)])
    # state drift: scatter of repeated blocks at the same angle (|Δθ| < 3 deg), per component
    ang = np.round(theta / 5) * 5
    rep = [g for _, g in pd.Series(range(len(theta))).groupby(ang) if len(g) >= 2]
    drift = np.sqrt(np.mean(np.concatenate([(Yb[g.to_numpy()] - Yb[g.to_numpy()].mean(0)) ** 2
                                            * len(g) / (len(g) - 1) for g in rep]), axis=0))
    lines = [f"{len(d)} FAM visits (count) in {len(theta)} blocks (count); rotator angles [deg]: "
             + ", ".join(f"{t:.0f}" for t in theta),
             f"altitude {d.altitude_deg.min():.1f}-{d.altitude_deg.max():.1f} deg",
             "",
             "Per group: chi2/dof of the three models over the block medians; sigma per component",
             "= the scatter of repeated blocks at one angle (state drift). Amplitudes [µm] are |C|, |O|",
             "of the O+C fit for the rotating components only.",
             ""]
    lines.append(f"{'pupil':>7} {'field':>8} {'n':>3} {'drift':>6} {'O':>16} {'C':>16} {'O+C':>16} "
                 f"{'|O|':>6} {'|C|':>6}")
    res = []
    for a, b in PAIRS:
        m = {5: 2, 7: 1, 9: 3, 14: 4}[a]
        for fname, ks, n_field in (("k1", [1], 0), ("k2,k3", [2, 3], 1), ("k4", [4], 0), ("k5,k6", [5, 6], 2)):
            if n_field == m:
                continue  # field and pupil spin equal: one component is frame-invariant
            k_idx = [k for k in ks for _ in (a, b)]
            j_idx = [j for _ in ks for j in (a, b)]
            Y = np.stack([[y[k, j] for k, j in zip(k_idx, j_idx)] for y in Yb])
            sig = np.tile(np.array([max(drift[k, j], 1e-3) for k, j in zip(k_idx, j_idx)]), len(theta))
            f = fit_group(Y, theta, k_idx, j_idx, sig)
            nn = len(k_idx)
            pO, pC = f["O+C"][2][:nn], f["O+C"][2][nn:]
            row = dict(pupil=f"Z{a}/Z{b}", field=fname, n=nn, drift=float(np.sqrt(np.mean(sig[:nn] ** 2))),
                       **{f"chi2_{k}": v[0] for k, v in f.items()}, **{f"dof_{k}": v[1] for k, v in f.items()},
                       O=float(np.sqrt(np.sum(pO ** 2))), C=float(np.sqrt(np.sum(pC ** 2))),
                       sd_ocs=float(np.sqrt(np.mean(Y.std(0) ** 2))),
                       sd_ccs=float(np.sqrt(np.mean(np.stack([[y[k, j] for k, j in zip(k_idx, j_idx)]
                                                              for y in Yccs]).std(0) ** 2))))
            res.append(row)
            lines.append(f"{row['pupil']:>7} {fname:>8} {nn:>3} {row['drift']:6.3f} "
                         + " ".join(f"{f[k][0] / f[k][1]:7.2f} ({f[k][1]:>2d})".rjust(16)
                                    for k in ("O", "C", "O+C"))
                         + f" {row['O']:6.3f} {row['C']:6.3f}")
    rt = pd.DataFrame(res)
    rt.to_csv(run.path / "fam_frame.csv", index=False)
    text = "\n".join(lines)
    print(text)
    print(rt[["pupil", "field", "sd_ocs", "sd_ccs", "drift", "O", "C"]].round(3).to_string(index=False))
    with PdfPages(run.path / "fam_frame.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.97, "Full-field FAM double Zernikes: telescope-fixed or camera-fixed?", fontsize=14, va="top")
        fig.text(0.04, 0.92, textwrap.dedent(__doc__.split("Run:")[0]), fontsize=8, va="top", family="monospace")
        fig.text(0.04, 0.50, text, fontsize=7, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        for a, b in PAIRS[:2]:
            fig, axs = plt.subplots(2, 4, figsize=(11, 8.5), sharex=True)
            for col, k in enumerate([1, 2, 3, 4]):
                for row, (Yv, fr) in enumerate(((Yb, "OCS"), (Yccs, "CCS"))):
                    ax = axs[row, col]
                    for j, mk in ((a, "o"), (b, "s")):
                        ax.errorbar(theta, Yv[:, k, j], yerr=drift[k, j], fmt=mk, ms=5, label=f"Z{j}")
                    ax.axhline(0, color="0.7", lw=0.8)
                    ax.set_title(f"DZ(k{k}, Z{a}/Z{b}) {fr}", fontsize=10)
                    if col == 0:
                        ax.set_ylabel(f"block median, Trim removed [µm], {fr}")
                    if row == 1:
                        ax.set_xlabel("camera rotator angle rotTelPos [deg]")
            axs[0, 0].legend(fontsize=8)
            fig.suptitle(f"FAM DZ of Z{a}/Z{b} for field orders k1-k4, block medians, in OCS (top) and CCS (bottom)",
                         fontsize=12)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            pdf.savefig(fig)
            plt.close(fig)
    print("wrote", run.path / "fam_frame.pdf")


if __name__ == "__main__":
    main()
