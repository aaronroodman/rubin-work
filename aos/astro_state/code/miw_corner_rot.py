"""Step 3d: the MIW at the corner sensors as a function of camera rotator angle.

The visit pairs subtract the Batoid design intrinsic. Replacing it with the Measured
Intrinsic Wavefront (MIW) changes each corner by m = MIW - Batoid. This script evaluates m
for every visit of the ``visit_pairs_lut v23post-cells-10_10pt-az`` pairs, at each
half-chip (SW0, SW1) and averaged per corner as the data are, in three ways:

``true9``  the free 9-rotator-bin split (``d14s-A_50_34_i_fsm_sparse_with22``), O read at the
           corner's true OCS position (phi_OCS = phi_CCS + rotTelPos) and C at its CCS
           position, as ``run_make_intrinsic_sidecar.py`` does for donuts;
``true5``  the 5-bin split that keeps a camera-fixed part for Z4 only
           (``d14s-A_50_34_i_fsm_with22_5rot``), evaluated the same way;
``fixed5`` the 5-bin split through `rubinwork.miw_corner.MiwCornerLookup`, which reads the
           reconstructed OCS field at the rotator-zero corner points for every rotator
           angle (the ``value_added`` ``--intrinsic miw`` route).

It then compares m with the measured corner deviation (total - Batoid): the per-corner
median in CCS, and the rotator curves of ``pattern_frame.py`` (pair differences, knots
every 10 deg, zero at 0 deg). Writes ``miw_corner_rot.pdf``. Run from the repository root::

    python aos/astro_state/code/miw_corner_rot.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pattern_frame as PF  # noqa: E402

from rubinwork import aos_state, miw_corner  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import catalog, cwfs_science, visit_pairs_lut as vpl  # noqa: E402
from rubinwork.products.visit_pairs_lut import reader as vr  # noqa: E402
from rubinwork.products.visit_pairs_lut.builders import build as B  # noqa: E402
from rubinwork.visit_pairs import RAFTS  # noqa: E402

MIW9 = ("d14s-A_50_34_i_fsm_sparse_with22", "20261203")
MIW5 = ("d14s-A_50_34_i_fsm_with22_5rot", "20261203")


def decomp(variant):
    return miw_corner.load_decomposition(
        catalog.path("miw", variant[0], variant[1]) / "intrinsic_split_decomp.parquet")


def polar_sample(field, r, phi, dec):
    """Bilinear sample of a (n_r, n_az) polar field at radius r [deg], azimuth phi [rad]."""
    R = np.hypot(dec["X"][:, 0], dec["Y"][:, 0])
    A = dec["A"]
    fr = np.clip((r - R[0]) / (R[1] - R[0]), 0, len(R) - 1.000001)
    i = fr.astype(int)
    u = fr - i
    fa = np.mod(phi - A[0], 2 * np.pi) / (A[1] - A[0])
    k = fa.astype(int) % len(A)
    v = fa - np.floor(fa)
    k1 = (k + 1) % len(A)
    return ((1 - u) * (1 - v) * field[i, k] + (1 - u) * v * field[i, k1]
            + u * (1 - v) * field[i + 1, k] + u * v * field[i + 1, k1])


def miw_true(dec, r, phi_ccs, theta_deg, noll):
    """MIW at camera-fixed points (r, phi_CCS) at rotator theta: O at the true OCS position.

    Returns OCS Zernikes, total and the O and C parts, each shape (n, len(noll)) [µm].
    """
    th = np.radians(theta_deg)
    phi_ocs = phi_ccs + th
    tot, op, cp = (np.full((len(r), len(noll)), np.nan) for _ in range(3))
    for col, j in enumerate(noll):
        ij = dec["noll"].index(j)
        o = polar_sample(dec["O_pol"][ij], r, phi_ocs, dec)
        c = np.exp(1j * dec["n_spin"][ij] * dec["s"][ij] * th) * polar_sample(dec["C_pol"][ij], r, phi_ccs, dec)
        take = np.real if dec["part"][ij] == 0 else np.imag
        op[:, col], cp[:, col] = take(o), take(c)
        tot[:, col] = op[:, col] + cp[:, col]
    return tot, op, cp


def rotation_signs(ccd):
    """Per Zernike pair, s with OCS = R(s m rotTelPos) CCS, from rows carrying both frames."""
    sub = ccd.sample(min(len(ccd), 20000), random_state=1)
    sign = {}
    for ja, jb, m in PF.PAIRS:
        err = {}
        for s in (+1, -1):
            t = np.radians(s * m * sub.rot_tel_pos.to_numpy())
            a, b = sub[f"zk_CCS_median_z{ja}"].to_numpy(), sub[f"zk_CCS_median_z{jb}"].to_numpy()
            err[s] = np.nanmedian(np.abs(np.cos(t) * a - np.sin(t) * b - sub[f"zk_OCS_median_z{ja}"].to_numpy()))
        sign[(ja, jb)] = min(err, key=err.get)
    return sign


def to_ccs(tab, theta_deg, sign):
    """Rotate a wide per-visit OCS table (z{j}_{raft}) into CCS."""
    out = tab.copy()
    for ja, jb, m in PF.PAIRS:
        t = np.radians(sign[(ja, jb)] * m * theta_deg)
        for r in RAFTS:
            a, b = tab[f"z{ja}_{r}"].to_numpy(), tab[f"z{jb}_{r}"].to_numpy()
            out[f"z{ja}_{r}"] = np.cos(t) * a + np.sin(t) * b
            out[f"z{jb}_{r}"] = -np.sin(t) * a + np.cos(t) * b
    return out


def to_wide(long, zk):
    """Half-chip rows (visit, raft, z{j}) to a per-visit table, mean of both halves."""
    n = long.groupby(["visit", "raft"]).size()
    g = long.groupby(["visit", "raft"])[[f"z{j}" for j in zk]].mean()[n == 2].unstack("raft")
    want = [(f"z{j}", r) for r in RAFTS for j in zk]
    g = g.reindex(columns=pd.MultiIndex.from_tuples(want))
    g.columns = [f"{z}_{r}" for z, r in want]
    return g


def validate(dec9, zk):
    """My true-position evaluator against the package's sidecar for the in-focus FAM CWFS."""
    side = pq.read_table(catalog.path("miw", *MIW9) / "wfs/d14s-fam_infocus/zk_intrinsic.parquet").to_pandas()
    noll = list(np.frombuffer(pq.read_schema(catalog.path("miw", *MIW9) / "wfs/d14s-fam_infocus/zk_intrinsic.parquet")
                              .metadata[b"nollIndices"], dtype=np.int64))
    side = side.sample(20000, random_state=2)
    don = pq.read_table(catalog.path("cwfs_tables", "d14s-fam_infocus") / "donuts.parquet",
                        columns=["day_obs", "seq_num", "rotator_angle"]).to_pandas()
    rot = don.groupby(["day_obs", "seq_num"]).rotator_angle.first()      # deg
    th = rot.reindex(pd.MultiIndex.from_arrays([side.day_obs, side.seq_num])).to_numpy(float)
    x, y = np.degrees(side.thx_OCS.to_numpy(float)), np.degrees(side.thy_OCS.to_numpy(float))
    r, phi_ocs = np.hypot(x, y), np.arctan2(y, x)
    tot, _, _ = miw_true(dec9, r, phi_ocs - np.radians(th), th, zk)
    ref = np.stack(side.zk_intrinsic_MI.to_numpy())
    ok = np.isfinite(th)
    lines = ["validation, true-position evaluator against run_make_intrinsic_sidecar (in-focus FAM "
             f"CWFS donuts, n {ok.sum()}), median |difference| [µm]:"]
    lines.append("  " + ", ".join(f"Z{j} {np.nanmedian(np.abs(tot[ok, i] - ref[ok, noll.index(j)])):.4f}"
                                  for i, j in enumerate(zk) if j in noll))
    return lines


def main():
    vc = vr.variant_config(PF.V)
    zk = list(vc["zk_noll"])
    name, _, bld = vc["fitted_smatrix"].partition("@")
    p = vpl.load_table("pairs", PF.V)
    vis = np.unique(np.r_[p.visit_id_1, p.visit_id_2])
    ccd = cwfs_science.load_table("ccd_visits", vc["cwfs_variant"])
    ccd = ccd[ccd.visit.isin(vis)].copy()
    ccd["half"] = ccd.detector.str[-3:]
    sign = rotation_signs(ccd)
    th_row = ccd.rot_tel_pos.to_numpy(float)

    dec9, dec5 = decomp(MIW9), decomp(MIW5)
    lines = validate(dec9, zk)

    # Camera-fixed half-chip positions: the median donut CCS position per detector.
    pos = ccd.groupby("detector")[["thx_CCS_median", "thy_CCS_median"]].median()
    xc = pos.thx_CCS_median.reindex(ccd.detector).to_numpy()
    yc = pos.thy_CCS_median.reindex(ccd.detector).to_numpy()
    r_row, phic_row = np.hypot(xc, yc), np.arctan2(yc, xc)
    lines.append("half-chip CCS positions [deg]: " + ", ".join(
        f"{d} r {np.hypot(*pos.loc[d]):.3f} phi {np.degrees(np.arctan2(pos.loc[d].iloc[1], pos.loc[d].iloc[0])):+.1f}"
        for d in pos.index))

    bat = np.column_stack([ccd[f"zk_intrinsic_OCS_median_z{j}"].to_numpy() for j in zk])
    dev = np.column_stack([ccd[f"zk_OCS_median_z{j}"].to_numpy() for j in zk]) - bat
    t9, o9, c9 = miw_true(dec9, r_row, phic_row, th_row, zk)
    t5, o5, c5 = miw_true(dec5, r_row, phic_row, th_row, zk)
    look = miw_corner.MiwCornerLookup(path=catalog.path("miw", *MIW5) / "intrinsic_split_decomp.parquet", round_deg=1)
    fix = np.full_like(t5, np.nan)
    sens = list(aos_state.SENSOR_NAMES)
    for key, idx in pd.Series(np.arange(len(ccd))).groupby(np.round(th_row, 1)).groups.items():
        f = look.field_at(key)                    # (4, n_zk) in SENSOR_NAMES order
        for k, r in enumerate(RAFTS):
            rows = np.asarray(idx)[ccd.raft.to_numpy()[np.asarray(idx)] == r]
            kk = [i for i, s in enumerate(sens) if s.startswith(r)][0]
            fix[rows] = f[kk, [look.noll.index(j) for j in zk]]

    base = ccd[["visit", "raft"]].reset_index(drop=True)

    def wide_of(arr):
        return to_wide(pd.concat([base, pd.DataFrame(arr, columns=[f"z{j}" for j in zk])], axis=1), zk)
    tabs = {"dev": wide_of(dev), "true9": wide_of(t9 - bat), "true5": wide_of(t5 - bat),
            "fixed5": wide_of(fix - bat), "C9": wide_of(c9), "C5": wide_of(c5),
            "fix_minus_true5": wide_of(fix - t5)}
    cols = list(tabs["dev"].columns)
    vtheta = ccd.groupby("visit").rot_tel_pos.median()

    # Per-corner median in CCS.
    lines += ["", "per-corner median over the pair visits, CCS [µm]: measured deviation (total - Batoid) "
              "against m = MIW - Batoid, Z5 Z6 Z7 Z8"]
    meds = {k: to_ccs(t, vtheta.reindex(t.index).to_numpy(), sign).median() for k, t in tabs.items()}
    for r in RAFTS:
        for k in ("dev", "true9", "true5", "fixed5"):
            lines.append(f"  {r} {k:<7}" + " ".join(f"{meds[k][f'z{j}_{r}']:+.3f}" for j in (5, 6, 7, 8)))

    # Rotator curves from the rotator pairs, same fit as pattern_frame.
    q = p[p.kind == "rotator"].reset_index(drop=True)
    th1, th2 = vtheta.reindex(q.visit_id_1).to_numpy(), vtheta.reindex(q.visit_id_2).to_numpy()
    cur = {k: PF.curves(t, q, th1, th2) for k, t in tabs.items()}
    FD, ED = cur["dev"]
    rms = lambda x: np.sqrt(np.mean(x[:, PF.FREE] ** 2))  # noqa: E731
    y2 = np.sum((FD[:, PF.FREE] / ED[:, PF.FREE]) ** 2)
    lines += ["", f"rotator curves, rotator pairs n {len(q)} (60 corner terms x 16 knots, zero at 0 deg)",
              f"{'m':<8}{'rms m [µm]':>12}{'rms dev - m [µm]':>18}{'even rms dev - m [µm]':>23}"
              f"{'chi2 left':>11}{'cosine(dev, m)':>16}"]
    lines.append(f"{'none':<8}{0:>12.4f}{rms(FD):>18.4f}{rms(PF.even(FD)):>23.4f}{1.0:>11.3f}{'':>16}")
    for k in ("true9", "true5", "fixed5"):
        Fm = cur[k][0]
        a, b = FD[:, PF.FREE].ravel(), Fm[:, PF.FREE].ravel()
        left = np.sum(((FD - Fm)[:, PF.FREE] / ED[:, PF.FREE]) ** 2) / y2
        lines.append(f"{k:<8}{rms(Fm):>12.4f}{rms(FD - Fm):>18.4f}{rms(PF.even(FD - Fm)):>23.4f}"
                     f"{left:>11.3f}{a @ b / np.linalg.norm(a) / np.linalg.norm(b):>16.3f}")
    lines.append("(chi2 left: chi2 of dev - m over chi2 of dev, Huber errors of dev, dimensionless)")
    lines.append(f"fixed5 - true5 (the rotator-zero-point readout) rotator curve rms {rms(cur['fix_minus_true5'][0]):.4f} µm; "
                 f"camera-fixed part C alone: 9-bin {rms(cur['C9'][0]):.4f} µm, 5-bin {rms(cur['C5'][0]):.4f} µm")
    j4 = [i for i, c in enumerate(cols) if c.startswith("z4_")]
    for k in ("dev", "true9", "true5", "fixed5", "C5"):
        F = cur[k][0]
        lines.append(f"  Z4 rotator curve, corner mean, {k:<7}: " + " ".join(
            f"{t:+.0f}:{v:+.3f}" for t, v in zip(PF.KNOTS[::2], F[j4].mean(axis=0)[::2])) + " [deg:µm]")

    # State fits on what is left once m is subtracted.
    jr = B.joint_recovery(vc["rotator_scheme"], vc["pointing"], name, bld, zk, source=vc["trim_source"])
    lines += ["", "models fitted to dev - m (as pattern_frame): chi2 left over chi2 of dev, dimensionless"]
    for k in ("none", "true9", "true5"):
        Fr = FD - (cur[k][0] if k != "none" else 0)
        out = []
        for lab, blocks in [("state 10 DOF", "c"), ("camera-fixed", "a"), ("camera-fixed + state", "ac")]:
            _, chi2, _, _ = PF.fit(Fr, ED, PF.design(cols, phi_ccs_corner(ccd), jr.A, blocks, sign))
            out.append(f"{lab} {chi2 / y2:.3f}")
        lines.append(f"  m = {k:<6}: " + ", ".join(out))

    # Elevation pairs: the MIW change from their small rotator changes.
    qe = p[p.kind == "elevation"]
    a_, b_ = qe.visit_id_1.to_numpy(), qe.visit_id_2.to_numpy()
    d_rot = vtheta.reindex(b_).to_numpy() - vtheta.reindex(a_).to_numpy()
    lines += ["", f"elevation pairs n {len(qe)}: |rotator change| median {np.nanmedian(np.abs(d_rot)):.2f} deg, "
              f"95th percentile {np.nanpercentile(np.abs(d_rot), 95):.2f} deg"]
    for k in ("true9", "fixed5"):
        t = tabs[k]
        d = t.reindex(b_).to_numpy() - t.reindex(a_).to_numpy()
        dd = tabs["dev"].reindex(b_).to_numpy() - tabs["dev"].reindex(a_).to_numpy()
        lines.append(f"  {k}: rms pair change of m {np.sqrt(np.nanmean(d ** 2)):.4f} µm against rms pair change of "
                     f"the measured deviation {np.sqrt(np.nanmean(dd ** 2)):.4f} µm (all 60 corner terms)")

    text = "\n".join(lines)
    print(text)
    run = study_run("aos/astro_state", "miw_corner_rot")
    (run.path / "summary.txt").write_text(text + "\n")
    np.savez(run.path / "curves.npz", knots=PF.KNOTS, cols=np.array(cols),
             **{f"F_{k}": v[0] for k, v in cur.items()}, E_dev=ED)
    make_pdf(run.path / "miw_corner_rot.pdf", text, cols, cur)
    print("wrote", run.path / "miw_corner_rot.pdf")


def phi_ccs_corner(ccd):
    """Corner field azimuth in CCS [rad], RAFTS order."""
    return np.radians([np.nanmedian(np.degrees(np.arctan2(g.thy_CCS_median, g.thx_CCS_median)))
                       for g in (ccd[ccd.raft == r] for r in RAFTS)])


def make_pdf(path, text, cols, cur):
    FD, ED = cur["dev"]
    with PdfPages(path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.97, "MIW at the corner sensors against camera rotator angle", fontsize=14, va="top")
        desc = (__doc__.split("Writes")[0].strip() + "\n\nPages 2-3: rotator curves of the measured deviation "
                "(points, ±1 Huber error) and of m for the three evaluations (lines). Page 4: dev - m(true9).")
        fig.text(0.04, 0.93, desc, fontsize=7.5, va="top", family="monospace")
        fig.text(0.04, 0.52, text, fontsize=5.6, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        lines = [("true9", "tab:blue"), ("true5", "tab:orange"), ("fixed5", "tab:green")]
        pages = [("Rotator curve: measured deviation and m = MIW - Batoid", FD, lines, [5, 6, 7, 8]),
                 ("Rotator curve: measured deviation and m = MIW - Batoid", FD, lines, [4, 9, 10, 11]),
                 ("Rotator curve: measured deviation - m(true9)", FD - cur["true9"][0], [], [5, 6, 7, 8])]
        for title, F, ls, js in pages:
            fig, ax = plt.subplots(len(js), 4, figsize=(11, 8.5), sharex=True, sharey="row")
            for r, j in enumerate(js):
                for k, raft in enumerate(RAFTS):
                    i = cols.index(f"z{j}_{raft}")
                    a = ax[r, k]
                    a.errorbar(PF.KNOTS, F[i], ED[i], fmt="o", ms=3, color="k", lw=0.8, label="measured")
                    for lab, col in ls:
                        a.plot(PF.KNOTS, cur[lab][0][i], color=col, lw=1.5, label=f"m {lab}")
                    a.axhline(0, color="0.7", lw=0.5)
                    if r == 0:
                        a.set_title(raft)
                    if k == 0:
                        a.set_ylabel(f"Z{j} change [µm]")
                    if r == len(js) - 1:
                        a.set_xlabel("camera rotator angle [deg]")
            if ls:
                ax[0, 0].legend(fontsize=6)
            fig.suptitle(title + " (OCS, zero at 0 deg)", fontsize=13)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
