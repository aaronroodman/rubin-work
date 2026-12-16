"""Mirror-mode AOS FWHM and the ΔLUT of each elevation-pair scheme as AOS FWHM.

The bounce mirror-mode changes, their DZ terms and AOS FWHM; the 10/10 and 10/8 ΔLUTs
against 22/12, with each fit's statistical error. Run from the repo root:
``python aos/dlut_fit_method/code/mode_iq.py``; writes ``mode_iq_*.csv`` and
``fig_pairs_10_vs_22.png`` into a ``mode_iq`` run directory.
"""
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rubinwork.bounce import legs
from rubinwork.common import study_run
from rubinwork.common.utils import repo_root
from rubinwork.products import catalog
from rubinwork.products.bounce_aba import reader as aba_reader
from rubinwork.products.fitted_smatrix import reader as fsm_reader
from rubinwork.products.visit_pairs_lut import reader as vpl_reader

BOUNCE = "d14s-batoid-22_12"
DOF22 = list(range(0, 17)) + list(range(30, 35))
HEX = list(range(10))
MIRROR = list(range(10, 17)) + list(range(30, 35))
VARIANTS = {"22/12": "v23post-el22_12-rot5_5", "10/10": "v23post-el10_10-rot5_5",
            "10/8": "v23post-el10_8-rot5_5"}


def mode_name(d):
    return f"M1M3 B{d - 9}" if d < 30 else f"M2 B{d - 29}"


def main():
    import sys
    out = study_run("aos/dlut_fit_method", "mode_iq").path
    sys.path.insert(0, str(repo_root() / "aos" / "code"))
    import aos_fwhm as afw
    from lsst.ts.intrinsic.wavefront.ofc_svd import build_ofc_svd
    from lsst.ts.wep.utils import convertZernikesToPsfWidth as conv

    cfg = legs.resolve_config(*aba_reader.mi_keys(BOUNCE),
                              analysis_config=repo_root() / "aos" / "analysis_config.yaml")
    cdir = str(fsm_reader.ofc_config_dir(*aba_reader.fitted_smatrix(BOUNCE)))
    iZs = list(cfg["pupil_j_range"])
    kr = cfg["focal_k_range"]

    def svd(dofs, n_keep):
        return build_ofc_svd(iZs, int(min(kr)), int(max(kr)), n_keep, n_dof=dofs,
                             ofc_normalization_yaml=cfg["ofc_normalization_yaml"],
                             ofc_config_dir=cdir)

    s22, s10 = svd(DOF22, 12), svd(HEX, 10)
    S = s22.estimator.sensitivity()          # (n_kj, 22), µm per µm or deg
    col = {d: i for i, d in enumerate(DOF22)}
    grid = afw.fp_grid()
    B = afw.focal_basis(s22, iZs, grid)

    def fwhm(dW):
        z = (np.asarray(dW, float) @ B.T).reshape(len(grid), len(iZs))
        return float(np.nanmedian(afw.zj_to_fwhm(z, iZs, conv)))

    st = pd.read_parquet(catalog.path("bounce_aba", BOUNCE) / "aba_state.parquet")
    st = st[st.kind == "dof"]
    # 1. Each mirror mode at its largest bounce change (night and leg).
    rows = []
    for d in MIRROR:
        t = st[st["index"] == d]
        r = t.loc[t.delta.abs().idxmax()]
        dW = S[:, col[d]] * r.delta
        top = np.argsort(-np.abs(dW))[:3]
        rows.append({"mode": mode_name(d), "night": r.night, "leg": r.leg,
                     "delta_um": r.delta, "err_um": r.err,
                     "max_abs_mean_over_legs_um": t.groupby("leg").delta.mean().abs().max(),
                     "dz_top": ", ".join(f"DZ({s22.kj_grid[i][0]},{s22.kj_grid[i][1]}) "
                                         f"{dW[i]:+.3f}" for i in top),
                     "fwhm_arcsec": fwhm(dW),
                     "fwhm_after_hex10_arcsec": fwhm(afw.residual_dW(s10, dW))})
    modes = pd.DataFrame(rows)
    # 2. Per bounce leg: all mirror modes together, and what hexapods alone leave.
    rows = []
    for (night, leg), t in st.groupby(["night", "leg"]):
        v = t.set_index("index").delta
        dW_m = S[:, [col[d] for d in MIRROR]] @ v.reindex(MIRROR).fillna(0).to_numpy()
        dW_all = S @ v.reindex(DOF22).fillna(0).to_numpy()
        rows.append({"night": night, "leg": leg,
                     "fwhm_all_22dof_arcsec": fwhm(dW_all),
                     "fwhm_mirror_modes_arcsec": fwhm(dW_m),
                     "fwhm_mirror_after_hex10_arcsec": fwhm(afw.residual_dW(s10, dW_m)),
                     "fwhm_all_after_hex10_arcsec": fwhm(afw.residual_dW(s10, dW_all))})
    legs_t = pd.DataFrame(rows)
    # 3. ΔLUT of each variant as a hexapod-DOF wavefront, its AOS FWHM, the FWHM of
    # the 10/10 - 22/12 difference, and (4) the FWHM of each fit's statistical error from
    # draws of the fit covariance (zero at the anchor, as the fit is).
    Shex = S[:, [col[d] for d in HEX]]
    rng = np.random.default_rng(2)
    n_draw = 40
    coefs = {n: vpl_reader.load_table("delta_coeffs", v, "20261216")
             for n, v in VARIANTS.items()}
    covs = {n: vpl_reader.load_table("delta_cov", v, "20261216")
            for n, v in VARIANTS.items()}
    draw_coef = {}
    for n in VARIANTS:
        c, cv = coefs[n], covs[n]
        draw_coef[n] = {}
        for (hexa, axis), cc in c[(c.i + c.j) > 0].groupby(["hexapod", "axis"]):
            terms = list(zip(cc.i.astype(int), cc.j.astype(int)))
            m = cv[(cv.hexapod == hexa) & (cv.axis == axis)].pivot_table(
                index=["i_a", "j_a"], columns=["i_b", "j_b"], values="cov")
            m = m.loc[terms, terms].to_numpy()
            # Sample in correlation form: the native covariance spans ~12 decades.
            sd = np.sqrt(np.diag(m))
            w, v = np.linalg.eigh(m / np.outer(sd, sd))
            dc = (rng.standard_normal((n_draw, len(terms))) * np.sqrt(np.clip(w, 0, None))
                  ) @ v.T * sd
            draw_coef[n][int(cc.dof.iloc[0])] = (terms, dc)

    def dlut_table(el, rot):
        el, rot = np.asarray(el, float), np.asarray(rot, float)
        D = {}
        for n in VARIANTS:
            D[n] = np.zeros((len(el), 10))
            for _, r in coefs[n].iterrows():
                D[n][:, int(r.dof)] += r.coeff * el ** int(r.i) * rot ** int(r.j)
        t = pd.DataFrame({"el_deg": el, "rot_deg": rot})
        for n in VARIANTS:
            key = n.replace("/", "_")
            t[f"fwhm_dlut_{key}_arcsec"] = [fwhm(Shex @ x) for x in D[n]]
            dr = np.zeros((n_draw, len(el), 10))
            for dof, (terms, dc) in draw_coef[n].items():
                X = np.column_stack([el ** i * rot ** j - 70.0 ** i * 0.0 ** j
                                     for i, j in terms])
                dr[:, :, dof] = dc @ X.T
            f = np.array([[fwhm(Shex @ dr[k, q]) for q in range(len(el))]
                          for k in range(n_draw)])
            t[f"fwhm_stat_{key}_arcsec"] = np.sqrt(np.mean(f ** 2, axis=0))
        for n in VARIANTS:
            if n == "22/12":
                continue
            key = n.replace("/", "_")
            diff = D[n] - D["22/12"]
            t[f"fwhm_diff_{key}_arcsec"] = [fwhm(Shex @ x) for x in diff]
            for d in HEX:
                t[f"diff_{key}_dof{d}"] = diff[:, d]
        return t

    el, rot = np.meshgrid(np.arange(30, 81, 5.0), np.arange(-60, 61, 15.0))
    grid_t = dlut_table(el.ravel(), rot.ravel())
    e1 = np.arange(25, 86, 2.5)
    r1 = np.arange(-90, 91, 5.0)
    cut_el = dlut_table(e1, np.zeros_like(e1))
    cut_rot = dlut_table(np.full_like(r1, 50.0), r1)
    plot_cuts(cut_el, cut_rot, out / "fig_pairs_10_vs_22.png")
    pd.set_option("display.width", 250)
    print(modes.round(4).to_string(index=False))
    print(legs_t.round(4).to_string(index=False))
    g = grid_t
    print("AOS FWHM over el 30-80 deg, |rot| <= 60 deg (arcsec): median / max")
    for c in [c for c in g if c.startswith("fwhm")]:
        print(f"  {c}: {g[c].median():.4f} / {g[c].max():.4f}")
    print("ΔLUT minus 22/12 ΔLUT, max |diff| on that grid (µm or deg):")
    print(g[[c for c in g if c.startswith("diff_")]].abs().max().round(5).to_string())
    for name, t in (("modes", modes), ("legs", legs_t), ("dlut_grid", grid_t),
                    ("cut_el", cut_el), ("cut_rot", cut_rot)):
        t.to_csv(out / f"mode_iq_{name}.csv", index=False)


def plot_cuts(cut_el, cut_rot, out):
    """AOS FWHM on two cuts. Top: each ΔLUT and its statistical error. Bottom: each
    hexapod-only ΔLUT minus the 22/12 one."""
    schemes = [("22_12", "22/12", "#2A6FDB"), ("10_10", "10/10", "#E8710A"),
               ("10_8", "10/8", "#1B9E77")]
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.2), dpi=200, sharex="col", sharey="row")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.86, bottom=0.10, wspace=0.05,
                        hspace=0.12)
    for col, (t, x, xlabel, title) in enumerate((
            (cut_el, "el_deg", "elevation (deg)", "Camera rotator angle 0 deg"),
            (cut_rot, "rot_deg", "camera rotator angle (deg)", "Elevation 50 deg"))):
        top, bot = axes[0, col], axes[1, col]
        for key, lab, color in schemes:
            top.plot(t[x], t[f"fwhm_dlut_{key}_arcsec"], color=color, lw=2,
                     label=f"correction by the {lab} ΔLUT")
            top.plot(t[x], t[f"fwhm_stat_{key}_arcsec"], color=color, lw=2, ls="--",
                     label=f"its statistical error, {lab}")
            if key != "22_12":
                bot.plot(t[x], t[f"fwhm_diff_{key}_arcsec"], color=color, lw=2,
                         label=f"ΔLUT {lab} − ΔLUT 22/12")
        top.set_title(title, fontsize=13)
        bot.set_xlabel(xlabel, fontsize=11)
        for ax in (top, bot):
            ax.tick_params(labelsize=10, length=2)
            ax.grid(color="0.93", lw=0.5)
            if col == 0:
                ax.axvline(70, color="0.6", lw=0.8, ls=":")
    axes[0, 0].set_ylabel("AOS FWHM of the\nΔLUT wavefront (arcsec)", fontsize=11)
    axes[1, 0].set_ylabel("AOS FWHM of the\nΔLUT difference (arcsec)", fontsize=11)
    axes[0, 0].set_ylim(0, 0.5)
    axes[1, 0].set_ylim(0, 0.3)
    h, lab = axes[0, 0].get_legend_handles_labels()
    order = range(6)  # legend fills by column: one column per scheme
    fig.legend([h[i] for i in order], [lab[i] for i in order], fontsize=9, loc="upper center",
               ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    axes[1, 1].legend(fontsize=9, loc="upper center", frameon=False)
    fig.savefig(out)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
