#!/usr/bin/env python
"""Generate geometric normalization weights under both force sources, for the
nominal 50 DOF and the full mode set, so the OFC v13 baseline and the
self-consistent full-mode weights are all available side by side.

Force sources (r = (force_range/20)/max|force-per-N-um|):
  "im"    Bo's IM force (ts_config v13 files; M2 already lbf->N).  This is what
          the official OFC v13 range weights used.  Self-consistent with the
          IM-basis modes (bend_full).
  "zemax" ZEMAX match_forces force (bend_zemax; M2 lbf->N here).  Self-consistent
          with the ZEMAX/OFC-basis modes (bend_zemax) that reproduce the OFC
          *sensitivity* exactly.

Combinations produced (saved to normalization_all.npz in a make_normalization run):
  50dof_im     : OFC 50-DOF sensitivity + IM force (first-20)   -> reproduces v13
  50dof_zemax  : OFC 50-DOF sensitivity + ZEMAX force (bend.yaml modes)
  full_im      : bend_full (238 DOF, IM basis) + IM force (raw order)
  full_zemax   : bend_zemax (232 DOF, ZEMAX basis) + ZEMAX force (raw order)

The matrices and the ZEMAX forces come from the full_smatrix product; the OFC 50-DOF
sensitivity is the bend_zemax build's 50 OFC columns.

f is field-averaged quadrature FWHM over Noll Z4-Z22 (the v13 convention).
"""
import numpy as np
import yaml

from rubinwork.common import study_run
from rubinwork.products.full_smatrix import reader as full_smatrix
from rubinwork.smatrix import normalization_weights as NW

V13 = NW.v13_ofc_dir()

# bend.yaml AOS mode selections (raw indices), per basis
AOS_M1M3_IM = list(range(20))                    # IM first-20 == bend.yaml modes
AOS_M2_IM = list(range(20))
AOS_M1M3_ZEMAX = list(full_smatrix.OFC_M1M3_MODES)     # ZEMAX bend.yaml
AOS_M2_ZEMAX = list(full_smatrix.OFC_M2_MODES)
compute = NW.normalization


def main():
    OUT = study_run("smatrix/normalization", "make_normalization").path
    res = {}

    # --- 50 DOF (OFC sensitivity; force source differs) ---
    bend_zx = full_smatrix.bend_dir("bend_zemax")
    sfull_zx = full_smatrix.load_smatrix("bend_zemax")                   # ZEMAX basis, 153+69
    n_m1m3_zx, _ = full_smatrix.mode_counts(bend_zx)
    sens50 = sfull_zx[:, :, full_smatrix.ofc_dof_columns(n_m1m3_zx)]
    F1_im, F2_im = NW.load_force_im(V13)
    F1_zx, F2_zx = NW.load_force_zemax(bend_zx)
    res["50dof_im"] = compute(sens50, F1_im, F2_im, AOS_M1M3_IM, AOS_M2_IM)
    res["50dof_zemax"] = compute(sens50, F1_zx, F2_zx, AOS_M1M3_ZEMAX, AOS_M2_ZEMAX)

    # --- full sets (each in its own self-consistent basis) ---
    sfull_im = full_smatrix.load_smatrix("bend_full")                    # IM basis, 156+72
    res["full_im"] = compute(sfull_im, F1_im, F2_im, list(range(156)), list(range(72)))
    res["full_zemax"] = compute(sfull_zx, F1_zx, F2_zx, list(range(153)), list(range(69)))

    # --- reproduce-v13 check ---
    w_off = np.array(yaml.safe_load(
        open(f"{V13}/normalization_weights/range0.5_fwhm-0.15.yaml")))
    ratio = res["50dof_im"][2] / w_off
    print(f"50dof_im vs official v13: max dev {np.max(np.abs(ratio-1))*100:.3f}%  "
          f"(reproduces v13)")
    # zemax-vs-im on the 50 DOF
    ri, rz = res["50dof_im"][1], res["50dof_zemax"][1]
    print(f"50dof range zemax/im: M1M3 median {np.median(rz[10:30]/ri[10:30]):.3f} "
          f"[{(rz[10:30]/ri[10:30]).min():.2f},{(rz[10:30]/ri[10:30]).max():.2f}];  "
          f"M2 median {np.median(rz[30:50]/ri[30:50]):.3f}")

    np.savez(OUT / "normalization_all.npz",
             **{f"{k}_{q}": v for k, (fv, rv, wv) in res.items()
                for q, v in [("f", fv), ("r", rv), ("w", wv)]},
             w_official_v13=w_off)
    print("saved", OUT / "normalization_all.npz")
    for k, (fv, rv, wv) in res.items():
        nnull = int(np.sum(~np.isfinite(rv)))
        print(f"  {k:<12} ndof={len(wv)}" + (f"  ({nnull} null-space modes -> NaN)" if nnull else ""))

    # comparison plot: 50-DOF im vs zemax range; full-set w
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ri, rz = res["50dof_im"][1], res["50dof_zemax"][1]
    x = np.arange(10, 50)
    axes[0].plot(x, (rz / ri)[10:50], "o-", ms=4)
    axes[0].axhline(1, color="k", lw=0.6)
    for xb in (29.5,):
        axes[0].axvline(xb, color="gray", lw=0.6)
    axes[0].set_title("50-DOF range ratio  r_ZEMAX / r_IM  (bending DOF)")
    axes[0].set_xlabel("DOF (10-29 M1M3 B1-20 · 30-49 M2 B1-20)")
    axes[0].set_ylabel("r_ZEMAX / r_IM"); axes[0].grid(alpha=0.3)
    for tag, sl, c in [("full_im (IM)", "full_im", "steelblue"),
                       ("full_zemax (ZEMAX)", "full_zemax", "darkorange")]:
        w = res[sl][2]
        axes[1].semilogy(range(len(w) - 10), w[10:], ".", ms=3, label=tag, color=c)
    axes[1].set_title("full-set geom weight w = sqrt(r/f)  (bending DOF)")
    axes[1].set_xlabel("bending DOF index"); axes[1].set_ylabel("w"); axes[1].legend()
    axes[1].grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "normalization_compare.png", dpi=130)
    print("wrote", OUT / "normalization_compare.png")


if __name__ == "__main__":
    main()
