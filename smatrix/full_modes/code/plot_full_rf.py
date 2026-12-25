#!/usr/bin/env python
"""Full-DOF normalization components: range r (ZEMAX and IM) and FWHM impact f.

Computes the full_zemax f, r and the full_im r as make_normalization.py does, from the
full_smatrix product and the v13 IM forces. Output: full_rf.png in a plot_full_rf run.
"""
import numpy as np
import matplotlib.pyplot as plt

from rubinwork.common import study_run
from rubinwork.products.full_smatrix import reader as full_smatrix
from rubinwork.smatrix import normalization_weights as NW

N_RIGID, N_M1M3_Z, N_M2_Z = 10, 153, 69
N_M1M3_I, N_M2_I = 156, 72


def main():
    OUT = study_run("smatrix/full_modes", "plot_full_rf").path
    sens = full_smatrix.load_smatrix("bend_zemax")
    forces = NW.load_force_zemax(full_smatrix.bend_dir("bend_zemax"))
    fZ, rZ, _ = NW.normalization(sens, *forces, list(range(N_M1M3_Z)), list(range(N_M2_Z)))  # 232
    with np.errstate(divide="ignore"):
        rI = NW.compute_range_weights(*NW.load_force_im(), list(range(N_M1M3_I)),
                                      list(range(N_M2_I)))   # 238 (IM basis)
    rI[~np.isfinite(rI)] = np.nan

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)

    # f (FWHM) — from full_zemax
    ax = axes[0]
    ax.semilogy(range(1, N_M1M3_Z + 1), fZ[N_RIGID:N_RIGID + N_M1M3_Z], ".-", ms=4,
                color="steelblue", label="M1M3")
    ax.semilogy(range(1, N_M2_Z + 1), fZ[N_RIGID + N_M1M3_Z:], ".-", ms=4,
                color="darkorange", label="M2")
    ax.axvspan(0.5, 20.5, color="gray", alpha=0.12, label="AOS-used 20")
    ax.set_ylabel("f  (FWHM, arcsec / DOF-unit)")
    ax.set_title("FWHM impact f  (field-averaged, Noll 4-22)  [full_zemax]")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")

    # r (range) — ZEMAX vs IM
    ax = axes[1]
    ax.semilogy(range(1, N_M1M3_Z + 1), rZ[N_RIGID:N_RIGID + N_M1M3_Z], ".-", ms=4,
                color="steelblue", label="M1M3 ZEMAX")
    ax.semilogy(range(1, N_M2_Z + 1), rZ[N_RIGID + N_M1M3_Z:], ".-", ms=4,
                color="darkorange", label="M2 ZEMAX")
    ax.semilogy(range(1, N_M1M3_I + 1), rI[N_RIGID:N_RIGID + N_M1M3_I], "x", ms=3,
                color="navy", alpha=0.6, label="M1M3 IM")
    ax.semilogy(range(1, N_M2_I + 1), rI[N_RIGID + N_M1M3_I:], "x", ms=3,
                color="saddlebrown", alpha=0.6, label="M2 IM")
    ax.axvspan(0.5, 20.5, color="gray", alpha=0.12)
    ax.set_ylabel("r  (range, DOF-unit)")
    ax.set_xlabel("bending mode number")
    ax.set_title("Range r  (force-per-micron; ZEMAX vs IM force)")
    ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    out = OUT / "full_rf.png"
    fig.savefig(out, dpi=130); print("wrote", out)


if __name__ == "__main__":
    main()
