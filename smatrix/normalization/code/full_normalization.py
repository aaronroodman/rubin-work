#!/usr/bin/env python
"""Full-mode geometric normalization weights (all 153 M1M3 + 69 M2 modes).

Uses the ZEMAX/OFC-basis full sensitivity matrix (bend_zemax, 232 DOF) and the
matching ZEMAX force-per-micron (bend_zemax/*_bend_forces), so r and f/sensitivity
are self-consistent for every mode (unlike the official v13 low-20, which pairs
ZEMAX sensitivity with IM-basis force).

  f_i = field-averaged quadrature FWHM, Noll Z4-Z22            [arcsec/DOF-unit]
  r_i = (force_range/20)/max|force-per-um| ; rb_stroke         [DOF-unit]
  w_i = sqrt(r_i/f_i)                                          (v13 geometric)

Inputs: the full_smatrix product's bend_zemax matrix and forces.
Outputs, in a full_normalization run:
  normalization_full.npz              (f, r, w, labels)
  fullmode_normalization.png          (f, r, w vs mode number)
"""
import os
import numpy as np
import matplotlib.pyplot as plt

from rubinwork.common import study_run
from rubinwork.products.full_smatrix import reader as full_smatrix
from rubinwork.smatrix import normalization_weights as NW

N_RIGID = 10
N_M1M3 = 153
N_M2 = 69
# OFC configuration. $TS_CONFIG_MTTCS_DIR is exported by the stack setup; fallback is
# the cross-environment /sdf/group form.
_MTTCS = os.environ.get("TS_CONFIG_MTTCS_DIR",
                        "/sdf/group/rubin/u/roodman/LSST/packages/ts_config_mttcs")
V13 = os.path.join(_MTTCS, "MTAOS/v13/ofc/normalization_weights",
                   "range0.5_fwhm-0.15.yaml")


def main():
    outdir = study_run("smatrix/normalization", "full_normalization").path
    DATA = full_smatrix.bend_dir("bend_zemax")
    sens = full_smatrix.load_smatrix("bend_zemax")                      # (31,29,232)
    assert sens.shape[2] == N_RIGID + N_M1M3 + N_M2

    # f: field-averaged FWHM, Noll 4-22; r: ZEMAX force per um (N; M2 converted from
    # lbf), all modes; w = sqrt(r/f). Null modes get r = w = NaN.
    f, r, w = NW.normalization(sens, *NW.load_force_zemax(DATA),
                               range(N_M1M3), range(N_M2))

    labels = (["M2dz", "M2dx", "M2dy", "M2Rx", "M2Ry",
               "Cdz", "Cdx", "Cdy", "CRx", "CRy"]
              + [f"M1M3_B{i}" for i in range(1, N_M1M3 + 1)]
              + [f"M2_B{i}" for i in range(1, N_M2 + 1)])
    np.savez(outdir / "normalization_full.npz", f=f, r=r, w=w, labels=labels)
    print("saved", outdir / "normalization_full.npz", " shape", w.shape)

    # low-20 sanity vs official v13
    import yaml
    w_off = np.array(yaml.safe_load(open(V13)))
    # The OFC's 50 DOF in v13 order: M1M3 b19 is raw mode 26, M2 b17-b19 raw 25-27.
    idx_full = full_smatrix.ofc_dof_columns(N_M1M3)
    ratio = w[idx_full] / w_off
    print(f"\nlow-50-DOF geom weights vs official v13 (ZEMAX force):")
    print(f"  rigid (0-9) max dev: {np.max(np.abs(ratio[:10]-1))*100:.2f}%")
    print(f"  M1M3 B1-20 median ratio {np.median(ratio[10:30]):.3f}, "
          f"M2 B1-20 median ratio {np.median(ratio[30:50]):.3f}")
    print("  (deviations reflect ZEMAX-vs-IM force basis for the rotated modes.)")

    # plot f, r, w vs mode number
    m1 = slice(N_RIGID, N_RIGID + N_M1M3)
    m2 = slice(N_RIGID + N_M1M3, None)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    for ax, arr, name in zip(axes, [f, r, w],
                             ["f  (FWHM, arcsec/DOF)", "r  (range, DOF-unit)",
                              "w = sqrt(r/f)  (geom normalization)"]):
        ax.semilogy(range(1, N_M1M3 + 1), arr[m1], ".-", ms=4, label="M1M3", color="steelblue")
        ax.semilogy(range(1, N_M2 + 1), arr[m2], ".-", ms=4, label="M2", color="darkorange")
        ax.axvspan(0.5, 20.5, color="gray", alpha=0.12)
        ax.set_ylabel(name); ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(); axes[0].set_title("Full-mode normalization components "
                                        "(153 M1M3 + 69 M2, ZEMAX/OFC basis; gray = AOS-used 20)")
    axes[-1].set_xlabel("bending mode number")
    fig.tight_layout()
    out = outdir / "fullmode_normalization.png"
    fig.savefig(out, dpi=130); print("wrote", out)


if __name__ == "__main__":
    main()
