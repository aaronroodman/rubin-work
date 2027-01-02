"""Plan 3g Q3: the 10/10 + pointing LUT with corner mode 8 dropped.

Compares ``visit_pairs_lut`` builds: ``v23post-cells-10_10pt-az`` (all 10 modes),
``-no8`` (modes 1-7, 9-10), ``-z11x`` and ``-z11x-no8`` (corner Z11 from the extra-focal
half-chip against the d14sx MIW, plan 3h), ``-ccs-med`` (median CCS corner term), ``22_14pt-az``, its
``-no12`` (22-DOF dz-pair mode 12 dropped) and v24
(``v23post-cells-extrap140``):

1. the dz trade: even rotator term (RotAng 0 to ±70 deg) of the pair change in need, M2 dz
   and Cam dz, rotator and elevation pairs [µm] (`lut_ccs.even_term`);
2. the mode-8 amplitude left in the pair changes (as M2 dz, µm; nMAD) and the pair scatter
   (nMAD of the change in need) per hexapod DOF [µm, deg];
3. the El 70 -> 40 deg change per rotator band of the elevation cells for M2 dz, Cam dz,
   M2 dx, Cam dx [µm] (`lut_ccs.m2_split`), and the Cam dz / M2 dz ratio it implies;
4. the cell floors and chi2/dof per hexapod axis (``fit_summary``).

Run: python aos/astro_state/code/lut_no8.py
"""
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork.common import study_run
from rubinwork.common.utils import nmad
from rubinwork.products import visit_pairs_lut as vpl

sys.path.insert(0, str(Path(__file__).parent))
import lut_ccs as LC  # noqa: E402
import mode8_iq as M8  # noqa: E402

BASE = "v23post-cells-10_10pt-az"
VARIANTS = {BASE: "10/10+pt", BASE + "-no8": "10/10+pt, no mode 8",
            BASE + "-z11x": "10/10+pt, extra Z11", BASE + "-z11x-no8": "10/10+pt, extra Z11, no mode 8",
            BASE + "-ccs-med": "10/10+pt, median c",
            "v23post-cells-22_14pt-az": "22/14+pt", "v23post-cells-22_14pt-az-no12": "22/14+pt, no mode 12",
            "v23post-cells-extrap140": "v24 (22/12)"}
HEX = ["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry", "Cam dz", "Cam dx", "Cam dy", "Cam rx", "Cam ry"]
SPLIT = {"M2 dz": 0, "Cam dz": 5, "M2 dx": 1, "Cam dx": 6}


def main():
    run = study_run("aos/astro_state", "lut_no8")
    A, w, V, s = M8.basis()
    L = ["Plan 3g Q3: the 10/10 + pointing LUT without corner mode 8", ""]
    res = {}
    for v, lab in VARIANTS.items():
        pairs = vpl.load_table("pairs", v)
        cells = vpl.load_table("cells", v)
        fs = vpl.load_table("fit_summary", v).set_index(["hexapod", "axis"])
        r = {"n": len(pairs)}
        for kind in ("rotator", "elevation"):
            for name, d in (("M2 dz", 0), ("Cam dz", 5)):
                col = f"d_need_dof{d}"
                r[f"{kind} {name}"] = LC.even_term(pairs, kind, col) if col in pairs else (np.nan, np.nan)
        dn = pairs[[f"d_need_dof{k}" for k in range(10)]].to_numpy(float)
        ok = np.all(np.isfinite(dn), axis=1)
        r["a8"] = nmad(M8.amplitude(dn[ok], w, V))
        r["scatter"] = [nmad(dn[ok & (pairs.kind == "elevation").to_numpy(), k]) for k in range(10)]
        r["split"] = {n: LC.m2_split(cells, d) for n, d in SPLIT.items()}
        r["fs"] = fs
        res[v] = r

    def pm(t):
        return f"{t[0]:+.0f} ± {t[1]:.0f}" if np.all(np.isfinite(t)) else "n/a"

    L.append("1. dz trade, even rotator term RotAng 0 -> ±70 deg of the pair change in need [µm]:")
    L.append(f"   {'variant':<24}{'rot M2 dz':>14}{'rot Cam dz':>14}{'el M2 dz':>14}{'el Cam dz':>14}")
    for v, lab in VARIANTS.items():
        r = res[v]
        L.append(f"   {lab:<24}" + "".join(f"{pm(r[k]):>14}" for k in
                                          ("rotator M2 dz", "rotator Cam dz", "elevation M2 dz", "elevation Cam dz")))
    L += ["", "2. mode-8 amplitude of the pair change (nMAD, as M2 dz [µm]) and the elevation-pair scatter "
          "(nMAD of the change in need [µm; deg for rx, ry]):"]
    for v, lab in VARIANTS.items():
        r = res[v]
        L.append(f"   {lab:<24} A8 {r['a8']:7.1f}; " + ", ".join(f"{n} {x:.4g}" for n, x in zip(HEX, r["scatter"])))
    L += ["", "3. change from El 70 to El 40 deg per rotator band of the elevation cells [µm]: median over bands "
          "(spread max - min)"]
    for v, lab in VARIANTS.items():
        sp = res[v]["split"]
        parts = []
        for n in SPLIT:
            x = np.array([y for y in sp[n].values() if np.isfinite(y)])
            parts.append(f"{n} {np.median(x):+.0f} ({np.ptp(x):.0f})" if len(x) else f"{n} n/a")
        mz = np.array([sp["M2 dz"][b] for b in sp["M2 dz"]])
        cz = np.array([sp["Cam dz"][b] for b in sp["M2 dz"]])
        ok = np.isfinite(mz) & np.isfinite(cz) & (np.abs(mz) > 1)
        ratio = np.median(cz[ok] / mz[ok]) if ok.any() else np.nan
        parts.append(f"Cam dz / M2 dz {ratio:+.2f} (dimensionless)")
        L.append(f"   {lab:<24} " + "; ".join(parts))
    L += ["", "4. cell floor and chi2/dof per axis (elevation cells / rotator cells) [µm or deg; dimensionless]:"]
    for v, lab in VARIANTS.items():
        fs = res[v]["fs"]
        parts = []
        for (hexa, axis), f in fs.iterrows():
            parts.append(f"{hexa[:3]} {axis}: {f.floor_elevation:.3g}/{f.floor_rotator:.3g}, "
                         f"{f.chi2dof_elevation:.2f}/{f.chi2dof_rotator:.2f}")
        L.append(f"   {lab:<24} " + "; ".join(parts))
    text = "\n".join(L)
    print(text)
    (run.path / "lut_no8.txt").write_text(text + "\n")
    with PdfPages(run.path / "lut_no8.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.97, "Plan 3g Q3: the 10/10 + pointing LUT with corner mode 8 dropped", fontsize=13, va="top")
        fig.text(0.04, 0.93, textwrap.dedent(__doc__.split("Run:")[0]), fontsize=7.5, va="top", family="monospace")
        fig.text(0.04, 0.62, "\n".join(textwrap.fill(l, 170, subsequent_indent="      ") for l in L),
                 fontsize=5.6, va="top", family="monospace")
        pdf.savefig(fig)
        plt.close(fig)
        fig, axs = plt.subplots(2, 2, figsize=(11, 8.5), sharex=True)
        for ax, n in zip(axs.flat, SPLIT):
            for v, lab in VARIANTS.items():
                sp = res[v]["split"][n]
                b = sorted(sp)
                ax.plot([(lo + hi) / 2 for lo, hi in b], [sp[k] for k in b], "o-", label=lab)
            ax.axhline(0, color="0.7", lw=0.8)
            ax.set_title(f"{n}: change from El 70 to El 40 deg", fontsize=11)
            ax.set_ylabel(f"{n} change [µm]")
        for ax in axs[1]:
            ax.set_xlabel("camera rotator angle, band centre [deg]")
        axs[0, 0].legend(fontsize=7)
        fig.suptitle("Elevation-cell change El 70 -> 40 deg per rotator band, by LUT variant", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        pdf.savefig(fig)
        plt.close(fig)
    print("wrote", run.path / "lut_no8.pdf")


if __name__ == "__main__":
    main()
