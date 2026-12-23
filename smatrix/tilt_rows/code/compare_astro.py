"""Danish-shift Noll 2, 3 rows (fitted_smatrix *_astro) against the G-tilt rows.

Evaluates each set of rows at the FAM field points, converts to µm of image with the
Z2 calibration, and scales each DOF by its ts_ofc allowed range (hexapod stroke;
bending-mode range from the v13 force files, `compute_range_weights`). Reports per DOF
the median and 95th percentile over FAM points of |row difference| at full range, in µm
of image and arcsec (50 µm per arcsec). Mirror modes are judged at ± the range, not at the
larger scan step.

Run from ``smatrix/tilt_rows/code``::

    python compare_astro.py --rows 20261222_rows

writes ``astro_compare.npz`` and ``astro_compare.pdf`` into run ``<date>_astro_compare``.
"""
import argparse
import os

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products.fitted_smatrix import reader  # noqa: E402
from rubinwork.smatrix import normalization_weights as NW  # noqa: E402
from rubinwork.smatrix.field_fit import field_basis  # noqa: E402

UM_PER_ARCSEC = 50.0
VARIANTS = ("dense21_astro", "sparse_no22_astro", "sparse_with22_astro")
DOF_NAMES = (["M2 dz", "M2 dx", "M2 dy", "M2 rx", "M2 ry",
              "Cam dz", "Cam dx", "Cam dy", "Cam rx", "Cam ry"]
             + [f"M1M3 B{i}" for i in range(1, 21)] + [f"M2 B{i}" for i in range(1, 21)])
_MTTCS = os.environ.get("TS_CONFIG_MTTCS_DIR",
                        "/sdf/group/rubin/u/roodman/LSST/packages/ts_config_mttcs")
V13 = os.path.join(_MTTCS, "MTAOS/v13/ofc")


def dof_range():
    """ts_ofc v13 allowed range per DOF, µm or deg."""
    f1 = np.abs(np.array(yaml.safe_load(open(f"{V13}/M1M3/M1M3_1um_156_force.yaml")))[:, 3:])
    f2 = np.abs(np.array(yaml.safe_load(open(f"{V13}/M2/M2_1um_72_force.yaml")))[:, 3:])
    return NW.compute_range_weights(f1, f2, list(range(20)), list(range(20)))


def image_at(rows, B, cal):
    """Rows (31, 2, 50) µm wavefront per DOF unit -> image (npts, 50, 2) µm per unit."""
    z = np.einsum("pk,kjd->pdj", B, rows[1:31])
    return z @ cal.T


def stats(diff, rng):
    """Median and 95th percentile over points of |diff| × range, µm of image."""
    a = np.linalg.norm(diff, axis=2) * rng
    return np.median(a, 0), np.percentile(a, 95, 0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", default="20261222_rows")
    a = ap.parse_args(argv)
    run = study_run("smatrix/tilt_rows", "astro_compare")
    rd = np.load(run.path.parent / a.rows / "rows.npz")
    cal = rd["z2_calibration"]
    fi = (rd["kind"] == "fam") & (rd["side"] == "intra")
    B = field_basis(30, rd["thx"][fi], rd["thy"][fi])
    rng = dof_range()

    ref = {"G-tilt (star centroid)": image_at(rd["rows_star_centroid"], B, cal),
           "Z-tilt (donut)": image_at(rd["rows_donut_ztilt"], B, cal)}
    G = ref["G-tilt (star centroid)"]
    astro = {}
    for v in VARIANTS:
        S, noll = reader.load(v)
        astro[v] = image_at(S[:, [2, 3]], B, cal)
    comps = {f"{v} − G-tilt": astro[v] - G for v in VARIANTS}
    comps["Z-tilt − G-tilt"] = ref["Z-tilt (donut)"] - G
    comps["sparse_no22_astro − dense21_astro"] = astro["sparse_no22_astro"] - astro["dense21_astro"]
    comps["sparse_with22_astro − sparse_no22_astro"] = (astro["sparse_with22_astro"]
                                                        - astro["sparse_no22_astro"])
    gmed, g95 = stats(G, rng)
    res = {k: stats(d, rng) for k, d in comps.items()}

    out = dict(dof_range=rng, dof_names=np.array(DOF_NAMES), gtilt_med=gmed, gtilt_p95=g95,
               comparisons=np.array(list(res)),
               med=np.array([r[0] for r in res.values()]),
               p95=np.array([r[1] for r in res.values()]))
    np.savez(run.path / "astro_compare.npz", **out)

    x = np.arange(50)
    hexa, bend = slice(0, 10), slice(10, 50)
    lines = ["Danish-shift Noll 2, 3 rows against G-tilt, at ± the ts_ofc allowed range",
             "",
             "Rows from fitted_smatrix *_astro (current) and tilt_rows " + a.rows + ".",
             "Evaluated at 385 FAM field points; |difference| in µm of image at full range",
             "(hexapod stroke; bending range from the v13 force files). 50 µm = 1 arcsec.",
             "",
             f"{'comparison':42s} {'hexapods med/p95 max':>22s} {'bending med/p95 max':>22s}",
             f"{'':42s} {'(µm of image)':>22s} {'(µm of image)':>22s}"]
    for k, (m, p) in res.items():
        lines.append(f"{k:42s} {m[hexa].max():10.2f} {p[hexa].max():10.2f}"
                     f"  {m[bend].max():10.3f} {p[bend].max():10.3f}")
    lines += ["", f"G-tilt shift itself, max over DOF of median |shift| at full range:",
              f"  hexapods {gmed[hexa].max():.0f} µm, bending {gmed[bend].max():.2f} µm"
              " (µm of image)"]
    for k in [c for c in res if "− G-tilt" in c]:
        m = res[k][0]
        lines.append(f"{k:34s} ratio median|diff|/median|G-tilt|, hexapods: "
                     + " ".join(f"{r:.3f}" for r in (m[hexa] / gmed[hexa])))
    print("\n".join(lines))

    with PdfPages(run.path / "astro_compare.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.04, 0.96, "\n".join(lines), va="top", family="monospace", fontsize=8.5)
        pdf.savefig(fig)
        plt.close(fig)
        style = [("C0", "o"), ("C1", "s"), ("C2", "^"), ("0.4", "x"), ("C4", "v"),
                 ("C5", "D")]
        for q, lab in ((0, "median"), (1, "95th percentile")):
            fig, ax = plt.subplots(figsize=(11, 6))
            ax.semilogy(x, (gmed, g95)[q], "k-", lw=2, label="G-tilt shift itself")
            for (k, r), (c, mk) in zip(res.items(), style):
                ax.semilogy(x, r[q], color=c, marker=mk, ms=5, lw=1, label=k)
            ax.axhline(UM_PER_ARCSEC * 0.01, color="0.6", ls=":", lw=1)
            ax.text(49.5, UM_PER_ARCSEC * 0.01 * 1.1, "0.01 arcsec", ha="right",
                    fontsize=8, color="0.4")
            ax.set_xticks(x)
            ax.set_xticklabels(DOF_NAMES, rotation=90, fontsize=7)
            ax.set_ylabel(f"{lab} over FAM points of |Δ image position| "
                          "at full range (µm of image)")
            ax.set_title(f"Noll 2, 3 rows at ± the allowed range: {lab} |difference| "
                         "per DOF over FAM points")
            ax.legend(fontsize=8, loc="upper right")
            ax.grid(alpha=0.3, which="both")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        # Field maps for the largest hexapod differences, dense21_astro − G-tilt.
        d = comps["dense21_astro − G-tilt"]
        thx, thy = rd["thx"][fi], rd["thy"][fi]
        fig, axs = plt.subplots(2, 2, figsize=(11, 9.5))
        for ax, i in zip(axs.flat, (1, 3, 6, 8)):
            amp = np.linalg.norm(d[:, i], axis=1) * rng[i]
            sc = ax.scatter(thx, thy, c=amp, s=25, cmap="viridis")
            ax.quiver(thx, thy, d[:, i, 0] * rng[i], d[:, i, 1] * rng[i], color="w",
                      scale=8 * np.percentile(amp, 95), width=0.004)
            ax.set_aspect("equal")
            unit = "deg" if i in (3, 4, 8, 9) else "µm"
            ax.set_title(f"{DOF_NAMES[i]} at full range {rng[i]:g} {unit}", fontsize=10)
            ax.set_xlabel("field x (deg)")
            ax.set_ylabel("field y (deg)")
            fig.colorbar(sc, ax=ax, label="|dense21_astro − G-tilt| (µm of image)")
        fig.suptitle("dense21_astro − G-tilt image position at full range, FAM points")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print(run.path)


if __name__ == "__main__":
    main()
