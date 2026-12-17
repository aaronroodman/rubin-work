"""Report on the v23 -> v24 hexapod LUT astrometric change: one PDF from ``lut_astrometry``.

    python astrometry/lut_v24_astrometry/code/lut_v24_report.py
"""
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.products import catalog, lut_astrometry as la  # noqa: E402

VARIANT = "v24-cells-extrap140"
BUILD = "20261217"
DOF_LABEL = {0: "M2 dz [µm]", 1: "M2 dx [µm]", 2: "M2 dy [µm]", 3: "M2 Rx [deg]",
             4: "M2 Ry [deg]", 5: "Cam dz [µm]", 6: "Cam dx [µm]", 7: "Cam dy [µm]",
             8: "Cam Rx [deg]", 9: "Cam Ry [deg]"}


def text_page(pdf, title, body):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.93, title, fontsize=18, weight="bold", va="top")
    fig.text(0.06, 0.86, "\n".join(textwrap.fill(p, 110) if p else "" for p in body),
             fontsize=11, va="top", family="monospace")
    pdf.savefig(fig)
    plt.close(fig)


def heat(ax, s, col, vmax=None, cmap="RdBu_r", label=""):
    p = s.pivot(index="el", columns="rot", values=col)
    v = p.to_numpy()
    if vmax is None:
        vmax = np.nanpercentile(np.abs(v), 99.5)
    vmin = -vmax if cmap == "RdBu_r" else np.nanmin(v)
    el, rot = p.index.to_numpy(), p.columns.to_numpy()
    de, dr = el[1] - el[0], rot[1] - rot[0]
    im = ax.imshow(v, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                   extent=[rot[0] - dr / 2, rot[-1] + dr / 2, el[0] - de / 2, el[-1] + de / 2])
    ax.set_xlabel("camera rotator angle [deg]")
    ax.set_ylabel("elevation [deg]")
    plt.colorbar(im, ax=ax, label=label)
    return im


def main():
    run = study_run("astrometry/lut_v24_astrometry", "v24_report")
    ddof, disp, s, sens = la.load(VARIANT, BUILD)
    cfg = la.variant_config(VARIANT)
    man = catalog.manifest(la.PRODUCT, VARIANT, BUILD)
    s = s.assign(r_tot=np.hypot(s.ca, s.ce))
    c = sens.dropna(subset=["mtaos_dx"]).set_index("dof")

    with PdfPages(run.path / "lut_v24_astrometry.pdf") as pdf:
        text_page(pdf, "v23 -> v24 hexapod LUT: astrometric and pointing change (batoid)", [
            f"Product lut_astrometry {VARIANT}@{BUILD}. New LUT: visit_pairs_lut "
            "v23post-cells-extrap140@20261217 (MTHexapod_v7_init_LUTv24.yaml). Base: ts_config_mttcs "
            f"{cfg['base_lut_tag']} (v23). Only elevation_rotation_coeffs differ.",
            "",
            "Method. The ΔLUT is evaluated on elevation 25-80 deg (5 deg steps) x camera "
            "rotator angle -80 to +80 deg (10 deg steps) and traced through batoid "
            f"(LSST_{cfg['band']}, {cfg['wavelength_nm']:.0f} nm) at rotator angle 0, i.e. in "
            "the Optical Coordinate System (OCS), where ts_ofc applies the hexapod DOF. "
            "Hardware DOF d go to batoid as b = -d with dy and Ry negated again (the stored "
            "S-matrix convention). Image positions are ray-bundle centroids on the detector "
            "at a 3x3 grid of field angles (0, +-1 deg).",
            "",
            "Pointing. (ca, ce) = 20 arcsec/mm x boresight image displacement (x, y): the "
            "collimation offset MTAOS would send to MTPtg for the same DOF change.",
            "",
            "Results.",
            f"  Boresight ca (cross-elevation): {s.ca.min():.1f} to {s.ca.max():.1f} arcsec;"
            f" ce (elevation): {s.ce.min():.1f} to {s.ce.max():.1f} arcsec.",
            f"  Camera hexapod part: |(ca, ce)| up to "
            f"{np.hypot(s.ca_cam, s.ce_cam).max():.1f} arcsec; M2 part up to "
            f"{np.hypot(s.ca_m2, s.ce_m2).max():.1f} arcsec.",
            f"  Batoid vs MTAOS pointing_correction_matrix (ts_config_mttcs {cfg['mtaos_tag']}): "
            f"max |difference| {np.abs(s.ca - s.ca_mtaos).max():.3f} arcsec in ca, "
            f"{np.abs(s.ce - s.ce_mtaos).max():.3f} arcsec in ce.",
            f"  In-field: field rotation |rot| < {np.abs(s.rot_arcsec).max():.4f} arcsec; "
            f"scale {s.scale_ppm.min():.1f} to {s.scale_ppm.max():.1f} ppm; non-affine "
            f"residual nMAD < {s.resid_nmad_um.max():.2f} µm "
            f"({s.resid_nmad_um.max() * 0.02:.3f} arcsec).",
            f"  Linearity: direct trace minus sensitivity x ΔDOF < "
            f"{man['config']['max_nonlinearity_um']:.3f} µm.",
        ])

        # Sign check against the deployed MTAOS matrix.
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        coll = [1, 2, 3, 4, 6, 7, 8, 9]
        names = [DOF_LABEL[i].split(" [")[0] for i in coll]
        for ax, comp, title in ((axes[0], "x", "x (-> ca)"), (axes[1], "y", "y (-> ce)")):
            b = c.loc[coll, f"d{comp}"].to_numpy()
            m = c.loc[coll, f"mtaos_d{comp}"].to_numpy()
            scale = np.where(np.isin(coll, [3, 4, 8, 9]), 1e-4, 1.0)
            xs = np.arange(len(coll))
            ax.bar(xs - 0.2, b * scale, 0.4, label="batoid (this convention)", color="#2a6fdb")
            ax.bar(xs + 0.2, m * scale, 0.4, label="MTAOS deployed matrix", color="#e8833a")
            ax.axhline(0, color="0.5", lw=0.8)
            ax.set_xticks(xs, names, rotation=45)
            ax.set_ylabel("image shift [µm per µm; 1e4 µm per deg for Rx, Ry]")
            ax.set_title(f"Boresight image shift {title} per unit DOF")
            ax.legend(fontsize=8)
        fig.suptitle("Batoid vs MTAOS pointing_correction_matrix, per hardware DOF")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # ΔDOF maps.
        d = ddof.copy()
        fig, axes = plt.subplots(2, 5, figsize=(17, 7))
        for i, ax in enumerate(axes.ravel()):
            heat(ax, d, f"ddof{i}", label=DOF_LABEL[i])
            ax.set_title(f"ΔLUT {DOF_LABEL[i]}", fontsize=10)
        fig.suptitle("ΔLUT (v24 - v23) per hardware DOF vs elevation and rotator angle")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Pointing maps, shared range.
        vmax = np.nanpercentile(np.abs(s[["ca", "ce"]].to_numpy()), 99.5)
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        for row, comp in enumerate(("ca", "ce")):
            for ax, (col, who) in zip(axes[row], ((comp, "total"), (f"{comp}_m2", "M2 hexapod"),
                                                  (f"{comp}_cam", "Camera hexapod"))):
                heat(ax, s, col, vmax=vmax, label=f"{comp} [arcsec]")
                ax.set_title(f"Boresight {comp} [arcsec], {who}")
        fig.suptitle("Pointing change v23 -> v24 as collimation offset (ca cross-elevation, "
                     "ce elevation), batoid")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # Pointing vs rotator angle per elevation.
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
        els = np.sort(s.el.unique())
        cmap = plt.get_cmap("viridis")
        for ax, comp in zip(axes, ("ca", "ce")):
            for k, e in enumerate(els):
                t = s[s.el == e].sort_values("rot")
                ax.plot(t.rot, t[comp], color=cmap(k / (len(els) - 1)), lw=2, label=f"{e:.0f}")
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_xlabel("camera rotator angle [deg]")
            ax.set_ylabel(f"{comp} [arcsec]")
            ax.set_title(f"Boresight {comp} [arcsec] vs rotator angle, one line per elevation")
        axes[1].legend(title="elevation [deg]", fontsize=8, ncol=2)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # In-field terms.
        fig, axes = plt.subplots(1, 3, figsize=(17, 5))
        heat(axes[0], s, "scale_ppm", label="scale [ppm]")
        axes[0].set_title("Plate-scale change [ppm]")
        heat(axes[1], s, "rot_arcsec", label="rotation [arcsec]")
        axes[1].set_title("Field rotation [arcsec], counter-clockwise in OCS")
        heat(axes[2], s, "resid_nmad_um", cmap="viridis", vmax=s.resid_nmad_um.max(),
             label="nMAD [µm]")
        axes[2].set_title("Non-affine residual nMAD [µm], 3x3 field grid")
        fig.suptitle("In-field astrometric change v23 -> v24 (affine fit of displacement on "
                     "nominal position)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    s.to_csv(run.path / "summary.csv", index=False, float_format="%.6g")
    run.write()
    print(f"wrote {run.path}")


if __name__ == "__main__":
    main()
