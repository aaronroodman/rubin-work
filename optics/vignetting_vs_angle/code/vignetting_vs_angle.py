"""Batoid vignetting fraction vs field angle for the Rubin optical system.

Regenerates ``vignetting_vs_angle.npz`` (ray-survival fraction vs field
angle, r band) into the run directory and compares it with the copy
committed at ``rubinwork/vignetting_vs_angle.npz``, which
`rubinwork.guider_catalog.VignettingCorrection.from_npz_file` reads to
correct guide-star fluxes for vignetting. Does not overwrite the committed
copy.

Run as::

    python optics/vignetting_vs_angle/code/vignetting_vs_angle.py
"""

import argparse

import batoid
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from tqdm import tqdm

from rubinwork.common import study_run
from rubinwork.common.utils import repo_root

WAVELENGTH = 622e-9
"""m; r band, same as the committed curve."""

NX = NY = 300
"""Rays per side of the square pupil grid at each field angle."""

THETA_MAX = 2.02
"""deg; field angle along +x, out to just past the vignetted field edge."""

DTHETA = 0.01
"""deg; field-angle step."""

COMMITTED_NPZ = repo_root(__file__) / "rubinwork" / "vignetting_vs_angle.npz"


def compute_survival(optic, thetas, nx=NX, ny=NY, wavelength=WAVELENGTH):
    """Fraction of a pupil-filling ray grid that survives to the detector.

    Parameters
    ----------
    optic : `batoid.Optic`
        The telescope model, e.g. from ``batoid.Optic.fromYaml("LSST_r.yaml")``.
    thetas : `numpy.ndarray`
        Field angles along +x, deg.
    nx, ny : `int`, optional
        Rays per side of the pupil grid.
    wavelength : `float`, optional
        m.

    Returns
    -------
    survival : `numpy.ndarray`
        Surviving ray fraction at each field angle, normalized to the
        on-axis (``theta=0``) value so the on-axis point is exactly 1.
    """
    raw = []
    for th in tqdm(thetas, desc="tracing field angles"):
        rays = batoid.RayVector.asGrid(
            optic=optic, wavelength=wavelength,
            theta_x=np.deg2rad(th), theta_y=0.0, nx=nx, ny=ny,
        )
        optic.trace(rays)
        raw.append((len(rays) - rays.vignetted.sum()) / len(rays))
    raw = np.array(raw)
    return raw / raw[0]


def compare_to_committed(thetas, vignetting, committed_path=COMMITTED_NPZ):
    """Interpolate `vignetting` onto the committed grid and report the max
    difference.

    Returns
    -------
    max_abs_diff : `float`
        Largest |difference| in surviving-ray fraction (dimensionless),
        over the field-angle range the two grids share.
    committed : `dict`
        The committed ``theta``, ``vignetting`` arrays.
    """
    committed = dict(np.load(committed_path))
    interp = np.interp(committed["theta"], thetas, vignetting)
    diff = interp - committed["vignetting"]
    return float(np.max(np.abs(diff))), committed


def _description_page(pdf, thetas, vignetting, max_abs_diff, committed_path):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.92, "Rubin vignetting fraction vs field angle (batoid)",
              fontsize=14, weight="bold")
    text = (
        f"LSST_r.yaml, wavelength {WAVELENGTH*1e9:.0f} nm, "
        f"{NX}x{NY} ray grid per field angle.\n"
        f"Field angle: 0 to {thetas.max():.2f} deg in steps of {DTHETA:.2f} deg "
        f"({len(thetas)} points).\n\n"
        "Vignetting is reported as the surviving (unvignetted) ray fraction,\n"
        "normalized to 1 at theta = 0 deg.\n\n"
        f"Committed copy: {committed_path}\n"
        f"Max |difference| vs this run's regenerated curve: "
        f"{max_abs_diff:.2e} (dimensionless, surviving-ray fraction)."
    )
    fig.text(0.08, 0.80, text, fontsize=10, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def plot_full_range(thetas, vignetting, pdf):
    coeff = np.polyfit(thetas, vignetting, 20)
    fig, ax = plt.subplots()
    ax.scatter(thetas, vignetting, c="k", s=5, label="traced")
    ax.plot(thetas, np.polyval(coeff, thetas), c="r", lw=0.5, label="degree-20 fit")
    ax.set_xlabel("field angle [deg]")
    ax.set_ylabel("surviving-ray fraction (dimensionless)")
    ax.set_title("Vignetting vs field angle, full range")
    ax.legend()
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_edge_zoom(thetas, vignetting, pdf, theta_lo=1.65):
    sel = thetas >= theta_lo
    coeff = np.polyfit(thetas[sel], vignetting[sel], 8)
    fig, ax = plt.subplots()
    ax.scatter(thetas[sel], vignetting[sel], c="k", s=5, label="traced")
    ax.plot(thetas[sel], np.polyval(coeff, thetas[sel]), c="r", lw=0.5,
            label="degree-8 fit")
    ax.set_xlabel("field angle [deg]")
    ax.set_ylabel("surviving-ray fraction (dimensionless)")
    ax.set_title(f"Vignetting vs field angle, field edge (>= {theta_lo} deg)")
    ax.set_xlim(theta_lo, thetas.max())
    ax.legend()
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--yaml", default="LSST_r.yaml")
    ap.add_argument("--theta-max", type=float, default=THETA_MAX)
    ap.add_argument("--dtheta", type=float, default=DTHETA)
    ap.add_argument("--label", default="vignetting_vs_angle")
    args = ap.parse_args()

    optic = batoid.Optic.fromYaml(args.yaml)
    thetas = np.arange(0.0, args.theta_max + args.dtheta / 2, args.dtheta)
    vignetting = compute_survival(optic, thetas)

    run = study_run("optics/vignetting_vs_angle", args.label)
    npz_path = run.path / "vignetting_vs_angle.npz"
    np.savez(npz_path, theta=thetas, vignetting=vignetting)
    print(f"wrote {npz_path}")

    max_abs_diff, committed = compare_to_committed(thetas, vignetting)
    print(f"max |difference| vs committed {COMMITTED_NPZ}: "
          f"{max_abs_diff:.2e} (dimensionless, surviving-ray fraction)")

    pdf_path = run.path / f"{args.label}.pdf"
    with PdfPages(pdf_path) as pdf:
        _description_page(pdf, thetas, vignetting, max_abs_diff, COMMITTED_NPZ)
        plot_full_range(thetas, vignetting, pdf)
        plot_edge_zoom(thetas, vignetting, pdf)
    print(f"wrote {pdf_path}")


if __name__ == "__main__":
    main()
