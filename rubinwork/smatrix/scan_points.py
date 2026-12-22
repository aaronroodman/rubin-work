"""Field points and defocus configurations of the donut sensitivity scan.

The scan behind ``fitted_smatrix`` (study ``smatrix/sparse_fit``) and the image-position
trace (study ``smatrix/tilt_rows``) use the same 940 configurations: the FAM field grid
(intra and extra), a 6 x 3 grid on each corner wavefront-sensor half-chip, and 26 check
points. Field angles are deg, batoid (CCS) frame, which is OCS at rotator angle 0.

The 2026-11-10 scan images and its ``responses.npz`` gave the 152 corner points (half-chip
centres and CWFS grid) in cameraGeom DVCS, x and y swapped against CCS, and batoid traced
them as given. ``configs(..., corner_frame="dvcs")`` reproduces those points.
"""
import numpy as np

from rubinwork.common.frames import dvcs_to_ccs_field
from . import compute_smatrix as cs

__all__ = ["SCAN_STEP", "CORNERS", "SCI_GRID_DEG", "CWFS_GRID", "cwfs_grid", "configs", "config_kind"]

CORNERS = {
    "R00_SW0": (-1.1251, -1.1897), "R00_SW1": (-1.2543, -1.1897),
    "R04_SW0": (-1.1897, 1.1251), "R04_SW1": (-1.1897, 1.2543),
    "R40_SW0": (1.1897, -1.1251), "R40_SW1": (1.1897, -1.2543),
    "R44_SW0": (1.1251, 1.1897), "R44_SW1": (1.2543, 1.1897),
}
"""Corner wavefront-sensor half-chip centres, field angle (deg, CCS)."""

SCAN_STEP = (
    11.331264864778095, 156.56398056411533, 156.56496800826685, 0.0013408022069366008,
    0.0013407895297016838, 10.91970188454653, 835.6595279443214, 835.1734309582852,
    0.0037254671467836604, 0.003783796640343726, 0.06332654967425363, 0.06336104891579625,
    0.12167709713971364, 0.06170900703006013, 0.06090159198244022, 0.09711696556717539,
    0.0975113215795308, 0.07247415062544188, 0.07218922203020547, 0.0643093939670949,
    0.06488138468470803, 0.13359586591465383, 0.07534095057563428, 0.07651171185202149,
    0.116880846016994, 0.11487425598171766, 0.060349394863910666, 0.06145105233274095,
    0.06830545907217905, 0.09822657506385253, 0.0911562416772619, 0.09115626244718829,
    0.09154808805264936, 0.08876851937769875, 0.11814308913832286, 0.10771724207117575,
    0.10775483359649435, 0.09112767895385038, 0.09113024453143685, 0.10496904827220074,
    0.10493909835195464, 0.0923166847106735, 0.09231663077068965, 0.10129195049717299,
    0.09836511235411557, 0.09405582166775567, 0.09297006081949608, 0.09032175272307486,
    0.09710823191703423, 0.09723200985175875)
"""Median over configurations of the scan's DOF step, per ts_ofc DOF (µm, or deg for
tilts); the step of the image-position trace."""

SCI_GRID_DEG = (-0.75, 0.0, 0.75)
"""Science check-point grid along each field axis, deg."""

CWFS_GRID = (6, 3)
"""Field points per corner half-chip along pixel x (4072) and y (2000)."""


def cwfs_grid(frame="ccs"):
    """6 x 3 cell centres on each corner half-chip.

    Parameters
    ----------
    frame : `str`, optional
        ``"ccs"`` or ``"dvcs"``.

    Returns
    -------
    points : `list` of `tuple`
        ``(name, thx, thy)``, field angle deg, in `frame`.
    """
    from lsst.obs.lsst import LsstCam
    from lsst.afw.cameraGeom import PIXELS, FIELD_ANGLE
    import lsst.geom as geom
    cam = LsstCam.getCamera()
    out = []
    for name in CORNERS:
        det = cam[name]
        bb = det.getBBox()
        tr = det.getTransform(PIXELS, FIELD_ANGLE)
        nx, ny = CWFS_GRID
        for i in range(nx):
            for j in range(ny):
                px = bb.getMinX() - 0.5 + (i + 0.5) * bb.getWidth() / nx
                py = bb.getMinY() - 0.5 + (j + 0.5) * bb.getHeight() / ny
                f = tr.applyForward(geom.Point2D(px, py))
                x, y = np.rad2deg([f.getX(), f.getY()])
                if frame == "ccs":
                    x, y = dvcs_to_ccs_field(x, y)
                out.append((f"{name}_x{i}y{j}", x, y))
    return out


def configs(which="check", corner_frame="ccs"):
    """Field point and defocus configurations.

    Parameters
    ----------
    which : `str`, optional
        ``check``: the 8 half-chip centres and 9 science points (both sides); ``fam``:
        the dense build's Gauss-Legendre field grid (11 rings x 35 spokes to 1.75 deg),
        camera shifted, both sides; ``cwfs``: `cwfs_grid` points, detector shifted, on
        that half-chip's side; ``all``: all three, in that order.
    corner_frame : `str`, optional
        ``"ccs"``, or ``"dvcs"`` for the corner points as the 2026-11-10 scan traced them.

    Returns
    -------
    configs : `list` of `tuple`
        ``(name, thx, thy, side, instrument)``: field angle deg (CCS; corner points in
        `corner_frame`), ``"intra"`` or
        ``"extra"``, ts_wep instrument name.
    """
    out = []
    if which in ("check", "all"):
        for name, (x, y) in CORNERS.items():
            if corner_frame == "dvcs":
                x, y = y, x
            side = "extra" if name.endswith("SW0") else "intra"
            out.append((name, x, y, side, "LsstCam"))
        tag = {-0.75: "m", 0.0: "0", 0.75: "p"}
        for x in SCI_GRID_DEG:
            for y in SCI_GRID_DEG:
                for side in ("intra", "extra"):
                    out.append((f"sci_{tag[x]}{tag[y]}_{side}", x, y, side, "LsstFamCam"))
    if which in ("fam", "all"):
        li, _ = np.polynomial.legendre.leggauss(cs.RINGS)
        radii = np.sqrt((1 + li) / 2) * cs.FIELD_RADIUS_DEG
        azs = np.linspace(0, 2 * np.pi, cs.SPOKES, endpoint=False)
        for ir, r in enumerate(radii):
            for ia, a in enumerate(azs):
                for side in ("intra", "extra"):
                    out.append((f"fam_r{ir:02d}_a{ia:02d}_{side}", r * np.cos(a),
                                r * np.sin(a), side, "LsstFamCam"))
    if which in ("cwfs", "all"):
        for name, x, y in cwfs_grid(corner_frame):
            side = "extra" if "_SW0_" in name else "intra"
            out.append((name, x, y, side, "LsstCam"))
    return out


def config_kind(name):
    """``"fam"``, ``"cwfs"`` or ``"check"`` for a configuration name of `configs`."""
    return "fam" if name.startswith("fam_") else ("cwfs" if "_x" in name else "check")
