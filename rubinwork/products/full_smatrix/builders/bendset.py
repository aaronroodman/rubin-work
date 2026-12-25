"""Write a ``batoid_rubin`` mode directory's ``bend.yaml`` and pad M2 to the M1M3 count."""
import pathlib

import numpy as np
from astropy.io import fits

__all__ = ["write_bend_yaml", "pad_modes"]


def write_bend_yaml(outdir, radii, n_m1m3, n_m2):
    """Write ``bend.yaml`` selecting every mode.

    Parameters
    ----------
    outdir : `str` or `pathlib.Path`
        The mode directory.
    radii : `dict` [`str`, `tuple`]
        ``{"M1": (R_inner, R_outer), "M2": ..., "M3": ...}`` of each mirror's Zernike
        part, m.
    n_m1m3, n_m2 : `int`
        Mode counts.
    """
    lines = []
    for m in ("M1", "M2", "M3"):
        r_inner, r_outer = radii[m]
        lines += [f"{m}:",
                  f"  grid: {{coords: {m}_bend_coords.fits.gz, file: {m}_bend_grid.fits.gz}}",
                  f"  zk: {{R_outer: {r_outer}, R_inner: {r_inner}, file: {m}_bend_zk.fits.gz}}"]
    lines += [f"use_m1m3_modes: {list(range(n_m1m3))}", f"use_m2_modes: {list(range(n_m2))}"]
    (pathlib.Path(outdir) / "bend.yaml").write_text("\n".join(lines) + "\n")


def pad_modes(outdir, mirror, n):
    """Zero-pad one mirror's Zernike and grid files to `n` modes.

    ``batoid_rubin.builder.load_bend`` indexes all three mirrors with the same mode
    indices, so M2's arrays need as many rows as M1M3 has modes; the padding rows are
    never selected by ``use_m2_modes``.
    """
    outdir = pathlib.Path(outdir)
    zk_file, grid_file = outdir / f"{mirror}_bend_zk.fits.gz", outdir / f"{mirror}_bend_grid.fits.gz"
    zk, grid = fits.getdata(zk_file), fits.getdata(grid_file)
    if zk.shape[0] >= n:
        return
    zk_p = np.zeros((n,) + zk.shape[1:], zk.dtype)
    zk_p[:zk.shape[0]] = zk
    grid_p = np.zeros(grid.shape[:1] + (n,) + grid.shape[2:], grid.dtype)
    grid_p[:, :grid.shape[1]] = grid
    fits.writeto(zk_file, zk_p, overwrite=True)
    fits.writeto(grid_file, grid_p, overwrite=True)
