"""Read the ``full_smatrix`` product: full bending-mode sets and their DZ sensitivity.

A build of variant ``<v>`` holds:

``bend/``
    ``bend.yaml`` and ``{M1,M2,M3}_bend_{zk,grid,coords}.fits.gz``, the format
    ``batoid_rubin.LSSTBuilder(bend_dir=)`` reads; ``use_m1m3_modes`` and
    ``use_m2_modes`` select every mode. M2's arrays are zero-padded to the M1M3 mode
    count, because ``batoid_rubin`` indexes all three mirrors with the same indices.
    ``bend_zemax`` also holds the force per mode, ``M1M3_bend_forces.fits.gz`` (N) and
    ``M2_bend_forces.fits.gz`` (lbf, as the FEA delivers it), and the actuator tables.
``smatrix_dz_31_29_<ndof>_<band>.npy`` (and ``.fits``)
    The double-Zernike sensitivity, shape (31 field Zernikes, 29 pupil Zernikes, ndof),
    um of wavefront per DOF unit (um for translations and bending modes, deg for the
    rigid-body tilts). DOF order: the 10 rigid-body DOF (M2 then camera, ZCS), then the
    M1M3 modes, then the M2 modes, each in raw mode order. Same conventions as the
    50-DOF OFC matrix, whose 20 modes per mirror are not the first 20 raw modes: its
    M1M3 b19 is raw mode 26, and its M2 b17-b19 are raw modes 25-27 (the Zenodo
    ``bend.yaml`` selection). `ofc_dof_columns` gives the 50 columns.
"""
import pathlib

import numpy as np
import yaml

from .. import catalog

__all__ = ["PRODUCT", "N_RIGID", "OFC_M1M3_MODES", "OFC_M2_MODES", "variants",
           "variant_config", "build_dir", "bend_dir", "mode_counts", "ofc_dof_columns",
           "smatrix_name", "smatrix_path", "load_smatrix"]

VARIANTS_FILE = pathlib.Path(__file__).with_name("variants.yaml")
PRODUCT = "full_smatrix"
N_RIGID = 10
BEND_SUBDIR = "bend"

OFC_M1M3_MODES = tuple(range(19)) + (26,)
"""Raw M1M3 mode of each OFC bending DOF b0-b19."""
OFC_M2_MODES = tuple(range(17)) + (25, 26, 27)
"""Raw M2 mode of each OFC bending DOF b0-b19."""


def _doc():
    with open(VARIANTS_FILE) as f:
        return yaml.safe_load(f)


def variants():
    """Variant names in ``variants.yaml`` order."""
    return list(_doc().get("variants") or {})


def variant_config(variant):
    """The ``variants.yaml`` entry of `variant`; `KeyError` if it is not defined."""
    entries = _doc().get("variants") or {}
    if variant not in entries:
        raise KeyError(f"no variant {variant!r} of {PRODUCT}; known: {list(entries)}")
    return entries[variant]


def build_dir(variant, build):
    """Where a build of `variant` is written, whether or not it exists yet."""
    return catalog.products_root() / PRODUCT / variant / build


def bend_dir(variant, build=catalog.CURRENT):
    """The ``bend/`` mode directory of a build, as a `str` for ``LSSTBuilder``."""
    return str(catalog.path(PRODUCT, variant, build) / BEND_SUBDIR)


def mode_counts(bend_directory):
    """``(n_m1m3, n_m2)`` from a mode directory's ``bend.yaml``."""
    cfg = yaml.safe_load((pathlib.Path(bend_directory) / "bend.yaml").read_text())
    return len(cfg["use_m1m3_modes"]), len(cfg["use_m2_modes"])


def ofc_dof_columns(n_m1m3):
    """Columns of the full DOF axis holding the 50 OFC DOF, in OFC order.

    Parameters
    ----------
    n_m1m3 : `int`
        M1M3 mode count of the build (153 for ``bend_zemax``).

    Returns
    -------
    columns : `list` [`int`]
        50 indices: the 10 rigid-body DOF, M1M3 b0-b19, M2 b0-b19.
    """
    return (list(range(N_RIGID)) + [N_RIGID + i for i in OFC_M1M3_MODES]
            + [N_RIGID + n_m1m3 + i for i in OFC_M2_MODES])


def smatrix_name(ndof, band):
    """File stem of the sensitivity matrix."""
    return f"smatrix_dz_31_29_{ndof}_{band}"


def smatrix_path(variant, build=catalog.CURRENT, band=None):
    """The ``.npy`` sensitivity matrix of a build; `band` defaults to the variant's."""
    d = catalog.path(PRODUCT, variant, build)
    n_m1m3, n_m2 = mode_counts(d / BEND_SUBDIR)
    band = band or variant_config(variant)["band"]
    return d / f"{smatrix_name(N_RIGID + n_m1m3 + n_m2, band)}.npy"


def load_smatrix(variant, build=catalog.CURRENT, band=None):
    """The sensitivity matrix, shape (31, 29, ndof), um per DOF unit."""
    return np.load(smatrix_path(variant, build, band))
