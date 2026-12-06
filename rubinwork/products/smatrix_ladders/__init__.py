"""The ``smatrix_ladders`` product: S-matrix test-block ladders and their measured slopes.

A **triplet** is a FAM intra, extra and in-focus exposure; a **ladder** is a run of
triplets that steps one degree of freedom (DOF) by a uniform amount. The stepped DOF is
the one with the largest Trim range over the ladder (camera hexapod dz, ``dof5``, from
``observation_reason``, since every triplet offsets it). x is the Trim of that DOF minus
the ladder median, in DOF units (µm, or deg for the hexapod tilts, dimensionless for the
bending modes); the hexapod look-up table (LUT) is not subtracted.

Files of a build:

``ladders.parquet``
    one row per ladder: ``ladder_id`` (``<day_obs>_<first seq_num>``), block, reason,
    ``dof`` stepped, step and span (DOF units), ``dof_reason`` (the DOF
    ``observation_reason`` names, -1 for bending), counts.
``triplets.parquet``
    one row per triplet: the intra, extra and in-focus ``seq_num``, the FAM key
    ``seq_num`` (the extra exposure), ``order`` in the ladder, ``x``, ``dof0``-``dof49``
    (Trim), ``lut_dof0``-``lut_dof9``, ``mjd``, ``alt_deg``, ``rotator_angle`` (deg),
    the FAM quality flags and ``use`` (in the slope fits).
``fam_dz.parquet``
    one row per (triplet, frame, method, k, j): ``dz_um`` and its Huber error ``err_um``,
    µm of wavefront. ``direct`` fits the per-donut Zernike minus the v3.14 intrinsic;
    ``centered`` first subtracts each star's mean over the ladder's used triplets, using
    only stars present in all of them.
``cwfs_z.parquet``
    one row per (triplet, frame, corner raft, j): ``z_um``, the mean over the raft's two
    sensors of the in-focus CWFS median, and the raft's donut field position ``thx``,
    ``thy`` (deg, same frame).
``slopes.parquet``
    one row per (ladder, source, frame, method, term): the fit z = a + s x over the used
    triplets. ``slope`` (µm of wavefront per DOF unit), ``slope_err`` (from the
    covariance product's d2 ``sigma_um``), ``slope_err_fit`` (from the residuals),
    ``intercept_um``, ``chi2``, ``ndof``, and ``quad`` with ``quad_err`` (µm per DOF unit
    squared) from z = a + s x + q x^2 when there are at least 4 triplets. ``source`` is
    ``fam`` (term ``k``, ``j``) or ``cwfs`` (term ``corner``, ``j``).

Read through `load`; build with
``python -m rubinwork.products.smatrix_ladders.builders.build_smatrix_ladders``.
"""

import pathlib

import yaml

from .. import catalog

PRODUCT = "smatrix_ladders"
TABLES = ("ladders", "triplets", "fam_dz", "cwfs_z", "slopes")
_VARIANTS = pathlib.Path(__file__).with_name("variants.yaml")

__all__ = ["PRODUCT", "TABLES", "load", "variant_config", "variants"]


def variants():
    """Variant names defined in ``variants.yaml``."""
    return list(yaml.safe_load(_VARIANTS.read_text())["variants"])


def variant_config(variant):
    """The ``variants.yaml`` entry of one variant, as a `dict`."""
    v = yaml.safe_load(_VARIANTS.read_text())["variants"]
    if variant not in v:
        raise KeyError(f"unknown smatrix_ladders variant {variant!r}; defined: {sorted(v)}")
    return dict(v[variant])


def load(table, variant, build=catalog.CURRENT):
    """One table of a build, as a `pandas.DataFrame`."""
    if table not in TABLES:
        raise ValueError(f"table must be one of {TABLES}, got {table!r}")
    return catalog.load(PRODUCT, variant, build=build, file=f"{table}.parquet")
