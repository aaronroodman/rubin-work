"""The ``fam_covariance`` product: per-FAM-triplet DZ noise-plus-jitter covariance.

The noise in one FAM triplet's Double-Zernike (DZ) fit, DZ(k, j), together with the
image-to-image wavefront jitter from turbulence, estimated two ways from one fam_tables
build:

- **ie**: the DZ fitted separately to the intra-focal and the extra-focal donuts of each
  triplet (two exposures about a minute apart), differenced, with each term's median (the
  fixed intra/extra offset) removed. Cov(DZ_intra - DZ_extra) / 4 is the covariance of
  the combined DZ, if the two sides' errors are independent and equal.
- **d2**: second differences of the combined DZ over trios of consecutive triplets in
  one Trim block, Cov(x[i+1] - 2 x[i] + x[i-1]) / 6, which removes a constant and a
  linear drift.

Both robust: each variance is an nMAD squared, each covariance
(nMAD(a+b)^2 - nMAD(a-b)^2) / 4. Files of a build:

``side_dz.parquet``
    one row per (triplet, side, frame): ``side`` in {intra, extra, both}, ``frame`` in
    {OCS, CCS}, ``dz_z{j}_c{k}`` in µm of wavefront.
``terms.parquet``
    one row per (method, frame, k, j): ``offset_um`` (the median removed; ie only),
    ``sigma_um`` (square root of the covariance diagonal), ``n``.
``covariance.parquet``
    one row per (method, frame, term pair): ``cov_um2`` and ``corr`` (dimensionless).

Read through `load` and `matrix`; build with
``python -m rubinwork.products.fam_covariance.builders.build_fam_covariance``.
"""

import pathlib

import numpy as np
import yaml

from .. import catalog

PRODUCT = "fam_covariance"
TABLES = ("side_dz", "terms", "covariance")
_VARIANTS = pathlib.Path(__file__).with_name("variants.yaml")

__all__ = ["PRODUCT", "TABLES", "load", "matrix", "variant_config", "variants"]


def variants():
    """Variant names defined in ``variants.yaml``."""
    return list(yaml.safe_load(_VARIANTS.read_text())["variants"])


def variant_config(variant):
    """The ``variants.yaml`` entry of one variant, as a `dict`."""
    v = yaml.safe_load(_VARIANTS.read_text())["variants"]
    if variant not in v:
        raise KeyError(f"unknown fam_covariance variant {variant!r}; defined: {sorted(v)}")
    return dict(v[variant])


def load(table, variant, build=catalog.CURRENT):
    """One table of a build, as a `pandas.DataFrame`."""
    if table not in TABLES:
        raise ValueError(f"table must be one of {TABLES}, got {table!r}")
    return catalog.load(PRODUCT, variant, build=build, file=f"{table}.parquet")


def matrix(variant, method, frame, kind="cov", build=catalog.CURRENT):
    """The covariance (µm^2) or correlation (dimensionless) as a square array.

    Parameters
    ----------
    variant : `str`
        Variant name.
    method : {'ie', 'd2'}
        Intra minus extra, or second differences.
    frame : {'OCS', 'CCS'}
        Frame of the DZ.
    kind : {'cov', 'corr'}, optional
        Covariance in µm^2 of wavefront (default) or correlation.
    build : `str`, optional
        Build name; ``current`` by default.

    Returns
    -------
    labels : `list` [`tuple`]
        ``(k, j)`` of each row and column, k then j ascending.
    m : `numpy.ndarray`, shape (n, n)
    """
    c = load("covariance", variant, build)
    c = c[(c.method == method) & (c.frame == frame)]
    labels = sorted({(int(k), int(j)) for k, j in zip(c.k_a, c.j_a)})
    idx = {kj: i for i, kj in enumerate(labels)}
    m = np.full((len(labels), len(labels)), np.nan)
    col = "cov_um2" if kind == "cov" else "corr"
    for ka, ja, kb, jb, v in zip(c.k_a, c.j_a, c.k_b, c.j_b, c[col]):
        m[idx[(ka, ja)], idx[(kb, jb)]] = m[idx[(kb, jb)], idx[(ka, ja)]] = v
    return labels, m
