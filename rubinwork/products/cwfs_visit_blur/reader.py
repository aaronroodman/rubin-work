"""Read the ``cwfs_visit_blur`` product: per-visit intra- and extra-focal CWFS blur.

One table per build, ``visit_blur.parquet``, one row per science visit of the
``cwfs_science`` build it was derived from:

``visit``, ``day_obs``, ``seq_num``, ``band``, ``mjd`` (TAI), ``alt``, ``az`` (deg),
``science_program``, ``observation_reason``
    the visit, as ``cwfs_science`` records it.
``blur_intra``, ``blur_extra`` (arcsec)
    median over the intra-focal (SW1) or extra-focal (SW0) corner CCDs of each CCD's
    ``blur_median``, the median Danish donut blur (FWHM) of its quality-cut donuts. Null
    when no CCD on that side has a value.
``blur_diff``, ``blur_mean`` (arcsec), ``n_rafts``
    the intra - extra difference and the mean blur, paired raft by raft: each corner raft
    whose two CCDs both have at least ``min_donuts`` donuts gives SW1 - SW0 and their mean,
    and the visit value is the median over those rafts. Null, with ``n_rafts`` 0, when no
    raft qualifies.
``z4_mean``, ``z11_mean``, ``z22_mean`` (um)
    mean over the same rafts' CCDs of the measured minus intrinsic Zernike, OCS.

The file is an astropy Table, so ``astropy.table.Table.read`` returns the units and
descriptions; `load` returns a `pandas.DataFrame`.

Typical read::

    from rubinwork.products.cwfs_visit_blur import reader
    v = reader.load("d13-blitz_rso1071")
"""

import pathlib

import pandas as pd
import yaml

from .. import catalog

__all__ = ["PRODUCT", "TABLE_FILE", "variants", "variant_config", "build_dir", "path",
           "load"]

VARIANTS_FILE = pathlib.Path(__file__).with_name("variants.yaml")
PRODUCT = "cwfs_visit_blur"
TABLE_FILE = "visit_blur.parquet"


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


def path(variant, build=catalog.CURRENT):
    """The table file of a build, resolved through the catalog."""
    return catalog.path(PRODUCT, variant, build) / TABLE_FILE


def load(variant, build=catalog.CURRENT):
    """The per-visit table of a build as a DataFrame; columns in the module docstring."""
    return pd.read_parquet(path(variant, build))
