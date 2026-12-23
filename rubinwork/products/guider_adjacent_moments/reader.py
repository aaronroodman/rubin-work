"""Read the ``guider_adjacent_moments`` product: PSF star moments beside each guider.

Layout of one night, ``products/guider_adjacent_moments/<variant>/nights/<YYYYMMDD>/``:

``guider_psfmoments_<night>.parquet``
    one row per (visit, guider): ``expId``, ``dayObs``, ``guider``, ``adjacent_ccd``,
    ``rot_deg`` (physical camera rotator angle, deg), ``n_stars`` (stars passing the
    signal-to-noise cut), ``n_hsm`` (stars measured), ``pixscale_ccd`` (arcsec/pix), and
    the median and RMS (``*_rms``) over the CCD's stars of ``Q1_ccd``, ``Q2_ccd``,
    ``T_ccd`` (arcsec**2), ``e1_ccd``, ``e2_ccd`` (dimensionless), ``coma1_ccd``,
    ``coma2_ccd``, ``tref1_ccd``, ``tref2_ccd`` (arcsec**3). Science-CCD pixel (DVCS)
    frame. A night with no processed science collection holds an empty table.
``manifest.json``
    the night's provenance; written last.

Typical read::

    from rubinwork.products.guider_adjacent_moments import reader
    df = reader.load(20260706)
    every = reader.load_nights()
"""

import pathlib

import pandas as pd
import yaml

from .. import catalog

__all__ = ["PRODUCT", "PRODUCT_VARIANT", "NIGHTS_DIR", "night_dir", "night_file", "nights",
           "variants", "variant_config", "config_path", "load", "load_nights"]

VARIANTS_FILE = pathlib.Path(__file__).with_name("variants.yaml")
PRODUCT = "guider_adjacent_moments"
PRODUCT_VARIANT = "v1"
NIGHTS_DIR = "nights"


def night_dir(night, variant=PRODUCT_VARIANT):
    """Where a night's partition is written, whether or not it exists yet."""
    return catalog.products_root() / PRODUCT / variant / NIGHTS_DIR / str(int(night))


def night_file(night):
    """File name of a night's table."""
    return f"guider_psfmoments_{int(night)}.parquet"


def nights(variant=PRODUCT_VARIANT, complete_only=True):
    """``day_obs`` values this variant holds, ascending; complete nights only by default."""
    root = catalog.products_root() / PRODUCT / variant / NIGHTS_DIR
    if not root.is_dir():
        return []
    return [int(e.name) for e in sorted(root.iterdir())
            if e.is_dir() and e.name.isdigit()
            and (not complete_only or catalog.is_complete(e))]


def _doc():
    with open(VARIANTS_FILE) as f:
        return yaml.safe_load(f)


def variants():
    """Variant names in ``variants.yaml`` order."""
    return list(_doc().get("variants") or {})


def variant_config(variant=PRODUCT_VARIANT):
    """The ``variants.yaml`` entry of `variant`; `KeyError` if it is not defined."""
    entries = _doc().get("variants") or {}
    if variant not in entries:
        raise KeyError(f"no variant {variant!r} of {PRODUCT}; known: {list(entries)}")
    return entries[variant]


def config_path(key, variant=PRODUCT_VARIANT):
    """Absolute path of a file a variant names relative to this product's directory."""
    return VARIANTS_FILE.parent / variant_config(variant)[key]


def load(night, variant=PRODUCT_VARIANT, night_root=None):
    """One night's table as a DataFrame.

    Parameters
    ----------
    night : `int` or `str`
        ``day_obs`` as ``YYYYMMDD``.
    variant : `str`, optional
        Product variant, ``'v1'`` by default.
    night_root : `str` or `pathlib.Path`, optional
        Read from this directory instead of the catalog, for a scratch build, which has no
        manifest and so is not in the catalog.

    Returns
    -------
    table : `pandas.DataFrame`
        The table as written; columns in the module docstring.
    """
    if night_root is not None:
        directory = pathlib.Path(night_root)
    else:
        directory = catalog.path(PRODUCT, variant, f"{NIGHTS_DIR}/{int(night)}")
    return pd.read_parquet(directory / night_file(night))


def load_nights(nights_=None, variant=PRODUCT_VARIANT):
    """Several nights concatenated; every complete night by default.

    Empty nights are skipped, so the result has the full column set.
    """
    if nights_ is None:
        nights_ = nights(variant)
    frames = [load(n, variant) for n in nights_]
    frames = [f for f in frames if len(f)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
