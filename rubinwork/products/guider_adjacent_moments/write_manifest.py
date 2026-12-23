"""Write the ``manifest.json`` that registers one night of ``guider_adjacent_moments``.

The last step of a night's build. A scratch build -- any directory that is not the
catalog's own ``nights/<night>/`` partition -- writes no manifest; the path decides.
Inputs are Butler collections (external), so they are recorded under ``config``.
"""

import pathlib

from .. import catalog, manifest
from . import reader

__all__ = ["is_catalog_build", "write"]


def is_catalog_build(night_root, variant=reader.PRODUCT_VARIANT):
    """Whether `night_root` is this product's catalog partition for a night."""
    night_root = pathlib.Path(night_root).resolve()
    try:
        nights_root = (catalog.products_root() / reader.PRODUCT / variant
                       / reader.NIGHTS_DIR).resolve()
    except Exception:  # noqa: BLE001
        return False
    return nights_root == night_root.parent


def write(night, night_root, variant=reader.PRODUCT_VARIANT, collection=None,
          build_options=None, status="complete"):
    """Write ``manifest.json`` for one night; `ValueError` for a scratch directory.

    Parameters
    ----------
    night : `int` or `str`
        ``day_obs`` as ``YYYYMMDD``.
    night_root : `str` or `pathlib.Path`
        The night's directory; must be the catalog partition.
    variant : `str`, optional
        Product variant, ``'v1'`` by default.
    collection : `str`, optional
        The Butler RUN collection the stars and images were read from; `None` for a
        night with no processed science collection.
    build_options : `dict`, optional
        Build-time settings recorded under ``config.build_options``.
    status : `str`, optional
        ``"complete"`` by default. Any other value keeps the night out of the catalog.
    """
    night = int(night)
    if not is_catalog_build(night_root, variant):
        raise ValueError(f"{night_root} is not the catalog partition of "
                         f"{reader.PRODUCT}/{variant} night {night}")
    config = dict(reader.variant_config(variant), day_obs=night, collection=collection)
    if build_options:
        config["build_options"] = dict(build_options)
    return manifest.write(night_root, product=reader.PRODUCT, variant=variant,
                          build=f"{reader.NIGHTS_DIR}/{night}", config=config, status=status)
