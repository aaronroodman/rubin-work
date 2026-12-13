"""Write the ``manifest.json`` that registers one night of ``guider_streaks``.

The last step of a night's build. A scratch build -- any directory that is not the
catalog's own ``nights/<night>/`` partition -- writes no manifest; the path decides.
Inputs are Butler ``guider_raw`` (external), so they are recorded under ``config``.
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


def write(night, night_root, variant=reader.PRODUCT_VARIANT, build_options=None,
          status="complete"):
    """Write ``manifest.json`` for one night; `ValueError` for a scratch directory."""
    night = int(night)
    if not is_catalog_build(night_root, variant):
        raise ValueError(f"{night_root} is not the catalog partition of "
                         f"{reader.PRODUCT}/{variant} night {night}")
    config = dict(reader.variant_config(variant), day_obs=night,
                  configs_kept=reader.configs_for_night(night, variant))
    if build_options:
        config["build_options"] = dict(build_options)
    return manifest.write(night_root, product=reader.PRODUCT, variant=variant,
                          build=f"{reader.NIGHTS_DIR}/{night}", config=config, status=status)
