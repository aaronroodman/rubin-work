"""Read the ``guider_streaks`` product: per-night census, series, spectra and traces.

Layout of one night, ``products/guider_streaks/<variant>/nights/<YYYYMMDD>/``:

``census_<night>.parquet``
    one row per ``guider_raw`` file (exposure, guider), every configuration, with the
    selection result in ``reject`` (``''`` when selected).
``series_<night>.parquet``
    one row per (selected star, stamp, slow-streak row).
``spectra_<night>.parquet``
    one row per (selected star, quantity, segment length, frequency).
``traces/<exposure>_<det_name>.fits``
    raw cutout cube of each selected star, with per-stamp and per-row tables.
"""

import pathlib

import pandas as pd
import yaml

from .. import catalog

__all__ = ["PRODUCT", "PRODUCT_VARIANT", "NIGHTS_DIR", "night_dir", "nights", "variants",
           "variant_config", "configs_for_night", "plateau", "load", "trace_path"]

VARIANTS_FILE = pathlib.Path(__file__).with_name("variants.yaml")
PRODUCT = "guider_streaks"
PRODUCT_VARIANT = "v1"
NIGHTS_DIR = "nights"
TABLES = ("census", "series", "spectra")


def night_dir(night, variant=PRODUCT_VARIANT):
    """Where a night's partition is written, whether or not it exists yet."""
    return catalog.products_root() / PRODUCT / variant / NIGHTS_DIR / str(int(night))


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


def configs_for_night(night, variant=PRODUCT_VARIANT):
    """``[ROIROWS, ROIMILLI]`` configurations the selection keeps on `night`."""
    cfg = variant_config(variant)
    return cfg.get("configs_by_month", {}).get(str(int(night))[:6], cfg["configs"])


def plateau(det_name, amp, variant=PRODUCT_VARIANT):
    """Saturation level of an amplifier, ADU above bias (interior or end amplifier)."""
    cfg = variant_config(variant)
    kind = "end" if amp in cfg["end_amps"] else "interior"
    levels = cfg["saturation_adu"].get(det_name, cfg["saturation_default_adu"])
    return float(levels[kind])


def load(table, night, variant=PRODUCT_VARIANT, night_root=None):
    """Load ``census``, ``series`` or ``spectra`` for one night as a DataFrame."""
    if table not in TABLES:
        raise ValueError(f"table must be one of {TABLES}, not {table!r}")
    root = pathlib.Path(night_root) if night_root else night_dir(night, variant)
    return pd.read_parquet(root / f"{table}_{int(night)}.parquet")


def trace_path(night, exposure, det_name, variant=PRODUCT_VARIANT, night_root=None):
    """Path of one selected star's trace FITS file."""
    root = pathlib.Path(night_root) if night_root else night_dir(night, variant)
    return root / "traces" / f"{int(exposure)}_{det_name}.fits"
