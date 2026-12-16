"""Read ``visit_pairs_lut`` builds, and the variant definitions they were built from."""
import functools
import pathlib

import pandas as pd
import yaml

from .. import catalog

PRODUCT = "visit_pairs_lut"
TABLES = ("pairs", "delta_coeffs", "delta_cov", "fit_summary", "cells")  # cells: fit_space cells only
VARIANTS_FILE = pathlib.Path(__file__).with_name("variants.yaml")


@functools.lru_cache(maxsize=1)
def _variants_doc():
    with open(VARIANTS_FILE) as f:
        return yaml.safe_load(f) or {}


def variants():
    """Names of every defined variant."""
    return list((_variants_doc().get("variants") or {}).keys())


def variant_config(variant):
    """One variant's settings: the ``defaults`` block with its own entry over it."""
    doc = _variants_doc()
    entries = doc.get("variants") or {}
    if variant not in entries:
        raise KeyError(f"unknown {PRODUCT} variant {variant!r}; defined: {sorted(entries)}")
    return {**(doc.get("defaults") or {}), **entries[variant]}


def build_dir(variant, build):
    """Where a build of `variant` is written, whether or not it exists yet."""
    return catalog.products_root() / PRODUCT / variant / build


def load_table(table, variant, build=catalog.CURRENT):
    """One parquet table of a build (one of `TABLES`)."""
    if table not in TABLES:
        raise ValueError(f"{table!r} is not a {PRODUCT} table; expected one of {TABLES}")
    return pd.read_parquet(catalog.path(PRODUCT, variant, build) / f"{table}.parquet")


def load(variant, build=catalog.CURRENT):
    """All tables of a build, in `TABLES` order."""
    return tuple(load_table(t, variant, build) for t in TABLES)
