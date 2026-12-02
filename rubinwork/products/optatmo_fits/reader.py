"""Read ``optatmo_fits`` visit partitions.

Typical read::

    from rubinwork.products import optatmo_fits
    summ = optatmo_fits.summary_table()            # one row per fitted visit
    fit = optatmo_fits.load_fit(2026051300025)     # dict of arrays
    basis = optatmo_fits.load_basis(2026051300025)
"""
import functools
import pathlib

import numpy as np
import pandas as pd
import yaml

from .. import catalog

__all__ = ["PRODUCT", "PRODUCT_VARIANT", "VISITS_DIR", "visit_dir", "visits",
           "load_fit", "load_basis", "load_summary", "summary_table", "variants",
           "variant_config"]

VARIANTS_FILE = pathlib.Path(__file__).with_name("variants.yaml")

PRODUCT = "optatmo_fits"

PRODUCT_VARIANT = "se50_34-ftf"

VISITS_DIR = "visits"


def visit_dir(visit, variant=PRODUCT_VARIANT):
    """Where a visit's partition is written, whether or not it exists yet."""
    return catalog.products_root() / PRODUCT / variant / VISITS_DIR / str(int(visit))


def visits(variant=PRODUCT_VARIANT, complete_only=True):
    """Visit ids of every partition in a variant, ascending."""
    root = catalog.products_root() / PRODUCT / variant / VISITS_DIR
    if not root.is_dir():
        return []
    return [int(e.name) for e in sorted(root.iterdir())
            if e.is_dir() and e.name.isdigit()
            and (not complete_only or catalog.is_complete(e))]


def _partition(visit, variant):
    return catalog.path(PRODUCT, variant, f"{VISITS_DIR}/{int(visit)}")


def load_fit(visit, variant=PRODUCT_VARIANT):
    """One visit's ``fit.npz`` as a `dict`.

    Keys as the old ``vmodefit_<seq>.npz``: ``thx``, ``thy`` (deg, OCS bin
    centres), ``detector``, ``rot`` (deg), ``data_mom``, ``data_err``,
    ``model_mom`` (stage, bin, moment; arcsec**n), ``A`` (stage, v-mode;
    `StateEstimator` v-mode amplitude), ``A_unit`` (the same in the fit's
    unit-norm columns), ``A_init``, ``atm`` (stage, [fwhm arcsec, g1, g2]),
    ``chi2``, ``cost``, ``stage_names`` and the monitor trace.
    """
    with np.load(_partition(visit, variant) / "fit.npz", allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def load_basis(visit, variant=PRODUCT_VARIANT):
    """The v-mode basis a visit's fit used (`rubinwork.optatmo.vmode_basis`)."""
    with np.load(_partition(visit, variant) / "basis.npz") as d:
        return {k: d[k] for k in d.files}


def load_summary(visit, variant=PRODUCT_VARIANT):
    """One visit's summary row (see `summary_table`)."""
    return pd.read_parquet(_partition(visit, variant) / "summary.parquet").iloc[0]


def summary_table(variant=PRODUCT_VARIANT):
    """One row per complete visit.

    Returns
    -------
    table : `pandas.DataFrame`
        ``visit``, ``day_obs``, ``seq_num``, ``band``, ``rot_deg`` (deg),
        ``n_stars``, ``n_cells`` (count), ``fit_time_s`` (s), and per stage
        ``<stage>_cost``, ``<stage>_chi2`` (sum over bins and moments,
        dimensionless), ``<stage>_success``, ``<stage>_fwhm`` (arcsec),
        ``<stage>_g1``, ``<stage>_g2`` (dimensionless), ``<stage>_v<i>``
        (`StateEstimator` v-mode amplitude); ``v<i>_init``.
    """
    rows = [pd.read_parquet(_partition(v, variant) / "summary.parquet")
            for v in visits(variant)]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


@functools.lru_cache(maxsize=1)
def _variants_doc():
    with open(VARIANTS_FILE) as handle:
        return yaml.safe_load(handle) or {}


def variants():
    """Variant names, in ``variants.yaml`` order."""
    return list(_variants_doc().get("variants") or {})


def variant_config(variant=PRODUCT_VARIANT):
    """One variant's ``variants.yaml`` entry."""
    entries = _variants_doc().get("variants") or {}
    if variant not in entries:
        raise KeyError(f"no variant {variant!r} of {PRODUCT}; known variants: {list(entries)}")
    return entries[variant]
