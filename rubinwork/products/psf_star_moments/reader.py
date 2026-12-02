"""Read ``psf_star_moments`` visit partitions.

Typical read::

    from rubinwork.products import psf_star_moments
    stars = psf_star_moments.load_stars(2026051300025)
    meta = psf_star_moments.visit_table()          # one row per built visit
"""
import functools
import pathlib

import pandas as pd
import yaml

from .. import catalog

__all__ = ["PRODUCT", "PRODUCT_VARIANT", "VISITS_DIR", "visit_dir", "visits",
           "load_stars", "load_visit", "visit_table", "variants", "variant_config",
           "visit_id"]

VARIANTS_FILE = pathlib.Path(__file__).with_name("variants.yaml")

PRODUCT = "psf_star_moments"

PRODUCT_VARIANT = "nv-s80-c45"

VISITS_DIR = "visits"


def visit_id(day_obs, seq_num):
    """Butler/ConsDB visit id, ``day_obs * 100000 + seq_num``."""
    return int(day_obs) * 100000 + int(seq_num)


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


def load_stars(visit, variant=PRODUCT_VARIANT):
    """One visit's stars.

    Returns
    -------
    stars : `pandas.DataFrame`
        ``visit``, ``detector``, ``x``, ``y`` (CCD pix), ``thx_dvcs_deg``,
        ``thy_dvcs_deg`` (deg, cameraGeom FIELD_ANGLE, which is the DVCS frame),
        ``psfFlux`` (nJy), ``ixx_tbl``, ``iyy_tbl``, ``ixy_tbl`` (pix**2, the
        catalog's own second moments), the 12 HSM moments ``e0 e1 e2 M21 M12 M30
        M03 M22 M31 M13 M40 M04`` (arcsec**n, measured on the pixel stamp, so in
        DVCS) and errors ``<m>_err`` for the first eight.
    """
    return pd.read_parquet(_partition(visit, variant) / "stars.parquet")


def load_visit(visit, variant=PRODUCT_VARIANT):
    """One visit's metadata row (see `visit_table`)."""
    return pd.read_parquet(_partition(visit, variant) / "visit.parquet").iloc[0]


def visit_table(variant=PRODUCT_VARIANT):
    """One row per complete visit.

    Returns
    -------
    table : `pandas.DataFrame`
        ``visit``, ``day_obs``, ``seq_num``, ``band``, ``physical_filter``,
        ``rot_deg`` (deg, the camera rotator: ConsDB ``physical_rotator_angle``,
        else the ``fam_tables`` ``rotTelPos``), ``rot_source``,
        ``alt_deg``, ``az_deg`` (deg), ``n_stars``, ``n_detectors`` (count).
    """
    rows = [pd.read_parquet(_partition(v, variant) / "visit.parquet")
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
