"""The ``psf_star_moments`` product: per-visit HSM moments of PSF stars.

Per visit, the stars selected from a Butler source catalog (``single_visit_star``)
with 2nd to 4th-order HSM moments recomputed on calibrated-image stamps by
`rubinwork.hsm_moments`, positions as DVCS field angles, and a one-row visit table
with the ConsDB camera rotator angle and pointing. The input to the optics plus
atmosphere fit, `rubinwork.products.optatmo_fits`.

Partitioned by visit, ``products/psf_star_moments/<variant>/visits/<visit>/``.

Build::

    python -m rubinwork.products.psf_star_moments.builders.build --visits 2026051300025

Read::

    from rubinwork.products import psf_star_moments
    stars = psf_star_moments.load_stars(2026051300025)
"""

from .reader import (  # noqa: F401
    PRODUCT,
    PRODUCT_VARIANT,
    VISITS_DIR,
    load_stars,
    load_visit,
    variant_config,
    variants,
    visit_dir,
    visit_id,
    visit_table,
    visits,
)
