"""The ``optatmo_fits`` product: per-visit optics plus atmosphere fits to PSF-star moments.

Per visit, the staged fit of `rubinwork.optatmo.staged_fit` to the visit's
``psf_star_moments``: wavefront = measured intrinsic wavefront (MIW) plus v-mode
amplitudes on the OFC `StateEstimator` basis, with a von Kármán atmosphere. Each
partition holds the binned data and model moments, the per-stage amplitudes,
atmosphere and cost, the basis used, and a one-row summary.

Partitioned by visit, ``products/optatmo_fits/<variant>/visits/<visit>/``.

Build (one visit is about 48 min; batch with ``run_build.sbatch``)::

    python -m rubinwork.products.optatmo_fits.builders.build --visits 2026051300025

Read::

    from rubinwork.products import optatmo_fits
    summ = optatmo_fits.summary_table()
"""

from .reader import (  # noqa: F401
    PRODUCT,
    PRODUCT_VARIANT,
    VISITS_DIR,
    load_basis,
    load_fit,
    load_summary,
    summary_table,
    variant_config,
    variants,
    visit_dir,
    visits,
)
