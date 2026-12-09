"""The ``ogk_covariance`` product: positive-definite wavefront noise covariances.

``fam_covariance`` and ``cwfs_covariance`` estimate each covariance term pairwise with
robust statistics, so their matrices are not positive definite: some |correlation|
exceed 1 and some eigenvalues are negative. They cannot be inverted for a generalized
least-squares fit or a chi2. This product gives the orthogonalized Gnanadesikan-Kettenring
(OGK) estimate `rubinwork.common.covariance.ogk_cov` of the same samples: positive definite
by construction, with the nMAD scale (variances within a few percent of the source's). How
it is formed and tested: the ``aos/ogk_covariance`` study.

For comparison only, each build also holds ``higham``: the source matrix repaired by
`rubinwork.common.covariance.nearest_psd_cov`, the nearest correlation matrix with every
eigenvalue at least ``eig_floor``, keeping each variance. The source matrices are far from
positive definite (smallest correlation eigenvalue down to -6), so this moves some
correlations by more than 1.

Files of a build:

``covariance.parquet``
    one row per (source, method, frame, estimator, term pair), upper triangle: ``source`` is ``fam``
    (terms ``k``, ``j``; ``corner`` empty) or ``cwfs`` (terms ``corner``, ``j``; ``k`` = -1);
    ``cov_um2`` (µm^2 of wavefront) and ``corr`` (dimensionless).
``repair.parquet``
    one row per (source, method, frame): term and sample counts; the input matrix's
    smallest correlation eigenvalue and number of negative ones; the Higham repair's
    largest |change in correlation|; the OGK smallest correlation eigenvalue; the median
    OGK and sample variance over the source nMAD^2; the median |OGK - Higham| correlation
    difference; split-half chi2 ratios against a Gaussian null, the spread of the per-sample chi2, and
    the whitened eigenvalue range with its Marchenko-Pastur edges (`builders.build_ogk_covariance.validate`; all dimensionless).

Read with `matrix`; build with
``python -m rubinwork.products.ogk_covariance.builders.build_ogk_covariance``.
"""

import pathlib

import numpy as np
import yaml

from .. import catalog

PRODUCT = "ogk_covariance"
TABLES = ("covariance", "repair")
_VARIANTS = pathlib.Path(__file__).with_name("variants.yaml")

__all__ = ["PRODUCT", "TABLES", "load", "matrix", "variant_config", "variants"]


def variants():
    """Variant names defined in ``variants.yaml``."""
    return list(yaml.safe_load(_VARIANTS.read_text())["variants"])


def variant_config(variant):
    """The ``variants.yaml`` entry of one variant, as a `dict`."""
    v = yaml.safe_load(_VARIANTS.read_text())["variants"]
    if variant not in v:
        raise KeyError(f"unknown ogk_covariance variant {variant!r}; defined: {sorted(v)}")
    return dict(v[variant])


def load(table, variant, build=catalog.CURRENT):
    """One table of a build, as a `pandas.DataFrame`."""
    if table not in TABLES:
        raise ValueError(f"table must be one of {TABLES}, got {table!r}")
    return catalog.load(PRODUCT, variant, build=build, file=f"{table}.parquet")


def matrix(variant, source, method, frame, kind="cov", estimator="ogk",
           build=catalog.CURRENT):
    """A repaired covariance (µm^2) or correlation (dimensionless) as a square array.

    Parameters
    ----------
    variant : `str`
    source : {'fam', 'cwfs'}
    method : `str`
        A method of the source product: ``ie`` or ``d2`` for fam; ``cf``, ``d2`` or
        ``d2_fam`` for cwfs.
    frame : {'OCS', 'CCS'}
    kind : {'cov', 'corr'}, optional
    estimator : {'ogk', 'higham'}, optional
    build : `str`, optional

    Returns
    -------
    labels : `list` [`tuple`]
        ``(k, j)`` for fam, ``(corner, j)`` for cwfs, in the source product's order.
    m : `numpy.ndarray`, shape (n, n)
        Positive definite.
    """
    c = load("covariance", variant, build)
    c = c[(c.source == source) & (c.method == method) & (c.frame == frame)
          & (c.estimator == estimator)]
    a = "k" if source == "fam" else "corner"
    labels = list(dict.fromkeys(zip(c[f"{a}_a"], c.j_a)))
    labels = [(int(x) if a == "k" else x, int(j)) for x, j in labels]
    idx = {kj: i for i, kj in enumerate(labels)}
    m = np.full((len(labels), len(labels)), np.nan)
    col = "cov_um2" if kind == "cov" else "corr"
    xa = c[f"{a}_a"].map(lambda v: int(v) if a == "k" else v)
    xb = c[f"{a}_b"].map(lambda v: int(v) if a == "k" else v)
    for pa, ja, pb, jb, v in zip(xa, c.j_a, xb, c.j_b, c[col]):
        i, k = idx[(pa, int(ja))], idx[(pb, int(jb))]
        m[i, k] = m[k, i] = v
    return labels, m
