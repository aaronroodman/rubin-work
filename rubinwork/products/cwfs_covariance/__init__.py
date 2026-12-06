"""The ``cwfs_covariance`` product: per-triplet noise-plus-jitter covariance of the corner
wavefront sensor (CWFS) Zernikes.

The variable is the in-focus CWFS Zernike of each corner of the focal plane (R00, R04,
R40, R44), Noll j, after combining intra and extra focal: one sensor for paired data,
the mean of SW0 (extra) and SW1 (intra) for unpaired. Read from one
``wfs_corner_compare`` build, which also holds the full-array-mode (FAM) wavefront
interpolated in azimuth to each corner. Three estimates, each a covariance over
(corner, j):

- **cf**: CWFS minus the interpolated FAM, each (corner, j) median removed. This is
  the CWFS and FAM-interpolation noise together, plus the jitter between the in-focus
  exposure and the FAM pair.
- **d2**: second differences of the CWFS over trios of consecutive triplets in one Trim
  block, Cov(x[i+1] - 2 x[i] + x[i-1]) / 6, with the ``fam_covariance`` cuts.
- **d2_fam**: the same d2 of the interpolated FAM. If the noise is white,
  Var(cf) = Var(d2) + Var(d2_fam).

All robust (`rubinwork.common.covariance.robust_cov`). Zernikes in µm of wavefront,
in OCS and in CCS (rotated by the rotator angle). Files of a build:

``corner_zk.parquet``
    one row per (triplet, frame, corner, j): ``cwfs_um``, ``fam_um``; ``order``, the
    triplet's position in time; ``trio_mid``, true for the middle triplet of a d2 trio.
``terms.parquet``
    one row per (method, frame, corner, j): ``offset_um`` (the median removed; cf
    only), ``sigma_um`` (square root of the covariance diagonal), ``n``.
``covariance.parquet``
    one row per (method, frame, term pair): ``cov_um2`` and ``corr`` (dimensionless).

Read through `load`, `matrix` and `samples`; build with
``python -m rubinwork.products.cwfs_covariance.builders.build_cwfs_covariance``.
"""

import pathlib

import numpy as np
import yaml

from .. import catalog

PRODUCT = "cwfs_covariance"
TABLES = ("corner_zk", "terms", "covariance")
METHODS = ("cf", "d2", "d2_fam")
CORNERS = ("R00", "R04", "R40", "R44")
_VARIANTS = pathlib.Path(__file__).with_name("variants.yaml")

__all__ = ["CORNERS", "METHODS", "PRODUCT", "TABLES", "load", "matrix", "samples",
           "variant_config", "variants"]


def variants():
    """Variant names defined in ``variants.yaml``."""
    return list(yaml.safe_load(_VARIANTS.read_text())["variants"])


def variant_config(variant):
    """The ``variants.yaml`` entry of one variant, as a `dict`."""
    v = yaml.safe_load(_VARIANTS.read_text())["variants"]
    if variant not in v:
        raise KeyError(f"unknown cwfs_covariance variant {variant!r}; defined: {sorted(v)}")
    return dict(v[variant])


def load(table, variant, build=catalog.CURRENT):
    """One table of a build, as a `pandas.DataFrame`."""
    if table not in TABLES:
        raise ValueError(f"table must be one of {TABLES}, got {table!r}")
    return catalog.load(PRODUCT, variant, build=build, file=f"{table}.parquet")


def matrix(variant, method, frame, kind="cov", build=catalog.CURRENT):
    """The covariance (µm^2) or correlation (dimensionless) as a square array.

    Parameters
    ----------
    variant : `str`
        Variant name.
    method : {'cf', 'd2', 'd2_fam'}
        CWFS minus FAM, CWFS second differences, or FAM second differences.
    frame : {'OCS', 'CCS'}
        Frame of the Zernikes.
    kind : {'cov', 'corr'}, optional
        Covariance in µm^2 of wavefront (default) or correlation.
    build : `str`, optional
        Build name; ``current`` by default.

    Returns
    -------
    labels : `list` [`tuple`]
        ``(corner, j)`` of each row and column, corner then j ascending.
    m : `numpy.ndarray`, shape (n, n)
    """
    c = load("covariance", variant, build)
    c = c[(c.method == method) & (c.frame == frame)]
    labels = sorted({(a, int(j)) for a, j in zip(c.corner_a, c.j_a)})
    idx = {q: i for i, q in enumerate(labels)}
    m = np.full((len(labels), len(labels)), np.nan)
    col = "cov_um2" if kind == "cov" else "corr"
    for ca, ja, cb, jb, v in zip(c.corner_a, c.j_a, c.corner_b, c.j_b, c[col]):
        m[idx[(ca, ja)], idx[(cb, jb)]] = m[idx[(cb, jb)], idx[(ca, ja)]] = v
    return labels, m


def samples(variant, method, frame, build=catalog.CURRENT):
    """The samples each covariance is the robust covariance of, before scaling.

    Parameters
    ----------
    variant : `str`
        Variant name.
    method : {'cf', 'd2', 'd2_fam'}
        CWFS minus FAM (median removed), or the second differences of the CWFS or FAM
        (median removed, not divided by sqrt(6)).
    frame : {'OCS', 'CCS'}
        Frame of the Zernikes.
    build : `str`, optional
        Build name; ``current`` by default.

    Returns
    -------
    labels : `list` [`tuple`]
        ``(corner, j)`` of each column, corner then j.
    x : `numpy.ndarray`, shape (n, n_labels)
        µm of wavefront; one row per triplet (cf) or per trio (d2, d2_fam).
    """
    z = load("corner_zk", variant, build)
    z = z[z.frame == frame]
    col = "fam_um" if method == "d2_fam" else "cwfs_um"
    w = z.pivot_table(index="order", columns=["corner", "j"], values=col).sort_index()
    labels = [(a, int(j)) for a, j in w.columns]
    if method == "cf":
        f = z.pivot_table(index="order", columns=["corner", "j"], values="fam_um").sort_index()
        x = w.to_numpy() - f[w.columns].to_numpy()
    else:
        mid = z.groupby("order").trio_mid.first().sort_index().to_numpy()
        i = np.flatnonzero(mid)
        a = w.to_numpy()
        x = a[i + 1] - 2 * a[i] + a[i - 1]
    return labels, x - np.median(x, axis=0)
