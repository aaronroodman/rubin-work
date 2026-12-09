"""The ``fam_state`` product: the optical state of every FAM triplet, with its posterior.

For each Full Array Mode (FAM) triplet of a fam_tables build, the 50 degrees of freedom
(DoF) recovered by maximum a posteriori (MAP) recovery from the triplet's double-Zernike
(DZ) fit against one measured intrinsic wavefront (MIW) build: a fit weighted by the
``ogk_covariance`` DZ noise covariance N, scaled per night, with a zero-mean Gaussian
prior of width ``prior_c`` x each DoF's range. Every program is included; the FAM quality
flag travels with each row. Method: ``aos/map_state_recovery/method.md``.

The DZ fits are the MIW build's own refit of every triplet (``fits.parquet``,
``z1toz6`` terms, k = 1-6), in the FAM tables' frame (OCS). The noise scale s^2 of a
night comes from its consecutive triplet pairs with the same Trim and pointing (elevation,
azimuth and rotator within ``max_move_deg``); a night with fewer than
``min_pairs`` takes the median over nights. The v-modes are the fitted S-matrix's 50
v-modes, DoF scaled by the normalization weights.

Files of a build:

``states.parquet``
    one row per FAM triplet: ``day_obs``, ``seq_num``, ``science_program``,
    ``visit_quality_pass``, ``mjd``, ``rotator_angle`` (deg), ``alt`` and ``az`` (rad);
    ``dof_<name>`` and ``dof_err_<name>`` (posterior mean and sigma, µm or deg per
    DoF); ``vmode_v<i>`` and ``vmode_err_v<i>`` (dimensionless); ``resid_z<j>_c<k>`` (the
    DZ residual w - S d, µm); ``noise_scale`` (s^2), ``noise_scale_pairs`` (pairs it came
    from, 0 for the fallback), ``n_terms``, ``chi2`` (r^T N^-1 r with the unscaled N),
    ``chi2_over_expected`` (chi2 / s^2 over n_terms - n_eff), ``n_eff`` (modes the
    data set) and ``posterior_id``. Triplets with no finite DZ term have NaN states and
    ``posterior_id`` -1.
``posterior.npz``
    ``cov_dof`` (n_post, 50, 50; DoF units squared), ``cov_vmode`` (n_post, 50, 50;
    dimensionless), ``resolution`` (n_post, 50, 50; E[d] = R d_true, dimensionless),
    ``dof_labels``, ``vmode_labels``. Row ``posterior_id`` of each array belongs to a
    triplet: the posterior depends only on the night's s^2 and on which DZ terms are
    finite, so each distinct one is stored once.

Read through `load` and `posterior`; build with
``python -m rubinwork.products.fam_state.builders.build_fam_state``.
"""

import pathlib

import numpy as np
import yaml

from .. import catalog

PRODUCT = "fam_state"
FILES = ("states.parquet", "posterior.npz")
_VARIANTS = pathlib.Path(__file__).with_name("variants.yaml")

__all__ = ["FILES", "PRODUCT", "load", "posterior", "variant_config", "variants"]


def variants():
    """Variant names defined in ``variants.yaml``."""
    return list(yaml.safe_load(_VARIANTS.read_text())["variants"])


def variant_config(variant):
    """The ``variants.yaml`` entry of one variant, as a `dict`."""
    v = yaml.safe_load(_VARIANTS.read_text())["variants"]
    if variant not in v:
        raise KeyError(f"unknown fam_state variant {variant!r}; defined: {sorted(v)}")
    return dict(v[variant])


def load(variant, build=catalog.CURRENT):
    """``states.parquet`` of a build, as a `pandas.DataFrame`."""
    return catalog.load(PRODUCT, variant, build=build, file="states.parquet")


def posterior(variant, build=catalog.CURRENT):
    """The posterior arrays of a build.

    Returns
    -------
    post : `dict`
        ``cov_dof``, ``cov_vmode``, ``resolution`` (each ``(n_post, 50, 50)``, indexed
        by a triplet's ``posterior_id``), ``dof_labels`` and ``vmode_labels``.
    """
    with np.load(catalog.path(PRODUCT, variant, build) / "posterior.npz") as z:
        return {k: z[k] for k in z.files}
