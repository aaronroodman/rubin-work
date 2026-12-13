"""The ``bounce_aba`` product: the A–B–A optical-state change across a telescope bounce.

Per (night, leg) of a bounce (the BLOCK-T720 elevation sweep against 70 deg, or the
BLOCK-T724 rotator bounce against 0 deg), each B visit is differenced against the A
(reference) visits on either side of it, with A interpolated in time to the
B time; the leg's ΔDZ is the median over its B visits. ΔDZ is recovered into degrees of
freedom (DOF) and v-modes under the variant's scheme, and every quantity carries a
Monte Carlo (MC) error from a noise model fitted to the same visits. The method is
`rubinwork.bounce.aba`; it reproduces the ``aos/bounce`` notebooks
``bounce_aba_optical_state_v2``-``v5``.

This is a different method from ``bounce_tables``, which reduces the time-ordered B−A
pairs by their median, with median-absolute-deviation errors.

A variant is one (scheme, intrinsic) pair (``variants.yaml``):

- scheme ``22_12``: 22 DOF, 12 modes, linear truncated solve; v-modes of the
  ``standard_22`` StateEstimator;
- scheme ``rbr_50_50``: 50 DOF, 50 modes, Range-Bounded Recovery (RBR); v-modes of the
  ``all_50`` StateEstimator;
- scheme ``cam_5_5``: the 5 camera hexapod DOF, 5 modes, linear solve; for the rotator
  bounce;
- intrinsic ``batoid``: the ``fam_tables`` DZ fit, batoid intrinsic subtracted;
  intrinsic ``miw``: the DZ refit of a ``miw`` build;
- ``fitted_smatrix``: the sensitivity matrix, a ``fitted_smatrix`` build; an MIW
  variant takes its MIW's. Without one, the ts_config_mttcs matrix.
- ``source: cwfs_tables`` (default ``fam_tables``): the same visits and legs, but each
  FAM triplet is measured by its in-focus member's corner wavefront (the ``cwfs_tables``
  variant named by ``cwfs_variant``), recovered by the linear corner recovery of
  `rubinwork.bounce.aba.CornerRecovery` (22/12 or cam_5_5, on the ``fitted_smatrix``),
  which the science-visit pairs also use. ``aba_dz`` then holds the corner Zernikes:
  ``k`` is the corner (1-4: R00, R04, R40, R44) and ``j`` the Noll index. The noise model
  has white noise only; there is no red-noise term.

A build writes four tables:

``aba_legs.parquet``
    one row per (night, leg): ``b_elev_deg`` (nominal B elevation, deg) or, for a
    rotator bounce, ``b_rot_deg`` (nominal B camera rotator angle, deg), visit counts
    ``n_A``, ``n_B``, ``n_aba``, the ΔDZ power (µm², sum over terms), the fraction of it
    the fit leaves (dimensionless, power) and the residual chi2 with its dof.
``aba_dz.parquet``
    one row per (night, leg, k, j): ``delta``, ``fit`` and ``resid`` (= delta − fit),
    each with ``*_err``, in µm of wavefront.
``aba_state.parquet``
    one row per (night, leg, kind, index), ``kind`` = ``dof`` or ``vmode``: ``name``,
    ``unit`` (``um``, ``deg`` for hexapod rotations, ``dimensionless`` for v-modes),
    ``delta``, ``err``. DOF ``index`` is the position in the 50-DOF list; v-mode
    ``index`` is 1-based.
``aba_noise.parquet``
    the noise model: per (k, j) the white per-visit sigma (µm). The red-noise fit of
    DZ(1,4) and the Ledoit–Wolf shrinkage are in the manifest under
    ``config.noise_model``.

Read a build with `load`::

    from rubinwork.products.bounce_aba import load
    legs, dz, state, noise = load("d13-batoid-22_12")

Build one, from the repository root (about a minute; RSP stack needed for ts_ofc)::

    python -m rubinwork.products.bounce_aba.builders.build --variant d13-batoid-22_12
"""

from .reader import (PRODUCT, TABLE_KEYS, TABLES, build_dir, fits_input, fitted_smatrix,
                     load, load_table, mi_keys, variant_config, variants)

__all__ = ["PRODUCT", "TABLE_KEYS", "TABLES", "build_dir", "fits_input", "fitted_smatrix",
           "load", "load_table", "mi_keys", "variant_config", "variants"]
