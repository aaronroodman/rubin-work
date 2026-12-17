"""The ``pointing_model_delta`` product: TPOINT term changes that absorb a LUT pointing change.

Reads one ``lut_astrometry`` build: the pointing change of a hexapod ΔLUT on an (El, RotAng)
grid, as the collOffset (ca, ce) [arcsec] that would correct it. MTAOS corrects only the
Trim, so after the LUT change the TPOINT model must supply that offset. Measured on sky,
collOffset ca acts as +CA and ce as +IE; the other terms follow from their TPOINT formulas
(ΔS = ΔA cos E):

    ca = ΔCA + ΔIA cos E + ΔNPAE sin E,      ce = ΔIE − ΔTF cos E.

The term changes are a weighted least-squares fit of the grid (science visits per cell, or
uniform). The ΔLUT is rotator-dependent and these terms are not, so table ``residual``
keeps what is left.

Tables:

- ``terms``: ``term``, ``current``, ``delta``, ``new`` [arcsec]; terms not fit have delta 0.
- ``residual``: per (``el``, ``rot``) [deg]: ``weight``, ``ca``, ``ce``, ``ca_fit``,
  ``ce_fit``, ``ca_resid``, ``ce_resid`` [arcsec].

File ``pointing_model.mod``: the new model in the format of ts_pointing_common
``src/data/mt.mod``, for ``MTPtg.cmd_pointLoadModel``.
"""

from .reader import PRODUCT, TABLES, build_dir, load, load_table, variant_config, variants

__all__ = ["PRODUCT", "TABLES", "build_dir", "load", "load_table", "variant_config",
           "variants"]
