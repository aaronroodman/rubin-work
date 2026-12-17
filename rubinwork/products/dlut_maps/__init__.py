"""The ``dlut_maps`` product: the ΔLUT as a map of median per-visit need in (El, RotAng) bins.

Reads one ``visit_dof`` build, keeps one LUT epoch (less the LUT-offset nights where the
variant says so), and bins the visits by elevation (El) and camera rotator angle (RotAng).
Per bin and DOF: the median need, and the ΔLUT, that median less the median of the anchor
bin (the bin centred on 70 deg El, 0 deg RotAng), so the map is zero there like the
``visit_pairs_lut`` ΔLUT. For the DOF in ``thermal_dofs`` (M2 dz, Cam dz) the need is first
corrected by the thermal focus prediction (``need − thermal``), on the visits with
``thermal_ok`` only. Errors are from resampling nights with replacement (``n_boot``
resamples), the anchor resampled with each bin.

Table ``maps``: one row per (DOF, bin) with at least ``min_visits`` visits: ``dof``,
``el_lo``, ``el_hi``, ``rot_lo``, ``rot_hi`` [deg], ``n``, ``n_nights``, ``el_mean``,
``rot_mean`` [deg], ``median``, ``median_err``, ``dlut``, ``dlut_err`` [µm, deg],
``thermal_corrected``, and for those DOF ``median_uncorrected`` and ``thermal_median``
(the same visits without the correction, and the correction's median).
"""

from .reader import PRODUCT, TABLES, build_dir, load, load_table, variant_config, variants

__all__ = ["PRODUCT", "TABLES", "build_dir", "load", "load_table", "variant_config",
           "variants"]
