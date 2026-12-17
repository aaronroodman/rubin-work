"""The ``visit_dof`` product: per science visit, the hexapod DOF needed beyond the LUT.

For each science visit with a complete corner-sensor deviation,
need = R(Dev) + Π(Trim + ΔLUT) (`rubinwork.visit_pairs.need_visits`), in one recovery
scheme per variant: R(Dev) the corner deviation recovered into DOF, Π the projection of the
Trim, with the LUT's difference from the nominal v23 LUT (value_added ``dlut``) added, into
the scheme's kept modes. The need is against the nominal LUT, so it compares across LUT
epochs. These are the per-visit values the ``visit_pairs_lut`` pairs difference.

Each visit also carries the thermal focus prediction (`rubinwork.thermal_focus.thermal_lut`)
projected the same way, ``thermal_dof{k}`` = Π(thermal DOF), which has the sign of the
need; ``thermal_ok`` is false where a thermal input is missing or the truss is above
`rubinwork.thermal_focus.lib.TRUSS_TEMP_MAX_C`. ``epoch`` is the pair studies' LUT epoch
(``old``, ``v23pre``, ``v23post``, or empty), and ``lut_offset_night`` marks the nights
with an offset LUT that the v23 pair sets drop.

Table ``visits``: one row per visit: ``visit_id``, ``day_obs``, ``seq_num``, ``band``,
``obs_start_mjd``, ``el_deg``, ``az_deg``, ``rot_deg``, ``epoch``, ``lut_offset_night``,
``thermal_ok``, ``truss_temp_c``, ``thermal_v1`` (dimensionless), and per DOF k
``dev_dof{k}``, ``trim_dof{k}``, ``need_dof{k}``, ``thermal_dof{k}`` [µm, deg], and
``resid_rms_um`` [µm of wavefront].
"""

from .reader import PRODUCT, TABLES, build_dir, load, load_table, variant_config, variants

__all__ = ["PRODUCT", "TABLES", "build_dir", "load", "load_table", "variant_config",
           "variants"]
