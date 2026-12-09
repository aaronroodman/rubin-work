"""The pair helpers, now `rubinwork.visit_pairs`; kept for the elevation_pairs notebooks.

`find_pairs` here keeps the notebooks' positional signature.
"""
from rubinwork.visit_pairs import *  # noqa: F401,F403
from rubinwork.visit_pairs import RAFTS  # noqa: F401
from rubinwork.visit_pairs import find_pairs as _find_pairs


def find_pairs(sci, min_del, max_daz, max_drot, max_dt_min, consecutive_only):
    """`rubinwork.visit_pairs.find_pairs` with |dEl| >= min_del and |dRot| < max_drot [deg]."""
    return _find_pairs(sci, max_dt_min, d_el=(min_del, float('inf')), d_rot=(0.0, max_drot),
                       max_daz=max_daz, consecutive_only=consecutive_only)
