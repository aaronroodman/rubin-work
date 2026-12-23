"""Tests of ``cwfs_visit_blur`` on a small hand-made ``ccd_visits`` table."""
import numpy as np
import pandas as pd
import pytest

from rubinwork.products.cwfs_visit_blur import reader
from rubinwork.products.cwfs_visit_blur.builders.build import DESCRIPTIONS, visit_table


def _ccd(rows):
    """``ccd_visits`` rows from (visit, raft, wfs_offset, n_quality, blur_median)."""
    out = []
    for visit, raft, offset, n_quality, blur in rows:
        out.append(dict(visit=visit, day_obs=20260101, seq_num=visit, band="r",
                        mjd=61000.0 + visit, alt=60.0, az=180.0, science_program="BLOCK-1",
                        observation_reason="science", raft=raft, wfs_offset=offset,
                        n_quality=n_quality, blur_median=blur,
                        **{f"zk_OCS_median_z{j}": 0.1 * j for j in (4, 11, 22)},
                        **{f"zk_intrinsic_OCS_median_z{j}": 0.0 for j in (4, 11, 22)}))
    return pd.DataFrame(out)


def test_paired_difference_uses_rafts_with_enough_donuts_on_both_ccds():
    ccd = _ccd([(1, "R00", -1, 5, 1.2), (1, "R00", 0, 5, 1.0),
                (1, "R04", -1, 5, 1.6), (1, "R04", 0, 5, 1.0),
                (1, "R40", -1, 2, 9.0), (1, "R40", 0, 5, 1.0)])
    v = visit_table(ccd, min_donuts=3).set_index("visit")
    assert v.loc[1, "n_rafts"] == 2
    assert v.loc[1, "blur_diff"] == pytest.approx(0.4)    # median of 0.2 and 0.6 arcsec
    assert v.loc[1, "blur_mean"] == pytest.approx(1.2)    # median of 1.1 and 1.3 arcsec
    # The side medians take every CCD with a blur, whatever its donut count.
    assert v.loc[1, "blur_intra"] == pytest.approx(1.6)
    assert v.loc[1, "blur_extra"] == pytest.approx(1.0)
    assert v.loc[1, "z11_mean"] == pytest.approx(1.1)


def test_a_visit_with_no_qualifying_raft_is_kept_with_nulls():
    ccd = _ccd([(2, "R00", -1, 1, 1.2), (2, "R00", 0, 1, 1.0),
                (3, "R00", -1, 5, np.nan), (3, "R00", 0, 5, np.nan)])
    v = visit_table(ccd, min_donuts=3).set_index("visit")
    assert list(v.index) == [2, 3]
    assert (v["n_rafts"] == 0).all()
    assert v["blur_diff"].isna().all()
    assert v.loc[2, "blur_intra"] == pytest.approx(1.2)
    assert np.isnan(v.loc[3, "blur_intra"])


def test_every_column_is_described():
    ccd = _ccd([(1, "R00", -1, 5, 1.2), (1, "R00", 0, 5, 1.0)])
    assert set(visit_table(ccd, 3).columns) == set(DESCRIPTIONS)


def test_variant_pins_a_cwfs_science_build():
    for variant in reader.variants():
        cfg = reader.variant_config(variant)
        assert "@" in cfg["cwfs_science"]
        assert int(cfg["min_donuts"]) >= 1
