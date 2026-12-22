import numpy as np
import pandas as pd

from rubinwork.common import frames
from rubinwork.common.covariance import trio_index
from rubinwork.products import cwfs_covariance as cc
from rubinwork.products.cwfs_covariance.builders.build_cwfs_covariance import (
    corner_values, to_ccs)


def test_variants():
    assert cc.variants() == ["d14s-T614", "d12-T614", "d13-T614", "d13ai-T614"]
    assert cc.variant_config("d13ai-T614")["corner_variant"] == "d13-ai_donut_t614"
    assert cc.variant_config("d14s-T614")["corner_variant"] == "d14s-fam_infocus"


def test_corner_values_averages_sw0_sw1_and_drops_incomplete():
    rows = []
    for seq, sensors in ((10, ("R00_SW0", "R00_SW1")), (11, ("R00_SW0",))):
        for s, v in zip(sensors, (1.0, 3.0)):
            for j in (4, 5):
                rows.append(dict(day_obs=1, seq_num=seq, corner=s, j=j, cwfs_median=v * j,
                                 fam_interp=v, rotator_angle=5.0))
    trip, labels, cw, fm = corner_values(pd.DataFrame(rows))
    assert list(trip.seq_num) == [10]
    assert labels == [("R00", 4), ("R00", 5)]
    assert np.allclose(cw, [[8.0, 10.0]]) and np.allclose(fm, [[2.0, 2.0]])


def test_to_ccs_matches_frames():
    labels = [("R00", 4), ("R00", 5), ("R00", 6), ("R04", 5), ("R04", 6)]
    x = np.array([[0.1, 0.3, -0.2, 0.5, 0.4]])
    out = to_ccs(x, labels, np.array([30.0]))
    z = np.zeros(7)
    z[4:7] = x[0, :3]
    assert np.allclose(out[0, :3], frames.ocs_to_ccs_zk(z, 30.0)[4:7])
    assert np.isclose(np.hypot(*out[0, 3:]), np.hypot(0.5, 0.4))


def test_trio_index_cuts():
    day = np.array([1, 1, 1, 1, 2])
    mjd = np.array([0, 2, 4, 9, 10]) / 1440
    trim = np.zeros((5, 2))
    assert list(trio_index(day, mjd, trim, 6.0)) == [1]
    trim[1, 0] = 1
    assert list(trio_index(day, mjd, trim, 6.0)) == []
