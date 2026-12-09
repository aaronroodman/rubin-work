import numpy as np
import pytest

from rubinwork import map_state as ms
from rubinwork.products import fam_state as fs
from rubinwork.products.fam_state.builders.build_fam_state import dedupe, night_scales


def test_variants():
    assert fs.variants() == ["d14s-map_c05"]
    cfg = fs.variant_config("d14s-map_c05")
    assert cfg["miw"].startswith("d14s-A_50_50_i_map_c05") and cfg["prior_c"] == 0.5


def test_same_state_pairs_need_same_night_gap_and_trim():
    day = np.array([1, 1, 1, 1, 2])
    mjd = np.array([0.0, 2.0, 4.0, 20.0, 1.0]) / 1440.0
    trim = np.zeros((5, 3))
    trim[2, 1] = 0.5
    a, b = ms.same_state_pairs(day, mjd, trim, max_gap_min=6.0)
    assert list(zip(a, b)) == [(0, 1)]


def test_night_scales_recover_scale_and_fall_back():
    rng = np.random.default_rng(1)
    N = np.diag(np.linspace(0.5, 2.0, 6))
    n = 400
    day = np.r_[np.full(n, 1), np.full(3, 2)]
    mjd = np.arange(n + 3) / 1440.0
    W = rng.normal(size=(n + 3, 6)) * np.sqrt(np.diag(N)) * np.sqrt(3.0) + 5.0
    s2, npair = night_scales(W, day, mjd, np.zeros((n + 3, 2)), N, 6.0, 5)
    assert s2[0] == pytest.approx(3.0, rel=0.15)
    assert npair[-1] == 0 and s2[-1] == s2[0]


def test_group_values_and_dedupe():
    assert np.all(ms.group_values(0.5) == 0.5)
    with pytest.raises(KeyError):
        ms.group_values({"M2_dz": 1.0})
    ids, (x,) = dedupe(["a", "b", "a", None], np.arange(4.0))
    assert list(ids) == [0, 1, 0, -1] and list(x) == [0.0, 1.0]
