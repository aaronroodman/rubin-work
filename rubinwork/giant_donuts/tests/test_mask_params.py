"""The v1000 ``maskParams`` file `fit_giant_donut` uses by default."""
import numpy as np
import yaml

from rubinwork.giant_donuts import MASK_PARAMS_V1000


def test_the_v1000_mask_params_file_is_beside_the_package():
    mask = yaml.safe_load(MASK_PARAMS_V1000.read_text())['maskParams']
    # The traced M1 edges on axis, in m: pupil_override sets the danish pupil from them.
    outer_m = np.polyval(mask['M1Baffle1']['outer']['radius'], 0.0)
    inner_m = np.polyval(mask['M1']['inner']['radius'], 0.0)
    assert 4.1 < outer_m < 4.2
    assert 2.5 < inner_m < 2.7
