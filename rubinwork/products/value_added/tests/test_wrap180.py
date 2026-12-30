"""`reader.wrap180` maps angles onto (-180, 180] deg."""
import numpy as np

from rubinwork.products.value_added import reader


def test_wrap180_half_open_interval():
    x = np.array([180.0, -180.0, 0.0, 190.0, -190.0, 540.0, 359.5, np.nan])
    want = np.array([180.0, 180.0, 0.0, -170.0, 170.0, 180.0, -0.5, np.nan])
    np.testing.assert_allclose(reader.wrap180(x), want)
