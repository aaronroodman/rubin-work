"""`rubinwork.miw_corner.MiwCornerLookup` reads the MIW where the corner sensors are."""
import numpy as np
import pytest
from scipy.spatial import Delaunay

pytest.importorskip("lsst.ts.intrinsic.wavefront.intrinsic_split")
from rubinwork import miw_corner  # noqa: E402

POINTS = np.array([[-1.19, -1.19], [-1.19, 1.19], [1.19, -1.19], [1.19, 1.19]])


def lookup(o_of_xy, c_of_xy, n_spin=0):
    """A lookup on a synthetic one-term polar decomposition, O and C given as f(x, y)."""
    r = np.linspace(0.06, 1.75, 80)
    a = np.radians(np.arange(0.0, 360.0, 2.0))
    X, Y = r[:, None] * np.cos(a), r[:, None] * np.sin(a)
    lk = object.__new__(miw_corner.MiwCornerLookup)
    lk.dec = dict(noll=[4], O_pol=o_of_xy(X, Y)[None].astype(complex),
                  C_pol=c_of_xy(X, Y)[None].astype(complex), n_spin=np.array([n_spin]),
                  s=np.array([1]), part=np.array([0]), A=a, X=X, Y=Y)
    lk.noll, lk.points, lk.round_deg = [4], POINTS, 3
    lk._tri = Delaunay(np.column_stack([X.ravel(), Y.ravel()]))
    lk.z4_height_um, lk._cache = None, {}
    return lk


@pytest.mark.parametrize("theta", [-60.0, 0.0, 35.0])
def test_telescope_fixed_part_is_read_where_the_corner_is(theta):
    lk = lookup(lambda x, y: x, lambda x, y: 0 * x)
    t = np.radians(theta)
    x_ocs = POINTS[:, 0] * np.cos(t) - POINTS[:, 1] * np.sin(t)
    np.testing.assert_allclose(lk.field_at(theta)[:, 0], x_ocs, atol=2e-3)


# reconstruct_at rolls C by a whole number of azimuth steps (2 deg here), so test on the grid.
@pytest.mark.parametrize("theta", [-60.0, 0.0, 34.0])
def test_camera_fixed_spin0_part_does_not_change_at_a_camera_fixed_sensor(theta):
    lk = lookup(lambda x, y: 0 * x, lambda x, y: y)
    np.testing.assert_allclose(lk.field_at(theta)[:, 0], POINTS[:, 1], atol=2e-3)
