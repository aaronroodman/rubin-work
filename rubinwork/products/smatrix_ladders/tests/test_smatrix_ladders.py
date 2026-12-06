import numpy as np
import pandas as pd

from rubinwork.products import smatrix_ladders as sl
from rubinwork.products.smatrix_ladders.builders import find_ladders as fl
from rubinwork.products.smatrix_ladders.builders.build_smatrix_ladders import line_fits


def test_variants():
    assert sl.variants() == ["d14s", "d13"]
    assert sl.variant_config("d14s")["k_max"] == 6


def test_line_fits_recovers_slope_and_error():
    rng = np.random.default_rng(1)
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    sigma = np.array([0.1, 0.5])
    Y = 3.0 + np.outer(x, [0.7, -2.0]) + rng.normal(0, sigma, (20000, 5, 2))
    s = np.array([line_fits(x, y, sigma)["slope"] for y in Y[:2000]])
    assert np.allclose(s.mean(0), [0.7, -2.0], atol=0.01)
    f = line_fits(x, Y[0], sigma)
    assert np.allclose(s.std(0), f["slope_err"], rtol=0.05)
    assert np.allclose(f["slope_err"], sigma / np.sqrt(10.0))


def _triplets(reason, dof, values):
    rows = []
    for i, v in enumerate(values):
        r = {f"dof{n}": 0.0 for n in range(50)}
        r.update({f"lut_dof{n}": 0.0 for n in range(10)})
        r[f"dof{dof}"] = v
        r.update(triplet=f"L#{i + 1}", ladder="L", reason=reason, block="BLOCK-T377",
                 day_obs=20250421, intra_seq=10 + 3 * i, extra_seq=11 + 3 * i,
                 acq_seq=12 + 3 * i)
        rows.append(r)
    return pd.DataFrame(rows)


def test_identify_ladders_dof_and_x():
    lad, tri = fl.identify_ladders(_triplets("sensitivity_m2_b3", 32, [-0.5, -0.25, 0, 0.25, 0.5]))
    assert lad.dof.iloc[0] == 32 and lad.dof_reason.iloc[0] == -1
    assert np.allclose(lad.step.iloc[0], 0.25) and lad.uniform_step.iloc[0]
    assert np.allclose(tri.x, [-0.5, -0.25, 0, 0.25, 0.5])
    assert lad.ladder_id.iloc[0] == "20250421_10"


def test_identify_ladders_cam_dz_uses_dof5():
    lad, tri = fl.identify_ladders(
        _triplets("sensitivity_cam_dz", 5, [-5167.7, -5130.2, -5092.7, -5055.2, -5017.7]))
    assert lad.dof.iloc[0] == 5 and lad.dof_reason.iloc[0] == 5
    assert np.allclose(lad.step.iloc[0], 37.5)
