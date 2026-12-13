"""The library copy of the thermal LUT coefficients matches the standalone calculator's."""
import pathlib

from rubinwork.common.utils import repo_root
from rubinwork.thermal_focus import thermal_lut


def test_coefficients_match_calculator():
    calc = pathlib.Path(repo_root()) / 'thermal_focus/trim_calculator/code/trim_coefficients.yaml'
    assert thermal_lut.COEFFICIENT_PATH.read_text() == calc.read_text()


def test_prediction_is_linear_in_v1():
    lut = thermal_lut.ThermalLUT()
    d = lut.dofs([2.0])[0]
    assert abs(d[5] - 2.0 * lut.v1_dof['Cam_dz']) < 1e-9
