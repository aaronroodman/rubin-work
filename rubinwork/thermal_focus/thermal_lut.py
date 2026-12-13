"""The thermal focus look-up table (LUT): the focus DOF the telescope needs, from thermal telemetry.

The five-channel Huber fit of the ``thermal_focus/trim_calculator`` study, as a library: the
v-mode-1 amplitude predicted from the TMA truss temperature and the four M1M3 bulk thermal
gradients, and the degree-of-freedom (DOF) content of that v-mode. The coefficients are
``thermal_lut_coefficients.yaml`` here, a copy of the calculator's ``trim_coefficients.yaml``
(the standalone calculator keeps its own copy; a test checks the two are identical).

Sign. The prediction is used through v-mode 1 and its DOF content only:
``dof = v1 * v1_dof``, with ``v1_dof`` = M2 dz −463.9 µm, Cam dz −645.7 µm, M1M3 B3 and M2 B5
per unit v1 (50-DOF, 34-mode projection). `check_sign` confirms that this DOF vector maps back
to v1 = +1. The calculator's ``v1_dz = v1 / v1_per_um_dz`` is **not** used: with
``v1_per_um_dz > 0`` it is the negative of the M2 dz + Cam dz sum. The fit target was
``v1_trim − v1_measured`` (``rubinwork.thermal_focus.lib.MEASURED_SIGN = −1``), which carries
the reversed measured-term sign of ``smatrix/docs/smatrix_ofc_sign.md`` section 7. Between
nights the Trim term dominates, so the prediction has the sign of the DOF needed beyond the LUT.
"""
import pathlib

import numpy as np
import yaml

#: Coefficient file [the calculator's fit].
COEFFICIENT_PATH = pathlib.Path(__file__).resolve().parent / 'thermal_lut_coefficients.yaml'

#: value_added columns of the five features, in `ThermalLUT.FEATURES` order. The truss column
#: is computed by `rubinwork.products.value_added.join_consdb` (group ``thermal``).
VALUE_ADDED_COLUMNS = ('truss_temp_mean_c', 'm1m3_z_gradient_c_per_m', 'm1m3_y_gradient_c_per_m',
                       'm1m3_radial_gradient_c_per_m', 'm1m3_x_gradient_c_per_m')

#: 50-DOF index of each ``v1_dof`` entry.
DOF_INDEX = {'M2_dz': 0, 'Cam_dz': 5, 'B1_3': 12, 'B2_5': 34}


class ThermalLUT:
    """The fitted thermal focus prediction.

    Parameters
    ----------
    path : `str` or `pathlib.Path`, optional
        Coefficient file; default `COEFFICIENT_PATH`.
    """

    FEATURES = ('truss_temp_c', 'z_gradient_c_per_m', 'y_gradient_c_per_m',
                'radial_gradient_c_per_m', 'x_gradient_c_per_m')

    def __init__(self, path=COEFFICIENT_PATH):
        with open(path) as handle:
            c = yaml.safe_load(handle)
        self.path = pathlib.Path(path)
        self.intercept_um = float(c['intercept_um'])
        self.truss_um_per_c = float(c['truss_um_per_c'])
        self.gradient_um_per_c_per_m = {k: float(v) for k, v in c['gradient_um_per_c_per_m'].items()}
        self.v1_per_um_dz = float(c['v1_per_um_dz'])
        self.v1_dof = {name: float(e['um_per_unit']) for name, e in c['v1_dof'].items()}

    def v1(self, truss_temp_c, z_gradient_c_per_m, y_gradient_c_per_m, radial_gradient_c_per_m,
           x_gradient_c_per_m):
        """Predicted v-mode-1 amplitude [dimensionless]; NaN where any input is NaN.

        Parameters
        ----------
        truss_temp_c : `array_like`
            TMA truss temperature [deg C].
        z_gradient_c_per_m, y_gradient_c_per_m, radial_gradient_c_per_m, x_gradient_c_per_m : \
                `array_like`
            M1M3 bulk thermal gradients [deg C per m].
        """
        g = self.gradient_um_per_c_per_m
        lin = (self.intercept_um + self.truss_um_per_c * np.asarray(truss_temp_c, float)
               + g['z'] * np.asarray(z_gradient_c_per_m, float)
               + g['y'] * np.asarray(y_gradient_c_per_m, float)
               + g['radial'] * np.asarray(radial_gradient_c_per_m, float)
               + g['x'] * np.asarray(x_gradient_c_per_m, float))
        return lin * self.v1_per_um_dz

    def dofs(self, v1):
        """DOF content of a v-mode-1 amplitude, shape ``(n, 50)`` [µm; DOF outside `DOF_INDEX` 0]."""
        v1 = np.atleast_1d(np.asarray(v1, float))
        out = np.zeros((len(v1), 50))
        for name, k in DOF_INDEX.items():
            out[:, k] = v1 * self.v1_dof[name]
        return out

    def dofs_from_value_added(self, df):
        """Predicted DOF, shape ``(len(df), 50)`` [µm], from a value_added frame.

        `df` carries `VALUE_ADDED_COLUMNS`. Rows with any feature missing are NaN.
        """
        return self.dofs(self.v1(*(df[c].to_numpy(float) for c in VALUE_ADDED_COLUMNS)))


def check_sign(lut=None, tol=0.02):
    """Map `ThermalLUT.dofs` of v1 = 1 back to v-mode 1 (50/34) and check it is +1.

    Returns
    -------
    v1_back : `float`
        The recovered v-mode-1 amplitude [dimensionless].

    Raises
    ------
    AssertionError
        If it differs from +1 by more than `tol` (dimensionless).
    """
    from rubinwork import aos_state
    lut = lut or ThermalLUT()
    se = aos_state.make_state_estimator(dof_set='all_50', n_modes=34)
    v = aos_state.vmodes_from_dofs(lut.dofs([1.0]), se, n_modes=34)[0, 0]
    assert abs(v - 1.0) < tol, f'thermal LUT DOF content maps to v1 = {v:+.4f}, not +1'
    return float(v)
