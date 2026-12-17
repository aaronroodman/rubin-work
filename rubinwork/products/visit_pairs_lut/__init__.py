"""The ``visit_pairs_lut`` product: a change to the hexapod look-up table (LUT) from
science-visit pairs.

Science visits close in time where only the elevation or the camera rotator angle changes
are paired (`rubinwork.visit_pairs.need_pairs`). Each visit's DOF needed beyond the LUT is
need = R(Dev) + Π(Trim + ΔLUT), so a pair measures need(e₂, t₂) − need(e₁, t₁). The
change ΔLUT is fit in the hexapod CSC's own polynomial basis (`rubinwork.common.hexapod_lut`:
c_ij e^i t^j, elevation e and camera rotator angle t in deg), so that a new LUT is the
current coefficients plus the fitted ones:

- Camera hexapod: the 2D elevation × rotation terms of each axis of the base LUT, fit to
  the elevation and rotator pairs together;
- M2 hexapod: elevation powers only, fit to the elevation pairs, since the camera
  rotator does not move M2.

Each pair set has its own recovery scheme (``elevation_scheme``, ``rotator_scheme``): by
default the elevation pairs in 22 DOF / 12 modes and the rotator pairs in the Camera
hexapod 5 DOF / 5 modes. Axes listed in ``camera_elevation_only_axes`` (Cam z) get no
rotation terms. The fit is Huber with night-clustered sandwich errors. Pairs measure
differences, so the constant is set to make the change zero at ``anchor`` (70 deg
elevation, 0 deg rotator). Axes are the CSC's (x, y, z in µm; u, v in deg), with
the DOF sign of the Trim (value_added ``lut_dof``).

``fit_space`` picks how the change is fit: ``dof`` (default), each axis to its DOF
change in every pair; ``wavefront``, both hexapods in one fit to the wavefront of the kept
modes; ``two_step``, the Camera to Camera 5/5, then M2 to what the Camera cannot make;
``cells``, a Huber slope per cell of mean elevation × mean rotator angle (dDOF/dEl from
the elevation pairs, dDOF/dRotAng from the rotator pairs, binning in ``cells``), then per
axis the polynomial's derivatives fit to the cell slopes, weights 1/(σ² + floor²), one
floor per slope kind set for chi2/dof = 1. In ``cells`` every pair passing the rotator cut
is a rotator pair, those also passing the elevation cut included. With ``m2_to_camera``,
M2 is fit first and, per elevation pair, the Camera 5/5 recovery of the corner wavefront
M2 makes beyond its ΔLUT is added to the Camera change before the Camera cells are fit
(pairs columns ``d_m2_to_cam_dof5``-``9``; the Camera cells before it are kept as kind
``elevation_before_m2_to_camera``).

Tables: ``pairs`` (the pair set with need at both ends), ``delta_coeffs`` (one row per
hexapod, axis and (i, j) term, in polyval2d units), ``delta_cov``, ``fit_summary`` and,
for ``cells``, ``cells`` (one row per cell and DOF: mean El and RotAng, slope, error).
For ``cells``, ``cells.fill`` fills sparse cells before the fit
(`rubinwork.visit_pairs.copy_wide_cells`, `rubinwork.visit_pairs.fill_cells`): wide cells
spread over narrower ones (``copy_wide``), and cells with fewer than ``min_pairs`` pairs, or
none, replaced by a linear extrapolation of the two nearest full cells; table ``cells``
column ``source`` says which (``measured``, ``copied``, ``extrapolated``).

The build also holds ``lut_candidate.yaml``, the base LUT's elevation_rotation_coeffs
with the change added, and ``MTHexapod_v7_init.yaml`` (``MTHexapod_v7_init_LUT<label>.yaml``
with a ``lut_label``), the hexapod CSC configuration of
ts_config_mttcs at the base tag with those coefficients in place, every other line as
there.
With a ``lut_label`` the build also writes ``laser_rotation_elevation_plus_visit_pairs_<label>.yaml``, a
start-up override with only the two coefficient blocks, in the form of ts_config_mttcs
``MTHexapod/v7/laser_rotation_elevation_v23.yaml``; the full ``_init`` file is not safe as an
override, since its ``host: localhost`` would replace the site file's controller hosts.
``delta_lut.yaml`` is the change alone, with its errors, in the same per-axis layout.
``m2_fixed: true`` keeps the M2 LUT as it is (ΔLUT zero) and fits the Camera only.
"""

from .reader import PRODUCT, TABLES, build_dir, load, load_table, variant_config, variants

__all__ = ["PRODUCT", "TABLES", "build_dir", "load", "load_table", "variant_config",
           "variants"]
