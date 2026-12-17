"""The ``lut_astrometry`` product: the image displacement of a hexapod LUT change, by batoid.

The ΔLUT (new LUT less the base LUT, ``elevation_rotation_coeffs`` only) is evaluated on an
(El, RotAng) grid and converted to the hardware DOF (M2 then Camera dz, dx, dy, Rx, Ry; µm
and deg). Each ΔDOF is traced through batoid at rotator angle 0 (OCS), with the hardware to
batoid convention of the stored S-matrix: batoid DOF = −F·d, F = −1 on dy and Ry
(`rubinwork.smatrix.compute_smatrix.OFC_Y_SIGN_FLIP`). Image positions are ray-bundle
centroids on the detector, in its own frame, which moves with the camera.

With that convention the image displacement per DOF equals the deployed MTAOS
``pointing_correction_matrix`` (table ``sensitivity``), whose signs were set on sky; so
(ca, ce) = plate scale × displacement is the collOffset MTAOS would send for that DOF.

Tables:

- ``delta_dof``: per (``el``, ``rot``) [deg], ``ddof0..9`` [µm, deg].
- ``displacement``: per (``el``, ``rot``, ``fx``, ``fy`` [deg, OCS]): ``x0``, ``y0``
  nominal centroid and ``dx``, ``dy`` its change [µm, OCS].
- ``summary``: per (``el``, ``rot``): boresight ``dx``, ``dy`` [µm, OCS], ``ca``, ``ce``
  [arcsec], the M2-only and Camera-only parts (``ca_m2`` ...) and the MTAOS-matrix
  prediction (``ca_mtaos``, ``ce_mtaos``) [arcsec]; the affine fit of displacement on
  nominal position: ``rot_arcsec`` (field rotation, counter-clockwise in OCS),
  ``scale_ppm``, ``shear1_ppm``, ``shear2_ppm`` and ``resid_nmad_um`` [µm].
- ``sensitivity``: per hardware DOF 0..9 and field point: ``dx``, ``dy`` per unit DOF
  [µm per µm, µm per deg], and at the centre the MTAOS matrix entries in the same units.
"""

from .reader import PRODUCT, TABLES, build_dir, load, load_table, variant_config, variants

__all__ = ["PRODUCT", "TABLES", "build_dir", "load", "load_table", "variant_config",
           "variants"]
