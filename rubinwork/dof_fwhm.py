"""AOS FWHM of a DOF vector: its wavefront through the sensitivity matrix, as a PSF FWHM.

The metric is `aos/code/aos_fwhm.py` (via `rubinwork.bounce.analysis._aos_fwhm`): the
Double Zernike (DZ) wavefront a DOF offset makes, evaluated on a focal-plane grid, each
pupil Zernike converted to a PSF width (ts_wep ``convertZernikesToPsfWidth``) and summed in
quadrature, then the median over the grid. It is an added blur, combining in quadrature
with the rest of the PSF.

The caller resolves the configuration from products (the OFC config directory of a
``fitted_smatrix`` build and the DZ ranges of an MIW configuration), so this library
imports no product.
"""
import numpy as np

#: The 22-DOF set: 10 hexapod, M1M3 bending 1-7, M2 bending 1-5 (ts_ofc order).
DOF22 = list(range(17)) + list(range(30, 35))


class DofFwhm:
    """AOS FWHM of hexapod DOF vectors.

    Parameters
    ----------
    pupil_j_range : sequence of `int`
        Pupil Noll indices of the DZ basis.
    focal_k_range : sequence of `int`
        Focal (field) indices of the DZ basis.
    ofc_normalization_yaml : `str`
        Normalization file of the OFC SVD.
    ofc_config_dir : `str`
        ts_ofc configuration directory holding the sensitivity matrix.
    n_modes : `int`, optional
        Modes of the 22-DOF SVD (only the sensitivity is used; the count does not change
        the metric).

    Notes
    -----
    ``S`` is the 22-DOF sensitivity at camera rotator angle 0 deg, µm of DZ wavefront per
    µm or deg. `fwhm` takes the 10 hexapod DOF (ts_ofc order: M2 dz, dx, dy, rx, ry, then
    the Camera) in µm and deg.
    """

    def __init__(self, pupil_j_range, focal_k_range, ofc_normalization_yaml, ofc_config_dir,
                 n_modes=12):
        from lsst.ts.intrinsic.wavefront.ofc_svd import build_ofc_svd
        from lsst.ts.wep.utils import convertZernikesToPsfWidth

        from rubinwork.bounce import analysis

        self._afw = analysis._aos_fwhm()
        self._conv = convertZernikesToPsfWidth
        svd = build_ofc_svd(list(pupil_j_range), int(min(focal_k_range)),
                            int(max(focal_k_range)), n_modes, n_dof=DOF22,
                            ofc_normalization_yaml=ofc_normalization_yaml,
                            ofc_config_dir=str(ofc_config_dir))
        self.noll = list(svd.iZs)
        self.grid = self._afw.fp_grid()
        self._B = self._afw.focal_basis(svd, svd.iZs, self.grid)
        self.S = svd.estimator.sensitivity()[:, [DOF22.index(d) for d in range(10)]]

    def fwhm(self, dof10, chunk=2000):
        """AOS FWHM [arcsec] of hexapod DOF vectors.

        Parameters
        ----------
        dof10 : `numpy.ndarray`
            Shape ``(10,)`` or ``(n, 10)``, µm and deg; NaN treated as 0.
        chunk : `int`, optional
            Vectors per batch.

        Returns
        -------
        fwhm : `float` or `numpy.ndarray`
            Median over the focal-plane grid of the quadrature-summed Zernike widths.
        """
        x = np.atleast_2d(np.nan_to_num(np.asarray(dof10, float)))
        ng, nz = len(self.grid), len(self.noll)
        out = np.empty(len(x))
        for a in range(0, len(x), chunk):
            dz = x[a:a + chunk] @ self.S.T                      # (m, n_dz)
            z = (dz @ self._B.T).reshape(-1, nz)                # (m * ng, nz)
            w = self._afw.zj_to_fwhm(z, self.noll, self._conv).reshape(-1, ng)
            out[a:a + chunk] = np.nanmedian(w, axis=1)
        return out if np.ndim(dof10) > 1 else float(out[0])
