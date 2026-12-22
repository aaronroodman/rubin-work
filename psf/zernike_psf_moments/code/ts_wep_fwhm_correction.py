"""Correction for ts_wep's analytic Zernike-to-FWHM conversion above ~0.2 arcsec.

`lsst.ts.wep.utils.convertZernikesToPsfWidth` gives each Zernike term's FWHM
contribution from theory; RSS-summing those overestimates the true (GalSim image)
dFWHM once it exceeds ~0.2 arcsec. Fits the correction

    dFWHM_corr = alpha * ln(1 + dFWHM_tswep)

against the true dFWHM measured from a simulated image (OpticalPSF annular Zernike
convolved with VonKarman atmosphere, HSM adaptive moments), over N=1000 random
low-order (Z4-Z22) aberration draws. From `PSF/zernike_conversion_test.ipynb`:
alpha = 1.06 (median ratio dFWHM_image / ln(1 + dFWHM_tswep), dimensionless).

    python psf/zernike_psf_moments/code/ts_wep_fwhm_correction.py
"""
import galsim
import numpy as np
from lsst.ts.wep.utils import convertZernikesToPsfWidth

from rubinwork.common import study_run

WAVELENGTH_NM = 500.0
WAVELENGTH_MICRONS = WAVELENGTH_NM / 1000.0
DIAM_M = 8.36
OBSCURATION = 0.61
ATM_R0_M = 0.1382  # Fried parameter at 500 nm
ATM_L0_M = 30.0
PIXEL_SCALE_ASEC = 0.2
N_DRAWS = 1000
SEED = 0


def dfwhm_from_zernikes(zernikes_waves):
    """ts_wep's analytic dFWHM (arcsec) from Zernike coefficients Z4-Z22, in waves."""
    zk_microns = WAVELENGTH_MICRONS * zernikes_waves
    return np.sqrt(np.sum(convertZernikesToPsfWidth(zk_microns)**2))


def _image(aberrations_waves):
    atm = galsim.VonKarman(lam=WAVELENGTH_NM, r0=ATM_R0_M, L0=ATM_L0_M)
    psf = galsim.Convolve(atm, galsim.OpticalPSF(
        lam=WAVELENGTH_NM, diam=DIAM_M, obscuration=OBSCURATION,
        aberrations=aberrations_waves, annular_zernike=True))
    return psf.drawImage(method='no_pixel', scale=PIXEL_SCALE_ASEC)


def _fwhm_arcsec(image):
    sigma_pix = galsim.hsm.FindAdaptiveMom(image).moments_sigma
    return sigma_pix * image.scale * 2 * np.sqrt(2 * np.log(2))


def dfwhm_from_image(zernikes_waves_z4_z22):
    """True dFWHM (arcsec): simulated aberrated image vs. unaberrated image."""
    full = np.zeros(23)
    full[4:] = zernikes_waves_z4_z22
    fwhm0 = _fwhm_arcsec(_image(np.zeros(23)))
    fwhm1 = _fwhm_arcsec(_image(full))
    return np.sqrt(np.abs(fwhm1**2 - fwhm0**2))


def simulate(n=N_DRAWS, seed=SEED):
    """N random low-order aberration draws; returns (dfwhm_image, dfwhm_zernike).

    Each draw scales 19 iid standard-normal Z4-Z22 terms by a common amplitude drawn
    uniformly in [0, 1/sqrt(19)] waves, as in the original notebook.
    """
    rng = np.random.default_rng(seed)
    amps = rng.uniform(0, 1, size=n) / np.sqrt(19)
    zernikes = amps[:, None] * rng.normal(size=(n, 23))
    zernikes[:, :4] = 0
    dfwhm_i = np.array([dfwhm_from_image(zk[4:]) for zk in zernikes])
    dfwhm_z = np.array([dfwhm_from_zernikes(zk[4:]) for zk in zernikes])
    return dfwhm_i, dfwhm_z


def fit_alpha(dfwhm_image, dfwhm_zernike):
    """Median ratio dFWHM_image / ln(1 + dFWHM_zernike) (dimensionless)."""
    return float(np.median(dfwhm_image / np.log(1 + dfwhm_zernike)))


def main():
    dfwhm_i, dfwhm_z = simulate()
    alpha = fit_alpha(dfwhm_i, dfwhm_z)
    corrected = alpha * np.log(1 + dfwhm_z)
    rms_before = np.sqrt(np.mean((dfwhm_i - dfwhm_z)**2))
    rms_after = np.sqrt(np.mean((dfwhm_i - corrected)**2))
    print(f'alpha = {alpha:.4f} (dimensionless, median ratio, N={N_DRAWS})')
    print(f'RMS(dFWHM_image - dFWHM_tswep)         = {rms_before:.4f} arcsec')
    print(f'RMS(dFWHM_image - alpha*ln(1+tswep))   = {rms_after:.4f} arcsec')

    run = study_run('psf/zernike_psf_moments', 'ts_wep_correction')
    np.savez(run.path / 'ts_wep_correction.npz', dfwhm_image=dfwhm_i,
             dfwhm_zernike=dfwhm_z, alpha=alpha)
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
