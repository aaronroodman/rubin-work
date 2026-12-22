"""Per-Zernike-term sensitivity of PSF FWHM, Z4-Z11, by GalSim ensemble simulation.

Draws N_STARS stars with independent uniform Z4-Z11 coefficients (+/-0.2 micron
each), convolves `galsim.OpticalPSF` (annular Zernike) with a `galsim.VonKarman`
atmosphere (0.6 arcsec seeing), measures FWHM by HSM adaptive moments, and reports
the Pearson r of each term's |coefficient| against FWHM. From
`PSF/zernike_fwhm_ensemble-3.ipynb`: Z11 (spherical) dominates at r=+0.905; Z4 +0.197,
Z5 +0.255, Z7 +0.217, Z8 +0.184, Z10 +0.147; Z6 and Z9 (the two trefoil-like terms)
below 0.07.

`lsst.ts.wep.utils.getPsfGradPerZernike(jmax=28)` gives ts_wep's own per-term FWHM
gradient, but the original notebook never compared it to these simulated r's --
that comparison is still outstanding (see study.md Log).

    python psf/zernike_psf_moments/code/ensemble_sensitivity.py
"""
import galsim
import numpy as np
import pandas as pd

from rubinwork.common import study_run

LAM_NM = 700.0  # r-band
DIAM_M = 8.36
OBSCURATION = 0.612
ATM_FWHM_ASEC = 0.6
ATM_L0_M = 25.0
PIXEL_SCALE_ASEC = 0.2
STAMP_SIZE = 64
NOLL_MIN, NOLL_MAX = 4, 11
N_TERMS = NOLL_MAX - NOLL_MIN + 1
COEFF_RANGE_UM = 0.2
N_STARS = 200
SEED = 42

NOLL_NAMES = {
    4: 'Z4 defocus', 5: 'Z5 oblique astig', 6: 'Z6 vert astig', 7: 'Z7 vert coma',
    8: 'Z8 horiz coma', 9: 'Z9 vert trefoil', 10: 'Z10 horiz trefoil',
    11: 'Z11 spherical',
}


def _von_karman_r0(fwhm_asec, lam_nm):
    """Fried parameter (m) at `lam_nm` giving the target VonKarman FWHM."""
    r0_lam = 0.976 * (lam_nm * 1e-9) / (fwhm_asec / 206265)
    return r0_lam * (0.5e-6 / (lam_nm * 1e-9))**1.2  # scale to 500 nm reference


def build_atm():
    return galsim.VonKarman(lam=LAM_NM, r0=_von_karman_r0(ATM_FWHM_ASEC, LAM_NM),
                            L0=ATM_L0_M)


def simulate_psf(atm, coeffs_um):
    """Total PSF (optical + atmosphere) for Z4-Z11 coefficients, in microns."""
    aber = np.zeros(NOLL_MAX + 1)
    for i, j in enumerate(range(NOLL_MIN, NOLL_MAX + 1)):
        aber[j] = coeffs_um[i] / (LAM_NM * 1e-3)  # microns -> waves
    optical = galsim.OpticalPSF(lam=LAM_NM, diam=DIAM_M, obscuration=OBSCURATION,
                                aberrations=aber, annular_zernike=True,
                                oversampling=2, pad_factor=2, suppress_warning=True)
    return galsim.Convolve([optical, atm]).drawImage(
        nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE_ASEC, method='no_pixel')


def measure_fwhm_hsm(image):
    try:
        shape = galsim.hsm.FindAdaptiveMom(image)
    except galsim.GalSimHSMError:
        return np.nan, np.nan, np.nan
    fwhm = 2.0 * np.sqrt(2.0 * np.log(2.0)) * shape.moments_sigma * PIXEL_SCALE_ASEC
    return fwhm, shape.observed_shape.e1, shape.observed_shape.e2


def run_ensemble(n_stars=N_STARS, seed=SEED):
    atm = build_atm()
    rng = np.random.default_rng(seed)
    coeffs_um = rng.uniform(-COEFF_RANGE_UM, COEFF_RANGE_UM, size=(n_stars, N_TERMS))
    fwhm = np.array([measure_fwhm_hsm(simulate_psf(atm, c))[0] for c in coeffs_um])
    return coeffs_um, fwhm


def per_term_pearson_r(coeffs_um, fwhm):
    """Pearson r(|coeff|, FWHM) per Noll term (dimensionless). Index 0 = Z4."""
    valid = np.isfinite(fwhm)
    rows = []
    for idx in range(N_TERMS):
        j = NOLL_MIN + idx
        r = float(np.corrcoef(np.abs(coeffs_um[valid, idx]), fwhm[valid])[0, 1])
        rows.append(dict(noll=j, name=NOLL_NAMES[j], pearson_r=r))
    return pd.DataFrame(rows)


def main():
    coeffs_um, fwhm = run_ensemble()
    table = per_term_pearson_r(coeffs_um, fwhm)
    print(f'FWHM (arcsec): median {np.nanmedian(fwhm):.4f}, std {np.nanstd(fwhm):.4f}, '
          f'N={N_STARS}')
    print(table.round(3).to_string(index=False))

    run = study_run('psf/zernike_psf_moments', 'ensemble_sensitivity')
    table.to_csv(run.path / 'per_term_pearson_r.csv', index=False)
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
