"""Simulate the SED-dependent PSF for TRILEGAL stars and compare their colors to DES Y6.

For each star, builds an LSST g-band narrow-band SED, offsets each narrow-band PSF
component radially by the DECam lateral-color shift (from Zemax Zernike maps) and sums
them with GalSim, then measures T, e1, e2 of the summed PSF with HSM adaptive moments
at several field radii. Bins stars by g-i color and reports the PSF moments as a
function of field radius and color, the chromatic PSF effect this study answers.

    python starcolor/colorpsf_sim/code/simulate_colorpsf.py [--n-stars N] [--n-des-rows N]

Ported from ~/notebooks/StarColor/des_colorpsf_simulation.ipynb (Aaron Roodman, 2024).
"""
import argparse
import pathlib

import matplotlib
matplotlib.use('Agg')
import fitsio  # noqa: E402
import galsim  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy.interpolate import interp1d  # noqa: E402

from rubinwork.common import study_run  # noqa: E402

CODE_DIR = pathlib.Path(__file__).resolve().parent
STUDY_DIR = CODE_DIR.parent
ZEMAX_DIR = STUDY_DIR / 'output' / 'zemax_decam_gband'
TRILEGAL_PKL = STUDY_DIR / 'output' / 'trilegal_spectra_region1.pkl'
#: DES Y6 Piff g-band reserve-star catalog (not portable: another user's /sdf/data area).
DES_GBAND_FITS = ('/sdf/data/rubin/user/schutt20/data/psf_catalogs/des_y6/'
                   'y6a2_piff_v3_HOMs_BFD_v1_foot+fg-131k-v2_goodexp_g_collated.fits')

#: Narrow g-band wavelength samples [nm] with a DECam Zemax lateral-color shift each.
WAVE_CENTERS = [400, 420, 440, 460, 480, 510, 530, 550]
#: Field radii sampled [deg]; DES/DECam max field is 1.1 deg.
FIELDS_DEG = np.linspace(0.0, 1.1, 11)
PIXSCALE_ARCSEC = 0.263  # LSST-camera-equivalent pixel scale used for the HSM draw
PIXSIZE_UM = 15.0
R0_500_M = 0.0725  # Kolmogorov/Von Karman r0 at 500nm, tuned for g-band T ~ 0.65 arcsec^2
L0_M = 25.0
RNG_SEED = 20261220


def load_lsst_bandpasses():
    """LSST ugriz GalSim bandpasses, thinned and AB-zeropointed.

    Returns
    -------
    bandpasses : `dict` [`str`, `galsim.Bandpass`]
        Keyed by single-letter band.
    """
    bandpasses = {}
    for band in 'ugrizy':
        bp = galsim.Bandpass(f'LSST_{band}.dat', 'nm')
        bp = bp.thin()
        bp = bp.withZeropoint('AB')
        bandpasses[band] = bp
    return bandpasses


def load_zemax_interpolators(wave_centers=WAVE_CENTERS):
    """DECam Zemax radial lateral-color shift, interpolated in field angle per wavelength.

    Parameters
    ----------
    wave_centers : `list` [`int`]
        Wavelengths [nm] with a ``decam_2012-gband-<nm>nm.pkl`` Zemax Zernike-map file.

    Returns
    -------
    interp : `dict` [`int`, `scipy.interpolate.interp1d`]
        Radial shift [micron] vs. field angle [deg], one interpolator per wavelength.
    """
    interp = {}
    for lam in wave_centers:
        df = pd.read_pickle(ZEMAX_DIR / f'decam_2012-gband-{lam}nm.pkl')
        r = df['rtheta'].to_numpy()
        dr_um = df['drfp'].to_numpy() * 1000.0  # mm -> micron
        order = np.argsort(r)
        interp[lam] = interp1d(r[order], dr_um[order], assume_sorted=True)
    return interp


def calc_t(moments):
    """HSM T = 2 sigma^2 / sqrt(1 - e1^2 - e2^2), in the units of ``moments.moments_sigma``.

    Parameters
    ----------
    moments : `galsim.hsm.ShapeData`
        Output of `galsim.hsm.FindAdaptiveMom`.

    Returns
    -------
    t : `float`
        Second-moment size T, same squared-length unit as ``moments_sigma``.
    """
    e1 = moments.observed_shape.e1
    e2 = moments.observed_shape.e2
    return 2.0 * moments.moments_sigma**2 / np.sqrt(1.0 - e1**2 - e2**2)


def make_star_mags_flux(df, bandpasses):
    """LSST-band magnitudes and g-band narrow-band fluxes for each star's SED.

    Parameters
    ----------
    df : `pandas.DataFrame`
        Must have ``seds_lam`` [nm] and ``seds_value`` (flambda) per row.
    bandpasses : `dict` [`str`, `galsim.Bandpass`]
        From `load_lsst_bandpasses`.

    Returns
    -------
    out : `pandas.DataFrame`
        ``<band>mag_sed`` for ugriz and ``flux<nm>`` [photons, 15s exposure] for each
        entry of `WAVE_CENTERS`, indexed like `df`.
    """
    exptime_s = 15.0
    a_m1_cm = 840.0
    a_m3_cm = 510.0
    atime = exptime_s * np.pi * (a_m1_cm**2 - a_m3_cm**2)

    bands = ['u', 'g', 'r', 'i', 'z']
    gband = bandpasses['g']
    narrow_bands = {wc: gband.truncate(blue_limit=wc - 10.0, red_limit=wc + 10.0)
                     for wc in WAVE_CENTERS}

    n = len(df)
    band_mags = np.zeros((len(bands), n))
    narrow_fluxes = np.zeros((len(WAVE_CENTERS), n))
    for i, (_, star) in enumerate(df.iterrows()):
        spec = galsim.LookupTable(star['seds_lam'], star['seds_value'])
        sed = galsim.SED(spec, 'nm', 'flambda') * galsim.DeltaFunction()
        for j, band in enumerate(bands):
            band_mags[j, i] = sed.calculateMagnitude(bandpasses[band])
        for j, wc in enumerate(WAVE_CENTERS):
            narrow_fluxes[j, i] = atime * sed.calculateFlux(narrow_bands[wc])

    out = {f'{band}mag_sed': band_mags[j] for j, band in enumerate(bands)}
    out.update({f'flux{wc}': narrow_fluxes[j] for j, wc in enumerate(WAVE_CENTERS)})
    return pd.DataFrame(out, index=df.index)


def psf_sum_shift(fluxes, shifts_arcsec, wavelengths_nm, r0_500=R0_500_M, l0=L0_M,
                   pixelscale=PIXSCALE_ARCSEC):
    """Sum per-wavelength Von Karman PSFs, each shifted by its lateral-color offset.

    Parameters
    ----------
    fluxes : `array_like`
        Photon flux per wavelength component.
    shifts_arcsec : `array_like`
        Radial centroid shift [arcsec] per wavelength component.
    wavelengths_nm : `array_like`
        Wavelength [nm] per component.
    r0_500 : `float`, optional
        Fried parameter at 500nm [m].
    l0 : `float`, optional
        Outer scale [m].
    pixelscale : `float`, optional
        Draw pixel scale [arcsec/pixel].

    Returns
    -------
    moments : `galsim.hsm.ShapeData`
        HSM adaptive moments of the summed image.
    """
    psfs = [galsim.VonKarman(flux=f, lam=lam, r0_500=r0_500, L0=l0).shift(dx=s, dy=0.0)
            for f, s, lam in zip(fluxes, shifts_arcsec, wavelengths_nm)]
    image = galsim.Add(psfs).drawImage(scale=pixelscale)
    return galsim.hsm.FindAdaptiveMom(image)


def simulate_stars(df, zemax_interp, fields_deg=FIELDS_DEG):
    """PSF FWHM, T, e1, e2 vs. field radius for every star's SED.

    Parameters
    ----------
    df : `pandas.DataFrame`
        Must have ``flux<nm>`` columns for each of `WAVE_CENTERS` (from
        `make_star_mags_flux`).
    zemax_interp : `dict` [`int`, `scipy.interpolate.interp1d`]
        From `load_zemax_interpolators`.
    fields_deg : `array_like`, optional
        Field radii [deg] to evaluate.

    Returns
    -------
    out : `pandas.DataFrame`
        `df` plus ``fwhms`` [arcsec], ``Ts`` [arcsec^2], ``e1s``, ``e2s`` — each a list
        over `fields_deg`, per row.
    """
    out = df.copy()
    fwhm_arr, t_arr, e1_arr, e2_arr = [], [], [], []
    for _, star in df.iterrows():
        fluxes = [star[f'flux{wc}'] for wc in WAVE_CENTERS]
        fwhms, ts, e1s, e2s = [], [], [], []
        for field in fields_deg:
            offsets_um = [zemax_interp[lam](field) for lam in WAVE_CENTERS]
            offsets_arcsec = (np.array(offsets_um) / PIXSIZE_UM) * PIXSCALE_ARCSEC
            moments = psf_sum_shift(fluxes, offsets_arcsec, WAVE_CENTERS)
            fwhms.append(0.92 * 2.355 * moments.moments_sigma * PIXSCALE_ARCSEC)
            ts.append(calc_t(moments) * PIXSCALE_ARCSEC**2)
            e1s.append(moments.observed_shape.e1)
            e2s.append(moments.observed_shape.e2)
        fwhm_arr.append(fwhms)
        t_arr.append(ts)
        e1_arr.append(e1s)
        e2_arr.append(e2s)
    out['fwhms'] = fwhm_arr
    out['Ts'] = t_arr
    out['e1s'] = e1_arr
    out['e2s'] = e2_arr
    return out


def mean_moments(df_bin, fields_deg=FIELDS_DEG):
    """Mean T, e1, e2 vs. field radius over the stars in one color bin.

    Parameters
    ----------
    df_bin : `pandas.DataFrame`
        Rows with ``Ts``, ``e1s``, ``e2s`` list columns (from `simulate_stars`).
    fields_deg : `array_like`, optional
        Field radii [deg] matching the list-column entries.

    Returns
    -------
    t_mean, e1_mean, e2_mean : `numpy.ndarray`
        Mean of each quantity at each field radius; shape ``(len(fields_deg),)``.
    """
    t = np.stack(df_bin['Ts'].to_numpy())
    e1 = np.stack(df_bin['e1s'].to_numpy())
    e2 = np.stack(df_bin['e2s'].to_numpy())
    return t.mean(axis=0), e1.mean(axis=0), e2.mean(axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-stars', type=int, default=2000,
                         help='TRILEGAL stars to simulate (random subsample); full sample is 10000.')
    parser.add_argument('--n-des-rows', type=int, default=1_000_000,
                         help='DES Y6 g-band rows to read for the color-distribution comparison.')
    args = parser.parse_args()

    run = study_run('starcolor/colorpsf_sim', 'colorpsf_sim')
    rng = np.random.default_rng(RNG_SEED)

    print(f'DES Y6 g-band catalog: reading GI_COLOR, G_MAG for first {args.n_des_rows} rows')
    des = fitsio.FITS(DES_GBAND_FITS)[1].read(columns=['GI_COLOR', 'G_MAG'],
                                               rows=range(args.n_des_rows))

    trilegal = pd.read_pickle(TRILEGAL_PKL)
    print(f'TRILEGAL sample: {len(trilegal)} stars with SEDs; using a subsample of {args.n_stars}')
    n_use = min(args.n_stars, len(trilegal))
    sample = trilegal.sample(n=n_use, random_state=rng.integers(2**31)).reset_index(drop=True)

    bandpasses = load_lsst_bandpasses()
    zemax_interp = load_zemax_interpolators()

    mag_flux = make_star_mags_flux(sample, bandpasses)
    stars = sample.join(mag_flux)

    print(f'Simulating PSF moments for {n_use} stars x {len(FIELDS_DEG)} field radii')
    dfout = simulate_stars(stars, zemax_interp)
    dfout.to_pickle(run.path / 'des_colorpsf_simulation.pkl')

    # three g-i color bins at g < 22.25, matching the original notebook's cuts
    gi = dfout['gmag_sed'] - dfout['imag_sed']
    bright = dfout['gmag_sed'] < 22.25
    bin1 = (gi >= 0.0) & (gi < 0.6) & bright
    bin2 = (gi >= 0.6) & (gi < 2.2) & bright
    bin3 = (gi >= 2.2) & (gi < 3.5) & bright
    n1, n2, n3 = bin1.sum(), bin2.sum(), bin3.sum()
    print(f'Color bins: 0.0<=g-i<0.6 n={n1}, 0.6<=g-i<2.2 n={n2}, 2.2<=g-i<3.5 n={n3}')

    pdf_path = run.path / 'colorpsf_sim.pdf'
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis('off')
        ax.text(0.05, 0.95, 'colorpsf_sim: SED-dependent PSF size and shape', fontsize=14,
                weight='bold', va='top')
        ax.text(0.05, 0.85,
                 'GalSim Von Karman PSF, summed over 8 g-band narrow-band SED components\n'
                 'per star (400-550nm), each shifted radially by the DECam Zemax lateral-\n'
                 'color offset for that wavelength. HSM adaptive moments (T, e1, e2) are\n'
                 f'measured on the summed image at {len(FIELDS_DEG)} field radii from 0 to\n'
                 f'{FIELDS_DEG[-1]:.1f} deg. Stars: {n_use} of {len(trilegal)} TRILEGAL/NOIRLab\n'
                 'stars (random subsample, with SEDs). Color bins at g-band mag < 22.25:\n'
                 f'0.0<=g-i<0.6 (n={n1}), 0.6<=g-i<2.2 (n={n2}), 2.2<=g-i<3.5 (n={n3}).\n'
                 f'r0_500={R0_500_M} m, L0={L0_M} m, pixel scale={PIXSCALE_ARCSEC} arcsec/pixel.',
                 fontsize=10, va='top', family='monospace')
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.hist(des['GI_COLOR'], bins=35, range=(0., 3.5), density=True, histtype='step',
                label=f'DES Y6 g-band stars (n={len(des)})')
        ax.hist(gi, bins=35, range=(0., 3.5), density=True, histtype='step',
                label=f'TRILEGAL/LSST-DR stars (n={n_use})')
        ax.set_xlabel('g-i Color [mag]')
        ax.set_ylabel('Normalized Count')
        ax.set_title('DES Y6 vs. TRILEGAL g-i Color Distribution')
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        for i in range(min(25, len(sample))):
            waves = sample['seds_lam'].iloc[i]
            vals = sample['seds_value'].iloc[i]
            ax.plot(waves, vals / np.sum(vals))
        ax.set_xlabel('Wavelength [nm]')
        ax.set_ylabel('Normalized SED Flambda [dimensionless]')
        ax.set_title('TRILEGAL Simulation, Example SEDs (25 stars)')
        pdf.savefig(fig)
        plt.close(fig)

        field_arcmin = FIELDS_DEG * 60.0
        t1, e1_1, e2_1 = mean_moments(dfout[bin1])
        t2, e1_2, e2_2 = mean_moments(dfout[bin2])
        t3, e1_3, e2_3 = mean_moments(dfout[bin3])

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(field_arcmin, t1, c='tab:blue', label=f'0.0<=g-i<0.6 (n={n1})')
        ax.plot(field_arcmin, t2, c='tab:orange', label=f'0.6<=g-i<2.2 (n={n2})')
        ax.plot(field_arcmin, t3, c='tab:red', label=f'2.2<=g-i<3.5 (n={n3})')
        ax.set_xlabel('Focal Plane Radius [arcmin]')
        ax.set_ylabel('Mean T [arcsec^2]')
        ax.set_title('PSF Size T vs. Field Radius, by g-i Color Bin')
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(field_arcmin, (t1 - t2) / t2, c='tab:blue', label=f'0.0<=g-i<0.6 vs. mid (n={n1})')
        ax.plot(field_arcmin, (t3 - t2) / t2, c='tab:red', label=f'2.2<=g-i<3.5 vs. mid (n={n3})')
        ax.axhline(0.0, c='tab:orange', lw=1, label=f'0.6<=g-i<2.2 (reference, n={n2})')
        ax.set_xlabel('Focal Plane Radius [arcmin]')
        ax.set_ylabel('delta T / T [dimensionless]')
        ax.set_title('Fractional PSF Size Shift vs. Field Radius, by g-i Color Bin')
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(field_arcmin, e1_1 - e1_2, c='tab:blue', label=f'0.0<=g-i<0.6 vs. mid (n={n1})')
        ax.plot(field_arcmin, e1_3 - e1_2, c='tab:red', label=f'2.2<=g-i<3.5 vs. mid (n={n3})')
        ax.axhline(0.0, c='tab:orange', lw=1, label=f'0.6<=g-i<2.2 (reference, n={n2})')
        ax.set_xlabel('Focal Plane Radius [arcmin]')
        ax.set_ylabel('delta e1 [dimensionless]')
        ax.set_title('PSF e1 Shift vs. Field Radius, by g-i Color Bin')
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)

    dt_edge = float((t1[-1] - t2[-1]) / t2[-1])
    de1_edge = float(e1_1[-1] - e1_2[-1])
    print(f'At {field_arcmin[-1]:.1f} arcmin: delta T/T (blue-mid) = {dt_edge:.4f} (dimensionless), '
          f'delta e1 (blue-mid) = {de1_edge:.5f} (dimensionless)')
    print(f'Wrote {pdf_path}')
    print(f'Wrote {run.path / "des_colorpsf_simulation.pkl"}')
    return run, dt_edge, de1_edge


if __name__ == '__main__':
    main()
