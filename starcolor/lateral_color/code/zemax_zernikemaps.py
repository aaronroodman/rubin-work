"""Regenerate the DECam g-band Zemax lateral-color pickles from the raw Zernike-map FITS.

Reads the eight `decam_2012-gband-<nm>nm.fits` Zemax Zernike-map exports (one per
wavelength, 400-550nm) and, for each, adds the focal-plane radius and the radial shift
relative to the 460nm (g-band center) map. Writes one pickle per wavelength — the
`colorpsf_sim` study's lateral-color input and this study's own comparison input.

    python starcolor/lateral_color/code/zemax_zernikemaps.py

Ported from ~/notebooks/Zemax/DECam_ZernikeMaps.ipynb (Aaron Roodman, 2024).
"""
import argparse
import pathlib

from astropy.io import fits
from astropy.table import Table
import numpy as np

STUDY_DIR = pathlib.Path(__file__).resolve().parent.parent
#: Zemax Zernike-map FITS files, copied into the study's output/ (34 MB, licensed
#: Zemax model, not regenerable); the originals stay in ~/notebooks/Zemax/ZernikeMaps.
ZERNIKE_MAPS_DIR = STUDY_DIR / 'output' / 'zemax' / 'ZernikeMaps'
#: g-band wavelength samples [nm]; 460 is the reference (g-band center).
WAVE_CENTERS = [400, 420, 440, 460, 480, 510, 530, 550]
LAM_REF = 460


def read_zernike_maps(wave_centers=WAVE_CENTERS, maps_dir=ZERNIKE_MAPS_DIR):
    """Load one Zemax Zernike-map FITS table per wavelength.

    Parameters
    ----------
    wave_centers : `list` [`int`]
        Wavelengths [nm].
    maps_dir : `pathlib.Path`
        Directory holding ``decam_2012-gband-<nm>nm.fits``.

    Returns
    -------
    dfdict : `dict` [`int`, `pandas.DataFrame`]
        Zemax Zernike-map table per wavelength; has ``xfp``, ``yfp`` [mm] and
        ``xtheta``, ``ytheta`` [deg].
    """
    dfdict = {}
    for lam in wave_centers:
        with fits.open(maps_dir / f'decam_2012-gband-{lam}nm.fits') as hdul:
            dfdict[lam] = Table(hdul[1].data).to_pandas()
    return dfdict


def add_radial_shift(dfdict, lam_ref=LAM_REF):
    """Add focal-plane radius and the radial shift relative to `lam_ref`, in place.

    Parameters
    ----------
    dfdict : `dict` [`int`, `pandas.DataFrame`]
        From `read_zernike_maps`; modified in place.
    lam_ref : `int`, optional
        Reference wavelength [nm] (`WAVE_CENTERS` entry) that the shift is measured
        against.

    Returns
    -------
    dfdict : `dict` [`int`, `pandas.DataFrame`]
        Same dict, each entry with four added columns: ``rfp`` [mm] focal-plane
        radius, ``dxfp``/``dyfp`` [mm] position offset from `lam_ref`, ``rtheta``
        [deg] field radius, ``drfp`` [mm] signed radial offset from `lam_ref`.
    """
    xfp_ref = dfdict[lam_ref]['xfp'].to_numpy()
    yfp_ref = dfdict[lam_ref]['yfp'].to_numpy()
    rfp_ref = np.sqrt(xfp_ref**2 + yfp_ref**2)

    for lam, df in dfdict.items():
        xfp = df['xfp'].to_numpy()
        yfp = df['yfp'].to_numpy()
        rfp = np.sqrt(xfp**2 + yfp**2)
        df['dxfp'] = xfp - xfp_ref
        df['dyfp'] = yfp - yfp_ref
        df['rfp'] = rfp
        df['rtheta'] = np.sqrt(df['xtheta'].to_numpy()**2 + df['ytheta'].to_numpy()**2)
        df['drfp'] = rfp - rfp_ref  # signed: + is farther from center than lam_ref
    return dfdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=pathlib.Path,
                         default=STUDY_DIR / 'output' / 'zemax',
                         help='Directory to write the regenerated pickles into.')
    args = parser.parse_args()

    dfdict = read_zernike_maps()
    add_radial_shift(dfdict)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for lam, df in dfdict.items():
        out = args.out_dir / f'decam_2012-gband-{lam}nm.pkl'
        df.to_pickle(out)
        print(f'Wrote {out}: {len(df)} field points, max field radius '
              f'{df["rtheta"].max():.3f} deg')


if __name__ == '__main__':
    main()
