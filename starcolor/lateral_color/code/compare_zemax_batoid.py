"""Compare the DECam lateral-color shift from Zemax and from Batoid.

Reads the Zemax radial-shift pickles (`zemax_zernikemaps.py`'s output) and the Batoid
wavelength scan (`batoid_lateral_color.py`'s `batoid_wavelength_scans.npz`) and plots
both on the same axes. Needs both scripts' outputs to exist first.

    python starcolor/lateral_color/code/compare_zemax_batoid.py

Ported from ~/notebooks/StarColor/opticalmodel_lateralcolorshift.ipynb
(Aaron Roodman, 2024).
"""
import argparse
import glob
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402

STUDY_DIR = pathlib.Path(__file__).resolve().parent.parent
ZEMAX_DIR = STUDY_DIR / 'output' / 'zemax'
WAVE_CENTERS = [400, 420, 440, 460, 480, 510, 530, 550]
LAM_REF = 460


def load_zemax(zemax_dir=ZEMAX_DIR, wave_centers=WAVE_CENTERS):
    """DECam Zemax radial shift vs. field angle, per wavelength.

    Parameters
    ----------
    zemax_dir : `pathlib.Path`
        Directory with `zemax_zernikemaps.py`'s ``decam_2012-gband-<nm>nm.pkl``.
    wave_centers : `list` [`int`]
        Wavelengths [nm].

    Returns
    -------
    dfdict : `dict` [`int`, `pandas.DataFrame`]
        Keyed by wavelength; has ``rtheta`` [deg] and ``drfp`` [mm].
    """
    return {lam: pd.read_pickle(zemax_dir / f'decam_2012-gband-{lam}nm.pkl')
            for lam in wave_centers}


def find_latest_batoid_scan(study_dir=STUDY_DIR):
    """Most recent `batoid_lateral_color.py` run's ``batoid_wavelength_scans.npz``.

    Parameters
    ----------
    study_dir : `pathlib.Path`
        The `lateral_color` study directory.

    Returns
    -------
    path : `pathlib.Path`
        Newest matching file by modification time.

    Raises
    ------
    `FileNotFoundError`
        If no run has produced the file yet.
    """
    matches = glob.glob(str(study_dir / 'output' / '*' / 'batoid_wavelength_scans.npz'))
    if not matches:
        raise FileNotFoundError(
            'No batoid_wavelength_scans.npz found; run batoid_lateral_color.py first.')
    return pathlib.Path(max(matches, key=lambda p: pathlib.Path(p).stat().st_mtime))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batoid-scan', type=pathlib.Path, default=None,
                         help='Path to batoid_wavelength_scans.npz; defaults to the latest run.')
    args = parser.parse_args()

    run = study_run('starcolor/lateral_color', 'compare_zemax_batoid')

    zemax = load_zemax()
    scan_path = args.batoid_scan or find_latest_batoid_scan()
    batoid_scan = np.load(scan_path)
    ang_decam = batoid_scan['decam_angle_deg']
    pos_decam = batoid_scan['decam_position_mm']
    ref_idx = list(batoid_scan['wave_centers_nm']).index(LAM_REF)

    pdf_path = run.path / 'compare_zemax_batoid.pdf'
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis('off')
        ax.text(0.05, 0.95, 'compare_zemax_batoid: DECam lateral color, Zemax vs. Batoid',
                 fontsize=14, weight='bold', va='top')
        ax.text(0.05, 0.85,
                 f'Zemax radial shift from {ZEMAX_DIR.name}/ Zernike maps vs. the Batoid\n'
                 f'wavelength scan from {scan_path.relative_to(STUDY_DIR)}.\n'
                 f'Both relative to the {LAM_REF}nm g-band center wavelength.',
                 fontsize=10, va='top', family='monospace')
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        for lam in WAVE_CENTERS:
            ax.scatter(zemax[lam]['rtheta'], zemax[lam]['drfp'] * 1000.0, s=4,
                       label=f'Zemax {lam} nm')
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        ax.set_xlabel('Field [deg]')
        ax.set_ylabel('Radial Shift [micron]')
        ax.set_title('DECam Zemax ZernikeMaps Lateral Color')
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 6))
        for lam in WAVE_CENTERS:
            ax.scatter(zemax[lam]['rtheta'], zemax[lam]['drfp'] * 1000.0, s=4,
                       label=f'Zemax {lam} nm')
        for i, wl in enumerate(batoid_scan['wave_centers_nm']):
            ax.plot(ang_decam[i], (pos_decam[i] - pos_decam[ref_idx]) * 1000.0,
                    label=f'Batoid {int(wl)} nm')
        ax.set_xlabel('Field [deg]')
        ax.set_ylabel('Radial Shift [micron]')
        ax.set_title('DECam Zemax vs. Batoid Lateral Color')
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        # quantify agreement at the field edge (1.1 deg) for the bluest/reddest bands
        edge_field = 1.1
        rows = []
        for i, wl in enumerate(batoid_scan['wave_centers_nm']):
            lam = int(wl)
            zem_edge = np.interp(edge_field, zemax[lam]['rtheta'], zemax[lam]['drfp'] * 1000.0)
            bat_edge = np.interp(edge_field, ang_decam[i], (pos_decam[i] - pos_decam[ref_idx]) * 1000.0)
            rows.append((lam, zem_edge, bat_edge))
        print('Lateral shift at field=1.1deg [micron], Zemax vs. Batoid:')
        for lam, zem_edge, bat_edge in rows:
            print(f'  {lam} nm: Zemax={zem_edge:.3f}, Batoid={bat_edge:.3f}, '
                  f'diff={zem_edge - bat_edge:.3f}')

    print(f'Wrote {pdf_path}')
    return run, rows


if __name__ == '__main__':
    main()
