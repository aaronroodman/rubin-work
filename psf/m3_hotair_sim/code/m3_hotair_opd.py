"""M3 hot-air phase screen: OPD, pupil geometry, and wavefront (batoid).

A column of hot air over half of M3 changes its local refractive index, which is
equivalent to a sag step on the mirror. ``batoid.Optic.withPerturbedSurface`` adds a
``Bicubic`` surface encoding that step; ``batoid.wavefront`` then gives the wavefront
error (OPD), in **waves**, over a square sampling grid that includes points outside
the true annular pupil (the central obscuration and the square's corners) -- those
points are not ``NaN`` in this batoid version, so a caller must build its own annulus
mask from ``wavefront().coords`` rather than relying on ``NaN``, or the PSF stage below
will integrate nonsense wavefront values from outside the pupil.

The screen's edge sits at M3 x=0. At the on-axis (0, 0) field point the chief ray
lands exactly there (verified: M3 footprint (0.0, 0.0) m at theta=0, vs. (0.42, 0.42) m
at theta=1 deg), landing the `batoid.wavefront` chief-ray reference on the Bicubic
surface's discontinuity and corrupting every OPD in the array (RMS inside the pupil
balloons to several waves, instead of the ~0.2 wave top-hat expected from the screen).
Use a nonzero field angle; the default here (1 deg, matching the original notebook)
keeps the chief ray away from the edge.

Standalone run: diagnostic OPD/wavefront figures for one (ΔT, thickness) case.

    python psf/m3_hotair_sim/code/m3_hotair_opd.py --delta-t 5.0 --thickness-cm 5.0
"""
import argparse

import batoid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402

WAVELENGTH_M = 622e-9  # r-band center
T_AMBIENT_K = 273.15 + 15.0  # 15 C
N_AIR_MINUS_1 = 2.93e-4  # n - 1 for air at 15 C, 1 atm, 622 nm (Edlen approximation)
M3_OUTER_RADIUS_M = 2.508
PHASE_SCREEN_NGRID = 50
PUPIL_GRID_NX = 256
OVERSAMPLING = 4
TELESCOPE_YAML = 'LSST_r.yaml'


def opd_m(delta_t_k, thickness_m):
    """Single-pass OPD (m) of a hot-air column at temperature excess ``delta_t_k``.

    Parameters
    ----------
    delta_t_k : `float`
        Temperature excess of the column above ambient, K.
    thickness_m : `float`
        Column thickness, m.

    Returns
    -------
    opd_m : `float`
        Optical path difference, m (negative: hot air has lower refractive index).
    """
    delta_n = -N_AIR_MINUS_1 * (delta_t_k / T_AMBIENT_K)
    return delta_n * thickness_m


def build_screen_telescope(telescope, delta_t_k, thickness_m, n_grid=PHASE_SCREEN_NGRID):
    """Telescope with a half-disk hot-air phase screen added to M3.

    The screen covers the x > 0 half of the M3 clear aperture (radius
    `M3_OUTER_RADIUS_M`) with a uniform sag of ``opd_m/2`` (the factor 2 is the
    double pass of a mirror sag vs. a single-pass OPD).

    Parameters
    ----------
    telescope : `batoid.Optic`
        Telescope to perturb.
    delta_t_k : `float`
        Temperature excess, K.
    thickness_m : `float`
        Column thickness, m.
    n_grid : `int`, optional
        Bicubic grid points per side.

    Returns
    -------
    telescope_screen : `batoid.Optic`
    opd : `float`
        Single-pass OPD, m, used for the screen.
    """
    opd = opd_m(delta_t_k, thickness_m)
    x_range = M3_OUTER_RADIUS_M * 1.1
    grid = np.linspace(-x_range, x_range, n_grid)
    X, Y = np.meshgrid(grid, grid)
    R = np.sqrt(X**2 + Y**2)
    sag = np.where((X > 0) & (R < M3_OUTER_RADIUS_M), opd / 2.0, 0.0)
    surface = batoid.Bicubic(grid, grid, sag)
    return telescope.withPerturbedSurface('LSST.M3', surface), opd


def verify_screen(telescope, telescope_screen, opd):
    """Sag difference at x = +/-0.4, +/-0.2 m (y=0), vs. the expected step.

    Returns
    -------
    rows : `list` of `tuple`
        ``(x_m, sag_diff_nm, expected_nm)``.
    """
    m3_orig = telescope.itemDict['LSST.M3']
    m3_mod = telescope_screen.itemDict['LSST.M3']
    xs = np.array([-0.4, -0.2, 0.2, 0.4])
    ys = np.zeros_like(xs)
    diff_nm = (m3_mod.surface.sag(xs, ys) - m3_orig.surface.sag(xs, ys)) * 1e9
    expected_nm = np.where(xs > 0, opd / 2.0 * 1e9, 0.0)
    return list(zip(xs, diff_nm, expected_nm))


def wavefront_and_mask(optic, theta_x_rad=0.0, theta_y_rad=0.0,
                        wavelength=WAVELENGTH_M, nx=PUPIL_GRID_NX):
    """Wavefront (waves) and the true annular-pupil mask, from pupil geometry.

    Parameters
    ----------
    optic : `batoid.Optic`
    theta_x_rad, theta_y_rad : `float`
        Field angle, rad.
    wavelength : `float`
        m.
    nx : `int`
        Pupil grid size per side.

    Returns
    -------
    wf : `batoid.Lattice`
        ``wf.array`` is the wavefront in waves (square grid, no masking).
    mask : `numpy.ndarray`, bool, shape (nx, nx)
        True inside the annular pupil (`optic.pupilSize`, `optic.pupilObscuration`).
    """
    wf = batoid.wavefront(optic, theta_x_rad, theta_y_rad, wavelength, nx=nx)
    coords = np.asarray(wf.coords)
    r = np.hypot(coords[..., 0], coords[..., 1])
    mask = (r <= optic.pupilSize / 2) & (r >= optic.pupilSize / 2 * optic.pupilObscuration)
    return wf, mask


def pixel_scale_arcsec(wf, nx=PUPIL_GRID_NX, oversampling=OVERSAMPLING,
                        wavelength=WAVELENGTH_M):
    """Fraunhofer PSF pixel scale (arcsec/pixel) for `fraunhofer_psf`'s padded FFT."""
    dx_m = abs(wf.primitiveVectors[0, 0])
    n_padded = nx * oversampling
    return (wavelength / (n_padded * dx_m)) * 206265.0


def fraunhofer_psf(wf, mask, oversampling=OVERSAMPLING):
    """PSF (Fraunhofer diffraction) from a masked wavefront.

    Fixes two bugs in the original notebook's ``wavefront_to_psf``: (1) the pupil
    amplitude must come from the geometric annulus `mask`, not ``~isnan(wf.array)``
    (this batoid version has no ``NaN`` outside the pupil, so that mask was a no-op
    and the FFT integrated nonsense wavefront values from the square grid's corners
    and central obscuration); (2) `batoid.wavefront` returns waves, not meters, so
    the phase is ``2*pi*wf`` with no division by wavelength.

    Parameters
    ----------
    wf : `batoid.Lattice`
        From `wavefront_and_mask`.
    mask : `numpy.ndarray`, bool
        Annular-pupil mask, same shape as ``wf.array``.
    oversampling : `int`, optional
        Zero-padding factor.

    Returns
    -------
    psf : `numpy.ndarray`
        Normalized (sum = 1) intensity image, shape ``(nx*oversampling,)*2``.
    """
    a = np.asarray(wf.array)
    phase = 2 * np.pi * a  # waves -> radians; no /wavelength (see docstring)
    complex_amplitude = mask.astype(float) * np.exp(1j * phase)
    nx = a.shape[0]
    n_padded = nx * oversampling
    padded = np.zeros((n_padded, n_padded), dtype=complex)
    start = (n_padded - nx) // 2
    padded[start:start + nx, start:start + nx] = complex_amplitude
    psf = np.abs(np.fft.fftshift(np.fft.fft2(np.fft.fftshift(padded))))**2
    return psf / psf.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--delta-t', type=float, default=5.0, help='temperature excess, K')
    ap.add_argument('--thickness-cm', type=float, default=5.0, help='column thickness, cm')
    ap.add_argument('--theta-deg', type=float, default=1.0, help='field angle (both axes), deg')
    args = ap.parse_args()
    thickness_m = args.thickness_cm / 100.0

    telescope = batoid.Optic.fromYaml(TELESCOPE_YAML)
    telescope_screen, opd = build_screen_telescope(telescope, args.delta_t, thickness_m)
    print(f'OPD = {opd * 1e9:.3f} nm ({opd / WAVELENGTH_M:.4f} waves) for '
          f'delta_T={args.delta_t:.1f} K, thickness={args.thickness_cm:.1f} cm')
    if args.theta_deg == 0.0:
        print('WARNING: on-axis (0,0) puts the chief ray exactly on the screen\'s x=0 '
              'edge (a Bicubic surface discontinuity), which corrupts the wavefront\'s '
              'chief-ray reference and gives nonsense OPD everywhere; use a nonzero '
              'field angle (default 1.0 deg, matching the original notebook).')

    for x, diff_nm, expected_nm in verify_screen(telescope, telescope_screen, opd):
        status = 'ok' if abs(diff_nm - expected_nm) < 1.0 else 'MISMATCH'
        print(f'  M3 sag diff at x={x:+.2f} m: {diff_nm:+.3f} nm '
              f'(expected {expected_nm:+.3f} nm) [{status}]')

    theta = np.deg2rad(args.theta_deg)
    wf0, mask = wavefront_and_mask(telescope, theta, theta)
    wf1, _ = wavefront_and_mask(telescope_screen, theta, theta)
    a0, a1 = np.asarray(wf0.array), np.asarray(wf1.array)
    print(f'Wavefront RMS inside pupil, no screen: {np.std(a0[mask]):.4f} waves')
    print(f'Wavefront RMS inside pupil, with screen: {np.std(a1[mask]):.4f} waves')

    run = study_run('psf/m3_hotair_sim', 'opd')
    with PdfPages(run.path / 'm3_hotair_opd.pdf') as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis('off')
        txt = (
            f'M3 hot-air phase screen: OPD and wavefront\n\n'
            f'delta_T = {args.delta_t:.1f} K, thickness = {args.thickness_cm:.1f} cm, '
            f'field = ({args.theta_deg:.1f}, {args.theta_deg:.1f}) deg\n'
            f'Single-pass OPD = {opd * 1e9:.3f} nm ({opd / WAVELENGTH_M:.4f} waves at '
            f'{WAVELENGTH_M * 1e9:.0f} nm)\n\n'
            'Screen verification (M3 surface sag difference vs. expected, at y=0):\n'
            + '\n'.join(f'  x={x:+.2f} m: {d:+.3f} nm (expected {e:+.3f} nm)'
                        for x, d, e in verify_screen(telescope, telescope_screen, opd))
            + f'\n\nWavefront RMS inside the true annular pupil (waves):\n'
            f'  no screen:   {np.std(a0[mask]):.4f}\n  with screen: {np.std(a1[mask]):.4f}\n\n'
            'Pupil masking note: batoid.wavefront() returns finite values over the full\n'
            'square sampling grid, not NaN outside the annulus -- the mask here comes\n'
            'from wavefront().coords and optic.pupilSize/pupilObscuration.'
        )
        ax.text(0.01, 0.99, txt, va='top', family='monospace', fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)

        extent = np.r_[-1, 1, -1, 1] * telescope.pupilSize / 2
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax, arr, title in zip(
                axes, [np.where(mask, a0, np.nan), np.where(mask, a1, np.nan),
                       np.where(mask, a1 - a0, np.nan)],
                ['No screen', 'With screen', 'Screen contribution (diff)']):
            im = ax.imshow(arr, extent=extent, origin='lower')
            ax.set_xlabel('m')
            ax.set_ylabel('m')
            ax.set_title(title, fontsize=10)
            plt.colorbar(im, ax=ax, label='OPD (waves)')
        fig.suptitle('Wavefront inside the annular pupil, masked by pupil geometry')
        fig.tight_layout()
        pdf.savefig(fig)
        fig.savefig(run.path / 'm3_hotair_wavefront.png', dpi=150)
        plt.close(fig)
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
