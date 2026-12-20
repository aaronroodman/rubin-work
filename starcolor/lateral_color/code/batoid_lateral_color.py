"""Batoid DECam and LSST v3.14 plate scale, radial distortion and lateral color.

Traces rays through the Batoid optical model at a range of field angles to get the
mean focal-plane position vs. field angle (the plate scale and its non-linear
radial-distortion part), then repeats per g-band narrow-band wavelength to get the
Batoid lateral-color shift relative to a reference wavelength, for both DECam and
LSST v3.14 g-band. `compare_zemax_batoid.py` compares the DECam result to Zemax.

    python starcolor/lateral_color/code/batoid_lateral_color.py [--n-angle N]

Ported from ~/notebooks/StarColor/Batoid_lateralcolorshift.ipynb (Aaron Roodman, 2024;
notebook credits Josh Meyers for the original WCS-via-Batoid approach).
"""
import argparse
import pathlib

import matplotlib
matplotlib.use('Agg')
import batoid  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from rubinwork.common import study_run  # noqa: E402

#: g-band wavelength samples [nm]; index 3 (460nm) is the reference for relative plots.
WAVE_CENTERS = [400., 420., 440., 460., 480., 510., 530., 550.]
LAM_REF_IDX = 3


def mypolyfit(x, y, terms, rcond=None):
    """`numpy.polyfit`, restricted to the given powers of `x` instead of 0..order.

    Parameters
    ----------
    x, y : `array_like`
        Fit data.
    terms : `array_like` [`int`]
        Powers of `x` to include (others are fixed at zero coefficient).
    rcond : `float`, optional
        Passed to `numpy.linalg.lstsq`; defaults to the numpy.polyfit convention.

    Returns
    -------
    coeffs : `numpy.ndarray`
        Highest-to-lowest-power coefficients, length ``max(terms) + 1``, matching
        `numpy.polyfit`/`numpy.polyval` convention; zero outside `terms`.
    """
    max_order = int(np.max(terms)) + 1
    lhs = np.vander(x, max_order)
    degrees = np.arange(max_order)[::-1]
    select = np.isin(degrees, terms)
    lhs = lhs[:, select]
    if rcond is None:
        rcond = len(x) * np.finfo(x.dtype).eps
    scale = np.sqrt((lhs * lhs).sum(axis=0))
    lhs = lhs / scale
    c, _resids, _rank, _s = np.linalg.lstsq(lhs, y, rcond=rcond)
    c = c / scale
    out = np.zeros(max_order)
    out[select] = c
    return out


def get_position_from_angle(scope, radius, wavelength_m, max_angle_deg, n_angle):
    """Mean focal-plane radial position vs. field angle, tracing a polar ray fan.

    Parameters
    ----------
    scope : `batoid.Optic`
        Traced optical model.
    radius : `float`
        Pupil outer radius for the ray fan [m].
    wavelength_m : `float`
        Ray wavelength [m].
    max_angle_deg : `float`
        Maximum field angle [deg]; angles are sampled linearly from 0.
    n_angle : `int`
        Number of field-angle samples.

    Returns
    -------
    angles_deg, positions_mm : `numpy.ndarray`
        Field angle [deg] and mean unvignetted focal-plane x position [mm], same
        shape ``(n_angle,)``.
    """
    angles_deg = np.linspace(0.0, max_angle_deg, n_angle)
    positions_mm = np.empty_like(angles_deg)
    for i, angle in enumerate(angles_deg):
        rays = batoid.RayVector.asPolar(
            optic=scope, outer=radius - 1e-8, wavelength=wavelength_m,
            theta_x=np.deg2rad(angle), theta_y=0., nrad=200, naz=1200,
            projection='gnomonic')
        scope.trace(rays)
        w = ~rays.vignetted
        positions_mm[i] = np.mean(rays.x[w]) * 1000.0  # m -> mm
    return angles_deg, positions_mm


def get_spots_at_angle(scope, radius, wavelengths_m, angle_deg):
    """Unvignetted ray fans at one field angle, one per wavelength (a spot diagram set).

    Parameters
    ----------
    scope : `batoid.Optic`
        Traced optical model.
    radius : `float`
        Pupil outer radius for the ray fan [m].
    wavelengths_m : `array_like`
        Ray wavelengths [m].
    angle_deg : `float`
        Field angle [deg], applied along x.

    Returns
    -------
    raylist : `list` [`batoid.RayVector`]
        Traced rays, one `batoid.RayVector` per wavelength (vignetted rays included;
        mask with ``~rays.vignetted``).
    """
    raylist = []
    for wl in wavelengths_m:
        rays = batoid.RayVector.asPolar(
            optic=scope, outer=radius - 1e-8, wavelength=wl,
            theta_x=np.deg2rad(angle_deg), theta_y=0., nrad=200, naz=1200,
            projection='gnomonic')
        scope.trace(rays)
        raylist.append(rays)
    return raylist


def plate_scale_fit(optic_name, radius, wavelength_m=620e-9, max_angle_deg=1.1,
                     n_angle=100, order=7):
    """Plate scale [arcsec/mm] and odd-order radial distortion polynomial.

    Fits focal-plane position (mm) to field angle (rad) with odd powers only
    (`mypolyfit`), in the obs_base `yamlCamera` convention: divide out the linear
    [1] coefficient to get mm -> rad with the first entry dimensionless.

    Parameters
    ----------
    optic_name : `str`
        Batoid YAML optic name, e.g. ``"DECam.yaml"``.
    radius : `float`
        Pupil outer radius for the ray fan [m].
    wavelength_m : `float`, optional
        Reference wavelength for the fit [m].
    max_angle_deg : `float`, optional
        Maximum field angle [deg].
    n_angle : `int`, optional
        Field-angle samples.
    order : `int`, optional
        Highest odd polynomial order to fit.

    Returns
    -------
    plate_scale_arcsec_per_mm : `float`
        Linear plate scale.
    radial_coeffs : `numpy.ndarray`
        DM-convention radial distortion polynomial (mm -> rad, highest-to-lowest
        power, first entry 1 by construction), length ``order + 1``.
    positions_mm, angles_deg : `numpy.ndarray`
        The underlying ray-trace samples.
    """
    scope = batoid.Optic.fromYaml(optic_name)
    angles_deg, positions_mm = get_position_from_angle(
        scope, radius, wavelength_m, max_angle_deg, n_angle)
    terms = np.arange(1, order + 1, 2)  # odd powers only
    angles_rad = np.deg2rad(angles_deg)
    fit = mypolyfit(positions_mm, angles_rad, terms)
    fit_dm = fit[::-1]  # numpy highest-to-lowest -> DM lowest-to-highest convention
    plate_scale_rad_per_mm = fit_dm[1]
    plate_scale_arcsec_per_mm = np.rad2deg(plate_scale_rad_per_mm) * 3600.0
    radial_coeffs = fit_dm / plate_scale_rad_per_mm
    return plate_scale_arcsec_per_mm, radial_coeffs, positions_mm, angles_deg


def wavelength_scan(optic_name, radius, max_angle_deg, n_angle,
                     wave_centers=WAVE_CENTERS):
    """Mean focal-plane position vs. field angle, at each of `wave_centers`.

    Parameters
    ----------
    optic_name : `str`
        Batoid YAML optic name.
    radius : `float`
        Pupil outer radius for the ray fan [m].
    max_angle_deg : `float`
        Maximum field angle [deg].
    n_angle : `int`
        Field-angle samples.
    wave_centers : `list` [`float`], optional
        Wavelengths [nm].

    Returns
    -------
    ang_arr, pos_arr : `numpy.ndarray`
        Shape ``(len(wave_centers), n_angle)``: field angle [deg] and mean
        focal-plane x position [mm] per wavelength.
    """
    scope = batoid.Optic.fromYaml(optic_name)
    nwl = len(wave_centers)
    ang_arr = np.zeros((nwl, n_angle))
    pos_arr = np.zeros((nwl, n_angle))
    for i, wl in enumerate(wave_centers):
        ang_arr[i], pos_arr[i] = get_position_from_angle(
            scope, radius, wl * 1e-9, max_angle_deg, n_angle)
    return ang_arr, pos_arr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n-angle', type=int, default=40,
                         help='Field-angle samples per wavelength scan (100 in the original notebook).')
    args = parser.parse_args()

    run = study_run('starcolor/lateral_color', 'batoid_lateral_color')

    print('DECam plate scale fit (r-band, 620nm reference)')
    ps_decam, rc_decam, pos_decam, ang_decam = plate_scale_fit('DECam.yaml', radius=2.0)
    print(f'DECam plate scale = {ps_decam:.4f} arcsec/mm')
    print(f'DECam radial coeffs (mm->rad, DM convention) = {rc_decam}')

    print('DECam g-band wavelength scan (400-550nm)')
    ang_decam_wl, pos_decam_wl = wavelength_scan('DECam.yaml', radius=2.0,
                                                  max_angle_deg=1.1, n_angle=args.n_angle)

    print('LSST v3.14 g-band plate scale fit (620nm reference)')
    ps_lsst, rc_lsst, pos_lsst, ang_lsst = plate_scale_fit('Rubin_v3.14_g.yaml', radius=4.2)
    print(f'LSST v3.14 g-band plate scale = {ps_lsst:.4f} arcsec/mm')

    print('LSST v3.14 g-band wavelength scan (400-550nm)')
    ang_lsst_wl, pos_lsst_wl = wavelength_scan('Rubin_v3.14_g.yaml', radius=4.2,
                                                max_angle_deg=1.75, n_angle=args.n_angle)

    pdf_path = run.path / 'batoid_lateral_color.pdf'
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis('off')
        ax.text(0.05, 0.95, 'batoid_lateral_color: Batoid plate scale and lateral color',
                 fontsize=14, weight='bold', va='top')
        ax.text(0.05, 0.85,
                 f'DECam plate scale (r-band, 620nm): {ps_decam:.4f} arcsec/mm.\n'
                 f'LSST v3.14 g-band plate scale: {ps_lsst:.4f} arcsec/mm.\n\n'
                 'Radial distortion polynomial is odd-order-only, mm position -> field\n'
                 'angle [rad], DM yamlCamera convention (linear term normalized to 1).\n\n'
                 f'Wavelength scans use {args.n_angle} field-angle samples per wavelength\n'
                 '(400-550nm g-band, relative to 460nm) to get the lateral-color shift,\n'
                 'the input `compare_zemax_batoid.py` checks against the Zemax model.',
                 fontsize=10, va='top', family='monospace')
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].plot(pos_decam, ang_decam)
        axes[0].set_xlabel('Focal Plane Radius [mm]')
        axes[0].set_ylabel('Field Angle [deg]')
        axes[0].set_title('DECam: Position -> Angle')
        fit_lin = np.polyfit(pos_decam, ang_decam, 1)
        axes[1].plot(pos_decam, ang_decam - np.polyval(fit_lin, pos_decam))
        axes[1].set_xlabel('Focal Plane Radius [mm]')
        axes[1].set_ylabel('Non-linear Part [deg]')
        axes[1].set_title('DECam: Radial Distortion (linear term removed)')
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        for i, wl in enumerate(WAVE_CENTERS):
            ax.plot(ang_decam_wl[i], (pos_decam_wl[i] - pos_decam_wl[LAM_REF_IDX]) * 1000.0,
                    label=f'{int(wl)} nm')
        ax.legend()
        ax.set_title('DECam Lateral Color (Batoid)')
        ax.set_xlabel('Field Angle [deg]')
        ax.set_ylabel('Relative Focal Plane Position [micron]')
        pdf.savefig(fig)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        for i, wl in enumerate(WAVE_CENTERS):
            ax.plot(ang_lsst_wl[i], (pos_lsst_wl[i] - pos_lsst_wl[LAM_REF_IDX]) * 1000.0,
                    label=f'{int(wl)} nm')
        ax.legend()
        ax.set_title('LSST v3.14 g-band Lateral Color (Batoid)')
        ax.set_xlabel('Field Angle [deg]')
        ax.set_ylabel('Relative Focal Plane Position [micron]')
        pdf.savefig(fig)
        plt.close(fig)

        raylist = get_spots_at_angle(batoid.Optic.fromYaml('DECam.yaml'), radius=2.0,
                                      wavelengths_m=np.array(WAVE_CENTERS) * 1e-9,
                                      angle_deg=1.0)
        fig, ax = plt.subplots(figsize=(8, 8))
        xmean = ymean = None
        for i, rays in enumerate(raylist):
            w = ~rays.vignetted
            if i == 0:
                xmean, ymean = np.mean(rays.x[w]), np.mean(rays.y[w])
            ax.scatter(rays.x[w] - xmean, rays.y[w] - ymean, s=0.1, alpha=0.5,
                       label=f'{int(WAVE_CENTERS[i])} nm')
        ax.set_aspect('equal')
        ax.legend(loc='lower left')
        ax.set_title('DECam Spot Diagram, Field=1.0 deg (Batoid)')
        pdf.savefig(fig)
        plt.close(fig)

    np.savez(run.path / 'batoid_wavelength_scans.npz',
             wave_centers_nm=WAVE_CENTERS,
             decam_angle_deg=ang_decam_wl, decam_position_mm=pos_decam_wl,
             lsst314_angle_deg=ang_lsst_wl, lsst314_position_mm=pos_lsst_wl)
    print(f'Wrote {pdf_path}')
    print(f'Wrote {run.path / "batoid_wavelength_scans.npz"}')
    return run, ps_decam, rc_decam, ps_lsst


if __name__ == '__main__':
    main()
