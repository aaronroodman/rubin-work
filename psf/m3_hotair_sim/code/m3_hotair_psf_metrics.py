"""Strehl ratio and FWHM vs. M3 hot-air temperature excess and column thickness.

Rewrites the metrics stage of the original notebook, which measured FWHM as the span
of pixels above half of a single row's maximum, in a *row fixed at the array's
geometric center* -- a measure with no connection to where the PSF peak actually
falls. Combined with the pupil-mask and wavefront-units bugs fixed in
`m3_hotair_opd.fraunhofer_psf`, that gave FWHM 2.00 -> 908.00 px (+45300%) for a
5 K / 5 cm screen while EE50 (a global, order-based measure, insensitive to exactly
where the center pixel lands) barely moved. Here FWHM, e1, e2 come from unweighted
moments in a 1 arcsec aperture about the centroid, plus the EE80 radius.

    python psf/m3_hotair_sim/code/m3_hotair_psf_metrics.py
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import batoid  # noqa: E402
from rubinwork.common import study_run  # noqa: E402

from m3_hotair_opd import (  # noqa: E402
    OVERSAMPLING, PUPIL_GRID_NX, TELESCOPE_YAML, WAVELENGTH_M,
    build_screen_telescope, fraunhofer_psf, pixel_scale_arcsec, wavefront_and_mask,
)

DELTA_T_GRID_K = [1.0, 5.0, 10.0, 20.0]
THICKNESS_GRID_CM = [1.0, 5.0, 10.0, 20.0]


APERTURE_RADIUS_ARCSEC = 1.0  # moments aperture about the centroid


def psf_metrics(psf, pix_scale_arcsec, radius_arcsec=APERTURE_RADIUS_ARCSEC):
    """Unweighted moments and EE80 of a PSF image, about its centroid.

    Peak-based Strehl and HSM adaptive moments are unstable on the speckled,
    aberrated baseline PSF at the 1 deg field point: HSM locks onto different lobes
    as the screen changes. Moments in a fixed aperture about the centroid vary
    smoothly with OPD.

    Returns
    -------
    fwhm : `float`
        Gaussian-equivalent FWHM, 2.355 sqrt(T/2), in arcsec.
    e1, e2 : `float`
        Ellipticity (Ixx - Iyy)/T and 2 Ixy/T, dimensionless.
    ee80 : `float`
        Radius enclosing 80% of the flux, in arcsec.
    """
    ny, nx = psf.shape
    y, x = np.mgrid[:ny, :nx].astype(float)
    flux = psf.sum()
    xc, yc = (psf * x).sum() / flux, (psf * y).sum() / flux
    dx, dy = (x - xc) * pix_scale_arcsec, (y - yc) * pix_scale_arcsec
    r = np.hypot(dx, dy)
    w = psf * (r < radius_arcsec)
    wsum = w.sum()
    ixx, iyy, ixy = ((w * dx * dx).sum() / wsum, (w * dy * dy).sum() / wsum,
                     (w * dx * dy).sum() / wsum)
    t = ixx + iyy
    order = np.argsort(r, axis=None)
    cum = np.cumsum(psf.ravel()[order]) / flux
    ee80 = r.ravel()[order][np.searchsorted(cum, 0.8)]
    return (2.0 * np.sqrt(2.0 * np.log(2.0)) * np.sqrt(t / 2.0),
            (ixx - iyy) / t, 2.0 * ixy / t, ee80)


def run_grid(theta_deg=1.0):
    """Strehl and FWHM over `DELTA_T_GRID_K` x `THICKNESS_GRID_CM`, at one field point.

    Field angle 1 deg (both axes), matching the original notebook. On-axis (0, 0)
    cannot be used: the screen's edge is at M3 x=0, exactly where the on-axis chief
    ray lands, which corrupts `batoid.wavefront`'s chief-ray OPD reference (see
    `m3_hotair_opd` module docstring). At 1 deg the telescope's own off-axis design
    wavefront error (RMS ~1.7 waves here, vs. ~0.1 on-axis) already dominates the
    baseline PSF; Strehl below is relative to that no-screen baseline, so it isolates
    the screen's added degradation rather than mixing it with the field-dependent
    design error, which this study is not about.
    """
    telescope = batoid.Optic.fromYaml(TELESCOPE_YAML)
    theta = np.deg2rad(theta_deg)
    wf0, mask = wavefront_and_mask(telescope, theta, theta)
    pix_scale = pixel_scale_arcsec(wf0)
    psf0 = fraunhofer_psf(wf0, mask)
    fwhm0, e1_0, e2_0, ee80_0 = psf_metrics(psf0, pix_scale)
    peak0 = psf0.max()

    rows = [dict(delta_t_k=0.0, thickness_cm=0.0, opd_nm=0.0, strehl=1.0, fwhm_asec=fwhm0,
                 e1=e1_0, e2=e2_0, ee80_asec=ee80_0)]
    for delta_t in DELTA_T_GRID_K:
        for thickness_cm in THICKNESS_GRID_CM:
            telescope_screen, opd = build_screen_telescope(
                telescope, delta_t, thickness_cm / 100.0)
            wf1, _ = wavefront_and_mask(telescope_screen, theta, theta)
            psf1 = fraunhofer_psf(wf1, mask)
            fwhm1, e1, e2, ee80 = psf_metrics(psf1, pix_scale)
            rows.append(dict(delta_t_k=delta_t, thickness_cm=thickness_cm,
                             opd_nm=opd * 1e9, strehl=psf1.max() / peak0,
                             fwhm_asec=fwhm1, e1=e1, e2=e2, ee80_asec=ee80))
    return pd.DataFrame(rows), pix_scale, fwhm0


def main():
    df, pix_scale, fwhm0 = run_grid()
    run = study_run('psf/m3_hotair_sim', 'metrics')
    df.to_csv(run.path / 'strehl_fwhm_grid.csv', index=False)

    rep = df[(df.delta_t_k == 5.0) & (df.thickness_cm == 5.0)].iloc[0]
    print(f'baseline (no screen) FWHM = {fwhm0:.4f} arcsec, pixel scale = '
          f'{pix_scale:.5f} arcsec/pix, pupil grid {PUPIL_GRID_NX}x{PUPIL_GRID_NX}, '
          f'oversampling {OVERSAMPLING}, wavelength {WAVELENGTH_M * 1e9:.0f} nm')
    print(f'delta_T=5.0 K, thickness=5.0 cm (OPD={rep.opd_nm:.1f} nm): '
          f'Strehl={rep.strehl:.4f}, FWHM={rep.fwhm_asec:.4f} arcsec '
          f'({(rep.fwhm_asec / fwhm0 - 1) * 100:+.1f}% vs. no screen)')

    with PdfPages(run.path / 'm3_hotair_psf_metrics.pdf') as pdf:
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis('off')
        txt = (
            'M3 hot-air phase screen: Strehl ratio and FWHM vs. temperature excess '
            'and column thickness\n\n'
            f'Field point (1, 1) deg, {WAVELENGTH_M * 1e9:.0f} nm, '
            f'{PUPIL_GRID_NX}x{PUPIL_GRID_NX} pupil '
            f'grid, {OVERSAMPLING}x oversampling. Strehl is the PSF peak relative to the '
            'no-screen baseline at the same field point (not an absolute, diffraction-'
            'limited Strehl). FWHM is 2.355 sqrt(T/2) from unweighted '
            f'moments in a {APERTURE_RADIUS_ARCSEC:.1f} arcsec aperture about the centroid; '
            'EE80 is the 80% encircled-energy radius.\n\n'
            f'Baseline (no screen) FWHM = {fwhm0:.4f} arcsec.\n\n'
            f'delta_T=5.0 K, thickness=5.0 cm (OPD={rep.opd_nm:.1f} nm): '
            f'Strehl={rep.strehl:.4f}, FWHM={rep.fwhm_asec:.4f} arcsec '
            f'({(rep.fwhm_asec / fwhm0 - 1) * 100:+.1f}% vs. baseline).\n\n'
            'Full grid (delta_T, thickness, OPD, Strehl, FWHM):\n'
            + df.round(4).to_string(index=False)
        )
        ax.text(0.01, 0.99, txt, va='top', family='monospace', fontsize=6.5)
        pdf.savefig(fig)
        plt.close(fig)

        piv_s = df[df.delta_t_k > 0].pivot(index='delta_t_k', columns='thickness_cm',
                                           values='strehl')
        piv_f = df[df.delta_t_k > 0].pivot(index='delta_t_k', columns='thickness_cm',
                                           values='fwhm_asec')
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, piv, title, cmap in zip(
                axes, [piv_s, piv_f],
                ['Strehl ratio (vs. no-screen baseline, dimensionless)',
                 'FWHM (arcsec, from aperture moments)'],
                ['viridis', 'viridis_r']):
            im = ax.imshow(piv.values, cmap=cmap, aspect='auto', origin='lower')
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels(piv.columns)
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels(piv.index)
            ax.set_xlabel('column thickness (cm)')
            ax.set_ylabel('temperature excess delta_T (K)')
            ax.set_title(title, fontsize=9)
            plt.colorbar(im, ax=ax)
        fig.suptitle('M3 hot-air screen degradation, 1 deg field point')
        fig.tight_layout()
        pdf.savefig(fig)
        fig.savefig(run.path / 'm3_hotair_strehl_fwhm_grid.png', dpi=150)
        plt.close(fig)
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
