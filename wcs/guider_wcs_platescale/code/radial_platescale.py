"""Radial plate-scale fit and corrected guider WCS check.

Does the guider-CCD initial sky WCS (``createInitialSkyWcsFromBoresight``,
boresight + orientation only) need a radial plate-scale correction beyond
the per-CCD boresight offset? For each science CCD, compares ``raw.wcs``
(the initial WCS) against ``preliminary_visit_image.wcs`` (the
astrometrically calibrated WCS): the per-CCD offset after mean-subtraction
(the radial term), the plate scale vs focal-plane radius, and how well a
corrected initial WCS -- boresight offset plus one adjusted overall plate
scale, no higher-order radial term -- removes the corner-by-corner residual
against the calibrated WCS.

Moved in from ``wcsstudy-part1/2/3.ipynb`` (see ``notebooks/``); the mean
per-CCD boresight offset itself is pointing error, already quantified far
more rigorously by ``astrometry/pointing_residuals`` -- only the radial
piece is salvaged here.

    python wcs/guider_wcs_platescale/code/radial_platescale.py \
        [--day-obs 20250519] [--seq-nums 200 300 400] [--check-seq-num 500]
"""
import argparse
import pathlib
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import astropy.units as u  # noqa: E402
from astropy.coordinates import Angle as AAngle  # noqa: E402
from lmfit import Model  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

import lsst.geom as geom  # noqa: E402
import lsst.utils  # noqa: E402
from lsst.daf.butler import Butler  # noqa: E402
from lsst.geom import Point2D, SpherePoint  # noqa: E402
from lsst.obs.base import createInitialSkyWcsFromBoresight  # noqa: E402
from lsst.obs.lsst import LsstCam  # noqa: E402

from rubinwork.common import study_run  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from wcs_geom import fit_linear_ransac, mk_new_camera, pixel_to_focal  # noqa: E402

REPO = '/repo/main'
#: 2025 LSSTCam data has rolled out of /repo/embargo onto /repo/main; nightlyValidation
#: carries preliminary_visit_image where the original weekly DRP collections do not.
COLLECTIONS = ['LSSTCam/raw/all', 'LSSTCam/runs/nightlyValidation']
#: LSSTCam pixel pitch, mm (10 um).
PIXEL_SIZE_MM = 0.01
#: R22_S11, the science CCD at the focal-plane center.
CENTER_DETECTOR = 94
#: Science CCDs only; ids 189-204 are corner wavefront/guide sensors.
SCIENCE_DETECTORS = range(189)
CAMERA_FILE = lsst.utils.getPackageDir('obs_lsst') + '/policy/lsstCam.yaml'


def fetch_wcs_pairs(butler, day_obs, seq_num):
    """``raw.wcs`` and ``preliminary_visit_image.wcs`` for one exposure's science CCDs.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
    day_obs, seq_num : `int`

    Returns
    -------
    init_wcs, cal_wcs : `dict` [`int`, `lsst.afw.geom.SkyWcs`]
        Keyed by detector id; only detectors where the get succeeded.
    """
    init_wcs, cal_wcs = {}, {}
    for idet in SCIENCE_DETECTORS:
        data_id = {'instrument': 'LSSTCam', 'detector': idet, 'day_obs': day_obs, 'seq_num': seq_num}
        try:
            init_wcs[idet] = butler.get('raw.wcs', data_id)
        except LookupError:
            pass
        try:
            w = butler.get('preliminary_visit_image.wcs', data_id)
            if w is not None:
                cal_wcs[idet] = w
        except LookupError:
            pass
    return init_wcs, cal_wcs


def detector_offsets(camera, init_wcs, cal_wcs, day_obs, seq_num):
    """Per-CCD offset between the init and calibrated WCS, at the CCD center.

    Parameters
    ----------
    camera : `lsst.afw.cameraGeom.Camera`
    init_wcs, cal_wcs : `dict` [`int`, `lsst.afw.geom.SkyWcs`]
    day_obs, seq_num : `int`

    Returns
    -------
    df : `pandas.DataFrame`
        One row per detector common to both: ``idet``, ``fpx``, ``fpy`` [mm],
        ``fpr`` [mm], ``fptheta`` [deg], ``dx``, ``dy`` [pix, init center
        minus the init pixel position of the calibrated-WCS sky position --
        i.e. calibrated minus init, in pixels], ``init_pixscale``,
        ``cal_pixscale`` [arcsec/pix, at the CCD center].
    """
    rows = []
    for idet, initwcs in init_wcs.items():
        if idet not in cal_wcs:
            continue
        calwcs = cal_wcs[idet]
        det = camera[idet]
        center = det.getBBox().getCenter()
        cal_radec = calwcs.pixelToSky(center)
        init_center = initwcs.skyToPixel(cal_radec)
        delta = center - init_center
        fpx, fpy = pixel_to_focal(center.getX(), center.getY(), det)
        fptheta = AAngle(np.arctan2(fpy[0], fpx[0]), unit='radian').wrap_at(360 * u.deg).deg
        rows.append(dict(
            day_obs=day_obs, seq_num=seq_num, idet=idet,
            fpx=fpx[0], fpy=fpy[0], fpr=float(np.hypot(fpx[0], fpy[0])), fptheta=fptheta,
            dx=delta.getX(), dy=delta.getY(),
            init_pixscale=initwcs.getPixelScale(center).asArcseconds(),
            cal_pixscale=calwcs.getPixelScale(center).asArcseconds(),
        ))
    return pd.DataFrame(rows)


def radial_fit(df):
    """RANSAC fit of the mean-subtracted offset length against focal-plane radius.

    Mean-subtracts (dx, dy) over the exposure's detectors first -- that mean is the
    per-CCD boresight offset, covered by ``astrometry/pointing_residuals`` -- then fits
    the residual length against radius: the radial term this study salvages.

    Parameters
    ----------
    df : `pandas.DataFrame`
        One exposure's `detector_offsets` output.

    Returns
    -------
    result : `dict`
        ``slope`` [pix/mm], ``slope_err`` [pix/mm], ``theta0`` [deg, the
        focal-plane angle where the mean-subtracted offset changes sign],
        ``mean_dx``, ``mean_dy`` [pix].
    """
    mean_dx, mean_dy = float(df.dx.mean()), float(df.dy.mean())
    dx_off, dy_off = df.dx - mean_dx, df.dy - mean_dy
    dlen = np.hypot(dx_off, dy_off)
    dtheta = AAngle(np.arctan2(dy_off, dx_off), unit='radian').wrap_at(360 * u.deg).deg
    x = df.fpr.to_numpy().reshape(-1, 1)
    _ransac, slope, _b, slope_err, _berr = fit_linear_ransac(x, dlen.to_numpy())
    theta0 = float(df.fptheta.to_numpy()[np.argsort(dtheta)[:5]].mean())
    return dict(mean_dx=mean_dx, mean_dy=mean_dy, slope=float(slope), slope_err=float(slope_err),
                theta0=theta0)


def even_quartic(r, c0, c2, c4):
    """Plate scale vs focal-plane radius `r` [mm], even powers only [arcsec/mm]."""
    return c0 + c2 * r ** 2 + c4 * r ** 4


def fit_plate_scale_radius(df, col):
    """Fit plate scale vs focal-plane radius to an even quartic.

    Odd terms are fixed at zero, matching the axisymmetric radial-distortion
    convention of the camera's own ``FieldAngle`` transform.

    Parameters
    ----------
    df : `pandas.DataFrame`
        Pooled `detector_offsets` rows, any number of exposures.
    col : `str`
        ``'init_pixscale'`` or ``'cal_pixscale'`` [arcsec/pix].

    Returns
    -------
    result : `lmfit.model.ModelResult`
        ``c0`` is the plate scale at the center [arcsec/mm]; `c2`, `c4`
        carry the radial falloff.
    """
    y = (df[col] / PIXEL_SIZE_MM).to_numpy()
    model = Model(even_quartic)
    params = model.make_params(c0=20.0, c2=0.0, c4=0.0)
    return model.fit(y, params, r=df.fpr.to_numpy())


def corrected_wcs_check(butler, camera, day_obs, seq_num, plate_scale_arcsec_mm):
    """Corner-by-corner residual of a corrected initial WCS against the calibrated WCS.

    Builds one corrected camera (`wcs_geom.mk_new_camera`, same CCD layout, one adjusted
    overall plate scale) and one corrected boresight + orientation (from the center
    detector's calibrated-minus-init offset), then compares every detector corner's sky
    position -- against the calibrated WCS, and against the uncorrected ``raw.wcs`` for
    the same corners.

    Parameters
    ----------
    butler : `lsst.daf.butler.Butler`
    camera : `lsst.afw.cameraGeom.Camera`
        Stock camera, for the uncorrected comparison.
    day_obs, seq_num : `int`
    plate_scale_arcsec_mm : `float`
        Plate scale to build the corrected camera with, arcsec/mm.

    Returns
    -------
    cdf : `pandas.DataFrame`
        One row per detector corner: ``idet``, ``fpx``, ``fpy`` [mm],
        ``dra_corr``, ``ddec_corr`` [arcsec, calibrated minus corrected],
        ``dra_init``, ``ddec_init`` [arcsec, calibrated minus raw.wcs].
    """
    init_wcs, cal_wcs = fetch_wcs_pairs(butler, day_obs, seq_num)
    if CENTER_DETECTOR not in cal_wcs or CENTER_DETECTOR not in init_wcs:
        raise RuntimeError(f'center detector {CENTER_DETECTOR} missing for {day_obs} seq_num {seq_num}')

    data_id = {'instrument': 'LSSTCam', 'detector': CENTER_DETECTOR, 'day_obs': day_obs, 'seq_num': seq_num}
    visit_info = butler.get('raw.visitInfo', data_id)

    center = camera[CENTER_DETECTOR].getBBox().getCenter()
    calwcs0, initwcs0 = cal_wcs[CENTER_DETECTOR], init_wcs[CENTER_DETECTOR]
    cal_radec0, init_radec0 = calwcs0.pixelToSky(center), initwcs0.pixelToSky(center)
    delta_ra = cal_radec0.getRa() - init_radec0.getRa()
    delta_dec = cal_radec0.getDec() - init_radec0.getDec()
    delta_rot = calwcs0.getRelativeRotationToWcs(initwcs0).wrapNear(geom.Angle(0.0))

    boresight = visit_info.getBoresightRaDec()
    new_boresight = SpherePoint(boresight.getRa() + delta_ra, boresight.getDec() + delta_dec)
    new_orientation = visit_info.getBoresightRotAngle() + delta_rot

    new_camera = mk_new_camera(CAMERA_FILE, plate_scale=geom.Angle(plate_scale_arcsec_mm, geom.arcseconds))

    rows = []
    for idet, calwcs in cal_wcs.items():
        new_det = new_camera[idet]
        corr_wcs = createInitialSkyWcsFromBoresight(new_boresight, new_orientation, new_det, flipX=False)
        initwcs = init_wcs.get(idet)
        for corner in new_det.getBBox().getCorners():
            fpx, fpy = pixel_to_focal(corner.getX(), corner.getY(), new_det)
            p = Point2D(corner)
            radec_cal = calwcs.pixelToSky(p)
            radec_corr = corr_wcs.pixelToSky(p)
            row = dict(
                idet=idet, fpx=float(fpx[0]), fpy=float(fpy[0]),
                dra_corr=(radec_cal.getRa() - radec_corr.getRa()).asArcseconds(),
                ddec_corr=(radec_cal.getDec() - radec_corr.getDec()).asArcseconds(),
            )
            if initwcs is not None:
                radec_init = initwcs.pixelToSky(p)
                row['dra_init'] = (radec_cal.getRa() - radec_init.getRa()).asArcseconds()
                row['ddec_init'] = (radec_cal.getDec() - radec_init.getDec()).asArcseconds()
            rows.append(row)
    return pd.DataFrame(rows), dict(delta_ra_arcsec=delta_ra.asArcseconds(),
                                    delta_dec_arcsec=delta_dec.asArcseconds(),
                                    delta_rot_arcsec=delta_rot.asArcseconds())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--day-obs', type=int, default=20250519)
    parser.add_argument('--seq-nums', type=int, nargs='+', default=[200, 300, 400])
    parser.add_argument('--check-seq-num', type=int, default=500)
    args = parser.parse_args()

    run = study_run('wcs/guider_wcs_platescale', 'radial_platescale')
    camera = LsstCam.getCamera()
    butler = Butler(REPO, collections=COLLECTIONS)

    per_exposure = []
    offsets = []
    for seq_num in args.seq_nums:
        init_wcs, cal_wcs = fetch_wcs_pairs(butler, args.day_obs, seq_num)
        df = detector_offsets(camera, init_wcs, cal_wcs, args.day_obs, seq_num)
        n_init, n_cal, n_both = len(init_wcs), len(cal_wcs), len(df)
        print(f'day_obs={args.day_obs} seq_num={seq_num}: raw.wcs {n_init}/189, '
              f'preliminary_visit_image.wcs {n_cal}/189, both {n_both}/189')
        if n_both < 20:
            continue
        rf = radial_fit(df)
        print(f'  radial slope = {rf["slope"]:.4f} +- {rf["slope_err"]:.4f} pix/mm, '
              f'theta0 = {rf["theta0"]:.1f} deg, '
              f'mean offset = ({rf["mean_dx"]:.2f}, {rf["mean_dy"]:.2f}) pix')
        per_exposure.append(dict(seq_num=seq_num, **rf, n=n_both))
        offsets.append(df)

    if not offsets:
        raise RuntimeError('no exposure had enough common detectors for a radial fit')
    pooled = pd.concat(offsets, ignore_index=True)

    fit_init = fit_plate_scale_radius(pooled, 'init_pixscale')
    fit_cal = fit_plate_scale_radius(pooled, 'cal_pixscale')
    print('Plate scale vs radius, even quartic [arcsec/mm]:')
    print(f'  init: c0={fit_init.params["c0"].value:.4f}+-{fit_init.params["c0"].stderr or float("nan"):.4f}, '
          f'c2={fit_init.params["c2"].value:.3g}, c4={fit_init.params["c4"].value:.3g}')
    print(f'  cal:  c0={fit_cal.params["c0"].value:.4f}+-{fit_cal.params["c0"].stderr or float("nan"):.4f}, '
          f'c2={fit_cal.params["c2"].value:.3g}, c4={fit_cal.params["c4"].value:.3g}')

    check_ok = True
    try:
        cdf, bore = corrected_wcs_check(butler, camera, args.day_obs, args.check_seq_num,
                                        plate_scale_arcsec_mm=fit_cal.params['c0'].value)
    except Exception as exc:  # noqa: BLE001 -- report and keep the fit results
        print(f'corrected-WCS check failed for seq_num {args.check_seq_num}: {exc!r}')
        check_ok = False

    pdf_path = run.path / 'radial_platescale.pdf'
    with PdfPages(pdf_path) as pdf:
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis('off')
        lines = [
            'Guider WCS radial plate-scale fit',
            f'day_obs {args.day_obs}, seq_nums {args.seq_nums}, check seq_num {args.check_seq_num}',
            f'collections: {COLLECTIONS} on {REPO}',
            '',
            'raw.wcs (boresight-only initial WCS) vs preliminary_visit_image.wcs (calibrated),',
            'per science CCD. The mean per-CCD offset is pointing error -- see',
            'astrometry/pointing_residuals. Plotted here: the radial residual after that',
            'mean is removed, and the plate scale vs focal-plane radius.',
            '',
        ]
        for row in per_exposure:
            lines.append(f'seq_num {row["seq_num"]}: n={row["n"]}, '
                          f'radial slope {row["slope"]:.4f}+-{row["slope_err"]:.4f} pix/mm, '
                          f'theta0 {row["theta0"]:.1f} deg')
        lines += ['', f'init plate scale at center: {fit_init.params["c0"].value:.4f} arcsec/mm',
                  f'cal plate scale at center: {fit_cal.params["c0"].value:.4f} arcsec/mm']
        if check_ok:
            lines += ['', f'corrected-WCS check (seq_num {args.check_seq_num}):',
                      f'boresight correction: dRA={bore["delta_ra_arcsec"]:.2f} arcsec, '
                      f'dDec={bore["delta_dec_arcsec"]:.2f} arcsec, '
                      f'dRot={bore["delta_rot_arcsec"]:.2f} arcsec',
                      f'median |residual| after correction: '
                      f'{np.median(np.hypot(cdf.dra_corr, cdf.ddec_corr)):.3f} arcsec, '
                      f'before (raw.wcs): {np.median(np.hypot(cdf.dra_init, cdf.ddec_init)):.2f} arcsec']
        ax.text(0.02, 0.98, '\n'.join(lines), va='top', ha='left', fontsize=10, family='monospace',
               transform=ax.transAxes)
        pdf.savefig(fig)
        plt.close(fig)

        for row, df in zip(per_exposure, offsets):
            mean_dx, mean_dy = row['mean_dx'], row['mean_dy']
            fig, ax = plt.subplots(figsize=(7, 7))
            q = ax.quiver(df.fpx, df.fpy, df.dx - mean_dx, df.dy - mean_dy, headwidth=2, alpha=0.6)
            ax.quiverkey(q, X=0.1, Y=0.95, U=5.0, label='5 pix', labelpos='E')
            ax.set_aspect('equal')
            ax.set_xlabel('X focal plane [mm]')
            ax.set_ylabel('Y focal plane [mm]')
            ax.set_title(f'Mean-subtracted offset (cal - init), seq_num {row["seq_num"]}')
            pdf.savefig(fig)
            plt.close(fig)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(pooled.fpr, pooled.init_pixscale / PIXEL_SIZE_MM, s=4, label='init WCS', alpha=0.5)
        ax.scatter(pooled.fpr, pooled.cal_pixscale / PIXEL_SIZE_MM, s=4, label='calibrated WCS', alpha=0.5)
        r_fit = np.linspace(0, pooled.fpr.max(), 200)
        ax.plot(r_fit, fit_init.eval(r=r_fit), color='C0')
        ax.plot(r_fit, fit_cal.eval(r=r_fit), color='C1')
        ax.set_xlabel('Focal plane radius [mm]')
        ax.set_ylabel('Plate scale [arcsec/mm]')
        ax.set_title(f'Plate scale vs radius, {len(args.seq_nums)} exposures, day_obs {args.day_obs}')
        ax.legend()
        pdf.savefig(fig)
        plt.close(fig)

        if check_ok:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
            q0 = axes[0].quiver(cdf.fpx, cdf.fpy, cdf.dra_init, cdf.ddec_init, headwidth=2, alpha=0.6)
            axes[0].quiverkey(q0, X=0.1, Y=0.95, U=30.0, label='30 arcsec', labelpos='E')
            axes[0].set_title('raw.wcs - calibrated (uncorrected)')
            q1 = axes[1].quiver(cdf.fpx, cdf.fpy, cdf.dra_corr, cdf.ddec_corr, headwidth=2, alpha=0.6)
            axes[1].quiverkey(q1, X=0.1, Y=0.95, U=1.0, label='1 arcsec', labelpos='E')
            axes[1].set_title('corrected WCS - calibrated')
            for ax in axes:
                ax.set_aspect('equal')
                ax.set_xlabel('X focal plane [mm]')
            axes[0].set_ylabel('Y focal plane [mm]')
            fig.suptitle(f'seq_num {args.check_seq_num}: boresight + one plate-scale correction')
            pdf.savefig(fig)
            plt.close(fig)

    pooled.to_csv(run.path / 'detector_offsets.csv', index=False)
    print(f'wrote {pdf_path}')


if __name__ == '__main__':
    main()
