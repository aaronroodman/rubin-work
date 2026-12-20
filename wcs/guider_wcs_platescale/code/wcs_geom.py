"""Geometry helpers for the guider WCS plate-scale study.

Pixel <-> focal-plane transforms, RA/Dec to Az/Alt, a robust linear fit, and
construction of an LSSTCam camera object with an adjusted plate scale. Moved
in from ``~/notebooks/Commissioning/WCS/wcsutils.py``; local to this study
(nothing else in rubin-work imports these).
"""
import numpy as np
import yaml

import astropy.units as u
from astropy.coordinates import SkyCoord
import lsst.afw.cameraGeom as cameraGeom
import lsst.afw.geom as afwGeom
import lsst.geom as geom
from lsst.obs.base.yamlCamera import makeAmplifierList
from sklearn.linear_model import LinearRegression, RANSACRegressor
from sklearn.metrics import mean_squared_error


def radec_to_azalt(ra, dec, location, obstime):
    """ICRS RA/Dec to azimuth and altitude at one observatory and time.

    Parameters
    ----------
    ra, dec : `float`
        Position, deg.
    location : `astropy.coordinates.EarthLocation`
        Observatory location.
    obstime : `astropy.time.Time`
        Time of observation.

    Returns
    -------
    az, alt : `float`
        Azimuth and altitude, deg.
    """
    coord = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, obstime=obstime, location=location, frame='icrs')
    return coord.altaz.az.deg, coord.altaz.alt.deg


def focal_to_pixel(fpx, fpy, det):
    """Focal-plane position (DVCS, mm) to detector pixel coordinates.

    Parameters
    ----------
    fpx, fpy : `array_like`
        Focal-plane position, mm, DVCS (see https://lse-349.lsst.io/).
    det : `lsst.afw.cameraGeom.Detector`
        Detector of interest.

    Returns
    -------
    x, y : `numpy.ndarray`
        Pixel coordinates.
    """
    tx = det.getTransform(cameraGeom.FOCAL_PLANE, cameraGeom.PIXELS)
    x, y = tx.getMapping().applyForward(np.vstack((fpx, fpy)).astype(float))
    return x.ravel(), y.ravel()


def pixel_to_focal(x, y, det):
    """Detector pixel coordinates to focal-plane position (DVCS, mm).

    Parameters
    ----------
    x, y : `array_like`
        Pixel coordinates.
    det : `lsst.afw.cameraGeom.Detector`
        Detector of interest.

    Returns
    -------
    fpx, fpy : `numpy.ndarray`
        Focal-plane position, mm, DVCS.
    """
    tx = det.getTransform(cameraGeom.PIXELS, cameraGeom.FOCAL_PLANE)
    fpx, fpy = tx.getMapping().applyForward(np.vstack((x, y)).astype(float))
    return fpx.ravel(), fpy.ravel()


def fit_linear_ransac(x, y):
    """Robust linear fit ``y = slope*x + intercept`` by RANSAC.

    Parameters
    ----------
    x : `numpy.ndarray`, shape (n, 1)
        Independent variable.
    y : `array_like`, shape (n,)
        Dependent variable, same units as the fit is wanted in.

    Returns
    -------
    ransac : `sklearn.linear_model.RANSACRegressor`
        The fitted estimator, with ``inlier_mask_`` set.
    slope, intercept : `float`
        Fit parameters, in ``y`` units per `x` unit and in `y` units.
    slope_error, intercept_error : `float`
        Formal errors from the inlier residual scatter (not a full
        covariance fit -- adequate for an order-of-magnitude check).
    """
    ransac = RANSACRegressor(LinearRegression())
    ransac.fit(x, y)
    inlier_mask = ransac.inlier_mask_
    slope = ransac.estimator_.coef_[0]
    intercept = ransac.estimator_.intercept_
    y_pred = ransac.predict(x[inlier_mask])
    mse = mean_squared_error(y[inlier_mask], y_pred)
    slope_error = np.sqrt(mse / np.sum((x[inlier_mask] - np.mean(x[inlier_mask])) ** 2))
    intercept_error = slope_error * np.sqrt(np.mean(x[inlier_mask] ** 2))
    return ransac, slope, intercept, slope_error, intercept_error


def mk_new_camera(camera_file, plate_scale=None, radial_coeffs=None):
    """Build an LSSTCam camera object with an adjusted plate scale.

    Loads the stock ``lsstCam.yaml`` geometry (CCD positions, pixel sizes)
    and replaces the focal-plane-to-field-angle radial transform with one
    scaled to `plate_scale` -- a per-night correction from the radial fit.

    Parameters
    ----------
    camera_file : `str`
        Path to an ``lsstCam.yaml`` camera-geometry file, e.g.
        ``lsst.utils.getPackageDir('obs_lsst') + '/policy/lsstCam.yaml'``.
    plate_scale : `lsst.geom.Angle`, optional
        Plate scale at the focal-plane center; the file's own value if
        `None`.
    radial_coeffs : `numpy.ndarray`, optional
        Radial-distortion polynomial coefficients (dimensionless, the same
        convention as the file's ``transforms.FieldAngle.coeffs``); the
        file's own coefficients if `None`.

    Returns
    -------
    camera : `lsst.afw.cameraGeom.Camera`
        Camera with the adjusted radial transform; CCD layout unchanged.
    """
    with open(camera_file) as f:
        params = yaml.load(f, Loader=yaml.CLoader)

    camera_name = params['name']
    if plate_scale is None:
        plate_scale = geom.Angle(params['plateScale'], geom.arcseconds)
    ccd_params = params['CCDs']

    if radial_coeffs is None:
        radial_coeffs = np.array(params['transforms']['FieldAngle']['coeffs'])
    transform = afwGeom.makeRadialTransform(radial_coeffs * plate_scale.asRadians())

    detector_configs = []
    for name, ccd in ccd_params.items():
        cfg = cameraGeom.DetectorConfig()
        cfg.name = name
        cfg.id = ccd['id']
        cfg.serial = ccd['serial']
        cfg.detectorType = ccd['detectorType']
        cfg.bbox_x0, cfg.bbox_y0 = ccd['bbox'][0]
        cfg.bbox_x1, cfg.bbox_y1 = ccd['bbox'][1]
        cfg.pixelSize_x, cfg.pixelSize_y = ccd['pixelSize']
        cfg.transformDict.nativeSys = ccd['transformDict']['nativeSys']
        cfg.transformDict.transforms = None
        cfg.refpos_x, cfg.refpos_y = ccd['refpos']
        cfg.offset_x, cfg.offset_y, cfg.offset_z = ccd['offset']
        cfg.transposeDetector = ccd['transposeDetector']
        cfg.pitchDeg = ccd['pitch']
        cfg.yawDeg = ccd['yaw']
        cfg.rollDeg = ccd['roll']
        detector_configs.append(cfg)

    amplifier_dict = {name: makeAmplifierList(ccd) for name, ccd in ccd_params.items()}

    builder = cameraGeom.Camera.Builder(camera_name)
    builder.setPupilFactoryClass(cameraGeom.pupil.PupilFactory)
    builder.setTransformFromFocalPlaneTo(cameraGeom.FIELD_ANGLE, transform)
    for cfg in detector_configs:
        cameraGeom.addDetectorBuilderFromConfig(builder, cfg, amplifier_dict[cfg.name], transform)

    return builder.finish()
