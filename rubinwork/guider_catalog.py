"""Guide-star catalog match: the star the TCS chose for each guider ROI.

Wraps the production ROI selection, `lsst.ts.observatory.control.utils.extras.guider_roi.
GuiderROIs` (``ts_observatory_control``, a local clone on the stack's path), so the
selection is exactly the TCS's. That class reads the Monster guide-star catalog and the
vignetting correction from the summit Butler; `CsvGuiderROIs` reads the same catalog from
Shuang Liang's HEALPix CSV files (nside 32, the files the summit ingest loads) and the
vignetting curve from its ``.npz`` source.

`match_visit` gives, per guider, the TCS star's catalog magnitudes, its vignetting
magnitude change and its amplifier position, and checks that the star found in the stamps
is that star.
"""

import pathlib

import numpy as np

__all__ = ["CATALOG_DIR", "VIGNETTING_NPZ", "CsvGuiderROIs", "make_guider_rois",
           "match_visit"]

CATALOG_DIR = "/sdf/home/s/shuang92/rubin-user/Monster_guide"
# Made by optics/vignetting_vs_angle; a committed copy.
VIGNETTING_NPZ = pathlib.Path(__file__).resolve().parent / "vignetting_vs_angle.npz"
MATCH_PX = 20.0   # found star within this of the TCS position, amplifier pixels


def make_guider_rois():
    """A `CsvGuiderROIs`; the class is built lazily so importing needs no TCS package."""
    import healpy as hp
    from astropy.table import Table
    from lsst.ts.observatory.control.utils.extras.guider_roi import GuiderROIs
    from lsst.ts.observatory.control.utils.extras.vignetting_correction import (
        VignettingCorrection)

    class _Csv(GuiderROIs):
        _cache = {}

        def _init_healpix(self):
            self.healpix_level, self.nside = 5, 32
            self.healpix_dim = "healpix5"
            self.npix = hp.nside2npix(self.nside)

        def _register_storage_classes(self):
            pass

        def _init_vignetting_correction(self):
            self.vignetting_correction_obj = VignettingCorrection.from_npz_file(VIGNETTING_NPZ)

        def _get_catalog_data_from_butler(self, hp_indices):
            out = []
            for i in (int(i) for i in hp_indices):
                if i not in self._cache:
                    self._cache[i] = Table.read(f"{CATALOG_DIR}/{i // 100}/{i}.csv",
                                                format="ascii.csv")
                if len(self._cache[i]):
                    out.append(self._cache[i])
            return out

    global CsvGuiderROIs
    CsvGuiderROIs = _Csv
    return _Csv(catalog_name="monster_guide_csv", vignetting_dataset="npz",
                collection=None, repo_name="LSSTCam")


CsvGuiderROIs = None  # set by make_guider_rois


def match_visit(groi, record, roi_size, roi_time, found):
    """TCS guide star per guider for one exposure, matched to the stars found.

    Parameters
    ----------
    groi : `CsvGuiderROIs`
        From `make_guider_rois`.
    record : `lsst.daf.butler.DimensionRecord`
        The exposure record (``tracking_ra``, ``tracking_dec``, ``sky_angle`` in deg,
        ``physical_filter``).
    roi_size, roi_time : `int`
        ``ROIROWS`` (px) and ``ROIMILLI`` (ms) of the exposure.
    found : `dict`
        ``det_name -> (amp, amp_col, amp_row)`` of the star found in each guider's stamps,
        amplifier readout pixels (``ROICOL + star_col``, ``ROIROW + star_row``).

    Returns
    -------
    rows : `list` of `dict`
        One per guider the TCS chose a star for: ``det_name``, ``band``, ``tcs_amp``,
        ``tcs_amp_col``, ``tcs_amp_row`` (px), ``mag_band``, ``gaia_g``, ``vig_dmag``
        (mag), ``dangle_deg`` (from boresight), ``match_dist_px`` and ``matched``.
    """
    band = record.physical_filter[0]
    _, stars = groi.get_guider_rois(ra=record.tracking_ra, dec=record.tracking_dec,
                                    sky_angle=record.sky_angle, roi_size=roi_size,
                                    roi_time=roi_time, band=band)
    rows = []
    for s in stars:
        det = str(s["ccdName"])
        d = dict(det_name=det, band=band, tcs_amp=str(s["ampName"]),
                 tcs_amp_col=float(s["ampX"]), tcs_amp_row=float(s["ampY"]),
                 mag_band=float(s[f"mag_{band}"]) if f"mag_{band}" in s.colnames else np.nan,
                 gaia_g=float(s["gaia_G"]), vig_dmag=float(s["delta_mag"]),
                 dangle_deg=float(s["dangle_boresight"]))
        f = found.get(det)
        if f is None or f[0] != d["tcs_amp"]:
            d.update(match_dist_px=np.nan, matched=False)
        else:
            dist = float(np.hypot(f[1] - d["tcs_amp_col"], f[2] - d["tcs_amp_row"]))
            d.update(match_dist_px=dist, matched=dist < MATCH_PX)
        rows.append(d)
    return rows
