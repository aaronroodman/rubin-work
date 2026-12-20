"""Four-point spider dither pattern for a guider/ROI pointing.

Lifted from ``Survey/spider_onsky.ipynb`` (`get_spider_points`), where it was
used to lay out a 3.5 deg Alt/Az spider dither and track how its sky
footprint rotates with the parallactic angle over a night.
"""

import numpy as np
import astropy.units as u
from astropy.coordinates import AltAz, SkyCoord


def get_spider_points(ra, dec, time, location):
    """Four dither points offset by half the spider diagonal in Alt/Az.

    The input pointing is converted to Alt/Az, offset by
    ``(3.5 deg / 2) / sqrt(2)`` along each Alt/Az diagonal direction (the
    corners of a square spider pattern 3.5 deg across), then converted back
    to RA/Dec.

    Parameters
    ----------
    ra, dec : `astropy.units.Quantity`
        Pointing centre, ICRS.
    time : `astropy.time.Time`
        Observation time for the Alt/Az transform.
    location : `astropy.coordinates.EarthLocation`
        Observer location.

    Returns
    -------
    ra_positions, dec_positions : `list` [`float`]
        RA, Dec in degrees for [centre, +x+y, -x+y, -x-y, +x-y] corners,
        where x, y are the Alt/Az offset directions.
    """
    radec_coord = SkyCoord(ra=ra, dec=dec, frame="icrs")
    altaz_frame = AltAz(obstime=time, location=location)
    initial_coord = radec_coord.transform_to(altaz_frame)

    dsep = (3.5 / 2.0) * u.deg / np.sqrt(2.0)
    offsets = [(dsep, dsep), (-dsep, dsep), (-dsep, -dsep), (dsep, -dsep)]
    altaz_positions = [initial_coord] + [
        initial_coord.spherical_offsets_by(dx, dy) for dx, dy in offsets
    ]

    sky_positions = [c.transform_to("icrs") for c in altaz_positions]
    ra_positions = [p.ra.degree for p in sky_positions]
    dec_positions = [p.dec.degree for p in sky_positions]
    return ra_positions, dec_positions
