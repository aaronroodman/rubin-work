"""Corner wavefront sensor (CWFS) Zernikes from ConsDB, as the fit's corner table.

The fit starts its v-mode amplitudes from the CWFS corner wavefront
(`vmode_fit.cwfs_vmode_amps`), which takes one row per corner: ``detector``
(e.g. ``R00_SW0``), ``thx_OCS``, ``thy_OCS`` (rad) and ``ztot_<i>`` (µm, total
OPD for Noll ``rubinwork.aos_state.ZK_NOLL[i]``). The Zernikes are ConsDB
``ccdvisit1_quicklook`` z4 to z26, the online values, available for every
on-sky visit. Corner positions are the SW0 detector centres from cameraGeom,
DVCS swapped to CCS and rotated to OCS by the camera rotator angle, matching
the star path in `data_fit.load_and_prep`.

Requires the LSST stack (cameraGeom) and ConsDB access.
"""
import numpy as np
import pandas as pd

from rubinwork import aos_state
from rubinwork.optatmo import frames

__all__ = ["fetch_consdb_corners", "corner_ocs_positions", "corner_table"]


def fetch_consdb_corners(visits, cdb=None):
    """ConsDB corner Zernikes, indexed by visit, columns ``z{noll}_{corner}`` (µm)."""
    if cdb is None:
        from rubinwork.common.telemetry_clients import make_consdb_client
        cdb = make_consdb_client(url='auto')
    out = []
    ids = [int(v) for v in visits]
    for i in range(0, len(ids), 500):
        out.append(aos_state.fetch_corner_zernikes_consdb(cdb, ids[i:i + 500]))
    return pd.concat(out) if out else pd.DataFrame()


def corner_ocs_positions(rot_deg, sign=1, cam=None):
    """OCS field positions (rad) of the corner SW0 sensor centres, by detector name."""
    import lsst.geom as geom
    from lsst.afw.cameraGeom import FIELD_ANGLE, PIXELS
    if cam is None:
        from lsst.obs.lsst import LsstCam
        cam = LsstCam.getCamera()
    pos = {}
    for det in aos_state.CORNERS:
        d = cam[int(det)]
        c = d.getBBox().getCenter()
        fa = d.getTransform(PIXELS, FIELD_ANGLE).applyForward(
            geom.Point2D(c.getX(), c.getY()))
        cx, cy = frames.dvcs_to_ccs_field(fa.getX(), fa.getY())
        tx, ty = frames.rotate_field(cx, cy, np.deg2rad(rot_deg), sign)
        pos[d.getName()] = (float(tx), float(ty))
    return pos


def corner_table(zk_row, rot_deg, sign=1, cam=None):
    """One visit's corner table from its `fetch_consdb_corners` row.

    Returns
    -------
    table : `pandas.DataFrame`
        ``detector``, ``thx_OCS``, ``thy_OCS`` (rad), ``ztot_<i>`` (µm); a
        corner with no Zernikes in ConsDB is left out.
    """
    recs = []
    for name, (tx, ty) in corner_ocs_positions(rot_deg, sign=sign, cam=cam).items():
        rec = {'detector': name, 'thx_OCS': tx, 'thy_OCS': ty}
        for i, noll in enumerate(aos_state.ZK_NOLL):
            col = f'z{noll}_{name}'
            rec[f'ztot_{i}'] = float(zk_row[col]) if col in zk_row.index else np.nan
        if np.isfinite([rec[f'ztot_{i}'] for i in range(len(aos_state.ZK_NOLL))]).any():
            recs.append(rec)
    return pd.DataFrame(recs)
