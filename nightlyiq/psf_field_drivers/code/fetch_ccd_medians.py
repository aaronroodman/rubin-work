"""Per-exposure medians over CCDs of the ConsDB PSF shape moments, pixel and Az/El frames.

Writes ``output/cache/ccd_medians.parquet``, one row per exposure. Uses the 181 CCDs of
`rubinwork.psf_field` (corner CCDs dropped). For each quantity the median over CCDs of
the real and imaginary parts is taken separately (``_1``, ``_2``), and ``_mag`` is
hypot of the two medians:

- ``eps``: ε = (Ixx − Iyy + 2i·Ixy)/T, dimensionless;
- ``teps``: Tε = Ixx − Iyy + 2i·Ixy [arcsec²], T = Ixx + Iyy;
- ``coma``, ``tref``, ``e4``: HSM standardized moments (spin 1, 3, 2), dimensionless;
- ``kurt`` (real) and ``t`` (T [arcsec²]).

Frames: ``pix`` is the CCD pixel frame, the moments as ConsDB stores them (T in
arcsec² with 0.2 arcsec/pixel); ``azel`` maps them with the camera Jacobian and the
rotator angle to Az/El (+x azimuth, +y elevation), as `rubinwork.psf_field` does.

    python nightlyiq/psf_field_drivers/code/fetch_ccd_medians.py [--day-obs 20260415]
"""
import argparse
import pathlib
import time

import numpy as np
import pandas as pd

from rubinwork import psf_field
from rubinwork.common.telemetry_clients import make_consdb_client
from rubinwork.psf_shape import azel_rotation

CACHE = pathlib.Path(__file__).resolve().parents[1] / 'output' / 'cache'
COLS = ('psf_ixx', 'psf_iyy', 'psf_ixy', 'psf_coma_1', 'psf_coma_2', 'psf_trefoil_1',
        'psf_trefoil_2', 'psf_e4_1', 'psf_e4_2', 'psf_kurtosis')
PIX_ARCSEC = 0.2


def night_ccd(cdb, day):
    q = (f'SELECT c.visit_id, c.detector, {", ".join("q." + c for c in COLS)} '
         f'FROM cdb_lsstcam.ccdvisit1 c '
         f'JOIN cdb_lsstcam.ccdvisit1_quicklook q ON q.ccdvisit_id = c.ccdvisit_id '
         f'JOIN cdb_lsstcam.visit1 v ON v.visit_id = c.visit_id '
         f'WHERE v.day_obs = {day}')
    ccd = cdb.query(q).to_pandas()
    rot = cdb.query(
        f'SELECT q.visit_id, q.physical_rotator_angle FROM cdb_lsstcam.visit1_quicklook q '
        f'JOIN cdb_lsstcam.visit1 v ON v.visit_id = q.visit_id '
        f'WHERE v.day_obs = {day}').to_pandas()
    for c in COLS:
        ccd[c] = pd.to_numeric(ccd[c], errors='coerce')
    ccd['visit_id'] = ccd['visit_id'].astype('int64')
    rot = dict(zip(rot['visit_id'].astype('int64'),
                   pd.to_numeric(rot['physical_rotator_angle'], errors='coerce')))
    return ccd, rot


def medians(g, rot_deg, geom):
    """Median-over-CCD row for one exposure (see the module docstring for the columns)."""
    det = g['detector'].astype(int).to_numpy()
    use = np.isin(det, list(geom)) & ~np.isin(det, psf_field.CORNER_DETECTORS)
    g, det = g[use], det[use]
    v = {c: g[c].to_numpy(float) for c in COLS}
    psi = psf_field.azel_angle(rot_deg)
    rot = azel_rotation(rot_deg)
    jac = np.array([geom[d]['jac'] for d in det]).reshape(-1, 2, 2)
    m_pix = np.stack([np.stack([v['psf_ixx'], v['psf_ixy']], -1),
                      np.stack([v['psf_ixy'], v['psf_iyy']], -1)], -2)
    m = rot @ jac @ m_pix @ np.transpose(jac, (0, 2, 1)) @ rot.T
    s2 = PIX_ARCSEC ** 2
    teps_pix = s2 * (v['psf_ixx'] - v['psf_iyy'] + 2j * v['psf_ixy'])
    t_pix = s2 * (v['psf_ixx'] + v['psf_iyy'])
    teps_az = (m[:, 0, 0] - m[:, 1, 1]) + 2j * m[:, 0, 1]
    t_az = m[:, 0, 0] + m[:, 1, 1]
    coma = v['psf_coma_1'] + 1j * v['psf_coma_2']
    tref = v['psf_trefoil_1'] + 1j * v['psf_trefoil_2']
    e4 = v['psf_e4_1'] + 1j * v['psf_e4_2']
    with np.errstate(invalid='ignore', divide='ignore'):
        q = {'pix': {'eps': teps_pix / t_pix, 'teps': teps_pix, 'coma': coma, 'tref': tref,
                     'e4': e4},
             'azel': {'eps': teps_az / t_az, 'teps': teps_az,
                      'coma': np.exp(1j * psi) * coma, 'tref': np.exp(3j * psi) * tref,
                      'e4': np.exp(2j * psi) * e4}}
    row = {'n_ccd': int(np.isfinite(t_pix).sum()), 'med_t': float(np.nanmedian(t_az)),
           'med_kurt': float(np.nanmedian(v['psf_kurtosis']))
           if np.isfinite(v['psf_kurtosis']).any() else np.nan}
    for frame, fields in q.items():
        for name, z in fields.items():
            ok = np.isfinite(z)
            if ok.sum() < 30:
                m1 = m2 = np.nan
            else:
                m1, m2 = float(np.median(z[ok].real)), float(np.median(z[ok].imag))
            row[f'med_{name}_{frame}_1'] = m1
            row[f'med_{name}_{frame}_2'] = m2
            row[f'med_{name}_{frame}_mag'] = float(np.hypot(m1, m2))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--day-obs', type=int, nargs='*', help='default: every inputs night')
    a = ap.parse_args()
    days = a.day_obs or sorted(pd.read_parquet(CACHE / 'inputs.parquet',
                                               columns=['day_obs']).day_obs.unique())
    cdb = make_consdb_client('auto')
    geom = psf_field.camera_geometry()
    rows, t0 = [], time.time()
    for i, day in enumerate(days):
        ccd, rot = night_ccd(cdb, int(day))
        for vid, g in ccd.groupby('visit_id'):
            r = rot.get(vid, np.nan)
            if not np.isfinite(r) or not np.isfinite(g['psf_ixx']).any():
                continue
            rows.append({'visit_id': vid, 'day_obs': int(day), **medians(g, float(r), geom)})
        if i % 20 == 0:
            print(f'{day}: {len(rows)} exposures so far ({time.time() - t0:.0f} s)',
                  flush=True)
    out = pd.DataFrame(rows)
    name = 'ccd_medians.parquet' if not a.day_obs else 'ccd_medians_test.parquet'
    out.to_parquet(CACHE / name)
    print(f'wrote {CACHE / name}: {len(out)} exposures ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
