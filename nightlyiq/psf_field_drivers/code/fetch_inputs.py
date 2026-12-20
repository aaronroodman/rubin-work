"""Assemble one row per exposure with the psf_field targets and every candidate driver.

Writes ``output/cache/inputs.parquet`` (overwritten on each run), one row per exposure
with a ``psf_field`` ε fit:

- value-added ``visit_telemetry``: ``pf_*``, sonic anemometers, wind, louvers, camera
  temperatures, M1M3 gradients, and ``m1m3_thermal_r2`` summaries;
- ``optical_state``: the 22/12 states ``v22_12__batoid__consdb_v1`` (prefix ``cdb_``) and
  ``v22_12__miw__d14s_rso1224`` (prefix ``d14_``). Columns: v-modes ``v1..v12``, the 22
  active DOF, ``resid_rms_um`` and ``fwhm_cwfs_arcsec``;
- ConsDB: exposure metadata, transformed-EFD temperatures, observation reason, AOS_FWHM
  and donut blur;
- corner wavefront, OCS [µm of wavefront], corner-major in R00, R04, R40, R44 order:
  - ConsDB: ``cdbtot_z{j}_{raft}`` (total) and ``cdbdev_z{j}_{raft}`` (minus the ts_ofc
    v13 batoid intrinsic), the input of the ConsDB state;
  - d14s (``cwfs_science`` ``d14-sparse_rso1224``): ``d14tot_z{j}_{raft}`` and
    ``d14dev_z{j}_{raft}`` (minus the MIW ``d14s-A_50_34_i_fsm_with22_5rot``), the
    input of the d14s state.

ConsDB is read one month at a time.

    python nightlyiq/psf_field_drivers/code/fetch_inputs.py
"""
import pathlib
import time

import numpy as np
import pandas as pd

from rubinwork import aos_state
from rubinwork.common.telemetry_clients import make_consdb_client
from rubinwork.products.value_added import reader
from rubinwork.products.value_added.builders import build_optical_state as bos

VA_BUILD = 'live'
CDB_STATE = 'v22_12__batoid__consdb_v1'
D14_STATE = 'v22_12__miw__d14s_rso1224'
D14_SOURCE = 'd14-sparse_rso1224@20261202'
D14_MIW = 'd14s-A_50_34_i_fsm_with22_5rot@20261203'
D14_SMATRIX = 'sparse_with22@20261114'
RAFTS = [s[:3] for s in aos_state.SENSOR_NAMES]
DOF22 = list(aos_state.DOF_SETS['standard_22'])
CACHE = pathlib.Path(__file__).resolve().parents[1] / 'output' / 'cache'
VA_PREFIX = ('pf_', 'sonic', 'cam_', 'louvers_', 'm1m3_x_grad', 'm1m3_y_grad',
             'm1m3_z_grad', 'm1m3_radial_grad', 'm1m3_ims_', 'pointing_')
VA_COLS = ('wind_speed_ms', 'wind_dir_deg', 'into_wind_deg', 'azimuth_deg',
           'min_after_twilight')
R2_COLS = ('m1m3_r2_coeff_c', 'm1m3_mean_temp_c', 'm1m3_std_temp_c', 'm1m3_range_temp_c',
           'm1_mean_temp_c', 'm3_mean_temp_c')
IQ_COLS = ('aos_fwhm', 'donut_blur_fwhm', 'psf_sigma_median')


def corner_cols(prefix, noll):
    return [f'{prefix}_z{j}_{r}' for r in RAFTS for j in noll]


def value_added(db):
    con = reader.open_db(db)
    try:
        all_cols = [r[0] for r in con.execute('DESCRIBE visit_telemetry').fetchall()]
        cols = [c for c in all_cols if c.startswith(VA_PREFIX) or c in VA_COLS]
        va = con.execute(f'SELECT visit_id, day_obs, seq_num, {", ".join(cols)} '
                         f'FROM visit_telemetry WHERE pf_eps_a00_re IS NOT NULL').df()
        r2 = con.execute(f'SELECT visit_id, {", ".join(R2_COLS)} '
                         f'FROM m1m3_thermal_r2').df()
    finally:
        con.close()
    va = va.merge(r2, on='visit_id', how='left')
    for vid, tag in ((CDB_STATE, 'cdb'), (D14_STATE, 'd14')):
        st = reader.optical_state(vid, db_path=db)
        keep = (['visit_id', 'resid_rms_um', 'fwhm_cwfs_arcsec']
                + [f'v{k}' for k in range(1, 13)] + [f'dof{k}' for k in DOF22])
        st = st[[c for c in keep if c in st.columns]]
        st.columns = ['visit_id'] + [f'{tag}_{c}' for c in st.columns[1:]]
        va = va.merge(st, on='visit_id', how='left')
    return va


def consdb_month(cdb, va_m):
    """Metadata, temperatures, IQ and the ConsDB corner wavefront for one month."""
    out = reader.join_consdb(va_m[['visit_id', 'day_obs', 'seq_num']],
                             groups=('meta', 'thermal'), cdb=cdb)
    days = ', '.join(str(d) for d in sorted(va_m.day_obs.unique()))
    iq = cdb.query(
        f'SELECT e.exposure_id AS visit_id, e.observation_reason, '
        f'{", ".join("q." + c for c in IQ_COLS)} '
        f'FROM cdb_lsstcam.exposure e '
        f'LEFT JOIN cdb_lsstcam.visit1_quicklook q ON q.visit_id = e.exposure_id '
        f'WHERE e.day_obs IN ({days})').to_pandas()
    for c in IQ_COLS:
        iq[c] = pd.to_numeric(iq[c], errors='coerce')
    iq['visit_id'] = iq['visit_id'].astype('int64')
    out = out.merge(iq, on='visit_id', how='left')

    noll = aos_state.ZK_NOLL
    dev, tot = [], []
    for _day, g in out.groupby('day_obs'):
        z_dev, _n, opd = bos.measured_deviation(
            cdb, g.visit_id.to_numpy('int64'), g.band.tolist(),
            g.rotator_angle_deg.to_numpy(float), 'batoid', noll, cache=CACHE_INTR)
        dev.append(pd.DataFrame(z_dev, index=g.index, columns=corner_cols('cdbdev', noll)))
        tot.append(pd.DataFrame(opd, index=g.index, columns=corner_cols('cdbtot', noll)))
    return pd.concat([out, pd.concat(dev), pd.concat(tot)], axis=1)


CACHE_INTR = {}


def d14s(meta):
    """d14s corner totals and MIW deviations, aligned to `meta` rows."""
    from rubinwork.miw_corner import MiwCornerLookup
    from rubinwork.products import catalog
    from rubinwork.miw_corner import DECOMP_FILE
    se, _ = bos.build_state_estimator('22_12', bos.FITTED_SMATRIX_PREFIX + D14_SMATRIX)
    noll = [int(j) for j in se.ofc_data.zn_selected]
    v, b = bos._split_spec(D14_MIW)
    look = MiwCornerLookup(mi_name='miw:' + D14_MIW,
                           path=catalog.path('miw', v, b) / DECOMP_FILE)
    dev = bos.CwfsScienceDeviation(D14_SOURCE, noll, miw_lookup=look)
    z, _n, opd = dev(meta.visit_id.to_numpy('int64'),
                     meta.rotator_angle_deg.to_numpy(float))
    return pd.concat([pd.DataFrame(z, index=meta.index, columns=corner_cols('d14dev', noll)),
                      pd.DataFrame(opd, index=meta.index,
                                   columns=corner_cols('d14tot', noll))], axis=1)


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    db = reader.catalog_db_path(build=VA_BUILD)
    t0 = time.time()
    va = value_added(db)
    print(f'value-added: {len(va)} exposures, {va.shape[1]} columns '
          f'({time.time() - t0:.0f} s)')
    cdb = make_consdb_client('auto')
    parts = []
    for month, g in va.groupby(va.day_obs // 100):
        parts.append(consdb_month(cdb, g))
        print(f'{month}: {len(g)} exposures ({time.time() - t0:.0f} s)', flush=True)
    c = pd.concat(parts, ignore_index=True)
    d = va.merge(c.drop(columns=['day_obs', 'seq_num']), on='visit_id', how='left')
    d = pd.concat([d, d14s(d)], axis=1)
    d.to_parquet(CACHE / 'inputs.parquet')
    n_c = int(np.isfinite(d[corner_cols('cdbdev', aos_state.ZK_NOLL)]).all(axis=1).sum())
    n_d = int(np.isfinite(d.filter(like='d14dev_')).all(axis=1).sum())
    print(f'wrote {CACHE / "inputs.parquet"}: {len(d)} exposures, {d.shape[1]} columns; '
          f'{n_c} with the ConsDB corner wavefront, {n_d} with d14s '
          f'({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
