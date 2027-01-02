"""Join the PSF-moment fits of one ``optatmo_fits`` variant to pointing, temperature,
wind and seeing telemetry, one row per visit.

Targets, per v-mode i (StateEstimator units, OCS): ``fit_v<i>`` (the fitted amplitude),
``cwfs_v<i>`` (the CWFS start of the fit) and ``dfit_v<i>`` (fit minus CWFS); the
fitted atmosphere ``atm_fwhm`` [arcsec], ``atm_g1`` and ``atm_g2`` (OCS, dimensionless;
OCS moves with the elevation axis, so its axes stay fixed against Az/El).

Telemetry: ``value_added`` ``visit_telemetry`` and ``m1m3_thermal_r2``; ConsDB
``efd_lsstcam.exposure_efd`` (dome and truss air temperatures, in-dome and outside wind,
through `rubinwork.common.consdb_efd`), ``cdb_lsstcam.exposure`` (elevation, weather
tower, DIMM) and ``cdb_lsstcam.visit1_quicklook`` (donut blur). Writes
``visits.parquet`` and ``columns.csv`` (name, group, units, description) to an
``assemble`` study run.

    python optatmo/fit_telemetry/code/assemble.py --variant d14s-se22_12-ftf
"""
import argparse

import numpy as np
import pandas as pd

from rubinwork.common import study_run
from rubinwork.common.consdb_efd import TEMP_COLS, WIND_COLS, fetch_scalars_pivoted
from rubinwork.common.telemetry_clients import make_consdb_client
from rubinwork.products import optatmo_fits, psf_star_moments
from rubinwork.products import value_added as va

NV = 12
CAM_PARTS = {  # camera temperature groups: mean over the listed sensors [degC]
    'cam_body': ['CamBodyXPlusTemp', 'CamBodyYPlusTemp', 'CamBodyYMinusTemp'],
    'cam_housing': ['CamHousXPlusTemp', 'CamHousXMinusTemp', 'CamHousYPlusTemp',
                    'CamHousYMinusTemp'],
    'cam_l1': ['L1XMinusTemp', 'L1YMinusTemp'],
    'cam_l2': ['L2XPlusTemp', 'L2XMinusTemp', 'L2YPlusTemp'],
    'cam_backflange': ['BackFlngXMinusTemp', 'BackFlngYMinusTemp'],
    'cam_shroud': ['ShrdRngXPlusTemp', 'ShrdRngXMinusTemp', 'ShrdRngYPlusTemp'],
}
TOP_RING = [123, 124, 125, 126]


def fit_table(variant, min_detectors):
    t = optatmo_fits.summary_table(variant)
    ndet = psf_star_moments.visit_table(
        optatmo_fits.variant_config(variant)['psf_star_moments']).set_index('visit').n_detectors
    t = t[t.visit.map(ndet).fillna(0) >= min_detectors].copy()
    out = pd.DataFrame({'visit': t.visit.astype(np.int64), 'day_obs': t.day_obs,
                        'seq_num': t.seq_num,
                        'set': np.where(t.init.str.contains('cwfs_tables'), 'FAM in-focus',
                                        'science'),
                        'rot_deg': t.rot_deg})
    for i in range(1, NV + 1):
        out[f'fit_v{i}'] = t[f'full_v{i}'].to_numpy()
        out[f'cwfs_v{i}'] = t[f'v{i}_init'].to_numpy()
        out[f'dfit_v{i}'] = out[f'fit_v{i}'] - out[f'cwfs_v{i}']
    out['atm_fwhm'] = t.full_fwhm.to_numpy()
    out['atm_g1'] = t.full_g1.to_numpy()
    out['atm_g2'] = t.full_g2.to_numpy()
    return out.reset_index(drop=True)


def value_added_table(visits):
    con = va.connect()
    con.register('v', pd.DataFrame({'visit_id': visits}))
    vt = con.execute('SELECT t.* FROM visit_telemetry t JOIN v USING (visit_id)').df()
    th = con.execute('SELECT r.m1m3_mean_temp_c, r.m1m3_r2_coeff_c, r.m1m3_std_temp_c, '
                     'r.visit_id FROM m1m3_thermal_r2 r JOIN v USING (visit_id)').df()
    return vt.merge(th, on='visit_id', how='left')


def consdb_tables(visits):
    cdb = make_consdb_client(url='auto')
    efd = fetch_scalars_pivoted(cdb, visits, hexapod=False).reset_index().rename(
        columns={**TEMP_COLS, **WIND_COLS})
    rows = []
    for i in range(0, len(visits), 1500):
        ids = ','.join(str(v) for v in visits[i:i + 1500])
        rows.append(cdb.query(
            'SELECT e.exposure_id, e.altitude, e.air_temp, e.humidity, e.pressure, '
            'e.dimm_seeing, q.donut_blur_fwhm FROM cdb_lsstcam.exposure e '
            'LEFT JOIN cdb_lsstcam.visit1_quicklook q ON q.visit_id = e.exposure_id '
            f'WHERE e.exposure_id IN ({ids})').to_pandas())
    ex = pd.concat(rows, ignore_index=True)
    for c in ex.columns:
        ex[c] = pd.to_numeric(ex[c], errors='coerce')
    return efd.merge(ex, on='exposure_id', how='outer').rename(
        columns={'exposure_id': 'visit_id'})


def derive(f, vt, cd):
    """Predictor columns and their (group, units, description)."""
    d = f[['visit']].copy()
    vt = vt.set_index('visit_id').reindex(f.visit)
    cd = cd.set_index('visit_id').reindex(f.visit)
    meta = {}

    def put(name, values, group, units, desc):
        d[name] = np.asarray(values, float)
        meta[name] = (group, units, desc)

    # pointing
    put('elevation', cd.altitude, 'pointing', 'deg', 'ConsDB exposure altitude')
    put('azimuth', vt.azimuth_deg, 'pointing', 'deg', 'azimuth')
    put('rotator', f.rot_deg, 'pointing', 'deg', 'ConsDB camera rotator angle')
    th = np.deg2rad(vt.into_wind_deg.to_numpy())
    ws = vt.wind_speed_ms.to_numpy()
    put('cos_into_wind', np.cos(th), 'wind', 'dimensionless',
        'cos(wind_dir - azimuth): +1 pointing into the wind, -1 away')
    put('sin_into_wind', np.sin(th), 'wind', 'dimensionless',
        'sin(wind_dir - azimuth): wind from one side or the other')
    put('abs_into_wind', np.abs(vt.into_wind_deg), 'wind', 'deg',
        '|wind_dir - azimuth|: 0 into the wind, 180 away')
    put('headwind', ws * np.cos(th), 'wind', 'm/s', 'wind speed x cos(into-wind angle)')
    put('crosswind', ws * np.sin(th), 'wind', 'm/s', 'wind speed x sin(into-wind angle)')
    put('wind_cos2', ws * np.cos(2 * th), 'wind', 'm/s',
        'wind speed x cos(2 x into-wind angle), the spin-2 term a wind shear would follow')
    put('wind_sin2', ws * np.sin(2 * th), 'wind', 'm/s', 'wind speed x sin(2 x into-wind angle)')
    put('wind_speed', ws, 'wind', 'm/s', 'weather-tower wind speed')
    put('wind_outside_airflow', cd.wind_speed_outside, 'wind', 'm/s',
        'ESS 301 outside airflow speed')
    put('wind_inside_110', vt.sonic110_mag_mean_ms, 'wind', 'm/s',
        'sonic 110 (deployable platform) mean speed over the exposure')
    put('wind_topring', vt[[f'sonic{k}_mag_mean_ms' for k in TOP_RING]].mean(axis=1),
        'wind', 'm/s', 'TMA top-ring sonics 123-126, mean speed')
    for k in [110] + TOP_RING:
        rms = np.sqrt((vt[[f'sonic{k}_rms_{a}_ms' for a in range(3)]] ** 2).sum(axis=1,
                                                                             min_count=3))
        put(f'turb_{k}', rms, 'wind', 'm/s',
            f'sonic {k}: RMS wind about the exposure mean, three axes in quadrature')
    put('louvers_open', vt.louvers_open_sum, 'wind', 'dimensionless',
        'dome louvers, equivalent fully open (count)')

    # air and structure temperatures
    m1m3_air = cd.m1m3_air_temp
    put('t_outside', cd.outside_temp, 'air temperature', 'degC', 'ESS 301 outside air')
    put('t_weather', cd.air_temp, 'air temperature', 'degC', 'weather-tower air')
    put('t_m1m3_air', m1m3_air, 'air temperature', 'degC', 'ESS 113 M1M3 air')
    put('t_m2_air', cd.m2_air_temp, 'air temperature', 'degC', 'ESS 112 M2 air')
    put('t_cam_air', cd.cam_air_temp, 'air temperature', 'degC', 'ESS 111 camera air')
    put('t_truss_pxpy', cd.tma_truss_temp_pxpy, 'air temperature', 'degC', 'TMA truss +X+Y')
    put('t_truss_mxmy', cd.tma_truss_temp_mxmy, 'air temperature', 'degC', 'TMA truss -X-Y')
    put('truss_gradient', cd.tma_truss_temp_pxpy - cd.tma_truss_temp_mxmy,
        'air temperature', 'degC', 'truss +X+Y minus -X-Y')
    put('dt_outside_m1m3', cd.outside_temp - m1m3_air, 'air temperature', 'degC',
        'outside air minus M1M3 air')
    put('dt_m2_m1m3', cd.m2_air_temp - m1m3_air, 'air temperature', 'degC',
        'M2 air minus M1M3 air')
    put('dt_cam_m1m3', cd.cam_air_temp - m1m3_air, 'air temperature', 'degC',
        'camera air minus M1M3 air')
    top_t = vt[[f'sonic{k}_sonic_temp_c' for k in TOP_RING]].mean(axis=1)
    put('dt_topring_110', top_t - vt.sonic110_sonic_temp_c, 'air temperature', 'degC',
        'top-ring sonic temperature minus sonic 110')
    put('dt_topring_m1m3', top_t - m1m3_air, 'air temperature', 'degC',
        'top-ring sonic temperature minus M1M3 air')

    # M1M3 glass
    put('t_m1m3_glass', vt.m1m3_mean_temp_c, 'M1M3 glass', 'degC', 'mean glass temperature')
    put('dt_glass_air', vt.m1m3_mean_temp_c - m1m3_air, 'M1M3 glass', 'degC',
        'glass minus M1M3 air')
    for a in ['x', 'y', 'z', 'radial']:
        put(f'm1m3_grad_{a}', vt[f'm1m3_{a}_gradient_c_per_m'], 'M1M3 glass', 'degC/m',
            f'M1M3 {a} thermal gradient')
    put('m1m3_r2', vt.m1m3_r2_coeff_c, 'M1M3 glass', 'degC',
        'quadratic radial term of the glass temperature')

    # camera
    amb = vt.cam_AmbAirtemp
    for name, parts in CAM_PARTS.items():
        t = vt[['cam_' + p for p in parts]].mean(axis=1)
        put('t_' + name, t, 'camera', 'degC', f'{name} mean of {len(parts)} sensors')
        put('dt_' + name, t - amb, 'camera', 'degC', f'{name} minus camera ambient air')
    put('cam_body_grad_y', vt.cam_CamBodyYPlusTemp - vt.cam_CamBodyYMinusTemp, 'camera',
        'degC', 'camera body Y+ minus Y-')
    put('cam_hous_grad_x', vt.cam_CamHousXPlusTemp - vt.cam_CamHousXMinusTemp, 'camera',
        'degC', 'housing X+ minus X-')
    put('cam_hous_grad_y', vt.cam_CamHousYPlusTemp - vt.cam_CamHousYMinusTemp, 'camera',
        'degC', 'housing Y+ minus Y-')

    # time and history, seeing
    put('min_after_twilight', vt.min_after_twilight, 'time', 'min',
        'time after evening 12 deg twilight')
    put('hex_dz_recent', vt.recent_hex_dz_um, 'time', 'um',
        'camera-hexapod |dz| moved over the last 30 min')
    put('dimm_seeing', cd.dimm_seeing, 'seeing', 'arcsec', 'DIMM seeing')
    put('donut_blur', cd.donut_blur_fwhm, 'seeing', 'arcsec', 'CWFS donut blur FWHM')
    put('humidity', cd.humidity, 'seeing', 'percent', 'weather-tower relative humidity')
    return d, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='d14s-se22_12-ftf')
    ap.add_argument('--min-detectors', type=int, default=150)
    args = ap.parse_args()
    f = fit_table(args.variant, args.min_detectors)
    visits = f.visit.tolist()
    vt = value_added_table(visits)
    cd = consdb_tables(visits)
    d, meta = derive(f, vt, cd)
    out = f.merge(d, on='visit')
    run = study_run('optatmo/fit_telemetry', 'assemble')
    out.to_parquet(run.path / 'visits.parquet', index=False)
    tgt = [(c, 'target', 'arcsec' if c == 'atm_fwhm' else
            'dimensionless' if c.startswith('atm_g') else 'StateEstimator units',
            c) for c in f.columns if c.startswith(('fit_', 'cwfs_', 'dfit_', 'atm_'))]
    pd.DataFrame(tgt + [(k, *v) for k, v in meta.items()],
                 columns=['name', 'group', 'units', 'description']).to_csv(
        run.path / 'columns.csv', index=False)
    cov = out[list(meta)].notna().mean().sort_values()
    print(f'{len(out)} visits (count): {out.set.value_counts().to_dict()}; '
          f'{out.day_obs.nunique()} nights')
    print('predictor coverage (fraction of visits), lowest:')
    print(cov.head(15).round(3).to_string())
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
