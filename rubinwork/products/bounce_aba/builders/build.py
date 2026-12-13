"""Build one ``bounce_aba`` variant: A–B–A Δ, recovery and MC errors, four tables.

Reads the DZ fit table named by the variant (``fam_tables`` for batoid, ``miw`` for an
MIW), applies the bounce visit selection, fits the noise model, runs
`rubinwork.bounce.aba.run`, and writes the tables and the manifest. Nothing here moves
``current``; that is ``python -m rubinwork.products.catalog set-current``.

    python -m rubinwork.products.bounce_aba.builders.build --variant d13-batoid-22_12
"""
import argparse
import datetime
import sys

import numpy as np
import pandas as pd

from rubinwork.bounce import aba
from rubinwork.bounce import analysis as ba
from rubinwork.bounce import legs as bl
from rubinwork.common.utils import repo_root

from ... import catalog, manifest
from .. import reader


def compute(variant, fits_build=catalog.CURRENT):
    """Run the reduction of one variant in memory.

    Parameters
    ----------
    variant : `str`
        Variant name.
    fits_build : `str`, optional
        Build of the upstream fit-table product; ``current`` by default.

    Returns
    -------
    tables : `dict` [`str`, `pandas.DataFrame`]
        The four tables of `reader.TABLES`.
    config : `dict`
        The manifest ``config``: the variant entry, the resolved keys and the fitted
        noise model.
    inputs : `dict`
        ``{product: "variant@build"}`` of the fit table read.
    """
    from lsst.ts.intrinsic.wavefront.ofc_svd import project_dz_table

    vc = reader.variant_config(variant)
    param_set, mi_name = reader.mi_keys(variant)
    cfg = bl.resolve_config(param_set, mi_name,
                            analysis_config=repo_root() / 'aos' / 'analysis_config.yaml')
    prod, pvar = reader.fits_input(variant)
    src = catalog.path(prod, pvar, fits_build)
    ft = ba.load_fit_table(src / 'fits.parquet', cfg, min_detectors=int(vc['min_detectors']))
    bounce = next(x for x in cfg['bounces'] if x['name'] == vc['bounce'])
    visits, pairs, legs = aba.leg_tables(ft, bounce, cfg['fit_prefix'], list(vc['day_obs']))
    fsm = reader.fitted_smatrix(variant)
    ofc_dir = None
    if fsm:
        from ...fitted_smatrix import reader as fsm_reader
        ofc_dir = fsm_reader.ofc_config_dir(*fsm)
    source = vc.get('source', 'fam_tables')
    if source == 'cwfs_tables':
        W, visits, pairs, legs, rec, cwfs_input = _cwfs_inputs(vc, ft, visits, pairs, legs, fsm)
        i_red = 0
        wn = aba.white_noise(W, pairs)
        # No red-noise term: the FAM model fits it on DZ(1,4), which has no single corner
        # equivalent. The white noise comes from the B-A pairs about 2.8 min apart, so it
        # already holds that much drift.
        rn = {'alpha': 1.0, 'sigma_r': 0.0, 'sigma_r_err': 0.0, 'alpha_err': 0.0,
              'chi2': float('nan'), 'dof': 0}
    else:
        rec = aba.make_recovery(vc['scheme'], cfg, ofc_config_dir=ofc_dir)
        W = project_dz_table(ft, cfg['fit_prefix'], rec.svd)[3]
        i_red = rec.kj.index(tuple(vc['red_term']))
        wn = aba.white_noise(W, pairs)
        rn = aba.red_noise(W, visits, i_red, wn['sigma_w'][i_red], list(vc['lag_bins_min']),
                           float(vc['t0_min']))
    res = aba.run(W, visits, legs, rec, wn, rn, i_red, n_mc=int(vc['n_mc']),
                  seed=int(vc['seed']), t0_min=float(vc['t0_min']))

    nt, nm = len(rec.kj), rec.to_vmode.shape[1]
    b_col = 'b_rot_deg' if bounce.get('camera_hexapod_only') else 'b_elev_deg'
    leg_rows, dz_rows, st_rows = [], [], []
    for L, r in zip(legs.itertuples(), res):
        base = {'night': int(L.night), 'leg': L.leg, b_col: float(L.b_value_deg)}
        p = float((r['dz'] ** 2).sum())
        leg_rows.append({**base, 'n_A': r['n_A'], 'n_B': r['n_B'], 'n_aba': r['n_aba'],
                         'dz_power_um2': p,
                         'frac_power_left': float((r['resid'] ** 2).sum()) / p,
                         'resid_chi2': float(((r['resid'] / r['resid_err']) ** 2).sum()),
                         'resid_chi2_dof': nt - nm})
        for a, (k, j) in enumerate(rec.kj):
            name = (f'{_RAFTS[k - 1]} Z{j}' if source == 'cwfs_tables' else f'DZ({k},{j})')
            dz_rows.append({**base, 'k': k, 'j': j, 'name': name,
                            'delta': r['dz'][a], 'err': r['dz_err'][a],
                            'fit': r['fit'][a], 'fit_err': r['fit_err'][a],
                            'resid': r['resid'][a], 'resid_err': r['resid_err'][a]})
        for a, i in enumerate(rec.dof_index):
            st_rows.append({**base, 'kind': 'dof', 'index': i, 'name': rec.labels[a],
                            'unit': rec.units[a], 'delta': r['dof'][a], 'err': r['dof_err'][a]})
        for m in range(nm):
            st_rows.append({**base, 'kind': 'vmode', 'index': m + 1, 'name': f'v{m + 1}',
                            'unit': 'dimensionless', 'delta': r['vmode'][m],
                            'err': r['vmode_err'][m]})
    noise = pd.DataFrame({'k': [k for k, _ in rec.kj], 'j': [j for _, j in rec.kj],
                          'name': [f'{_RAFTS[k - 1]} Z{j}' if source == 'cwfs_tables'
                                   else f'DZ({k},{j})' for k, j in rec.kj],
                          'sigma_w_um': wn['sigma_w']})
    tables = {'aba_legs': pd.DataFrame(leg_rows), 'aba_dz': pd.DataFrame(dz_rows),
              'aba_state': pd.DataFrame(st_rows), 'aba_noise': noise}
    config = {**vc, 'variant': variant, 'param_set': param_set, 'mi_name': mi_name,
              'n_visits_after_cut': len(ft), 'n_terms': nt, 'n_dof': len(rec.dof_index),
              'n_modes': nm,
              'noise_model': {'white_shrink_ledoit_wolf': wn['shrink'],
                              'white_n_pairs': wn['n_pairs'], 'white_n_groups': wn['n_groups'],
                              'red_sigma_r_um': rn['sigma_r'],
                              'red_sigma_r_err_um': rn['sigma_r_err'],
                              'red_alpha': rn['alpha'], 'red_alpha_err': rn['alpha_err'],
                              'red_chi2': rn['chi2'], 'red_dof': rn['dof']}}
    inputs = {prod: f'{pvar}@{src.name}'}
    if source == 'cwfs_tables':
        inputs['cwfs_tables'] = cwfs_input
    if fsm:
        inputs['fitted_smatrix'] = f'{fsm[0]}@{ofc_dir.parent.name}'
    return tables, config, inputs


_RAFTS = ('R00', 'R04', 'R40', 'R44')


def _cwfs_inputs(vc, ft, visits, pairs, legs, fsm):
    """Per-visit corner wavefront and corner recovery for a ``source: cwfs_tables`` variant.

    The FAM fit table still selects the visits and defines the legs; the measurement of
    each selected FAM triplet is its in-focus member's corner wavefront, from the
    ``cwfs_tables`` variant named by ``cwfs_variant``. A visit without a complete corner
    wavefront is dropped, and a leg left with no A-B-A triplet is dropped.
    """
    from rubinwork import visit_pairs

    from ...fitted_smatrix import reader as fsm_reader
    if not fsm:
        raise ValueError('a cwfs_tables variant needs a fitted_smatrix')
    noll = [int(j) for j in fsm_reader.load(*fsm)[1]]
    cpath = catalog.path('cwfs_tables', vc['cwfs_variant'])
    cv = pd.read_parquet(cpath / 'visits.parquet', columns=['nollIndices'])
    if [int(j) for j in cv['nollIndices'].iloc[0]] != noll:
        raise ValueError(f"cwfs_tables {vc['cwfs_variant']} Noll set differs from the matrix's {noll}")
    donuts = pd.read_parquet(cpath / 'donuts.parquet')
    donuts = donuts[donuts['day_obs'].isin(list(vc['day_obs']))]
    z = visit_pairs.corner_deviation_donuts(donuts, noll)
    keys = pd.DataFrame({'day_obs': np.asarray(ft['day_obs']).astype(int),
                         'seq_num': np.asarray(ft['seq_num']).astype(int)})
    zc = [c for c in z.columns if c.startswith('z')]
    W = keys.merge(z, on=['day_obs', 'seq_num'], how='left')[zc].to_numpy(float)
    good = np.isfinite(W).all(axis=1)
    visits = visits[good[visits['row'].to_numpy()]].reset_index(drop=True)
    pairs = pairs[good[pairs['row_A'].to_numpy()] & good[pairs['row_B'].to_numpy()]]
    pairs = pairs.reset_index(drop=True)
    keep = [len(aba.aba_matrix(aba.leg_visits(visits, L.night, L.leg))) > 0
            for L in legs.itertuples()]
    legs = legs[keep].reset_index(drop=True)
    dof_set, n_modes = {'22_12': ('standard_22', 12),
                        'cam_5_5': ('camera_hexapod_5', 5)}[vc['scheme']]
    se = fsm_reader.state_estimator(*fsm, dof_set=dof_set, n_modes=n_modes)
    rec = aba.CornerRecovery(vc['scheme'], se, n_modes, noll)
    return W, visits, pairs, legs, rec, f"{vc['cwfs_variant']}@{cpath.name}"


def build(variant, build=None, fits_build=catalog.CURRENT, overwrite=False):
    """Compute one variant and write its build directory and manifest.

    Returns
    -------
    build_dir : `pathlib.Path`
    """
    build = build or datetime.datetime.now(datetime.UTC).strftime('%Y%m%d')
    out = reader.build_dir(variant, build)
    if (out / 'manifest.json').exists() and not overwrite:
        raise FileExistsError(f'{out} already has a manifest; pass --overwrite')
    tables, config, inputs = compute(variant, fits_build)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(out / f'{name}.parquet', index=False)
    manifest.write(out, product=reader.PRODUCT, variant=variant, build=build,
                   config=config, inputs=inputs)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m rubinwork.products.bounce_aba.builders.build',
                                 description='Build one bounce_aba variant.')
    ap.add_argument('--variant', required=True)
    ap.add_argument('--build', default=None, help='Build name (default: today, YYYYMMDD)')
    ap.add_argument('--fits-build', default=catalog.CURRENT,
                    help='Build of the upstream fam_tables or miw variant')
    ap.add_argument('--overwrite', action='store_true',
                    help='Rewrite a build that already has a manifest')
    args = ap.parse_args(argv)
    out = build(args.variant, args.build, args.fits_build, args.overwrite)
    legs = pd.read_parquet(out / 'aba_legs.parquet')
    print(f'wrote {out}: {len(legs)} (night, leg)')
    print(legs[['night', 'leg', 'n_aba', 'frac_power_left']].to_string(index=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
