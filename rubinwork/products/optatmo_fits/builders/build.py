"""Build ``optatmo_fits`` visit partitions (run on the USDF: Butler and ConsDB).

Per visit: read its ``psf_star_moments`` stars and camera rotator angle, start the
v-mode amplitudes from the ConsDB corner wavefront, run the staged fit
(`rubinwork.optatmo.staged_fit`) on the `StateEstimator` v-mode basis, and write
the partition. A visit takes about 48 min of wall time on 4 cores, so large sets
go to batch (``run_build.sbatch``).

    python -m rubinwork.products.optatmo_fits.builders.build --visits 2026051300025
    python -m rubinwork.products.optatmo_fits.builders.build \\
        --visit-file visits.txt --task 3 --n-tasks 100 --skip-existing
"""
import argparse
import time

import jax
# float64 before anything is traced: MIGRAD needs it, and the 2026-08 fits ran with it.
jax.config.update('jax_enable_x64', True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rubinwork.optatmo import fit as fitmod  # noqa: E402
from rubinwork.optatmo import staged_fit, vmode_basis  # noqa: E402
from rubinwork.optatmo.config import ParamLayout, load_config  # noqa: E402

from ... import catalog, manifest  # noqa: E402
from .. import reader  # noqa: E402

__all__ = ["setup", "fit_one", "main"]


def setup(variant):
    """Everything shared across a variant's visits.

    Returns
    -------
    ctx : `dict`
        ``vcfg`` (variant entry), ``cfg`` (fit config with the overrides),
        ``model``, ``miw``, ``basis``, ``unit`` (unit-norm basis), ``layout``,
        ``miw_collection``.
    """
    from rubinwork.optatmo.miw import MIWCombined

    vcfg = reader.variant_config(variant)
    cfg = staged_fit.apply_model_overrides(load_config(), vcfg.get('config_overrides'))
    miw, miw_source = _miw(vcfg['miw'], vcfg['miw_filter'])
    if vcfg.get('miw_fallback'):
        fb, fb_source = _miw(vcfg['miw_fallback'], vcfg['miw_filter'])
        miw = MIWCombined(miw, fb)
        miw_source = f'{miw_source}; other terms {fb_source}'
    basis = vmode_basis.vmode_basis(**vcfg['basis'])
    unit = vmode_basis.unit_basis(basis)
    names = [f'v{i + 1}' for i in range(basis['U_eff'].shape[1])]
    layout = ParamLayout({**cfg, 'moment_offsets': {'moments': [], 'init': 0.0}}, names)
    return dict(vcfg=vcfg, cfg=cfg, model=fitmod.build_model(cfg), miw=miw,
                basis=basis, unit=unit, layout=layout, miw_source=miw_source)


def _miw(variant, physical_filter):
    """An MIW evaluator for a ``miw`` variant (``variant`` or ``variant@build``): an
    external Butler calibration, or a build's ``intrinsic_split_maps``; returns it and a
    source string."""
    from rubinwork.optatmo.miw import MIWCalib, MIWMaps
    from rubinwork.products.miw import reader as miw_reader
    if variant in miw_reader.external_variants():
        man = catalog.manifest('miw', variant, build='external')
        return (MIWCalib(man['location'], physical_filter=physical_filter,
                         repo=man.get('config', {}).get('butler_repo', '/repo/main')),
                f'{variant}@external')
    variant, _, build = variant.partition('@')
    path = catalog.path('miw', variant, build or catalog.CURRENT)
    return MIWMaps(path / 'intrinsic_split_maps.parquet'), f'{variant}@{path.name}'


def fit_one(visit, ctx, meta, zk, variant):
    """Fit one visit and write its partition; returns the manifest path.

    `zk` is the ConsDB corner table (``init: cwfs_consdb``) or a `cwfs_start.CwfsStart`
    (``init: cwfs_danish``).
    """
    from rubinwork.optatmo.cwfs_corners import corner_table
    from rubinwork.optatmo.vmode_fit import cwfs_vmode_amps
    from rubinwork.products import psf_star_moments

    vcfg, cfg, layout, unit = ctx['vcfg'], ctx['cfg'], ctx['layout'], ctx['unit']
    jmax, sign = cfg['geometry']['jmax'], int(vcfg.get('sign', 1))
    norm = unit['col_norm']
    rot = float(meta['rot_deg'])
    start = None
    if vcfg['init'] == 'cwfs_danish':
        start, noll, rot_cwfs, src = zk.table(visit)
        if start is None:
            return None
        if vcfg.get('rotator') == 'cwfs':
            rot = rot_cwfs                 # the frame the corner OCS positions are in
    stars = psf_star_moments.load_stars(visit, vcfg['psf_star_moments'])
    prep, cat = staged_fit.prepare_visit(stars, rot, cfg, sign=sign)
    n_bins_all = len(cat['thx_deg'])
    if vcfg.get('miw_outside') == 'drop':
        # Bins where the MIW is undefined (outside a grid MIW's field) are dropped rather
        # than given a zero intrinsic.
        z = ctx['miw'].zernikes(cat['thx_deg'], cat['thy_deg'], cat['rotator_rad'], jmax,
                                cat['detector'])
        keep = np.isfinite(z[:, 4:]).all(axis=1)
        cat = {k: np.asarray(val)[keep] for k, val in cat.items()}

    A_init_unit = np.zeros(layout.n_dz)
    init_used = 'zero'
    if start is not None:
        try:
            A_init_unit = cwfs_vmode_amps(start, ctx['miw'], unit, np.deg2rad(rot), jmax,
                                          fp_radius=1.75, noll=noll,
                                          offsets=cfg.get('cwfs', {}).get('offsets', {}))
        except RuntimeError as e:          # no finite corner values
            print(f'  {visit}: {e}', flush=True)
            return None
        init_used = f'cwfs_danish: {src}, Noll {noll}'
    if vcfg['init'] == 'cwfs_consdb' and visit in zk.index:
        corners = corner_table(zk.loc[visit], rot, sign=sign)
        if len(corners):
            A_init_unit = cwfs_vmode_amps(corners, ctx['miw'], unit, np.deg2rad(rot),
                                          jmax, fp_radius=1.75,
                                          offsets=cfg.get('cwfs', {}).get('offsets', {}))
            init_used = f'cwfs_consdb ({len(corners)} corners)'
    label = f'{visit}'
    t0 = time.time()
    res = staged_fit.fit_visit(prep, cat, unit, ctx['miw'], ctx['model'], layout, cfg,
                               plan=vcfg['plan'], A_init=A_init_unit,
                               minimizer=vcfg['minimizer'], label=label)
    fit_time = time.time() - t0

    out = reader.visit_dir(visit, variant)
    out.mkdir(parents=True, exist_ok=True)
    mon = res['monitor']
    stt = mon.stats(res['res'])
    vnames = layout.dz_names
    mon.plot(str(out / 'fitmon.png'), res['res'], layout.i_dz, vnames, res['atm_idx'],
             layout.atm_free, reg_lambda=0.0,
             title=f'{visit} (rot {rot:.1f} deg) {variant} plan={vcfg["plan"]}',
             off_idx=[], off_names=[])
    A = res['A'] / norm
    np.savez(
        out / 'fit.npz',
        thx=cat['thx_deg'], thy=cat['thy_deg'], detector=cat['detector'], rot=rot,
        data_mom=cat['moments'], data_err=cat['errors'],
        fit_moments=np.array(cfg['fit']['moments']), n_stars=len(prep['thx']),
        n_cells=len(cat['thx_deg']), init=init_used, minimizer=vcfg['minimizer'],
        plan=vcfg['plan'], jmax=jmax, A_init=A_init_unit / norm,
        A_init_unit=A_init_unit, atm_names=np.array(layout.atm_free),
        stage_names=res['stage_names'], A=A, A_unit=res['A'], atm=res['atm'],
        model_mom=res['model_mom'], chi2=res['chi2'], cost=res['cost'],
        success=res['success'], free_vmodes_mask=res['mask'],
        mon_costs=stt['costs'], mon_params=stt['params'],
        mon_iter_evals=stt['iter_evals'], stage_evals=res['stage_evals'],
        n_stages=len(res['stage_names']), fit_time_s=fit_time)
    vmode_basis.save_basis(ctx['basis'], out / 'basis.npz')

    row = dict(visit=int(visit), day_obs=int(meta['day_obs']), seq_num=int(meta['seq_num']),
               band=str(meta['band']), rot_deg=rot, n_stars=len(prep['thx']),
               n_cells=len(cat['thx_deg']), n_cells_dropped=n_bins_all - len(cat['thx_deg']),
               fit_time_s=fit_time, init=init_used)
    for s, name in enumerate(res['stage_names']):
        row.update({f'{name}_cost': float(res['cost'][s]),
                    f'{name}_chi2': float(res['chi2'][s]),
                    f'{name}_success': bool(res['success'][s])})
        row.update({f'{name}_{a}': float(res['atm'][s][i])
                    for i, a in enumerate(layout.atm_free)})
        row.update({f'{name}_{v}': float(A[s][i]) for i, v in enumerate(vnames)})
    row.update({f'{v}_init': float(A_init_unit[i] / norm[i]) for i, v in enumerate(vnames)})
    pd.DataFrame([row]).to_parquet(out / 'summary.parquet', index=False)

    config = dict(variant_entry=vcfg, fit_config=cfg, visit=int(visit),
                  miw_source=ctx['miw_source'], init_used=init_used)
    inputs = {'psf_star_moments': f'{vcfg["psf_star_moments"]}@visits/{int(visit)}',
              'miw': ctx['miw_source']}
    if start is not None:
        inputs.update(zk.sources)
    return manifest.write(
        out, product=reader.PRODUCT, variant=variant,
        build=f'{reader.VISITS_DIR}/{int(visit)}', config=config, inputs=inputs)


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m rubinwork.products.optatmo_fits.builders.build',
                                 description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--visits', type=int, nargs='+')
    src.add_argument('--visit-file', help='text file, one visit id per line')
    ap.add_argument('--variant', default=reader.PRODUCT_VARIANT)
    ap.add_argument('--task', type=int, default=0,
                    help='this task index: fits visits task, task + n_tasks, ...')
    ap.add_argument('--n-tasks', type=int, default=1)
    ap.add_argument('--skip-existing', action='store_true')
    ap.add_argument('--min-detectors', type=int, default=0,
                    help='skip visits whose stars cover fewer detectors (count)')
    args = ap.parse_args(argv)

    from rubinwork.optatmo.cwfs_corners import fetch_consdb_corners
    from rubinwork.products import psf_star_moments

    visits = (args.visits if args.visits else
              [int(x) for x in open(args.visit_file).read().split() if x.strip()])
    visits = visits[args.task::args.n_tasks]
    if args.skip_existing:
        done = set(reader.visits(args.variant))
        visits = [v for v in visits if v not in done]
    print(f'{len(visits)} visits to fit into {reader.PRODUCT}/{args.variant}', flush=True)
    if not visits:
        return
    ctx = setup(args.variant)
    vt = psf_star_moments.visit_table(ctx['vcfg']['psf_star_moments']).set_index('visit')
    if ctx['vcfg']['init'] == 'cwfs_consdb':
        zk = fetch_consdb_corners(visits)
    elif ctx['vcfg']['init'] == 'cwfs_danish':
        from .cwfs_start import CwfsStart
        zk = CwfsStart(ctx['vcfg'].get('cwfs_tables'), ctx['vcfg'].get('cwfs_science'),
                       ctx['vcfg'].get('cwfs_science_estimator', 'mtaos'))
    else:
        zk = pd.DataFrame()
    for v in visits:
        if v not in vt.index:
            print(f'  {v}: no psf_star_moments partition, skipped', flush=True)
            continue
        if int(vt.loc[v, 'n_detectors']) < args.min_detectors:
            print(f'  {v}: stars on {int(vt.loc[v, "n_detectors"])} detectors, '
                  f'under {args.min_detectors}, skipped', flush=True)
            continue
        path = fit_one(v, ctx, vt.loc[v], zk, args.variant)
        print(f'  {v}: ' + (f'wrote {path}' if path else 'no CWFS corners, skipped'),
              flush=True)


if __name__ == '__main__':
    main()
