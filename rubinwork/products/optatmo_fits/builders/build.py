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
    from rubinwork.optatmo.miw import MIWCalib

    vcfg = reader.variant_config(variant)
    cfg = staged_fit.apply_model_overrides(load_config(), vcfg.get('config_overrides'))
    miw_man = catalog.manifest('miw', vcfg['miw'], build='external')
    miw = MIWCalib(miw_man['location'], physical_filter=vcfg['miw_filter'],
                   repo=miw_man.get('config', {}).get('butler_repo', '/repo/main'))
    basis = vmode_basis.vmode_basis(**vcfg['basis'])
    unit = vmode_basis.unit_basis(basis)
    names = [f'v{i + 1}' for i in range(basis['U_eff'].shape[1])]
    layout = ParamLayout({**cfg, 'moment_offsets': {'moments': [], 'init': 0.0}}, names)
    return dict(vcfg=vcfg, cfg=cfg, model=fitmod.build_model(cfg), miw=miw,
                basis=basis, unit=unit, layout=layout,
                miw_collection=miw_man['location'])


def fit_one(visit, ctx, meta, zk, variant):
    """Fit one visit and write its partition; returns the manifest path."""
    from rubinwork.optatmo.cwfs_corners import corner_table
    from rubinwork.optatmo.vmode_fit import cwfs_vmode_amps
    from rubinwork.products import psf_star_moments

    vcfg, cfg, layout, unit = ctx['vcfg'], ctx['cfg'], ctx['layout'], ctx['unit']
    jmax, sign = cfg['geometry']['jmax'], int(vcfg.get('sign', 1))
    norm = unit['col_norm']
    rot = float(meta['rot_deg'])
    stars = psf_star_moments.load_stars(visit, vcfg['psf_star_moments'])
    prep, cat = staged_fit.prepare_visit(stars, rot, cfg, sign=sign)

    A_init_unit = np.zeros(layout.n_dz)
    init_used = 'zero'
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
               n_cells=len(cat['thx_deg']), fit_time_s=fit_time, init=init_used)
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
                  miw_collection=ctx['miw_collection'], init_used=init_used)
    return manifest.write(
        out, product=reader.PRODUCT, variant=variant,
        build=f'{reader.VISITS_DIR}/{int(visit)}', config=config,
        inputs={'psf_star_moments': f'{vcfg["psf_star_moments"]}@visits/{int(visit)}',
                'miw': f'{vcfg["miw"]}@external'})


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
    zk = (fetch_consdb_corners(visits) if ctx['vcfg']['init'] == 'cwfs_consdb'
          else pd.DataFrame())
    for v in visits:
        if v not in vt.index:
            print(f'  {v}: no psf_star_moments partition, skipped', flush=True)
            continue
        if int(vt.loc[v, 'n_detectors']) < args.min_detectors:
            print(f'  {v}: stars on {int(vt.loc[v, "n_detectors"])} detectors, '
                  f'under {args.min_detectors}, skipped', flush=True)
            continue
        path = fit_one(v, ctx, vt.loc[v], zk, args.variant)
        print(f'  {v}: wrote {path}', flush=True)


if __name__ == '__main__':
    main()
