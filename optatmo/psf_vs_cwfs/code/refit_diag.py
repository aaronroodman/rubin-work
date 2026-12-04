"""Refit famcwfs_prod visits to tell non-convergence from the basis change.

The ``optatmo_fits`` rerun (``StateEstimator`` basis, 300-iteration limit) fits worse
than the old ``famcwfs_prod`` fits (old SVD basis, focal k 1 to 6). For each visit this
refits the product's inputs (``psf_star_moments`` stars, ConsDB rotator angle and
corner start) with these settings:

- ``new_long``: new basis, iteration limit ``--maxiter``;
- ``old_300``: old basis, limit 300 (the old fits' setting on the new inputs);
- ``old_long``: old basis, limit ``--maxiter``;
- ``k6_long``: the v-modes (DOF combinations) chosen by the SVD of the normalized
  sensitivity matrix over focal k 1 to 6 and the 21 fitted pupil terms, as the old basis
  chose them; the fit then uses each mode's full wavefront, the sensitivity matrix
  times its DOF vector over focal k 1 to 30; limit ``--maxiter``;
- ``k6w6_long``: the same modes with their wavefront cut to focal k 1 to 6, as the old
  basis did, so it is the old basis rebuilt through ``vmode_basis``; limit ``--maxiter``.

The old fit (``old_prod``) and the product fit (``new_prod``) are evaluated alongside.
For each, the deviation wavefront at the old corner-table positions is compared with
the CWFS corners minus the MIW, as in ``compare_rerun.py``. Writes ``fits.parquet``
(one row per visit and setting), ``corners.parquet`` and ``terms.csv`` to a study run
(label ``--label``). ``--start old_table --rot old`` uses the old fits' Danish 1.2
corner tables and rotator angle instead of ConsDB; ``full_long`` is the product's
``StateEstimator`` basis built here. Each fit also writes ``fit_<visit>_<setting>.npz``
(binned data and model moments, OCS bin positions, amplitudes, atmosphere). Meant for a GPU (``code/batch/refit_diag_gpu.sbatch``).
Resumable: a visit and setting already in the run's ``fits.parquet`` at the same
iteration limit is not refit.

    python optatmo/psf_vs_cwfs/code/refit_diag.py --n-visits 20 --maxiter 5000
    python optatmo/psf_vs_cwfs/code/refit_diag.py --start old_table --rot old \
        --label refit_focal --settings old_300 old_long k6w6_long k6_long full_long
"""
import argparse
import time

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from compare_rerun import CORNERS, JMAX, OLD, corner_positions, huber, old_fits  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.optatmo import fit as fitmod, staged_fit  # noqa: E402
from rubinwork.optatmo.config import ParamLayout, load_config  # noqa: E402
from rubinwork.optatmo.cwfs_corners import corner_table, fetch_consdb_corners  # noqa: E402
from rubinwork.optatmo.miw import MIWCalib  # noqa: E402
from rubinwork.optatmo.vmode_basis import unit_basis, vmode_basis  # noqa: E402
from rubinwork.optatmo.vmode_fit import NOLL_CWFS, cwfs_vmode_amps, wavefront_at  # noqa: E402
from rubinwork.products import catalog, optatmo_fits, psf_star_moments  # noqa: E402

VARIANT = 'se50_34-ftf'
OLD_SVD = OLD / 'data' / 'svd' / 'ofc_svd_50_34_k6.npz'


def old_basis():
    d = dict(np.load(OLD_SVD))
    return unit_basis(dict(U_eff=d['U_eff'], kj_grid=d['kj_grid'], iZs=d['iZs']))


def corner_rows(visit, label, A, basis, pos, miw, name2id, rot):
    cx = np.array([p[0] for p in pos.values()])
    cy = np.array([p[1] for p in pos.values()])
    w = wavefront_at(A, basis, cx, cy, jmax=JMAX)
    rows = []
    for k, (c, p) in enumerate(pos.items()):
        miwc = np.nan_to_num(miw.zernikes(p[0], p[1], rot, JMAX, [name2id.get(p[2], -1)])[0])
        rows += [dict(visit=visit, setting=label, corner=c, noll=j, psf=w[k, j],
                      cwfs=p[3].get(j, np.nan) - miwc[j]) for j in NOLL_CWFS]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-visits', type=int, default=20)
    ap.add_argument('--visits', type=int, nargs='+',
                    help='fit these visits instead of the random --n-visits sample')
    ap.add_argument('--maxiter', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--old-maxiter', type=int, default=300, help='limit for old_300')
    ap.add_argument('--run-date', help='YYYYMMDD of the run directory (default today)')
    ap.add_argument('--dry-run', action='store_true', help='list the fits to run and stop')
    ap.add_argument('--start', choices=['consdb', 'old_table'], default='consdb',
                    help='corner Zernikes for the start: ConsDB quicklook, or the old '
                         'Danish 1.2 corner table optatmo/data/cwfs_<visit>.parquet')
    ap.add_argument('--rot', choices=['consdb', 'old'], default='consdb',
                    help='rotator angle: psf_star_moments (ConsDB) or the old fit\'s '
                         '(fam_tables rotTelPos)')
    ap.add_argument('--label', default='refit_diag', help='study run label')
    ap.add_argument('--settings', nargs='+', default=['new_long', 'old_300', 'old_long',
                                                      'k6_long', 'k6w6_long'])
    args = ap.parse_args()
    from lsst.obs.lsst import LsstCam
    cam = LsstCam.getCamera()
    name2id = {d.getName(): d.getId() for d in cam}

    vcfg = optatmo_fits.variant_config(VARIANT)
    man = catalog.manifest('miw', vcfg['miw'], build='external')
    miw = MIWCalib(man['location'], physical_filter=vcfg['miw_filter'])
    olds = old_fits()
    done = set(optatmo_fits.visits(VARIANT))
    pool = sorted(v for v in olds if v in done)
    rng = np.random.default_rng(args.seed)
    visits = sorted(set([2026031500200]) | set(rng.choice(pool, args.n_visits - 1,
                                                          replace=False).tolist()))
    if args.visits:
        visits = sorted(args.visits)
    zk = fetch_consdb_corners(visits) if args.start == 'consdb' else None
    bases = {'new': None, 'old': old_basis(),
             'full': unit_basis(vmode_basis()),
             'k6': unit_basis(vmode_basis(svd_focal_max=6)),
             'k6w6': unit_basis(vmode_basis(svd_focal_max=6, focal_max=6))}
    known = {'new_long': ('new', args.maxiter), 'full_long': ('full', args.maxiter),
             'old_300': ('old', args.old_maxiter), 'old_long': ('old', args.maxiter),
             'k6_long': ('k6', args.maxiter), 'k6w6_long': ('k6w6', args.maxiter)}
    settings = [(name, *known[name]) for name in args.settings]
    print(f'start {args.start}, rotator {args.rot}, settings {args.settings}', flush=True)
    print(f'{len(visits)} visits (count), device {jax.devices()[0].platform}', flush=True)

    run = study_run('optatmo/psf_vs_cwfs', args.label, date=args.run_date)
    fits, corners = [], []
    f0 = (pd.read_parquet(run.path / 'fits.parquet')
          if (run.path / 'fits.parquet').exists() else pd.DataFrame())
    if 'maxiter' in f0.columns:
        c0 = pd.read_parquet(run.path / 'corners.parquet')
        want = {label: m for label, _, m in settings}
        ok = f0[f0.setting.isin(['old_prod', 'new_prod'])
                | (f0.setting.isin(want) & (f0.maxiter == f0.setting.map(want)))]
        pairs = set(zip(ok.visit, ok.setting))
        fits = ok.to_dict('records')
        corners = [r for r in c0.to_dict('records') if (r['visit'], r['setting']) in pairs]
        print(f'resuming: {len(pairs)} visit-settings (count) already done', flush=True)
    done = {(r['visit'], r['setting']) for r in fits}
    if args.dry_run:
        todo = [(v, label) for v in visits for label, _, _ in settings if (v, label) not in done]
        print(f'{len(todo)} fits (count) to run:', pd.Series([t[1] for t in todo])
              .value_counts().to_dict())
        if args.start == 'old_table' and args.rot == 'old':
            cfg = staged_fit.apply_model_overrides(load_config(), vcfg['config_overrides'])
            d = []
            for v in visits:
                old = np.load(olds[v])
                A0 = cwfs_vmode_amps(pd.read_parquet(OLD / 'data' / f'cwfs_{v}.parquet'),
                                     miw, bases['old'], np.deg2rad(float(old['rot'])),
                                     cfg['geometry']['jmax'], fp_radius=1.75,
                                     offsets=cfg.get('cwfs', {}).get('offsets', {}))
                d.append(np.max(np.abs(A0 - old['A_init'])))
            print(f'old-basis start against the old fits\' A_init: max |dA| {max(d):.2e} '
                  f'(unit-norm amplitude, over {len(visits)} visits)')
        return
    for v in visits:
        if all((v, label) in done for label, _, _ in settings):
            continue
        meta = psf_star_moments.load_visit(v, vcfg['psf_star_moments'])
        stars = psf_star_moments.load_stars(v, vcfg['psf_star_moments'])
        pos = corner_positions(v)
        old = np.load(olds[v])
        rot = float(old['rot']) if args.rot == 'old' else float(meta['rot_deg'])
        start = (corner_table(zk.loc[v], rot) if args.start == 'consdb'
                 else pd.read_parquet(OLD / 'data' / f'cwfs_{v}.parquet'))
        prod = optatmo_fits.load_fit(v, VARIANT)
        bases['new'] = unit_basis(optatmo_fits.load_basis(v, VARIANT))
        if (v, 'old_prod') not in done:
            corners += corner_rows(v, 'old_prod', old['A'][-1],
                                   str(OLD / old['svd_file'].item()), pos, miw, name2id,
                                   np.deg2rad(rot))
            corners += corner_rows(v, 'new_prod', prod['A_unit'][-1], bases['new'], pos,
                                   miw, name2id, np.deg2rad(rot))
            fits.append(dict(visit=v, setting='old_prod', cost=float(old['cost'][-1]),
                             success=bool(old['success'][-1]),
                             n_eval=int(old['stage_evals'][-1])))
            fits.append(dict(visit=v, setting='new_prod', cost=float(prod['cost'][-1]),
                             success=bool(prod['success'][-1]),
                             n_eval=int(prod['stage_evals'][-1])))
        for label, bname, maxiter in settings:
            if (v, label) in done:
                continue
            cfg = staged_fit.apply_model_overrides(load_config(), vcfg['config_overrides'])
            cfg['optimizer']['maxiter'] = maxiter
            basis = bases[bname]
            names = [f'v{i + 1}' for i in range(basis['U_eff'].shape[1])]
            layout = ParamLayout({**cfg, 'moment_offsets': {'moments': [], 'init': 0.0}},
                                 names)
            prep, cat = staged_fit.prepare_visit(stars, rot, cfg)
            A0 = cwfs_vmode_amps(start, miw, basis, np.deg2rad(rot),
                                 cfg['geometry']['jmax'], fp_radius=1.75,
                                 offsets=cfg.get('cwfs', {}).get('offsets', {}))
            t0 = time.time()
            res = staged_fit.fit_visit(prep, cat, basis, miw, fitmod.build_model(cfg), layout,
                                       cfg, plan=vcfg['plan'], A_init=A0,
                                       label=f'{v} {label}')
            r = res['res']
            fits.append(dict(visit=v, setting=label, maxiter=maxiter,
                             cost=float(res['cost'][-1]),
                             success=bool(res['success'][-1]), nit=int(r.nit),
                             n_eval=int(res['stage_evals'][-1]), message=str(r.message),
                             fwhm=float(res['atm'][-1][0]), time_s=time.time() - t0,
                             A_unit=res['A'][-1].tolist(),
                             max_abs_dA_vs_old_prod=(float(np.max(np.abs(res['A'][-1]
                                                                         - old['A'][-1])))
                                                     if bname == 'old' else np.nan)))
            np.savez(run.path / f'fit_{v}_{label}.npz', thx=cat['thx_deg'],
                     thy=cat['thy_deg'], detector=cat['detector'], data_mom=cat['moments'],
                     data_err=cat['errors'], model_mom=res['model_mom'][-1],
                     A_unit=res['A'][-1], atm=res['atm'][-1],
                     atm_names=np.array(layout.atm_free), cost=res['cost'][-1], rot=rot)
            corners += corner_rows(v, label, res['A'][-1], basis, pos, miw, name2id,
                                   np.deg2rad(rot))
            print({k: fits[-1][k] for k in ('visit', 'setting', 'cost', 'nit', 'time_s')},
                  flush=True)
        pd.DataFrame(fits).to_parquet(run.path / 'fits.parquet', index=False)
        pd.DataFrame(corners).to_parquet(run.path / 'corners.parquet', index=False)

    c = pd.DataFrame(corners)
    terms = []
    for (s, j), g in c[c.noll.isin([4, 5, 6, 7, 8])].groupby(['setting', 'noll']):
        h = huber(g.cwfs.to_numpy(), g.psf.to_numpy())
        terms.append(dict(setting=s, noll=j, nmad_diff_um=float(nmad((g.psf - g.cwfs)
                                                                     .dropna().to_numpy())),
                          **h))
    terms = pd.DataFrame(terms)
    terms.to_csv(run.path / 'terms.csv', index=False)
    f = pd.DataFrame(fits)
    ref = f[f.setting == 'old_prod'].set_index('visit').cost
    f['cost_over_old_prod'] = f.cost / f.visit.map(ref)
    print(f.groupby('setting')[['cost_over_old_prod', 'success', 'n_eval']].median()
          .to_string())
    print(terms.round(3).to_string(index=False))
    print(f'wrote {run.path}  (corners {", ".join(CORNERS)})')


if __name__ == '__main__':
    main()
