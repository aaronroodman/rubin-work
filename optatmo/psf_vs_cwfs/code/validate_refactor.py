"""Refit one famcwfs_prod visit with the rubinwork.optatmo library on the OLD inputs.

Same stars, old SVD basis (``optatmo/data/svd/ofc_svd_50_34_k6.npz``), old corner
table (``optatmo/data/cwfs_<visit>.parquet``) and the rotator angle the old fit
used, so any difference from the old ``vmodefit_<seq>.npz`` is the refactor's.
Writes ``refactor_<visit>.json`` to a ``validate_refactor`` study run.

    python optatmo/psf_vs_cwfs/code/validate_refactor.py --day 20260315 --seq 200
"""
import argparse
import json

import jax
jax.config.update('jax_enable_x64', True)
import numpy as np  # noqa: E402

from rubinwork.common import latest_run, study_run  # noqa: E402
from rubinwork.common.utils import repo_root  # noqa: E402
from rubinwork.optatmo import fit as fitmod, staged_fit  # noqa: E402
from rubinwork.optatmo.config import ParamLayout, load_config  # noqa: E402
from rubinwork.optatmo.miw import MIWCalib  # noqa: E402
from rubinwork.optatmo.vmode_fit import cwfs_vmode_amps  # noqa: E402

OLD = repo_root() / 'optatmo'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--day', type=int, required=True)
    ap.add_argument('--seq', type=int, required=True)
    args = ap.parse_args()
    visit = args.day * 100000 + args.seq
    runs = latest_run('optatmo/psf_vs_cwfs', 'famcwfs_prod')
    old = dict(np.load(runs / str(args.day) / 'fits' / f'vmodefit_{args.seq}.npz'))
    svd = str(OLD / old['svd_file'].item())
    rot = float(old['rot'])

    cfg = staged_fit.apply_model_overrides(load_config())
    names = [f'v{i + 1}' for i in range(old['A'].shape[1])]
    layout = ParamLayout({**cfg, 'moment_offsets': {'moments': [], 'init': 0.0}}, names)
    miw = MIWCalib('u/gmegias/calib/DM-55048/intrinsicZernikes.v3', physical_filter='i_39')
    prep, cat = staged_fit.prepare_visit(str(OLD / 'data' / f'psfmoments_{visit}.parquet'),
                                         rot, cfg)
    A_init = cwfs_vmode_amps(str(OLD / 'data' / f'cwfs_{visit}.parquet'), miw, svd,
                             np.deg2rad(rot), cfg['geometry']['jmax'], fp_radius=1.75,
                             offsets=cfg.get('cwfs', {}).get('offsets', {}))
    res = staged_fit.fit_visit(prep, cat, svd, miw, fitmod.build_model(cfg), layout, cfg,
                               plan=str(old['plan']), A_init=A_init,
                               minimizer=str(old['minimizer']), label=str(visit))
    out = dict(
        visit=visit, rot_deg=rot,
        n_cells_old=int(old['n_cells']), n_cells_new=int(len(cat['thx_deg'])),
        max_abs_dA_init=float(np.max(np.abs(A_init - old['A_init']))),
        cost_old=old['cost'].tolist(), cost_new=res['cost'].tolist(),
        atm_old=old['atm'].tolist(), atm_new=res['atm'].tolist(),
        max_abs_dA_per_stage=np.max(np.abs(res['A'] - old['A']), axis=1).tolist(),
        rms_A_old_per_stage=np.sqrt(np.mean(old['A'] ** 2, axis=1)).tolist())
    run = study_run('optatmo/psf_vs_cwfs', 'validate_refactor')
    path = run.path / f'refactor_{visit}.json'
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
