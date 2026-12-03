"""Time and check settings of the JAX Fraunhofer moment engine on real fitted bins.

Takes the bins of one ``optatmo_fits`` visit at its final parameters. For each engine
setting (backend fft or mft, stamp, oversampling, pupil samples), times one jitted
value-and-gradient of the fit's chi2 over ``--n-bins`` bins (median of ``--repeat``
calls after compilation) and the change in the fitted moments against the production
setting, in units of the bins' errors. Run once with float64 (production) and once with
``--x32``. Writes ``engine_<device>_<x64|x32>.csv`` to a ``time_engine`` study run.

    python optatmo/fast_moments/code/time_engine.py --visit 2026031500200 --n-bins 742
"""
import argparse
import sys
import time

X32 = '--x32' in sys.argv
import jax  # noqa: E402
jax.config.update('jax_enable_x64', not X32)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.optatmo import staged_fit  # noqa: E402
from rubinwork.optatmo.config import load_config  # noqa: E402
from rubinwork.optatmo.jax_optatmo import MOMENT_LABELS, JaxOptAtmoPSF  # noqa: E402
from rubinwork.optatmo.miw import MIWCalib  # noqa: E402
from rubinwork.optatmo.vmode_basis import unit_basis  # noqa: E402
from rubinwork.optatmo.vmode_fit import build_vmode_design  # noqa: E402
from rubinwork.products import catalog, optatmo_fits  # noqa: E402

VARIANT = 'se50_34-ftf'
#: (backend, stamp, oversample or mft_oversample, n_pupil, chunk); the first is
#: production. chunk = bins per lax.map step (None: one vmap over all bins).
SETTINGS = [('fft', 24, 12, None, None), ('fft', 24, 12, None, 128),
            ('fft', 24, 12, None, 32), ('fft', 24, 12, None, 8),
            ('fft', 24, 11, None, None), ('fft', 20, 12, None, None),
            ('mft', 24, 4, 128, None), ('mft', 24, 4, 192, None), ('mft', 24, 4, 256, None)]


def bins(visit, n_bins):
    vcfg = optatmo_fits.variant_config(VARIANT)
    cfg = staged_fit.apply_model_overrides(load_config(), vcfg.get('config_overrides'))
    man = catalog.manifest('miw', vcfg['miw'], build='external')
    miw = MIWCalib(man['location'], physical_filter=vcfg['miw_filter'])
    f = optatmo_fits.load_fit(visit, VARIANT)
    unit = unit_basis(optatmo_fits.load_basis(visit, VARIANT))
    jmax = cfg['geometry']['jmax']
    idx = np.random.default_rng(0).choice(len(f['thx']), min(n_bins, len(f['thx'])),
                                          replace=False)
    thx, thy, det = f['thx'][idx], f['thy'][idx], f['detector'][idx]
    G = build_vmode_design(unit, thx, thy, jmax, fp_radius=1.75)[0]
    z0 = np.nan_to_num(miw.zernikes(thx, thy, np.full(len(idx), np.deg2rad(float(f['rot']))),
                                    jmax, det))
    return cfg, z0, G, f['A_unit'][-1], f['atm'][-1], f['data_mom'][idx], f['data_err'][idx]


def engine(cfg, backend, stamp, over, n_pupil):
    g = cfg['geometry']
    kw = dict(jmax=g['jmax'], diam=g['diam'], obscuration=g['obscuration'],
              lam_nm=g['lam_nm'], pixel_scale=g['pixel_scale'], stamp=stamp,
              annular=g.get('annular', False), kernel=cfg['atmosphere']['kernel'],
              L0=cfg['atmosphere']['L0'], backend=backend)
    if backend == 'fft':
        kw['oversample'] = over
    else:
        kw.update(mft_oversample=over, n_pupil=n_pupil)
    return JaxOptAtmoPSF(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--visit', type=int, default=2026031500200)
    ap.add_argument('--n-bins', type=int, default=742)
    ap.add_argument('--repeat', type=int, default=3)
    ap.add_argument('--x32', action='store_true')
    args = ap.parse_args()
    cfg, z0, G, A, atm, data, err = bins(args.visit, args.n_bins)
    sel = jnp.asarray([MOMENT_LABELS.index(m) for m in cfg['fit']['moments']])
    dt = jnp.float32 if args.x32 else jnp.float64
    z0, G, data, err = (jnp.asarray(x, dt) for x in (z0, G, data, err))
    p = jnp.asarray(np.concatenate([A, atm]), dt)
    n_dz = len(A)
    device = jax.devices()[0].platform
    run = study_run('optatmo/fast_moments', 'time_engine')
    ref_file = run.path / f'ref_moments_{args.visit}_{len(z0)}.npy'
    rows = []
    # float32 runs compare against the float64 production moments, when saved.
    ref = np.load(ref_file) if (args.x32 and ref_file.exists()) else None
    for backend, stamp, over, npup, chunk in SETTINGS:
        try:
            model = engine(cfg, backend, stamp, over, npup)
        except AssertionError as exc:
            print(f'{backend} {stamp} {over} {npup} {chunk}: {exc}')
            continue

        def moments(q, model=model, chunk=chunk):
            Z = z0 + jnp.einsum('skp,p->sk', G, q[:n_dz])
            one = jax.vmap(lambda z: model.moments_adaptive(z, q[n_dz:]))
            if chunk is None:
                return one(Z)
            n = Z.shape[0]
            pad = (-n) % chunk
            Zp = jnp.concatenate([Z, jnp.repeat(Z[-1:], pad, axis=0)]).reshape(
                -1, chunk, Z.shape[1])
            return jax.lax.map(one, Zp).reshape(-1, len(MOMENT_LABELS))[:n]

        def chi2(q):
            r = (data[:, sel] - moments(q)[:, sel]) / err[:, sel]
            return jnp.sum(r ** 2)

        vg = jax.jit(jax.value_and_grad(chi2))
        t0 = time.time()
        jax.block_until_ready(vg(p))
        t_compile = time.time() - t0
        ts = []
        for _ in range(args.repeat):
            t0 = time.time()
            jax.block_until_ready(vg(p))
            ts.append(time.time() - t0)
        mom = np.asarray(jax.jit(moments)(p))
        if ref is None:
            ref = mom
            if not args.x32:
                np.save(ref_file, ref)
        dm = np.abs(mom - ref)[:, np.asarray(sel)] / np.asarray(err)[:, np.asarray(sel)]
        row = dict(device=device, x64=not args.x32, backend=backend, stamp=stamp,
                   oversample=over, n_pupil=npup, chunk=chunk, n_bins=int(len(z0)),
                   t_compile_s=t_compile, t_value_grad_s=float(np.median(ts)),
                   t_per_bin_ms=1e3 * float(np.median(ts)) / len(z0),
                   dmom_over_err_median=float(np.median(dm)),
                   dmom_over_err_max=float(np.max(dm)))
        row.update({f'dmax_{m}': float(dm[:, k].max())
                    for k, m in enumerate(cfg['fit']['moments'])})
        rows.append(row)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
               if not k.startswith('dmax_')}, flush=True)
    out = run.path / f'engine_{device}_{"x32" if args.x32 else "x64"}.csv'
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f'wrote {out}')


if __name__ == '__main__':
    main()
