"""The Zernike-integral (phase-gradient) moment formula against the Fraunhofer model,
at the fitted wavefronts of ``optatmo_fits`` visits.

Per visit: rebuild the fit's forward model at its final parameters (wavefront = MIW +
v-modes, von Kármán atmosphere), so the Fraunhofer HSM moments of each bin are the
truth. Evaluate `moments_analytic.analytic_moments` (geometric, unweighted, Gaussian
atmosphere of sigma = FWHM / 2.3548, plus the atmosphere's shear at 2nd order) on the
same wavefronts. Per fitted moment: Pearson r and Spearman rho of formula against truth,
a Huber calibration truth = a + b * formula fitted on the other visits, and the
calibrated error against the bins' errors and against the fit's own residuals. Then the
linearized shift of the fitted parameters if the calibrated formula replaced the
Fraunhofer model, delta p = -(J^T J)^+ J^T delta r, against the parameter errors scaled
by sqrt(chi2/dof). Writes ``metrics.csv``, ``shifts.csv`` and ``eval_formula.pdf`` to an
``eval_formula`` study run.

    python optatmo/fast_moments/code/eval_formula.py --n-visits 3
"""
import argparse
import pathlib
import sys
import time

import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from moments_analytic import AnnularPupil, analytic_moments  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.optatmo import fit as fitmod, staged_fit  # noqa: E402
from rubinwork.optatmo.config import ParamLayout, load_config  # noqa: E402
from rubinwork.optatmo.jax_optatmo import MOMENT_LABELS  # noqa: E402
from rubinwork.optatmo.miw import MIWCalib  # noqa: E402
from rubinwork.optatmo.model import Forward  # noqa: E402
from rubinwork.optatmo.vmode_basis import unit_basis  # noqa: E402
from rubinwork.optatmo.vmode_fit import build_vmode_design  # noqa: E402
from rubinwork.products import catalog, optatmo_fits  # noqa: E402

VARIANT = 'se50_34-ftf'


def setup(variant=VARIANT):
    vcfg = optatmo_fits.variant_config(variant)
    cfg = staged_fit.apply_model_overrides(load_config(), vcfg.get('config_overrides'))
    man = catalog.manifest('miw', vcfg['miw'], build='external')
    miw = MIWCalib(man['location'], physical_filter=vcfg['miw_filter'])
    return cfg, fitmod.build_model(cfg), miw


def visit_forward(visit, cfg, model, miw, variant=VARIANT):
    """Forward model and final parameters of one fitted visit."""
    f = optatmo_fits.load_fit(visit, variant)
    unit = unit_basis(optatmo_fits.load_basis(visit, variant))
    jmax = cfg['geometry']['jmax']
    names = [f'v{i + 1}' for i in range(unit['U_eff'].shape[1])]
    layout = ParamLayout({**cfg, 'moment_offsets': {'moments': [], 'init': 0.0}}, names)
    rot = np.full(len(f['thx']), np.deg2rad(float(f['rot'])))
    G = build_vmode_design(unit, f['thx'], f['thy'], jmax, fp_radius=1.75)[0]
    z0 = np.nan_to_num(miw.zernikes(f['thx'], f['thy'], rot, jmax, f['detector']))
    fwd = Forward(model, layout, z0, G, f['data_mom'], f['data_err'],
                  cfg['fit']['moments'], cfg['fit'].get('weights', {}) or {})
    p = np.concatenate([f['A_unit'][-1], f['atm'][-1]])
    return f, fwd, p, z0 + np.einsum('sjv,v->sj', G, f['A_unit'][-1])


def formula_moments(Z, atm, pupil):
    """Analytic moments per bin, in MOMENT_LABELS order (arcsec**n)."""
    fwhm, g1, g2 = (float(a) for a in atm)
    s2 = (fwhm / 2.3548) ** 2
    gsq = g1 * g1 + g2 * g2
    # Sheared circular Gaussian: covariance s2 * S S^T, S the unit-determinant shear.
    S = np.array([[1 + g1, g2], [g2, 1 - g1]]) / np.sqrt(1 - gsq)
    C = s2 * S @ S.T
    out = np.zeros((len(Z), len(MOMENT_LABELS)))
    for i, z in enumerate(Z):
        m = analytic_moments(z, pupil, sigma_atm_arcsec=np.sqrt(s2))
        # Replace the isotropic 2nd-order atmosphere by the sheared one.
        m['e1'] += C[0, 0] - C[1, 1]
        m['e2'] += 2 * C[0, 1]
        m['e0'] += C[0, 0] + C[1, 1] - 2 * s2
        out[i] = [m[k] for k in MOMENT_LABELS]
    return out


def residual_jacobian(fwd, p, batch=128):
    """d(residuals)/dp, (n_bins, n_fit_moments, n_params), in bin batches."""
    model, sel, w, n_dz = fwd.model, fwd.sel, jnp.sqrt(fwd.w), fwd.n_dz
    atm_pos, atm_init = fwd.atm_free_pos, fwd.atm_init

    def res(q, z0, G, d, e):
        Z = z0 + jnp.einsum('skp,p->sk', G, q[:n_dz])
        atm = atm_init
        for ai, pi in atm_pos:
            atm = atm.at[ai].set(q[pi])
        M = jax.vmap(lambda z: model.moments_adaptive(z, atm))(Z)
        return (d[:, sel] - M[:, sel]) / e[:, sel] * w[None, :]

    jvp = jax.jit(lambda q, t, z0, G, d, e:
                  jax.jvp(lambda x: res(x, z0, G, d, e), (q,), (t,))[1])
    n = fwd.d.shape[0]
    q = jnp.asarray(p)
    cols = []
    for k in range(len(p)):
        t = jnp.zeros(len(p)).at[k].set(1.0)
        parts = [np.asarray(jvp(q, t, fwd.z0[i:i + batch], fwd.G[i:i + batch],
                                fwd.d[i:i + batch], fwd.e[i:i + batch]))
                 for i in range(0, n, batch)]
        cols.append(np.concatenate(parts))
        print(f'    jacobian column {k + 1}/{len(p)}', flush=True)
    return np.stack(cols, axis=-1)


def huber(x, y):
    fit = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
    return float(fit.params[0]), float(fit.params[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-visits', type=int, default=3)
    ap.add_argument('--visits', type=int, nargs='*')
    ap.add_argument('--pupil-grid', type=int, default=192)
    args = ap.parse_args()
    run = study_run('optatmo/fast_moments', 'eval_formula')
    cfg, model, miw = setup()
    fit_m = cfg['fit']['moments']
    sel = [MOMENT_LABELS.index(m) for m in fit_m]
    pupil = AnnularPupil(diam=cfg['geometry']['diam'],
                         obscuration=cfg['geometry']['obscuration'], ngrid=args.pupil_grid)
    visits = args.visits or optatmo_fits.visits(VARIANT)[:args.n_visits]

    per = {}
    for v in visits:
        t0 = time.time()
        f, fwd, p, Z = visit_forward(v, cfg, model, miw)
        truth = np.asarray(jax.jit(fwd.moments)(jnp.asarray(p)))
        t_fr = time.time() - t0
        t1 = time.time()
        form = formula_moments(Z, f['atm'][-1], pupil)
        t_an = time.time() - t1
        check = float(np.max(np.abs(truth - f['model_mom'][-1])))
        print(f'{v}: {len(Z)} bins; |recomputed - stored model| max {check:.2e}; '
              f'Fraunhofer {t_fr:.0f} s, formula {t_an:.1f} s', flush=True)
        J = residual_jacobian(fwd, p)
        per[v] = dict(f=f, fwd=fwd, p=p, truth=truth, form=form, J=J,
                      t_fraunhofer_s=t_fr, t_formula_s=t_an, check=check)

    rows, shifts = [], []
    for v, d in per.items():
        others = [u for u in per if u != v] or [v]
        cal = {}
        for j in sel:
            x = np.concatenate([per[u]['form'][:, j] for u in others])
            y = np.concatenate([per[u]['truth'][:, j] for u in others])
            cal[j] = huber(x, y)
        f, truth, form = d['f'], d['truth'], d['form']
        form_cal = form.copy()
        for j in sel:
            form_cal[:, j] = cal[j][0] + cal[j][1] * form[:, j]
        resid_fit = f['data_mom'] - truth
        for j, m in zip(sel, fit_m):
            dm = form_cal[:, j] - truth[:, j]
            rows.append(dict(
                visit=v, moment=m, pearson=float(stats.pearsonr(form[:, j], truth[:, j])[0]),
                spearman=float(stats.spearmanr(form[:, j], truth[:, j])[0]),
                cal_intercept=cal[j][0], cal_slope=cal[j][1],
                err_over_bin_err=float(nmad(dm) / np.median(f['data_err'][:, j])),
                err_over_fit_resid=float(nmad(dm) / nmad(resid_fit[:, j]))))

        # Linearized parameter shift from the calibrated formula error.
        w = np.sqrt(np.asarray(d['fwd'].w))
        dr = -((form_cal - truth)[:, sel] / f['data_err'][:, sel]) * w[None, :]
        Jm = d['J'].reshape(-1, d['J'].shape[-1])
        F = Jm.T @ Jm
        Finv = np.linalg.pinv(F, rcond=1e-10)
        r0 = np.asarray(d['fwd'].residuals(jnp.asarray(d['p']))).ravel()
        dof = max(len(r0) - Jm.shape[1], 1)
        scale = float(np.sqrt(r0 @ r0 / dof))
        dp = -Finv @ Jm.T @ dr.ravel()
        sig = np.sqrt(np.clip(np.diag(Finv), 0, None)) * scale
        layout = d['fwd'].layout
        names = list(layout.dz_names) + [f'atm_{a}' for a in layout.atm_free]
        for k, n in enumerate(names):
            shifts.append(dict(visit=v, param=n, shift=float(dp[k]), sigma=float(sig[k]),
                               shift_over_sigma=float(dp[k] / sig[k]) if sig[k] > 0 else np.nan,
                               chi2_per_dof=scale ** 2))

    met, sh = pd.DataFrame(rows), pd.DataFrame(shifts)
    met.to_csv(run.path / 'metrics.csv', index=False)
    sh.to_csv(run.path / 'shifts.csv', index=False)
    timing = pd.DataFrame([dict(visit=v, n_bins=len(d['truth']), t_fraunhofer_s=d['t_fraunhofer_s'],
                                t_formula_s=d['t_formula_s'], max_recompute_diff=d['check'])
                           for v, d in per.items()])
    timing.to_csv(run.path / 'timing.csv', index=False)

    with PdfPages(run.path / 'eval_formula.pdf') as pdf:
        summ = met.groupby('moment', sort=False)[['pearson', 'spearman', 'cal_slope',
                                                  'err_over_bin_err', 'err_over_fit_resid']].median()
        key = sh[sh.param.isin(['v1', 'v2', 'v3', 'atm_fwhm', 'atm_g1', 'atm_g2'])]
        ks = key.groupby('param')['shift_over_sigma'].median()
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis('off')
        txt = (f'Formula vs Fraunhofer, {len(per)} visits (count): {", ".join(map(str, per))}\n\n'
               'Per fitted moment, median over visits (dimensionless):\n'
               + summ.round(3).to_string() +
               '\n\nLinearized parameter shift / sigma (sigma scaled by sqrt(chi2/dof)), '
               'median over visits:\n' + ks.round(3).to_string() +
               f'\n\nmax |shift/sigma| over all v-modes, per visit:\n'
               + sh[sh.param.str.startswith('v')].groupby('visit')['shift_over_sigma']
               .apply(lambda s: np.nanmax(np.abs(s))).round(2).to_string() +
               '\n\nTiming (s, this node):\n' + timing.round(2).to_string(index=False))
        ax.text(0.01, 0.99, txt, va='top', family='monospace', fontsize=8)
        pdf.savefig(fig)
        plt.close(fig)
        v = next(iter(per))
        fig, axes = plt.subplots(2, 4, figsize=(11, 6.5))
        for ax, j, m in zip(axes.flat, sel, fit_m):
            ax.scatter(per[v]['form'][:, j], per[v]['truth'][:, j], s=4, alpha=0.4,
                       edgecolors='none')
            ax.set_title(m, fontsize=9)
            ax.set_xlabel('formula (arcsec**n)', fontsize=7)
            ax.set_ylabel('Fraunhofer HSM (arcsec**n)', fontsize=7)
            ax.tick_params(labelsize=6)
        fig.suptitle(f'visit {v}: per-bin moments, formula against Fraunhofer', fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)
    print(summ.round(3).to_string())
    print(ks.round(3).to_string())
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
