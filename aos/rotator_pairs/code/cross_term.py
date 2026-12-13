"""Elevation x rotator cross-term: one harmonic model fit to elevation and rotator pairs.

For each camera hexapod DOF the DOF needed beyond the nominal LUT, ``need = R(Dev) +
Pi(Trim + dLUT)`` (22/12 on ``sparse_with22``), is modelled as

    need(e, t) = p1 sin e + p2 cos e + q1 cos t + q2 sin t + cos e (r1 cos t + r2 sin t)

with e the elevation and t the camera rotator angle; ``../cross_term.md`` gives the physics
and the derivation. A pair measures need(e2, t2) - need(e1, t1), so each pair gives one row
``d(need) = a + sum_i c_i d(b_i)`` over the six basis functions b_i, fitted by Huber with
night-clustered errors. The fit is made three ways per epoch: elevation pairs only, rotator
pairs only, and both together (a pair in both sets counted once). The joint model is then
evaluated at the bounce conditions: the elevation bounce at t = 0 deg against 70 deg
elevation, and the rotator bounce at e = 70 deg against 0 deg rotator angle.

Pair cuts are those of the two studies: elevation pairs |dEl| >= 2.5 deg, |dRot| < 5 deg;
rotator pairs 2 <= |dRot| < 15 deg, |dEl| < 5 deg; both same band, dt <= 5 min, no azimuth
cut. Writes ``coefficients.csv``, ``model_vs_bounce.csv`` and ``cross_term.pdf`` into a dated
run directory.

    python aos/rotator_pairs/code/cross_term.py
"""
import argparse

import matplotlib
matplotlib.use('Agg')

from rubinwork.common import study_run

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--epochs', nargs='+', default=['old', 'v23pre', 'v23post'],
               choices=['old', 'v23pre', 'v23post'])
args = p.parse_args()

EPOCH_DAYS = {'old': (20250415, 20251208), 'v23pre': (20251209, 20260418),
              'v23post': (20260420, 20261114)}
EXTRA_LUT_NIGHTS = [20251214, 20251216, 20260419]
MAX_DT_MIN = 5.0
EL_CUTS = dict(d_el=(2.5, float('inf')), d_rot=(0.0, 5.0))   # elevation pairs [deg]
ROT_CUTS = dict(d_el=(0.0, 5.0), d_rot=(2.0, 15.0))          # rotator pairs [deg]
CWFS_VARIANT = 'd14-sparse_rso1224'
FSM = ('sparse_with22', '20261114')
NOLL = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]
CAM = [5, 6, 7, 8, 9]
MAIN = [6, 9]  # Cam dx, Cam ry: the DOF asked for; the other three on a later page
LABEL = {5: 'Cam dz', 6: 'Cam dx', 7: 'Cam dy', 8: 'Cam rx', 9: 'Cam ry'}
BASIS = ['sin_e', 'cos_e', 'cos_t', 'sin_t', 'cos_e_cos_t', 'cos_e_sin_t']
COEF = ['p1', 'p2', 'q1', 'q2', 'r1', 'r2']
EL_BOUNCE = ('d14s-batoid-22_12', 70.0)          # variant, A elevation [deg]
ROT_BOUNCE = ('d14s-batoid-T724-22_12', 'd14sr-batoid-T724multi-22_12')  # A = 0 deg, e = 70 deg
ROT_BOUNCE_EL_DEG = 70.0
ROT_BINS = [(-90.0, -30.0), (-30.0, -5.0), (-5.0, 20.0), (20.0, 90.0)]  # [deg]
EL_BINS = [(25.0, 45.0), (45.0, 60.0), (60.0, 70.0), (70.0, 85.0)]       # [deg]
COLOR = {'old': 'C0', 'v23pre': 'C3', 'v23post': 'C4'}

run = study_run('aos/rotator_pairs', 'cross_term_22_12', date='20261213')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from rubinwork import aos_state  # noqa: E402
from rubinwork import visit_pairs as VP  # noqa: E402
from rubinwork.common.utils import setup_plotting  # noqa: E402
from rubinwork.products import cwfs_science  # noqa: E402
from rubinwork.products import value_added as efd_db  # noqa: E402
from rubinwork.products.bounce_aba import reader as bounce_aba  # noqa: E402
from rubinwork.products.fitted_smatrix import reader as fsm_reader  # noqa: E402
from rubinwork.thermal_focus import lib as tf_lib  # noqa: E402

setup_plotting()


def unit(k):
    return 'deg' if k in (8, 9) else 'um'


def basis(e_deg, t_deg):
    """The six basis functions [dimensionless] at elevation e and rotator angle t [deg]."""
    e, t = np.broadcast_arrays(np.radians(np.asarray(e_deg, float)),
                               np.radians(np.asarray(t_deg, float)))
    return np.stack([np.sin(e), np.cos(e), np.cos(t), np.sin(t), np.cos(e) * np.cos(t),
                     np.cos(e) * np.sin(t)], axis=-1)


def load_visits():
    trim_cols = [f'dof{k}' for k in range(50)]
    dlut_cols = [f'dlut_dof{k}' for k in range(10)]
    vis = efd_db.visits(columns=['visit_id', 'day_obs', 'seq_num'] + trim_cols + dlut_cols)
    vis = vis.dropna(subset=dlut_cols)
    for k in range(10):
        vis[f'dof{k}'] = vis[f'dof{k}'] + vis[f'dlut_dof{k}']
    vis = efd_db.join_consdb(vis, groups=('meta',))
    sci = vis[vis['img_type'] == 'science'].dropna(
        subset=['band', 'obs_start_mjd', 'altitude_deg', 'azimuth_deg_consdb', 'rotator_angle_deg'])
    sci = sci.copy()
    for c in ('obs_start_mjd', 'altitude_deg', 'azimuth_deg_consdb', 'rotator_angle_deg'):
        sci[c] = pd.to_numeric(sci[c]).astype(float)
    return sci


def fit(dX, y, nights):
    """Huber fit of y on [1, dX] with night-clustered covariance; drops non-finite rows."""
    ok = np.isfinite(y)
    X = np.column_stack([np.ones(ok.sum()), dX[ok]])
    res = sm.RLM(y[ok], X, M=sm.robust.norms.HuberT()).fit()
    cov = VP.huber_cluster_cov(X, y[ok], nights[ok], res.params, res.scale)
    return res.params[1:], cov[1:, 1:], int(ok.sum()), len(np.unique(nights[ok]))


def predict(c, cov, e_deg, t_deg, e0_deg, t0_deg):
    """Model need(e, t) - need(e0, t0) and its error."""
    d = basis(e_deg, t_deg) - basis(e0_deg, t0_deg)
    val = d @ c
    err = np.sqrt(np.einsum('ni,ij,nj->n', d, cov, d))
    return val, err


def huber_slope(x, y, extra=None):
    ok = np.isfinite(y)
    cols = [x[ok]] + ([] if extra is None else [extra[ok]])
    res = sm.RLM(y[ok], sm.add_constant(np.column_stack(cols)), M=sm.robust.norms.HuberT()).fit()
    return res.params[1], res.bse[1]


sci_all = load_visits()
ccd = cwfs_science.load_table('ccd_visits', CWFS_VARIANT)
se = fsm_reader.state_estimator(*FSM, dof_set='standard_22', n_modes=12)
DOF22 = aos_state.DOF_SETS['standard_22']

coef_rows, pair_sets = [], {}
for epoch in args.epochs:
    lo, hi = EPOCH_DAYS[epoch]
    drop = [] if epoch == 'old' else sorted(
        [n for n in tf_lib.LUT_EPOCH_OFFSET_NIGHTS if n >= lo] + EXTRA_LUT_NIGHTS)
    sci = sci_all[(sci_all['day_obs'] >= lo) & (sci_all['day_obs'] <= hi)
                  & ~sci_all['day_obs'].isin(drop)]
    pe = VP.find_pairs(sci, MAX_DT_MIN, max_daz=None, **EL_CUTS).assign(kind='elevation')
    pr = VP.find_pairs(sci, MAX_DT_MIN, max_daz=None, **ROT_CUTS).assign(kind='rotator')
    pv = np.unique(np.r_[pe['visit_id_1'], pe['visit_id_2'], pr['visit_id_1'], pr['visit_id_2']])
    z_dev = VP.corner_deviation(ccd, pv, zk_noll=NOLL)
    sci_i = sci.set_index('visit_id')
    pvis = VP.recover_states(z_dev, sci_i, se, 12, 'standard_22')
    vids = pvis.index.to_numpy()
    dev50 = np.zeros((len(vids), 50))
    trim50 = np.zeros_like(dev50)
    for k in DOF22:
        dev50[:, k] = pvis[f'dev_dof{k}']
    trim50[:, DOF22] = sci_i.loc[vids, [f'dof{k}' for k in DOF22]].to_numpy(float)
    need50 = dev50 + VP.project_dofs(trim50, se, 12)
    per = pd.DataFrame({f'need_dof{k}': need50[:, k] for k in CAM}, index=pvis.index)
    both = pd.concat([pe, pr], ignore_index=True)
    # A pair in both sets is counted once in the joint fit.
    both['in_both'] = both.duplicated(['visit_id_1', 'visit_id_2'], keep=False)
    both = both.drop_duplicates(['visit_id_1', 'visit_id_2'], keep='first').reset_index(drop=True)
    both = VP.attach_deltas(both, per, [f'need_dof{k}' for k in CAM])
    both = both[both['d_need_dof6'].notna()].reset_index(drop=True)
    both['el_2_deg'] = both['el_1_deg'] + both['d_el_deg']
    both['rot_2_deg'] = both['rot_1_deg'] + both['d_rot_deg']
    dB = basis(both['el_2_deg'], both['rot_2_deg']) - basis(both['el_1_deg'], both['rot_1_deg'])
    for i, b in enumerate(BASIS):
        both[f'd_{b}'] = dB[:, i]
    pair_sets[epoch] = both
    print(f'{epoch}: {int((both.kind == "elevation").sum())} elevation pairs, '
          f'{int((both.kind == "rotator").sum())} rotator pairs ({int(both.in_both.sum() // 2)} in '
          f'both, counted once), {both.day_obs.nunique()} nights')
    nights = both['day_obs'].to_numpy()
    for k in CAM:
        y = both[f'd_need_dof{k}'].to_numpy(float)
        for name, m in (('elevation', both['kind'].eq('elevation') | both['in_both']),
                        ('rotator', both['kind'].eq('rotator') | both['in_both']),
                        ('joint', np.ones(len(both), bool))):
            m = np.asarray(m)
            c, cov, n, nn = fit(dB[m], y[m], nights[m])
            coef_rows.append(dict(epoch=epoch, dof=k, label=LABEL[k], unit=unit(k), fit=name,
                                  n_pairs=n, n_nights=nn,
                                  **{cn: c[i] for i, cn in enumerate(COEF)},
                                  **{f'{cn}_err': np.sqrt(cov[i, i]) for i, cn in enumerate(COEF)},
                                  cov=';'.join(f'{v:.6g}' for v in cov.ravel())))
coefs = pd.DataFrame(coef_rows)
coefs.to_csv(run.path / 'coefficients.csv', index=False, float_format='%.6g')


def coef_of(epoch, k, name='joint'):
    r = coefs[(coefs['epoch'] == epoch) & (coefs['dof'] == k) & (coefs['fit'] == name)].iloc[0]
    return (np.array([r[c] for c in COEF]),
            np.array([float(v) for v in r['cov'].split(';')]).reshape(6, 6))


# Bounce points (22/12).
eb = bounce_aba.load_table('aba_state', EL_BOUNCE[0])
eb = eb[(eb['kind'] == 'dof') & eb['index'].isin(CAM)]
rb = pd.concat([bounce_aba.load_table('aba_state', v) for v in ROT_BOUNCE], ignore_index=True)
rb = rb[(rb['kind'] == 'dof') & rb['index'].isin(CAM)]

mrows = []
for epoch in args.epochs:
    for k in CAM:
        c, cov = coef_of(epoch, k)
        for el in sorted(eb['b_elev_deg'].unique()):
            v, e = predict(c, cov, [el], [0.0], EL_BOUNCE[1], 0.0)
            b = eb[(eb['index'] == k) & (eb['b_elev_deg'] == el)]
            mrows.append(dict(epoch=epoch, dof=k, label=LABEL[k], unit=unit(k), bounce='elevation',
                              at_deg=el, model=v[0], model_err=e[0], bounce_mean=b['delta'].mean(),
                              n_nights=len(b)))
        for t in sorted(rb['b_rot_deg'].unique()):
            v, e = predict(c, cov, [ROT_BOUNCE_EL_DEG], [t], ROT_BOUNCE_EL_DEG, 0.0)
            b = rb[(rb['index'] == k) & (rb['b_rot_deg'] == t)]
            mrows.append(dict(epoch=epoch, dof=k, label=LABEL[k], unit=unit(k), bounce='rotator',
                              at_deg=t, model=v[0], model_err=e[0], bounce_mean=b['delta'].mean(),
                              n_nights=len(b)))
mvb = pd.DataFrame(mrows)
mvb.to_csv(run.path / 'model_vs_bounce.csv', index=False, float_format='%.6g')
print(mvb[mvb['dof'].isin(MAIN)].to_string(index=False, float_format=lambda v: f'{v:+.4g}'))

EL_GRID = np.linspace(25.0, 80.0, 56)
ROT_GRID = np.linspace(-70.0, 70.0, 57)
with PdfPages(run.path / 'cross_term.pdf') as pdf:
    lines = ['Elevation x rotator cross-term: harmonic model fit to elevation and rotator pairs',
             '', 'need(e, t) = p1 sin e + p2 cos e + q1 cos t + q2 sin t + cos e (r1 cos t + r2 sin t)',
             '  e = elevation, t = camera rotator angle (ConsDB physical_rotator_angle);',
             '  need = R(Dev) + Pi(Trim + dLUT), 22/12 on sparse_with22, from ' + CWFS_VARIANT,
             '  fit: d(need) = a + sum_i c_i d(b_i) per pair, Huber, night-clustered errors',
             '  r1, r2: the cross-term (lateral gravity ~ cos e, turning with the rotator)', '',
             'Coefficients, in the DOF unit per unit basis function (basis dimensionless):', '']
    for k in CAM:
        lines.append(f'{LABEL[k]} [{unit(k)}]')
        lines.append(f'  {"epoch":<8}{"fit":<10}{"pairs":>8}{"nights":>7}'
                     + ''.join(f'{c:>22}' for c in COEF))
        for _, r in coefs[coefs['dof'] == k].iterrows():
            lines.append(f'  {r.epoch:<8}{r.fit:<10}{r.n_pairs:>8d}{r.n_nights:>7d}'
                         + ''.join(f'{r[c]:>+12.4g} +-{r[c + "_err"]:<8.2g}' for c in COEF))
        lines.append('')
    fig = plt.figure(figsize=(17, 11))
    fig.text(0.02, 0.98, '\n'.join(lines), fontsize=6.2, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)

    for page_dofs in (MAIN, [k for k in CAM if k not in MAIN]):
        fig, axs = plt.subplots(len(page_dofs), 2, figsize=(15, 4.8 * len(page_dofs)),
                                layout='constrained', squeeze=False)
        for row, k in zip(axs, page_dofs):
            ax = row[0]
            for epoch in args.epochs:
                c, cov = coef_of(epoch, k)
                v, e = predict(c, cov, EL_GRID, np.zeros_like(EL_GRID), EL_BOUNCE[1], 0.0)
                ax.plot(EL_GRID, v, color=COLOR[epoch], lw=2, label=f'model {epoch}, t = 0 deg')
                ax.fill_between(EL_GRID, v - e, v + e, color=COLOR[epoch], alpha=0.15)
            b = eb[eb['index'] == k]
            ax.errorbar(b['b_elev_deg'], b['delta'], yerr=b['err'], fmt='o', color='k', ms=4,
                        capsize=2, label='elevation bounce B - A, per night')
            ax.plot([EL_BOUNCE[1]], [0.0], 'o', mfc='none', mec='k', ms=7)
            ax.axhline(0, color='0.6', lw=0.5)
            ax.set_xlabel('elevation [deg] (rotator 0 deg; A = 70 deg, open circle)', fontsize=8)
            ax.set_ylabel(f'{LABEL[k]} [{unit(k)}]')
            ax.set_title(f'{LABEL[k]}: joint model at rotator 0 deg against the elevation bounce',
                         fontsize=9)
            ax.legend(fontsize=7)
            ax = row[1]
            for epoch in args.epochs:
                c, cov = coef_of(epoch, k)
                v, e = predict(c, cov, np.full_like(ROT_GRID, ROT_BOUNCE_EL_DEG), ROT_GRID,
                               ROT_BOUNCE_EL_DEG, 0.0)
                ax.plot(ROT_GRID, v, color=COLOR[epoch], lw=2, label=f'model {epoch}, e = 70 deg')
                ax.fill_between(ROT_GRID, v - e, v + e, color=COLOR[epoch], alpha=0.15)
            b = rb[rb['index'] == k]
            for night, g in b.groupby('night'):
                ax.errorbar(g['b_rot_deg'], g['delta'], yerr=g['err'], fmt='o', color='k',
                            mfc='k' if night >= 20261205 else 'w', ms=5, capsize=2,
                            label=f'rotator bounce B - A, {night}')
            ax.plot([0.0], [0.0], 'o', mfc='none', mec='k', ms=7)
            ax.axhline(0, color='0.6', lw=0.5)
            ax.set_xlabel('camera rotator angle [deg] (elevation 70 deg; A = 0 deg, open circle)',
                          fontsize=8)
            ax.set_ylabel(f'{LABEL[k]} [{unit(k)}]')
            ax.set_title(f'{LABEL[k]}: joint model at elevation 70 deg against the rotator bounce',
                         fontsize=9)
            ax.legend(fontsize=7)
        fig.suptitle('Joint elevation x rotator model (22/12) evaluated at the bounce conditions, '
                     'band +-1 sigma night-clustered; bounce points 22/12', fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)

    # How the cross-term shows in the data: elevation slope by rotator angle and rotator slope
    # by elevation, binned pair fits against the joint model's derivatives.
    fig, axs = plt.subplots(len(MAIN), 2, figsize=(15, 4.8 * len(MAIN)), layout='constrained',
                            squeeze=False)
    for row, k in zip(axs, MAIN):
        for epoch in args.epochs:
            ps = pair_sets[epoch]
            c, _ = coef_of(epoch, k)
            pe = ps[ps['kind'].eq('elevation') | ps['in_both']]
            tm = pe['rot_1_deg'] + 0.5 * pe['d_rot_deg']
            em = pe['el_1_deg'] + 0.5 * pe['d_el_deg']
            xs, ys, es = [], [], []
            for lo, hi in ROT_BINS:
                m = ((tm >= lo) & (tm < hi)).to_numpy()
                s, se_ = huber_slope(pe['d_el_deg'].to_numpy()[m], pe[f'd_need_dof{k}'].to_numpy()[m])
                xs.append(np.median(tm[m]))
                ys.append(s)
                es.append(se_)
            row[0].errorbar(xs, ys, yerr=es, fmt='o', color=COLOR[epoch], ms=5, capsize=2,
                            label=f'{epoch}: elevation pairs, Huber slope per rotator bin')
            e0 = float(np.median(em))
            d = (basis(e0 + 0.5, ROT_GRID) - basis(e0 - 0.5, ROT_GRID)) @ c
            row[0].plot(ROT_GRID, d, color=COLOR[epoch], lw=1.5,
                        label=f'{epoch}: model d/de at e = {e0:.0f} deg (median)')
            pr = ps[ps['kind'].eq('rotator') | ps['in_both']]
            tm = pr['rot_1_deg'] + 0.5 * pr['d_rot_deg']
            em = pr['el_1_deg'] + 0.5 * pr['d_el_deg']
            inner = ((tm >= -30) & (tm < 20)).to_numpy()
            xs, ys, es = [], [], []
            for lo, hi in EL_BINS:
                m = inner & ((em >= lo) & (em < hi)).to_numpy()
                s, se_ = huber_slope(pr['d_rot_deg'].to_numpy()[m], pr[f'd_need_dof{k}'].to_numpy()[m],
                                     pr['d_el_deg'].to_numpy()[m])
                xs.append(np.median(em[m]))
                ys.append(s)
                es.append(se_)
            row[1].errorbar(xs, ys, yerr=es, fmt='o', color=COLOR[epoch], ms=5, capsize=2,
                            label=f'{epoch}: rotator pairs (midpoint rotator -30 to 20 deg)')
            t0 = float(np.median(tm[inner]))
            d = (basis(EL_GRID, t0 + 0.5) - basis(EL_GRID, t0 - 0.5)) @ c
            row[1].plot(EL_GRID, d, color=COLOR[epoch], lw=1.5,
                        label=f'{epoch}: model d/dt at t = {t0:.0f} deg (median)')
        u = unit(k)
        row[0].set_xlabel('pair midpoint camera rotator angle [deg]', fontsize=8)
        row[0].set_ylabel(f'd {LABEL[k]} / d elevation [{u}/deg]')
        row[0].set_title(f'{LABEL[k]}: elevation slope against rotator angle', fontsize=9)
        row[1].set_xlabel('pair midpoint elevation [deg]', fontsize=8)
        row[1].set_ylabel(f'd {LABEL[k]} / d rotator [{u}/deg]')
        row[1].set_title(f'{LABEL[k]}: rotator slope against elevation', fontsize=9)
        for ax in row:
            ax.axhline(0, color='0.6', lw=0.5)
            ax.legend(fontsize=6)
    fig.suptitle('The cross-term in the pairs: binned Huber slopes (points, formal errors) against '
                 'the joint model derivative (lines)', fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)
print(f'Wrote {run.path}')
