"""Elevation x rotator cross-term: one harmonic model fit to elevation and rotator pairs.

For each camera hexapod DOF the DOF needed beyond the nominal LUT, ``need = R(Dev) +
Pi(Trim + dLUT)`` (22/12 on ``sparse_with22``), is modelled as

    need(e, t) = p1 sin e + p2 cos e + q1 cos t + q2 sin t + cos e (r1 cos t + r2 sin t)

with e the elevation and t the camera rotator angle; ``../cross_term.md`` gives the physics
and the derivation. A pair measures need(e2, t2) - need(e1, t1), so each pair gives one row
``d(need) = a + sum_i c_i d(b_i)`` over the six basis functions b_i, fitted by Huber with
night-clustered errors. The fit is made three ways per epoch: elevation pairs only, rotator
pairs only, and both together (a pair in both sets counted once). The joint model is then
evaluated at the bounce conditions, against the bounce from the FAM fit and from the in-focus
corner sensors (CWFS): the elevation bounce at t = 0 deg against 70 deg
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
p.add_argument('--recompute', action='store_true',
               help='rebuild the pair sets even if this run directory already holds them')
p.add_argument('--n-boot', type=int, default=50, help='night-bootstrap resamples per epoch')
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
EL_BOUNCE_CWFS = 'd14s-cwfs-22_12'  # the same bounces from the in-focus corner sensors
ROT_BOUNCE_CWFS = ('d14s-cwfs-T724-22_12', 'd14sr-cwfs-T724multi-22_12')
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


def build_pairs(epoch, sci_all, ccd, se):
    """Elevation and rotator pairs of one epoch with the camera DOF need at both ends."""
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
    # M2 dz (DOF 0) is carried for the thermal dz check; the model is fit to CAM only.
    per = pd.DataFrame({f'need_dof{k}': need50[:, k] for k in [0] + CAM}, index=pvis.index)
    both = pd.concat([pe, pr], ignore_index=True)
    # A pair in both sets is counted once in the joint fit.
    both['in_both'] = both.duplicated(['visit_id_1', 'visit_id_2'], keep=False)
    both = both.drop_duplicates(['visit_id_1', 'visit_id_2'], keep='first').reset_index(drop=True)
    both = VP.attach_deltas(both, per, [f'need_dof{k}' for k in [0] + CAM])
    both = both[both['d_need_dof6'].notna()].reset_index(drop=True)
    both['el_2_deg'] = both['el_1_deg'] + both['d_el_deg']
    both['rot_2_deg'] = both['rot_1_deg'] + both['d_rot_deg']
    return both


DOF22 = aos_state.DOF_SETS['standard_22']
se = fsm_reader.state_estimator(*FSM, dof_set='standard_22', n_modes=12)
pair_sets = {}
for epoch in args.epochs:
    path = run.path / f'pairs_{epoch}.parquet'
    if path.exists() and not args.recompute:
        pair_sets[epoch] = pd.read_parquet(path)
        print(f'{epoch}: pair set read from {path.name}')
        continue
    if 'sci_all' not in globals():
        sci_all = load_visits()
        ccd = cwfs_science.load_table('ccd_visits', CWFS_VARIANT)
    pair_sets[epoch] = build_pairs(epoch, sci_all, ccd, se)
    pair_sets[epoch].to_parquet(path, index=False)

coef_rows = []
for epoch in args.epochs:
    both = pair_sets[epoch]
    dB = basis(both['el_2_deg'], both['rot_2_deg']) - basis(both['el_1_deg'], both['rot_1_deg'])
    print(f'{epoch}: {int((both.kind == "elevation").sum())} elevation pairs, '
          f'{int((both.kind == "rotator").sum())} rotator pairs, {int(both.in_both.sum())} in '
          f'both (counted once), {both.day_obs.nunique()} nights')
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
ec = bounce_aba.load_table('aba_state', EL_BOUNCE_CWFS)
ec = ec[(ec['kind'] == 'dof') & ec['index'].isin(CAM)]
rc = pd.concat([bounce_aba.load_table('aba_state', v) for v in ROT_BOUNCE_CWFS], ignore_index=True)
rc = rc[(rc['kind'] == 'dof') & rc['index'].isin(CAM)]

mrows = []
for epoch in args.epochs:
    for k in CAM:
        c, cov = coef_of(epoch, k)
        for el in sorted(eb['b_elev_deg'].unique()):
            v, e = predict(c, cov, [el], [0.0], EL_BOUNCE[1], 0.0)
            b = eb[(eb['index'] == k) & (eb['b_elev_deg'] == el)]
            bc = ec[(ec['index'] == k) & (ec['b_elev_deg'] == el)]
            mrows.append(dict(epoch=epoch, dof=k, label=LABEL[k], unit=unit(k), bounce='elevation',
                              at_deg=el, model=v[0], model_err=e[0], bounce_mean=b['delta'].mean(),
                              bounce_cwfs_mean=bc['delta'].mean(), n_nights=len(b)))
        for t in sorted(rb['b_rot_deg'].unique()):
            v, e = predict(c, cov, [ROT_BOUNCE_EL_DEG], [t], ROT_BOUNCE_EL_DEG, 0.0)
            b = rb[(rb['index'] == k) & (rb['b_rot_deg'] == t)]
            bc = rc[(rc['index'] == k) & (rc['b_rot_deg'] == t)]
            mrows.append(dict(epoch=epoch, dof=k, label=LABEL[k], unit=unit(k), bounce='rotator',
                              at_deg=t, model=v[0], model_err=e[0], bounce_mean=b['delta'].mean(),
                              bounce_cwfs_mean=bc['delta'].mean(), n_nights=len(b)))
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
            ax.errorbar(b['b_elev_deg'] - 0.6, b['delta'], yerr=b['err'], fmt='o', color='k', ms=4,
                        capsize=2, label='elevation bounce B - A per night, FAM')
            b = ec[ec['index'] == k]
            ax.errorbar(b['b_elev_deg'] + 0.6, b['delta'], yerr=b['err'], fmt='D', color='C1',
                        mfc='w', ms=4, capsize=2, label='elevation bounce B - A per night, CWFS')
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
            for pts, off, col, src in ((rb, -1.5, 'k', 'FAM'), (rc, 1.5, 'C1', 'CWFS')):
                b = pts[pts['index'] == k]
                for night, g in b.groupby('night'):
                    ax.errorbar(g['b_rot_deg'] + off, g['delta'], yerr=g['err'], fmt='o', color=col,
                                mfc=col if night >= 20261205 else 'w', ms=5, capsize=2,
                                label=f'rotator bounce {src}, {night}')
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

    # v23post alone, every camera DOF, against both bounce measurements.
    ep = 'v23post' if 'v23post' in args.epochs else args.epochs[-1]
    fig, axs = plt.subplots(len(CAM), 2, figsize=(15, 4.0 * len(CAM)), layout='constrained')
    for row, k in zip(axs, CAM):
        c, cov = coef_of(ep, k)
        for ax, (eg, tg, e0, t0, xg, fam, cw, col) in zip(row, (
                (EL_GRID, np.zeros_like(EL_GRID), EL_BOUNCE[1], 0.0, EL_GRID, eb, ec, 'b_elev_deg'),
                (np.full_like(ROT_GRID, ROT_BOUNCE_EL_DEG), ROT_GRID, ROT_BOUNCE_EL_DEG, 0.0,
                 ROT_GRID, rb, rc, 'b_rot_deg'))):
            v, e = predict(c, cov, eg, tg, e0, t0)
            ax.plot(xg, v, color=COLOR[ep], lw=2, label=f'joint model {ep}')
            ax.fill_between(xg, v - e, v + e, color=COLOR[ep], alpha=0.2)
            off = 0.6 if col == 'b_elev_deg' else 1.5
            b = fam[fam['index'] == k]
            ax.errorbar(b[col] - off, b['delta'], yerr=b['err'], fmt='o', color='k', ms=4,
                        capsize=2, label='bounce per night, FAM')
            b = cw[cw['index'] == k]
            ax.errorbar(b[col] + off, b['delta'], yerr=b['err'], fmt='D', color='C1', mfc='w', ms=4,
                        capsize=2, label='bounce per night, in-focus CWFS')
            ax.plot([e0 if col == 'b_elev_deg' else t0], [0.0], 'o', mfc='none', mec='k', ms=7)
            ax.axhline(0, color='0.6', lw=0.5)
            ax.set_ylabel(f'{LABEL[k]} [{unit(k)}]')
            ax.legend(fontsize=6)
        row[0].set_xlabel('elevation [deg] (rotator 0 deg)', fontsize=8)
        row[1].set_xlabel('camera rotator angle [deg] (elevation 70 deg)', fontsize=8)
    fig.suptitle(f'{ep}: joint elevation x rotator model (22/12) at the bounce conditions against '
                 'the bounce from the FAM fit (black) and the in-focus corner sensors (orange)',
                 fontsize=10)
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
    # ------------------------------------------------------------------ validation pages
    import matplotlib.colors as mcolors
    E_EDGES = np.array([25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 90.0])  # [deg]
    T_EDGES = np.arange(-90.0, 91.0, 15.0)                         # [deg]
    EL_LEGS, ROT_LEGS = [30.0, 40.0, 50.0, 60.0, 75.0], [-60.0, -30.0, 30.0, 60.0]

    def masks(ps):
        return {'elevation pairs': np.asarray(ps['kind'].eq('elevation') | ps['in_both']),
                'rotator pairs': np.asarray(ps['kind'].eq('rotator') | ps['in_both']),
                'all pairs (joint fit)': np.ones(len(ps), bool)}

    def mids(ps):
        return ((ps['el_1_deg'] + 0.5 * ps['d_el_deg']).to_numpy(),
                (ps['rot_1_deg'] + 0.5 * ps['d_rot_deg']).to_numpy())

    def cell_text(ax, x_edges, y_edges, vals, fmt, colors):
        for i in range(len(x_edges) - 1):
            for j in range(len(y_edges) - 1):
                v = vals[i, j]
                if not np.isfinite(v):
                    continue
                ax.text(0.5 * (x_edges[i] + x_edges[i + 1]), 0.5 * (y_edges[j] + y_edges[j + 1]),
                        fmt(v), ha='center', va='center', fontsize=6.5, color=colors[i, j])

    def contrast(cmap, norm, vals):
        rgba = cmap(norm(np.nan_to_num(vals, nan=1.0)))
        lum = 0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]
        return np.where(lum > 0.5, 'k', 'w')

    def mark_bounces(ax):
        ax.plot(np.zeros(len(EL_LEGS)), EL_LEGS, '+', color='C3', ms=10, mew=2,
                label='elevation bounce B (rotator 0 deg)')
        ax.plot(ROT_LEGS, np.full(len(ROT_LEGS), ROT_BOUNCE_EL_DEG), 'x', color='C3', ms=9, mew=2,
                label='rotator bounce B (elevation 70 deg)')
        ax.plot([0.0], [70.0], 'o', mfc='none', mec='C3', ms=10, mew=2, label='bounce A')

    # (a) Pairs per (elevation, rotator) cell.
    cmap = plt.get_cmap('cividis')
    fig, axs = plt.subplots(len(args.epochs), 3, figsize=(21, 5.3 * len(args.epochs)),
                            layout='constrained', squeeze=False)
    for row, epoch in zip(axs, args.epochs):
        ps = pair_sets[epoch]
        em, tm = mids(ps)
        for ax, (name, m) in zip(row, masks(ps).items()):
            H, _, _ = np.histogram2d(tm[m], em[m], bins=[T_EDGES, E_EDGES])
            H = np.where(H > 0, H, np.nan)
            norm = mcolors.LogNorm(vmin=1, vmax=max(np.nanmax(H), 2))
            mesh = ax.pcolormesh(T_EDGES, E_EDGES, H.T, cmap=cmap, norm=norm)
            fig.colorbar(mesh, ax=ax, label='pairs per cell (log scale)')
            cell_text(ax, T_EDGES, E_EDGES, H, lambda v: f'{int(v)}', contrast(cmap, norm, H))
            mark_bounces(ax)
            ax.set_xlabel('pair midpoint camera rotator angle [deg]', fontsize=8)
            ax.set_ylabel('pair midpoint elevation [deg]', fontsize=8)
            ax.set_title(f'{epoch}: {name}, n = {int(m.sum())}', fontsize=9)
        row[0].legend(fontsize=6, loc='lower left')
    fig.suptitle('Number of pairs per (midpoint elevation, midpoint rotator angle) cell, by epoch; '
                 'red marks = the bounce B and A conditions', fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)

    # (b) Local slopes against the joint model, per cell: pull = (data - model) / error.
    MIN_CELL = 100
    pull_rows = []
    pcmap, pnorm = plt.get_cmap('RdBu_r'), mcolors.Normalize(vmin=-5, vmax=5)
    for k in MAIN:
        fig, axs = plt.subplots(len(args.epochs), 2, figsize=(15, 5.0 * len(args.epochs)),
                                layout='constrained', squeeze=False)
        for row, epoch in zip(axs, args.epochs):
            ps = pair_sets[epoch]
            c, _ = coef_of(epoch, k)
            em, tm = mids(ps)
            mk = masks(ps)
            y = ps[f'd_need_dof{k}'].to_numpy(float)
            for ax, kind in zip(row, ('elevation', 'rotator')):
                P = np.full((len(T_EDGES) - 1, len(E_EDGES) - 1), np.nan)
                for i in range(len(T_EDGES) - 1):
                    for j in range(len(E_EDGES) - 1):
                        m = (mk[f'{kind} pairs'] & (tm >= T_EDGES[i]) & (tm < T_EDGES[i + 1])
                             & (em >= E_EDGES[j]) & (em < E_EDGES[j + 1]))
                        if m.sum() < MIN_CELL or len(np.unique(ps['day_obs'][m])) < 3:
                            continue
                        e0, t0 = float(np.median(em[m])), float(np.median(tm[m]))
                        if kind == 'elevation':
                            X = np.column_stack([np.ones(m.sum()), ps['d_el_deg'][m]])
                            dm = (basis(e0 + 0.5, t0) - basis(e0 - 0.5, t0)) @ c
                        else:
                            X = np.column_stack([np.ones(m.sum()), ps['d_rot_deg'][m],
                                                 ps['d_el_deg'][m]])
                            dm = (basis(e0, t0 + 0.5) - basis(e0, t0 - 0.5)) @ c
                        res = sm.RLM(y[m], X, M=sm.robust.norms.HuberT()).fit()
                        cov = VP.huber_cluster_cov(X, y[m], ps['day_obs'].to_numpy()[m], res.params,
                                                   res.scale)
                        err = np.sqrt(cov[1, 1])
                        P[i, j] = (res.params[1] - dm) / err
                        pull_rows.append(dict(epoch=epoch, dof=k, kind=kind, rot_lo=T_EDGES[i],
                                              el_lo=E_EDGES[j], n=int(m.sum()), slope=res.params[1],
                                              slope_err=err, model=dm, pull=P[i, j]))
                mesh = ax.pcolormesh(T_EDGES, E_EDGES, P.T, cmap=pcmap, norm=pnorm)
                fig.colorbar(mesh, ax=ax, label='pull (data - model) / clustered error')
                cell_text(ax, T_EDGES, E_EDGES, P, lambda v: f'{v:+.1f}',
                          np.where(np.abs(np.nan_to_num(P)) > 3, 'w', 'k'))
                mark_bounces(ax)
                fin = np.isfinite(P)
                chi = float(np.nansum(P ** 2))
                ax.set_title(f'{epoch}, {LABEL[k]}: {kind}-pair slope per cell against the model '
                             f'derivative; chi2/dof = {chi:.0f}/{int(fin.sum())}', fontsize=9)
                ax.set_xlabel('pair midpoint camera rotator angle [deg]', fontsize=8)
                ax.set_ylabel('pair midpoint elevation [deg]', fontsize=8)
        fig.suptitle(f'{LABEL[k]}: local Huber slope in each cell ({"d/d elevation"} for elevation '
                     f'pairs, d/d rotator for rotator pairs) against the joint model, as a pull; '
                     f'cells with >= {MIN_CELL} pairs and >= 3 nights', fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)
    pd.DataFrame(pull_rows).to_csv(run.path / 'cell_pulls.csv', index=False, float_format='%.6g')

    # (c) Coefficients from the elevation-only, rotator-only and joint fits.
    for k in MAIN:
        fig, axs = plt.subplots(1, 6, figsize=(22, 4.2), layout='constrained')
        g = coefs[coefs['dof'] == k]
        for ax, cn in zip(axs, COEF):
            for off, (name, mk_) in zip((-0.15, 0.0, 0.15), (('elevation', 's'), ('rotator', 'D'),
                                                              ('joint', 'o'))):
                h = g[g['fit'] == name].set_index('epoch').loc[args.epochs]
                ax.errorbar(np.arange(len(args.epochs)) + off, h[cn], yerr=h[f'{cn}_err'], fmt=mk_,
                            ms=5, capsize=2, label=f'{name} pairs' if name != 'joint' else 'joint')
            ax.set_xticks(range(len(args.epochs)), args.epochs)
            ax.axhline(0, color='0.6', lw=0.5)
            ax.set_title(f'{cn} [{unit(k)}]', fontsize=9)
        axs[0].legend(fontsize=7)
        fig.suptitle(f'{LABEL[k]}: model coefficients from elevation pairs alone, rotator pairs '
                     'alone and both, by epoch, +-1 sigma night-clustered (p: elevation; q: '
                     'rotating offset; r: cross-term)', fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)

    # (d) Second harmonic in the rotator angle: refit with cos 2t and sin 2t added.
    def basis2(e_deg, t_deg):
        t = np.radians(np.broadcast_arrays(np.asarray(e_deg, float), np.asarray(t_deg, float))[1])
        return np.concatenate([basis(e_deg, t_deg), np.stack([np.cos(2 * t), np.sin(2 * t)],
                                                              axis=-1)], axis=-1)

    h2_rows = []
    fig, axs = plt.subplots(len(MAIN), 2, figsize=(15, 4.8 * len(MAIN)), layout='constrained',
                            squeeze=False)
    for row, k in zip(axs, MAIN):
        for epoch in args.epochs:
            ps = pair_sets[epoch]
            dB2 = basis2(ps['el_2_deg'], ps['rot_2_deg']) - basis2(ps['el_1_deg'], ps['rot_1_deg'])
            c2, cov2, _, _ = fit(dB2, ps[f'd_need_dof{k}'].to_numpy(float), ps['day_obs'].to_numpy())
            h2_rows.append(dict(epoch=epoch, dof=k, label=LABEL[k], unit=unit(k),
                                cos2t=c2[6], cos2t_err=np.sqrt(cov2[6, 6]),
                                sin2t=c2[7], sin2t_err=np.sqrt(cov2[7, 7])))
            c, cov = coef_of(epoch, k)
            for ax, (eg, tg, e0, t0, xg) in zip(row, (
                    (EL_GRID, np.zeros_like(EL_GRID), EL_BOUNCE[1], 0.0, EL_GRID),
                    (np.full_like(ROT_GRID, ROT_BOUNCE_EL_DEG), ROT_GRID, ROT_BOUNCE_EL_DEG, 0.0,
                     ROT_GRID))):
                d1 = basis(eg, tg) - basis(e0, t0)
                d2 = basis2(eg, tg) - basis2(e0, t0)
                ax.plot(xg, d1 @ c, '-', color=COLOR[epoch], lw=2, label=f'{epoch}: first harmonic')
                ax.plot(xg, d2 @ c2, '--', color=COLOR[epoch], lw=1.5,
                        label=f'{epoch}: + cos 2t, sin 2t')
        b = eb[eb['index'] == k]
        row[0].errorbar(b['b_elev_deg'], b['delta'], yerr=b['err'], fmt='o', color='k', ms=4,
                        capsize=2, label='elevation bounce')
        b = rb[rb['index'] == k]
        row[1].errorbar(b['b_rot_deg'], b['delta'], yerr=b['err'], fmt='o', color='k', ms=4,
                        capsize=2, label='rotator bounce')
        row[0].set_xlabel('elevation [deg] (rotator 0 deg)', fontsize=8)
        row[1].set_xlabel('camera rotator angle [deg] (elevation 70 deg)', fontsize=8)
        for ax in row:
            ax.set_ylabel(f'{LABEL[k]} [{unit(k)}]')
            ax.axhline(0, color='0.6', lw=0.5)
            ax.legend(fontsize=6)
    h2 = pd.DataFrame(h2_rows)
    h2.to_csv(run.path / 'second_harmonic.csv', index=False, float_format='%.6g')
    txt = '\n'.join(f'{r.epoch} {r.label}: cos2t {r.cos2t:+.3g} +- {r.cos2t_err:.2g}, sin2t '
                     f'{r.sin2t:+.3g} +- {r.sin2t_err:.2g} {r.unit}' for r in h2.itertuples())
    fig.suptitle('Second harmonic test: joint model with and without cos 2t and sin 2t, at the bounce '
                 'conditions\n' + txt, fontsize=8)
    pdf.savefig(fig)
    plt.close(fig)

    # (e) Night bootstrap of the bounce predictions against the clustered errors.
    rng = np.random.default_rng(20261213)
    boot_rows = []
    for epoch in args.epochs:
        ps = pair_sets[epoch]
        dB = basis(ps['el_2_deg'], ps['rot_2_deg']) - basis(ps['el_1_deg'], ps['rot_1_deg'])
        nights_e = ps['day_obs'].to_numpy()
        uniq = np.unique(nights_e)
        idx_of = {n: np.nonzero(nights_e == n)[0] for n in uniq}
        D_el = basis(EL_LEGS, np.zeros(len(EL_LEGS))) - basis(EL_BOUNCE[1], 0.0)
        D_rot = basis(np.full(len(ROT_LEGS), ROT_BOUNCE_EL_DEG), ROT_LEGS) - basis(ROT_BOUNCE_EL_DEG, 0.0)
        D = np.vstack([D_el, D_rot])
        for k in MAIN:
            y = ps[f'd_need_dof{k}'].to_numpy(float)
            draws = []
            for _ in range(args.n_boot):
                ix = np.concatenate([idx_of[n] for n in rng.choice(uniq, len(uniq))])
                X = np.column_stack([np.ones(len(ix)), dB[ix]])
                ok = np.isfinite(y[ix])
                r = sm.RLM(y[ix][ok], X[ok], M=sm.robust.norms.HuberT()).fit()
                draws.append(D @ r.params[1:])
            draws = np.array(draws)
            c, cov = coef_of(epoch, k)
            for i, (kind, at) in enumerate([('elevation', a) for a in EL_LEGS]
                                           + [('rotator', a) for a in ROT_LEGS]):
                boot_rows.append(dict(epoch=epoch, dof=k, label=LABEL[k], unit=unit(k), bounce=kind,
                                      at_deg=at, model=D[i] @ c, err_clustered=np.sqrt(D[i] @ cov @ D[i]),
                                      err_bootstrap=draws[:, i].std(ddof=1)))
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(run.path / 'bootstrap.csv', index=False, float_format='%.6g')
    fig, axs = plt.subplots(1, len(MAIN), figsize=(14, 5), layout='constrained', squeeze=False)
    for ax, k in zip(axs[0], MAIN):
        for epoch in args.epochs:
            g = boot[(boot['dof'] == k) & (boot['epoch'] == epoch)]
            for kind, mk_ in (('elevation', 'o'), ('rotator', 's')):
                h = g[g['bounce'] == kind]
                ax.plot(h['err_clustered'], h['err_bootstrap'], mk_, color=COLOR[epoch], ms=6,
                        label=f'{epoch}, {kind} bounce legs')
        lim = 1.1 * boot[boot['dof'] == k][['err_clustered', 'err_bootstrap']].to_numpy().max()
        ax.plot([0, lim], [0, lim], color='0.6', lw=0.8)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel(f'night-clustered error of the prediction [{unit(k)}]', fontsize=8)
        ax.set_ylabel(f'{args.n_boot}-resample night-bootstrap std [{unit(k)}]', fontsize=8)
        ax.set_title(f'{LABEL[k]}: prediction errors at each bounce leg', fontsize=9)
        ax.legend(fontsize=6)
    fig.suptitle('Error check: night bootstrap against the clustered sandwich error, for the joint '
                 'model at every bounce leg; line = equality', fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)

    # (f) Band split of the joint fit, v23post (or the last epoch run).
    ep = 'v23post' if 'v23post' in args.epochs else args.epochs[-1]
    ps = pair_sets[ep]
    dB = basis(ps['el_2_deg'], ps['rot_2_deg']) - basis(ps['el_1_deg'], ps['rot_1_deg'])
    bands = [b for b, n in ps['band'].value_counts().items() if n >= 5000]
    fig, axs = plt.subplots(len(MAIN), 2, figsize=(15, 4.8 * len(MAIN)), layout='constrained',
                            squeeze=False)
    for row, k in zip(axs, MAIN):
        for ib, band in enumerate(sorted(bands, key='ugrizy'.find)):
            m = (ps['band'] == band).to_numpy()
            cb, covb, n, _ = fit(dB[m], ps[f'd_need_dof{k}'].to_numpy(float)[m],
                                 ps['day_obs'].to_numpy()[m])
            for ax, (eg, tg, e0, t0, xg) in zip(row, (
                    (EL_GRID, np.zeros_like(EL_GRID), EL_BOUNCE[1], 0.0, EL_GRID),
                    (np.full_like(ROT_GRID, ROT_BOUNCE_EL_DEG), ROT_GRID, ROT_BOUNCE_EL_DEG, 0.0,
                     ROT_GRID))):
                v, e = predict(cb, covb, eg, tg, e0, t0)
                ax.plot(xg, v, color=f'C{ib}', lw=1.8, label=f'band {band} ({n} pairs)')
                ax.fill_between(xg, v - e, v + e, color=f'C{ib}', alpha=0.12)
        b = eb[eb['index'] == k]
        row[0].errorbar(b['b_elev_deg'], b['delta'], yerr=b['err'], fmt='o', color='k', ms=4,
                        capsize=2, label='elevation bounce')
        b = rb[rb['index'] == k]
        row[1].errorbar(b['b_rot_deg'], b['delta'], yerr=b['err'], fmt='o', color='k', ms=4,
                        capsize=2, label='rotator bounce')
        row[0].set_xlabel('elevation [deg] (rotator 0 deg)', fontsize=8)
        row[1].set_xlabel('camera rotator angle [deg] (elevation 70 deg)', fontsize=8)
        for ax in row:
            ax.set_ylabel(f'{LABEL[k]} [{unit(k)}]')
            ax.axhline(0, color='0.6', lw=0.5)
            ax.legend(fontsize=6)
    fig.suptitle(f'Band split, {ep}: the joint model fit to each band alone, at the bounce '
                 'conditions, band +-1 sigma night-clustered', fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)
print(f'Wrote {run.path}')
