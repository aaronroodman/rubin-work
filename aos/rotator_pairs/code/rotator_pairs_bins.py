"""Rotator pairs in midpoint-rotator bins against the A-B-A rotator bounce.

Science-visit pairs on one night, at most 5 min apart, in the same band, with the camera
rotator angle changing by 2 to 15 deg and the elevation by less than 5 deg. No azimuth cut.
Per visit, the plotted quantity is the DOF (degree of freedom) needed beyond the nominal
hexapod look-up table (LUT), ``need = R(Dev) + Pi(Trim + dLUT)``, as in
``aos/elevation_pairs`` (``../../elevation_pairs/elevation_pairs_equations.md``).

R is the camera hexapod 5/5 recovery (``--scheme cam_5_5``, the DOF the rotator LUT
covers) or 22/12 (``--scheme 22_12``, the check), on the stored ``sparse_with22`` matrix.
Pi = R S over the 22 DOF the Trim lives in, so under 5/5 an M2 Trim lands partly on the
camera DOF (`rubinwork.visit_pairs.project_dofs`).

In each bin of pair midpoint rotator angle the change is fit as
``d(need) = a + b dRot + c dEl`` with a Huber fit and night-clustered errors; ``c`` takes
out the elevation term. The bin slopes ``b`` are chained from 0 at rotator 0 deg (the
-5 to +20 deg bin passes through 0 there; each outer bin starts where its inner neighbour
ends) and drawn on the ``bounce_aba`` rotator points. Writes ``pairs.parquet``,
``slopes.csv``, ``chain.csv`` and ``rotator_pairs.pdf`` into a dated run directory.

    python aos/rotator_pairs/code/rotator_pairs_bins.py --scheme cam_5_5 --epoch v23
"""
import argparse

import matplotlib
matplotlib.use('Agg')

from rubinwork.common import study_run

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--scheme', choices=['cam_5_5', '22_12'], default='cam_5_5')
p.add_argument('--epoch', choices=['old', 'v23', 'v23pre', 'v23post', 'all'], default='v23',
               help='old: day_obs 20250415-20251208, before the v23 LUT; v23: 20251209-20261114 '
                    'less the LUT-offset nights; v23pre: 20251209-20260418 and v23post: '
                    '20260420-20261114, v23 before and after the summit normalization switch; '
                    'all: 20250415-20261114')
args = p.parse_args()

EPOCH_DAYS = {'old': (20250415, 20251208), 'v23': (20251209, 20261114),
              'v23pre': (20251209, 20260418), 'v23post': (20260420, 20261114),
              'all': (20250415, 20261114)}  # 20261114: last night of cwfs_science d14-sparse_rso1224
SCHEME, EPOCH = args.scheme, args.epoch
DAY_OBS_MIN, DAY_OBS_MAX = EPOCH_DAYS[EPOCH]
# 20251214, 20251216: M2 LUT dz about +1,300 um. 20260419: the summit normalization switched
# and reverted twice during the night. Dropped with the thermal_focus LUT-offset nights.
EXTRA_LUT_NIGHTS = [20251214, 20251216, 20260419]
D_ROT_DEG = (2.0, 15.0)       # |camera rotator change| window [deg]
D_EL_DEG = (0.0, 5.0)         # |elevation change| window [deg]
MAX_DT_MIN = 5.0              # maximum time between the two visit starts [min]
ROT_BINS = [(-90.0, -30.0), (-30.0, -5.0), (-5.0, 20.0), (20.0, 90.0)]  # midpoint bins [deg]
ROT_REF_DEG = 0.0             # the bounce A rotator angle, where its delta is 0
CWFS_VARIANT = 'd14-sparse_rso1224'
FSM = ('sparse_with22', '20261114')
NOLL = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]
DOF_SET, N_MODES = {'cam_5_5': ('camera_hexapod_5', 5), '22_12': ('standard_22', 12)}[SCHEME]
BOUNCES_CWFS = {  # the same bounces from the in-focus corner sensors
    'cam_5_5': ('d14s-cwfs-T724-cam_5_5', 'd14sr-cwfs-T724multi-cam_5_5'),
    '22_12': ('d14s-cwfs-T724-22_12', 'd14sr-cwfs-T724multi-22_12')}[SCHEME]
BOUNCES = {  # bounce_aba variant per scheme: (old two nights, multi-angle nights)
    'cam_5_5': ('d14s-batoid-T724-cam_5_5', 'd14sr-batoid-T724multi-cam_5_5'),
    '22_12': ('d14s-batoid-T724-22_12', 'd14sr-batoid-T724multi-22_12')}[SCHEME]
PLOT_DROT_MAX_DEG = 15.0
Y_QUANTILES = (0.001, 0.999)

run = study_run('aos/rotator_pairs', f'bins4_d14s_{SCHEME}_dt5min_drot2to15_del5_{EPOCH}',
                date='20261209')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from rubinwork import aos_state  # noqa: E402
from rubinwork import visit_pairs as VP  # noqa: E402
from rubinwork.common.utils import nmad, setup_plotting  # noqa: E402
from rubinwork.products import cwfs_science  # noqa: E402
from rubinwork.products import value_added as efd_db  # noqa: E402
from rubinwork.products.bounce_aba import reader as bounce_aba  # noqa: E402
from rubinwork.products.fitted_smatrix import reader as fsm_reader  # noqa: E402
from rubinwork.thermal_focus import lib as tf_lib  # noqa: E402

setup_plotting()
DOF22 = aos_state.DOF_SETS['standard_22']
DOF_IDX = aos_state.DOF_SETS[DOF_SET]
DOF_LABEL = {0: 'M2 dz', 1: 'M2 dx', 2: 'M2 dy', 3: 'M2 rx', 4: 'M2 ry',
             5: 'Cam dz', 6: 'Cam dx', 7: 'Cam dy', 8: 'Cam rx', 9: 'Cam ry',
             **{k: f'M1M3 B{k - 9}' for k in range(10, 30)},
             **{k: f'M2 B{k - 29}' for k in range(30, 50)}}


def dof_unit(k):
    return 'deg' if k in (3, 4, 8, 9) else 'um'


QUANT = [(f'dof{k}', f'need_dof{k}', DOF_LABEL[k], dof_unit(k)) for k in DOF_IDX]
if SCHEME == '22_12':
    QUANT += [(f'v{m}', f'need_v{m}', f'v{m}', 'dimensionless') for m in range(1, N_MODES + 1)]
HEX_Q = [f'dof{k}' for k in DOF_IDX if k < 10]

LUT_OFFSET_NIGHTS = [] if EPOCH == 'old' else sorted(
    [n for n in tf_lib.LUT_EPOCH_OFFSET_NIGHTS if n >= DAY_OBS_MIN] + EXTRA_LUT_NIGHTS)

# Per visit: Trim + dLUT, the LUT in use minus the nominal one.
trim_cols = [f'dof{k}' for k in range(50)]
dlut_cols = [f'dlut_dof{k}' for k in range(10)]
vis = efd_db.visits(columns=['visit_id', 'day_obs', 'seq_num'] + trim_cols + dlut_cols)
n0 = len(vis)
vis = vis.dropna(subset=dlut_cols)
for k in range(10):
    vis[f'dof{k}'] = vis[f'dof{k}'] + vis[f'dlut_dof{k}']
print(f'Trim + dLUT: {len(vis)} of {n0} visits have a dLUT')
vis = efd_db.join_consdb(vis, groups=('meta',))
sci = vis[vis['img_type'] == 'science'].dropna(
    subset=['band', 'obs_start_mjd', 'altitude_deg', 'azimuth_deg_consdb', 'rotator_angle_deg'])
sci = sci[(sci['day_obs'] >= DAY_OBS_MIN) & (sci['day_obs'] <= DAY_OBS_MAX)
          & ~sci['day_obs'].isin(LUT_OFFSET_NIGHTS)].copy()
for c in ('obs_start_mjd', 'altitude_deg', 'azimuth_deg_consdb', 'rotator_angle_deg'):
    sci[c] = pd.to_numeric(sci[c]).astype(float)
print(f'{len(sci)} science visits on {sci["day_obs"].nunique()} nights, {DAY_OBS_MIN} to '
      f'{DAY_OBS_MAX}, less LUT-offset nights {LUT_OFFSET_NIGHTS}')

pairs = VP.find_pairs(sci, MAX_DT_MIN, d_el=D_EL_DEG, d_rot=D_ROT_DEG, max_daz=None)
print(f'{len(pairs)} pairs over {pairs["day_obs"].nunique()} nights')

ccd = cwfs_science.load_table('ccd_visits', CWFS_VARIANT)
pair_visits = np.unique(np.r_[pairs['visit_id_1'], pairs['visit_id_2']])
z_dev = VP.corner_deviation(ccd, pair_visits, zk_noll=NOLL)
print(f'{len(z_dev)} of {len(pair_visits)} pair visits have a complete corner deviation')

se = fsm_reader.state_estimator(*FSM, dof_set=DOF_SET, n_modes=N_MODES)
se22 = se if SCHEME == '22_12' else fsm_reader.state_estimator(*FSM, dof_set='standard_22',
                                                               n_modes=12)
sci_i = sci.set_index('visit_id')
per_visit = VP.recover_states(z_dev, sci_i, se, N_MODES, DOF_SET)
vids = per_visit.index.to_numpy()
dev50 = np.zeros((len(vids), 50))
for k in DOF_IDX:
    dev50[:, k] = per_visit[f'dev_dof{k}']
trim50 = np.zeros_like(dev50)
trim50[:, DOF22] = sci_i.loc[vids, [f'dof{k}' for k in DOF22]].to_numpy(float)
need50 = dev50 + VP.project_dofs(trim50, se, N_MODES, source_estimator=se22)
for k in DOF_IDX:
    per_visit[f'need_dof{k}'] = need50[:, k]
    per_visit[f'lutterm_dof{k}'] = need50[:, k] - dev50[:, k]  # Pi(Trim + dLUT)
if SCHEME == '22_12':
    need_v = aos_state.vmodes_from_dofs(need50, se, n_modes=N_MODES)
    for m in range(1, N_MODES + 1):
        per_visit[f'need_v{m}'] = need_v[:, m - 1]
print(f'{len(per_visit)} visits with a state; median subspace residual '
      f'{per_visit["resid_rms_um"].median():.4f} um of wavefront')

# Diagnostic split of the hexapod change: R(Dev) alone and Pi(Trim + dLUT) alone.
PARTS = [(f'{part}_dof{k}', f'{col}_dof{k}', f'{DOF_LABEL[k]} {part}', dof_unit(k))
         for k in DOF_IDX if k < 10 for part, col in (('dev', 'dev'), ('lut', 'lutterm'))]
names = ([col for _, col, _, _ in QUANT] + [col for _, col, _, _ in PARTS]
         + ['resid_rms_um'])
pairs = VP.attach_deltas(pairs, per_visit, names)
ps = pairs[pairs[f'd_{QUANT[0][1]}'].notna()].reset_index(drop=True)
ps['rot_mid_deg'] = ps['rot_1_deg'] + 0.5 * ps['d_rot_deg']
ps['el_mid_deg'] = ps['el_1_deg'] + 0.5 * ps['d_el_deg']
n_vis = len(np.unique(np.r_[ps['visit_id_1'], ps['visit_id_2']]))
print(f'{len(ps)} of {len(pairs)} pairs have a state at both visits, '
      f'{ps["day_obs"].nunique()} nights, {n_vis} distinct visits')

samples = {'all': np.ones(len(ps), bool)}
for lo, hi in ROT_BINS:
    samples[f'{lo:g}-{hi:g}'] = ((ps['rot_mid_deg'] >= lo) & (ps['rot_mid_deg'] < hi)).to_numpy()
xr, xe = ps['d_rot_deg'].to_numpy(), ps['d_el_deg'].to_numpy()
nights = ps['day_obs'].to_numpy()


def huber_fit2(m, y):
    # d(need) = a + b dRot + c dEl: Huber, night-clustered covariance.
    ok = m & np.isfinite(y)
    X = np.column_stack([np.ones(ok.sum()), xr[ok], xe[ok]])
    res = sm.RLM(y[ok], X, M=sm.robust.norms.HuberT()).fit()
    cov = VP.huber_cluster_cov(X, y[ok], nights[ok], res.params, res.scale)
    # Correlation of d(need), less the elevation term, with dRot.
    yr = y[ok] - res.params[2] * xe[ok]
    return dict(slope=res.params[1], slope_err=res.bse[1], slope_err_cl=np.sqrt(cov[1, 1]),
                el_slope=res.params[2], el_slope_err_cl=np.sqrt(cov[2, 2]),
                intercept=res.params[0], scale=res.scale, n=int(ok.sum()),
                n_nights=len(np.unique(nights[ok])),
                r=stats.pearsonr(xr[ok], yr)[0], rho=stats.spearmanr(xr[ok], yr)[0],
                nmad_resid=nmad(y[ok] - X @ res.params))


rows = []
for s, m in samples.items():
    for q, col, lab, u in QUANT + PARTS:
        f = huber_fit2(m, ps[f'd_{col}'].to_numpy(float))
        rows.append(dict(quantity=q, label=lab, sample=s, unit=f'{u}/deg', **f))
slopes = pd.DataFrame(rows)
slopes['signif'] = slopes['slope'] / slopes['slope_err_cl']
slopes['cl_over_formal'] = slopes['slope_err_cl'] / slopes['slope_err']


def fit_of(q, s):
    return slopes[(slopes['quantity'] == q) & (slopes['sample'] == s)].iloc[0]


def chain(q, rot):
    """Chained pair change from 0 deg to ``rot`` [deg] and its error (bins independent)."""
    lo_, hi_ = sorted((rot, ROT_REF_DEG))
    sign = 1.0 if rot > ROT_REF_DEG else -1.0
    val, var = 0.0, 0.0
    for lo, hi in ROT_BINS:
        overlap = max(0.0, min(hi, hi_) - max(lo, lo_))
        if overlap > 0:
            f = fit_of(q, f'{lo:g}-{hi:g}')
            val += sign * f['slope'] * overlap
            var += (f['slope_err_cl'] * overlap) ** 2
    return val, np.sqrt(var)


# Bounce points: the old two nights (+60 deg) and the multi-angle nights.
bounce = []
for v in BOUNCES + BOUNCES_CWFS:
    try:
        st = bounce_aba.load_table('aba_state', v)
    except Exception as exc:  # a build not made yet: the plot goes without it
        print(f'bounce_aba {v}: not available ({type(exc).__name__}); skipped')
        continue
    st = st[st['kind'] == 'dof'].copy()
    st['quantity'] = 'dof' + st['index'].astype(str)
    st['variant'] = v
    bounce.append(st[['variant', 'night', 'leg', 'b_rot_deg', 'quantity', 'delta', 'err']])
bounce = pd.concat(bounce, ignore_index=True) if bounce else pd.DataFrame(
    columns=['variant', 'night', 'leg', 'b_rot_deg', 'quantity', 'delta', 'err'])

legs = sorted(bounce['b_rot_deg'].unique()) if len(bounce) else [-60.0, -30.0, 30.0, 60.0]
crow = []
for q in HEX_Q:
    for r_ in legs:
        val, err = chain(q, r_)
        row = dict(quantity=q, label=DOF_LABEL[int(q[3:])], unit=dof_unit(int(q[3:])),
                   rot_deg=r_, pairs=val, pairs_err=err)
        for vs, tag in ((BOUNCES, ''), (BOUNCES_CWFS, '_cwfs')):
            b = bounce[(bounce['quantity'] == q) & (bounce['b_rot_deg'] == r_)
                       & bounce['variant'].isin(vs)]
            row[f'bounce{tag}'] = b['delta'].mean() if len(b) else np.nan
            row[f'bounce{tag}_err'] = np.sqrt((b['err'] ** 2).sum()) / len(b) if len(b) else np.nan
            row[f'n_bounce{tag}_nights'] = len(b)
        crow.append(row)
chain_tab = pd.DataFrame(crow)

ps.to_parquet(run.path / 'pairs.parquet', index=False)
slopes.to_csv(run.path / 'slopes.csv', index=False, float_format='%.6g')
chain_tab.to_csv(run.path / 'chain.csv', index=False, float_format='%.6g')
bounce.to_csv(run.path / 'bounce_points.csv', index=False, float_format='%.6g')
print(slopes[slopes['quantity'].isin(HEX_Q)][['quantity', 'sample', 'slope', 'slope_err_cl',
                                              'el_slope', 'r', 'rho', 'n', 'n_nights']]
      .to_string(index=False, float_format=lambda v: f'{v:.4g}'))
print(chain_tab.to_string(index=False, float_format=lambda v: f'{v:.4g}'))

NEED = 'R(Dev) + Pi(Trim + dLUT)'
SCHEME_TXT = {'cam_5_5': 'camera hexapod 5/5', '22_12': '22/12'}[SCHEME]
PLOT_ROT_MAX_DEG = 70.0  # pairs reach -74 to +71 deg (1-99 pct); bounce legs +-60 deg

with PdfPages(run.path / 'rotator_pairs.pdf') as pdf:
    lines = [f'Rotator pairs in midpoint-rotator bins: {SCHEME_TXT} recovery from {CWFS_VARIANT}',
             '',
             f'PLOTTED QUANTITY: {NEED}, the DOF needed beyond the nominal LUT',
             '(stored S = -true S). Change = later visit minus earlier visit.',
             f'Fit per bin: d(need) = a + b dRot + c dEl, Huber, night-clustered errors.', '',
             f'Epoch {EPOCH}: day_obs {DAY_OBS_MIN} to {DAY_OBS_MAX}, less LUT-offset nights '
             f'{LUT_OFFSET_NIGHTS}',
             f'Cuts: {D_ROT_DEG[0]:g} <= |dRot| < {D_ROT_DEG[1]:g} deg, |dEl| < {D_EL_DEG[1]:g} '
             f'deg, no azimuth cut, same band, dt <= {MAX_DT_MIN:g} min',
             f'Pairs: {len(pairs)} found, {len(ps)} with a state at both visits, '
             f'{ps["day_obs"].nunique()} nights, {n_vis} distinct visits',
             'Bins by midpoint rotator angle (Rot1 + Rot2) / 2 [deg]: '
             + ', '.join(f'{k} n = {int(v.sum())}' for k, v in samples.items() if k != 'all'),
             f'Bounce: {", ".join(BOUNCES)}', '',
             'b = slope per deg of rotator +- night-clustered error; c = slope per deg of elevation.',
             'Units: um/deg, tilts deg/deg; v-modes 1/deg.', '',
             f'  {"quantity":<10}' + ''.join(f'{s:>30}' for s in samples)]
    for q, _, lab, u in QUANT:
        txt = f'  {lab:<10}'
        for s in samples:
            f = fit_of(q, s)
            txt += f'{f["slope"]:+11.3e} +-{f["slope_err_cl"]:8.1e} {f["signif"]:+6.1f}s '
        lines.append(txt)
    lines += ['', '  elevation term c:']
    for q, _, lab, u in QUANT:
        txt = f'  {lab:<10}'
        for s in samples:
            f = fit_of(q, s)
            txt += f'{f["el_slope"]:+11.3e} +-{f["el_slope_err_cl"]:8.1e}        '
        lines.append(txt)
    lines += ['', '  split of b: R(Dev) alone (dev) and Pi(Trim + dLUT) alone (lut):']
    for q, _, lab, u in PARTS:
        txt = f'  {lab:<14}'
        for s_ in samples:
            f = fit_of(q, s_)
            txt += f'{f["slope"]:+11.3e} +-{f["slope_err_cl"]:8.1e}       '
        lines.append(txt)
    lines += ['', 's = slope / clustered error (dimensionless)', '',
              'Chain from 0 at rotator 0 deg against the bounce B - A mean over nights:']
    for r_ in chain_tab.itertuples():
        lines.append(f'  {r_.label:<7} at {r_.rot_deg:+5.0f} deg: pairs {r_.pairs:+10.4g} +- '
                     f'{r_.pairs_err:.2g}, bounce FAM {r_.bounce:+10.4g} +- {r_.bounce_err:.2g}, '
                     f'CWFS {r_.bounce_cwfs:+10.4g} +- {r_.bounce_cwfs_err:.2g} {r_.unit} '
                     f'({r_.n_bounce_nights} nights)')
    fig = plt.figure(figsize=(16, 11))
    fig.text(0.02, 0.98, '\n'.join(lines), fontsize=6.5, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)

    # Hexapod DOF against rotator angle: bounce points and the chained pair curve.
    fig, axs = plt.subplots(2, 3, figsize=(18, 10), layout='constrained')
    night_mark = {20260420: 's', 20260513: 'D', 20261205: 'o', 20261206: '^'}
    for ax, q in zip(axs.flat, HEX_Q):
        k = int(q[3:])
        # One colour per bin: the chain from 0 at 0 deg, drawn bin by bin.
        for i, (lo, hi) in enumerate(ROT_BINS):
            f = fit_of(q, f'{lo:g}-{hi:g}')
            xx = np.linspace(max(lo, -PLOT_ROT_MAX_DEG), min(hi, PLOT_ROT_MAX_DEG), 20)
            ys, es = np.array([chain(q, r_) for r_ in xx]).T
            ax.plot(xx, ys, '-', color=f'C{i}', lw=2,
                    label=f'{lo:g} to {hi:g} deg: {f["slope"]:+.3g} +- {f["slope_err_cl"]:.2g} '
                          f'{dof_unit(k)}/deg')
            ax.fill_between(xx, ys - es, ys + es, color=f'C{i}', alpha=0.25)
        for vs, off, col, src in ((BOUNCES, -1.5, 'k', 'FAM'), (BOUNCES_CWFS, 1.5, 'C7', 'CWFS')):
            b = bounce[(bounce['quantity'] == q) & bounce['variant'].isin(vs)]
            for night, g in b.groupby('night'):
                ax.errorbar(g['b_rot_deg'] + off, g['delta'], yerr=g['err'],
                            fmt=night_mark.get(night, 'o'), color=col,
                            mfc=col if night >= 20261205 else 'w', ms=5, capsize=2,
                            label=f'bounce {src}, {night}')
        ax.plot([ROT_REF_DEG], [0.0], 'o', mfc='none', mec='k', ms=7)
        for lo, _ in ROT_BINS[1:]:
            ax.axvline(lo, color='0.85', lw=0.5, zorder=0)
        ax.axhline(0, color='0.6', lw=0.5)
        ax.set_xlabel('camera rotator angle [deg]; bounce A = 0 deg (open circle)', fontsize=8)
        ax.set_ylabel(f'{DOF_LABEL[k]} [{dof_unit(k)}]')
        ax.set_title(f'{DOF_LABEL[k]}: bounce B - A and rotator-pair slopes', fontsize=9)
        ax.legend(fontsize=6)
    for ax in list(axs.flat)[len(HEX_Q):]:
        ax.axis('off')
    fig.suptitle(f'Hexapod DOF against camera rotator angle, {SCHEME_TXT}: bounce B - A per night '
                 f'(black: FAM fit; grey: in-focus corner sensors) and\n{NEED} rotator-pair bin slopes chained from 0 at 0 deg, one colour per '
                 'midpoint-rotator bin, band +-1 sigma night-clustered; grey lines = bin edges',
                 fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)

    # Per quantity: d(need) less the elevation term against dRot, per bin.
    for q, col, lab, u in QUANT:
        fig, axs = plt.subplots(2, 3, figsize=(21, 10.5), layout='constrained')
        for ax, (s, m) in zip(axs.flat, samples.items()):
            f = fit_of(q, s)
            y = ps[f'd_{col}'].to_numpy(float) - f['el_slope'] * xe
            ok = m & np.isfinite(y)
            xv, yv = xr[ok], y[ok]
            ylo, yhi = np.quantile(yv, Y_QUANTILES)
            pad = 0.05 * (yhi - ylo)
            hb = ax.hexbin(xv, yv, gridsize=(60, 30), mincnt=1, bins='log', cmap='viridis',
                           extent=(-PLOT_DROT_MAX_DEG, PLOT_DROT_MAX_DEG, ylo - pad, yhi + pad))
            fig.colorbar(hb, ax=ax, label='pairs per bin (log scale)')
            xx = np.array([-PLOT_DROT_MAX_DEG, PLOT_DROT_MAX_DEG])
            ax.plot(xx, f['intercept'] + f['slope'] * xx, color='C3', lw=1.5, label='Huber fit')
            ax.axhline(0, color='0.6', lw=0.5)
            ax.set_xlim(-PLOT_DROT_MAX_DEG, PLOT_DROT_MAX_DEG)
            ax.set_ylim(ylo - pad, yhi + pad)
            ax.set_xlabel('rotator change, later minus earlier [deg]')
            ax.set_ylabel(f'{lab} change less c dEl [{u}]')
            title = 'all pairs' if s == 'all' else f'midpoint rotator {s} deg'
            ax.set_title(f'{lab}, {title}\nslope {f["slope"]:+.3g} +- {f["slope_err_cl"]:.2g} '
                         f'{u}/deg ({f["signif"]:+.1f} sigma, night-clustered)\n'
                         f'Pearson r = {f["r"]:+.3f}, Spearman rho = {f["rho"]:+.3f}, '
                         f'n = {f["n"]} pairs', fontsize=8)
            ax.legend(fontsize=7, loc='upper left')
        fig.suptitle(f'{lab}: change in {NEED} ({SCHEME_TXT}), less the fitted elevation term, '
                     'against the rotator change', fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)
print(f'Wrote {run.path}')
