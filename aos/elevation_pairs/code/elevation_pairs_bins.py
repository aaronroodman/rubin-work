"""Elevation pairs in midpoint-elevation bins against the A-B-A bounce test.

Science-visit pairs on one night, at most 5 min apart, with the camera rotator angle
changing by less than 5 deg, the band unchanged and an elevation change of at least 2.5 deg.
No azimuth cut: the optical state should not depend on the telescope mount (TMA) azimuth. Per visit, the plotted quantity is the DOF (degree of freedom) the telescope
needed beyond the nominal v23 hexapod look-up table (LUT):

    need = R(Dev) + Trim + dLUT            (--lut-term raw)
    need = R(Dev) + Pi(Trim + dLUT)        (--lut-term proj)

R(Dev) is the 22/12 recovery of the corner deviation on the stored ``sparse_with22`` matrix.
The Trim enters with a plus sign because the stored sensitivity matrix is the negative of
the true one (``smatrix/docs/smatrix_ofc_sign.md``). dLUT is ``value_added`` ``dlut_dof0..9``,
the LUT in use minus the nominal one. Pi is `rubinwork.visit_pairs.project_dofs`. The derivation is in
``../elevation_pairs_equations.md``.

The pair changes are fit against the elevation change with Huber lines, with night-clustered
errors, and drawn on the ``bounce_aba`` points: the 65-75 deg segment passes through 0 at the
bounce reference, 70 deg, and each lower segment starts where the one above ends, so the
bounce values do not place the segments. Writes ``pairs_bins.parquet``,
``slopes_bins.csv``, ``slopes_by_del.csv`` and ``elevation_pairs_bins.pdf`` into a dated run
directory. Converted from ``notebooks/elevation_pairs_bins_v2.ipynb``.

    python aos/elevation_pairs/code/elevation_pairs_bins.py --epoch v23post
"""
import argparse
import matplotlib
matplotlib.use('Agg')

from rubinwork.common import study_run

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('--epoch', choices=['old', 'v23', 'v23pre', 'v23post', 'all'], default='all',
               help="old: day_obs 20250415-20251208, before the last LUT change; v23: "
                    "20251209-20261114 less the LUT-offset nights; v23pre: 20251209-20260418 and "
                    "v23post: 20260420-20261114, the v23 nights before and after the summit "
                    "normalization switch (20260419 mixed, dropped); all: 20250415-20261114")
p.add_argument('--lut-term', choices=['raw', 'proj'], default='proj',
               help='raw: R(Dev) + Trim + dLUT; proj: R(Dev) + Pi(Trim + dLUT)')
args = p.parse_args()

EPOCH_DAYS = {'old': (20250415, 20251208), 'v23': (20251209, 20261114),
              'v23pre': (20251209, 20260418), 'v23post': (20260420, 20261114),
              'all': (20250415, 20261114)}  # 20261114: last night of cwfs_science d14-sparse_rso1224
EPOCH, LUT_TERM = args.epoch, args.lut_term
DAY_OBS_MIN, DAY_OBS_MAX = EPOCH_DAYS[EPOCH]
USE_DLUT = True
DROP_LUT_OFFSET_NIGHTS = EPOCH.startswith('v23')
# 20251214, 20251216: M2 LUT dz about +1,300 um. 20260419: the summit normalization switched to
# range0.5_fwhm-0.15 at 19:20 UTC and reverted twice during the night. Dropped in the v23 epochs.
EXTRA_LUT_NIGHTS = [20251214, 20251216, 20260419]
MIN_DELTA_EL_DEG = 2.5        # minimum |elevation change| [deg]
MAX_DELTA_AZ_DEG = None       # no azimuth cut
MAX_DELTA_ROT_DEG = 5.0       # maximum |camera rotator angle change| [deg]
MAX_DT_MIN = 5.0              # maximum time between the two visit starts [min]
CONSECUTIVE_ONLY = False
CWFS_VARIANT = 'd14-sparse_rso1224'  # cwfs_science variant: Danish 1.4 sparse with Z22
FSM = ('sparse_with22', '20261114')  # fitted_smatrix (variant, build) of the d14s products
NOLL = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]  # Noll j the sparse fit carries
DOF_SET, N_MODES = 'standard_22', 12  # the 22/12 scheme
DZ_J = [4, 5, 6, 7, 8]        # DZ(1,j) terms in the summary and linearity tables, Noll j
# Every DZ(k,j) fitted and plotted: k = 1 at all bounce j, k = 2 and 3 at j = 4..8.
DZ_KJ = ([(1, j) for j in NOLL]
         + [(k, j) for k in (2, 3) for j in range(4, 9)])
EL_BINS = [(25.0, 35.0), (35.0, 45.0), (45.0, 55.0), (55.0, 65.0), (65.0, 75.0)]  # midpoint bins [deg]
BOUNCE_VARIANT = 'd14s-batoid-22_12'  # bounce_aba variant: 22/12, batoid intrinsic, sparse_with22
BOUNCE_REF_EL_DEG = 70.0      # the bounce A elevation, where its delta is 0 by definition
N_BOOT_CHECK = 200            # night resamples checking the clustered errors of v1 and DZ(1,4)
DEL_RANGES = [(2.5, 5.0), (5.0, 10.0), (10.0, 90.0)]  # abs(dEl) ranges for the linearity table [deg]
PLOT_DEL_MAX_DEG = 30.0       # plotted |elevation change| range [deg]
Y_QUANTILES = (0.001, 0.999)  # y range of each panel, quantiles of the plotted pairs
MEDIAN_BIN_DEG = 2.0          # running-median bin width in elevation change [deg]
MIN_PER_MEDIAN_BIN = 20       # fewest pairs for a median point

# Pinned date: reruns overwrite the 2026-12-09 run of this epoch and LUT term.
run = study_run('aos/elevation_pairs', f'bins5_d14s_22_12_dt5min_del2p5_noaz_{EPOCH}_{LUT_TERM}',
                date='20261209')

import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats
import statsmodels.api as sm

from rubinwork import aos_state
from rubinwork.common.utils import nmad, setup_plotting
from rubinwork.products import cwfs_science
from rubinwork.products.fitted_smatrix import reader as fsm_reader
from rubinwork.products.bounce_aba import reader as bounce_aba
from rubinwork.products import value_added as efd_db
from rubinwork.thermal_focus import lib as tf_lib

from rubinwork import visit_pairs as PL

warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)
setup_plotting()

DOF_IDX = aos_state.DOF_SETS[DOF_SET]
DOF_LABEL = {0: 'M2 dz', 1: 'M2 dx', 2: 'M2 dy', 3: 'M2 rx', 4: 'M2 ry',
             5: 'Cam dz', 6: 'Cam dx', 7: 'Cam dy', 8: 'Cam rx', 9: 'Cam ry',
             **{k: f'M1M3 B{k - 9}' for k in range(10, 30)},
             **{k: f'M2 B{k - 29}' for k in range(30, 50)}}
#: Hexapod tilts are stored in deg; every other DOF in um.
DOF_UNIT = {k: ('deg' if k in (3, 4, 8, 9) else 'um') for k in range(50)}
LUT_OFFSET_NIGHTS = [] if not DROP_LUT_OFFSET_NIGHTS else sorted(
    [n for n in tf_lib.LUT_EPOCH_OFFSET_NIGHTS if n >= DAY_OBS_MIN] + EXTRA_LUT_NIGHTS)

# (quantity, delta column, label, unit), in page order: DZ, v-modes, DOF.
QUANT = ([(f'dz{k}_{j}', f'd_dz{k}_{j}', f'DZ({k},{j})', 'um of wavefront') for k, j in DZ_KJ]
         + [(f'v{m}', f'd_need_v{m}', f'v{m}', 'dimensionless') for m in range(1, N_MODES + 1)]
         + [(f'dof{k}', f'd_need_dof{k}', f'dof{k} {DOF_LABEL[k]}', DOF_UNIT[k]) for k in DOF_IDX])
QLAB = {q: (lab, u) for q, _, lab, u in QUANT}
GROUPS = {'DZ(1,j)': [f'dz{k}_{j}' for k, j in DZ_KJ if k == 1],
          'DZ(2,j) and DZ(3,j)': [f'dz{k}_{j}' for k, j in DZ_KJ if k > 1],
          'v-modes': [f'v{m}' for m in range(1, N_MODES + 1)],
          '22 DOF': [f'dof{k}' for k in DOF_IDX]}


def huber_fit(x, y):
    # statsmodels Huber line; returns slope, formal error, scale and the correlations.
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    res = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
    return dict(slope=res.params[1], slope_err=res.bse[1], intercept=res.params[0],
                intercept_err=res.bse[0], scale=res.scale, r=stats.pearsonr(x, y)[0],
                rho=stats.spearmanr(x, y)[0], n=len(x), nmad_resid=nmad(y - res.fittedvalues))


def short_unit(unit):
    return '' if unit == 'dimensionless' else unit.replace(' of wavefront', '')

trim_cols = [f'dof{k}' for k in range(50)]
lut_cols = [f'lut_dof{k}' for k in range(10)]
dlut_cols = [f'dlut_dof{k}' for k in range(10)]
vis = efd_db.visits(columns=['visit_id', 'day_obs', 'seq_num'] + trim_cols + lut_cols
                    + dlut_cols)
if USE_DLUT:
    # Hexapod position = LUT + Trim = nominal LUT + (Trim + dLUT).
    n0 = len(vis)
    vis = vis.dropna(subset=dlut_cols)
    for k in range(10):
        vis[f'dof{k}'] = vis[f'dof{k}'] + vis[f'dlut_dof{k}']
    print(f'Trim + dLUT: {len(vis)} of {n0} visits have a dLUT')
vis = efd_db.join_consdb(vis, groups=('meta',))
sci_all = vis[vis['img_type'] == 'science'].dropna(
    subset=['band', 'obs_start_mjd', 'altitude_deg', 'azimuth_deg_consdb', 'rotator_angle_deg'])
keep = ((sci_all['day_obs'] >= DAY_OBS_MIN) & (sci_all['day_obs'] <= DAY_OBS_MAX)
        & ~sci_all['day_obs'].isin(LUT_OFFSET_NIGHTS))
sci = sci_all[keep]
print(f'{len(sci)} science visits on {sci["day_obs"].nunique()} nights, day_obs {DAY_OBS_MIN} to {DAY_OBS_MAX}, '
      f'less LUT-offset nights {LUT_OFFSET_NIGHTS}')
pairs = PL.find_pairs(sci, MAX_DT_MIN, d_el=(MIN_DELTA_EL_DEG, np.inf),
                      d_rot=(0.0, MAX_DELTA_ROT_DEG), max_daz=MAX_DELTA_AZ_DEG,
                      consecutive_only=CONSECUTIVE_ONLY)
print(f'{len(pairs)} pairs over {pairs["day_obs"].nunique()} nights')

ccd = cwfs_science.load_table('ccd_visits', CWFS_VARIANT)
pair_visits = np.unique(np.r_[pairs['visit_id_1'], pairs['visit_id_2']])
z_dev = PL.corner_deviation(ccd, pair_visits, zk_noll=NOLL)
print(f'{len(z_dev)} of {len(pair_visits)} pair visits have a complete {CWFS_VARIANT} corner '
      f'deviation; {CWFS_VARIANT} spans day_obs {ccd["day_obs"].min()} to {ccd["day_obs"].max()}')
# DZ is the 22/12 subspace fit, to match the pairs' S(1,j) x DOF.
b_state = bounce_aba.load_table('aba_state', BOUNCE_VARIANT)
b_state['quantity'] = np.where(b_state['kind'] == 'vmode', 'v' + b_state['index'].astype(str),
                               'dof' + b_state['index'].astype(str))
b_dz = bounce_aba.load_table('aba_dz', BOUNCE_VARIANT)
b_dz = b_dz[[kj in DZ_KJ for kj in zip(b_dz['k'], b_dz['j'])]].copy()
b_dz['quantity'] = 'dz' + b_dz['k'].astype(str) + '_' + b_dz['j'].astype(str)
b_dz = b_dz.drop(columns=['delta', 'err']).rename(columns={'fit': 'delta', 'fit_err': 'err'})
bcols = ['night', 'leg', 'b_elev_deg', 'quantity', 'delta', 'err']
bounce = pd.concat([b_state[bcols], b_dz[bcols]], ignore_index=True)
print(f'{len(bounce)} bounce points, {bounce["quantity"].nunique()} quantities, '
      f'B elevations {sorted(bounce["b_elev_deg"].unique())} deg')

se = fsm_reader.state_estimator(*FSM, dof_set=DOF_SET, n_modes=N_MODES)
per_visit = PL.recover_states(z_dev, sci.set_index('visit_id'), se, N_MODES, DOF_SET)
print(f'{len(per_visit)} visits with a state and a Trim; median subspace residual '
      f'{per_visit["resid_rms_um"].median():.4f} um of wavefront')
S = np.asarray(se.ofc_data.sensitivity_matrix)
# DOF needed beyond the nominal LUT: R(Dev) + (Trim + dLUT), or R(Dev) + Pi(Trim + dLUT).
dev50 = np.zeros((len(per_visit), 50))
trim50 = np.zeros_like(dev50)
for k in DOF_IDX:
    dev50[:, k] = per_visit[f'dev_dof{k}']
    trim50[:, k] = per_visit[f'trim_dof{k}']
if LUT_TERM == 'proj':
    trim50 = PL.project_dofs(trim50, se, N_MODES)
need50 = dev50 + trim50
need_v = aos_state.vmodes_from_dofs(need50, se, n_modes=N_MODES)
for m in range(1, N_MODES + 1):
    per_visit[f'need_v{m}'] = need_v[:, m - 1]
for k in DOF_IDX:
    per_visit[f'need_dof{k}'] = need50[:, k]
for k, j in DZ_KJ:
    per_visit[f'dz{k}_{j}'] = need50[:, DOF_IDX] @ S[k, j, DOF_IDX]
v1_dz14 = se.get_dofs_from_vmodes(np.r_[1.0, np.zeros(N_MODES - 1)]) @ S[1, 4, DOF_IDX]
print(f'S(1,4) check: dof0 {S[1, 4, 0]:+.4e}, dof5 {S[1, 4, 5]:+.4e} um of wavefront per um; '
      f'DZ(1,4) per unit v1 = {v1_dz14:+.3f} um of wavefront')

names = ([f'need_v{m}' for m in range(1, N_MODES + 1)] + [f'need_dof{k}' for k in DOF_IDX]
         + [f'dz{k}_{j}' for k, j in DZ_KJ] + ['resid_rms_um'])
pairs = PL.attach_deltas(pairs, per_visit, names)
ps = pairs[pairs['d_need_v1'].notna()].reset_index(drop=True)
ps['el_mid_deg'] = ps['el_1_deg'] + 0.5 * ps['d_el_deg']
n_vis = len(np.unique(np.r_[ps['visit_id_1'], ps['visit_id_2']]))
print(f'{len(ps)} of {len(pairs)} pairs have a state at both visits, over '
      f'{ps["day_obs"].nunique()} nights and {n_vis} distinct visits')
print('|dEl| distribution [deg]:', np.histogram(ps['d_el_deg'].abs(), [0, 1, 2, 5, 10, 15, 20, 30, 90])[0])

samples = {'all': np.ones(len(ps), bool)}
for lo, hi in EL_BINS:
    samples[f'{lo:g}-{hi:g}'] = (ps['el_mid_deg'] >= lo) & (ps['el_mid_deg'] < hi)
samples = {k: np.asarray(v) for k, v in samples.items()}
x = ps['d_el_deg'].to_numpy()
Y = ps[[col for _, col, _, _ in QUANT]].to_numpy()
rows, scale, start = [], {}, {}
for s, m in samples.items():
    fits = [huber_fit(x[m], Y[m, i]) for i in range(len(QUANT))]
    scale[s] = np.array([f['scale'] for f in fits])
    start[s] = np.array([[f['intercept'] for f in fits], [f['slope'] for f in fits]])
    rows += [dict(quantity=q, sample=s, unit=f'{u}/deg', **f) for (q, _, _, u), f in zip(QUANT, fits)]
m10 = np.abs(x) >= 10
rows += [dict(quantity=q, sample='abs_del_ge_10', unit=f'{u}/deg', **huber_fit(x[m10], Y[m10, i]))
         for i, (q, _, _, u) in enumerate(QUANT)]
slopes = pd.DataFrame(rows)

nights_all = ps['day_obs'].to_numpy()
t0 = time.time()
for s_, m in samples.items():
    sel = slopes['sample'] == s_
    slopes.loc[sel, 'slope_err_cl'] = PL.huber_cluster_slope_err(
        x[m], Y[m], nights_all[m], start[s_], scale[s_])
t_cl = time.time() - t0
slopes['cl_over_formal'] = slopes['slope_err_cl'] / slopes['slope_err']
slopes['signif'] = slopes['slope'] / slopes['slope_err_cl']
print(f'night-clustered errors: {len(samples)} samples x {len(QUANT)} quantities in {t_cl:.2f} s')

# Check: night bootstrap of v1 and DZ(1,4) with the fixed-scale engine.
qi = [[q for q, _, _, _ in QUANT].index(q) for q in ('v1', 'dz1_4')]
t0 = time.time()
chk = PL.night_bootstrap(x, Y[:, qi], nights_all, samples,
                         {k: v[qi] for k, v in scale.items()},
                         {k: v[:, qi] for k, v in start.items()}, n_boot=N_BOOT_CHECK)
t_chk = time.time() - t0
boot_check = []
for s_ in samples:
    for j, q in enumerate(('v1', 'dz1_4')):
        f = slopes[(slopes['quantity'] == q) & (slopes['sample'] == s_)].iloc[0]
        boot_check.append((s_, q, f['slope_err_cl'], chk[s_][:, j].std(ddof=1)))
        print(f'{s_:>6} {q:<6} slope error: clustered {boot_check[-1][2]:.3e}, bootstrap '
              f'{boot_check[-1][3]:.3e} per deg ({QLAB[q][1]})')
print(f'{N_BOOT_CHECK}-resample bootstrap check took {t_chk:.0f} s')

# Linearity: slopes by abs(dEl) range inside each sample.
lin = []
lq = ['v1'] + [f'dz1_{j}' for j in DZ_J]
li = [[q for q, _, _, _ in QUANT].index(q) for q in lq]
for s_, m in samples.items():
    for lo, hi in DEL_RANGES:
        mm = m & (np.abs(x) >= lo) & (np.abs(x) < hi)
        fits = [huber_fit(x[mm], Y[mm, i]) for i in li]
        par = np.array([[f['intercept'] for f in fits], [f['slope'] for f in fits]])
        err = PL.huber_cluster_slope_err(x[mm], Y[mm][:, li], nights_all[mm], par,
                                         np.array([f['scale'] for f in fits]))
        lin += [dict(sample=s_, del_lo=lo, del_hi=hi, quantity=q, slope=f['slope'],
                     slope_err_cl=e, n=f['n']) for q, f, e in zip(lq, fits, err)]
lin = pd.DataFrame(lin)
cols = ['quantity', 'sample', 'unit', 'slope', 'slope_err', 'slope_err_cl', 'cl_over_formal',
        'signif', 'intercept', 'r', 'rho', 'n']
print(slopes[slopes['quantity'].isin(['v1'] + [f'dz1_{j}' for j in DZ_J])][cols]
      .to_string(index=False, float_format=lambda v: f'{v:.4g}'))

pairs.to_parquet(run.path / 'pairs_bins.parquet', index=False)
slopes.to_csv(run.path / 'slopes_bins.csv', index=False, float_format='%.6g')
lin.to_csv(run.path / 'slopes_by_del.csv', index=False, float_format='%.6g')

NEED = 'R(Dev) + Pi(Trim + dLUT)' if LUT_TERM == 'proj' else 'R(Dev) + Trim + dLUT'
WHAT = (f'Plotted: change in {NEED}, '
        'the DOF needed beyond the nominal LUT, later minus earlier visit.')
SAMPLE_TITLE = {'all': 'all pairs', **{f'{lo:g}-{hi:g}': f'midpoint elevation {lo:g}-{hi:g} deg'
                                       for lo, hi in EL_BINS}}


def fit_of(q, s):
    return slopes[(slopes['quantity'] == q) & (slopes['sample'] == s)].iloc[0]


def hexbin_panel(ax, fig, xv, yv, f, ylabel, title):
    # x is the elevation change [deg]; y range spans Y_QUANTILES of the plotted pairs.
    ok = np.isfinite(xv) & np.isfinite(yv) & (np.abs(xv) <= PLOT_DEL_MAX_DEG)
    xv, yv = xv[ok], yv[ok]
    ylo, yhi = np.quantile(yv, Y_QUANTILES)
    pad = 0.05 * (yhi - ylo)
    ylo, yhi = ylo - pad, yhi + pad
    hb = ax.hexbin(xv, yv, gridsize=(60, 30), mincnt=1, bins='log', cmap='viridis',
                   extent=(-PLOT_DEL_MAX_DEG, PLOT_DEL_MAX_DEG, ylo, yhi))
    fig.colorbar(hb, ax=ax, label='pairs per bin (log scale)')
    edges = np.arange(-PLOT_DEL_MAX_DEG, PLOT_DEL_MAX_DEG + MEDIAN_BIN_DEG / 2, MEDIAN_BIN_DEG)
    idx = np.digitize(xv, edges)
    xm, ym, em = [], [], []
    for i in np.unique(idx):
        yy = yv[idx == i]
        if len(yy) >= MIN_PER_MEDIAN_BIN:
            xm.append(np.median(xv[idx == i]))
            ym.append(np.median(yy))
            # Error of a median: 1.253 sigma / sqrt(n), with sigma from nMAD.
            em.append(1.253 * nmad(yy) / np.sqrt(len(yy)))
    ax.errorbar(xm, ym, yerr=em, fmt='o', color='white', mec='k', ms=4, ecolor='k',
                capsize=2, label=f'median per {MEDIAN_BIN_DEG:g} deg bin')
    xx = np.array([-PLOT_DEL_MAX_DEG, PLOT_DEL_MAX_DEG])
    ax.plot(xx, f['intercept'] + f['slope'] * xx, color='C3', lw=1.5, label='Huber fit')
    ax.axhline(0, color='0.6', lw=0.5)
    ax.axvline(0, color='0.6', lw=0.5)
    ax.set_xlim(-PLOT_DEL_MAX_DEG, PLOT_DEL_MAX_DEG)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel('elevation change, later minus earlier [deg]')
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc='upper left')


def fit_title(head, f, unit):
    u = short_unit(unit)
    return (f'{head}\nslope {f["slope"]:+.3g} +- {f["slope_err_cl"]:.2g} {u}/deg '
            f'({f["signif"]:+.1f} sigma, night-clustered)\n'
            f'Pearson r = {f["r"]:+.3f}, Spearman rho = {f["rho"]:+.3f}, n = {f["n"]} pairs')


def bounce_curve(q):
    # Bounce points per B elevation (40 deg = mean of its nights), plus 0 at the reference.
    b = bounce[bounce['quantity'] == q].groupby('b_elev_deg')['delta'].mean()
    b.loc[BOUNCE_REF_EL_DEG] = 0.0
    return b.sort_index()


def bounce_panel(ax, q):
    lab, unit = QLAB[q]
    b = bounce[bounce['quantity'] == q]
    for (night, el), g in b.groupby(['night', 'b_elev_deg']):
        off = 0.0
        if el == 40.0:
            off = {20260418: -0.8, 20260419: 0.0, 20260513: 0.8}.get(night, 0.0)
        ax.errorbar(el + off, g['delta'].iloc[0], yerr=g['err'].iloc[0], fmt='o', color='k',
                    ms=5, capsize=2)
    ax.plot([BOUNCE_REF_EL_DEG], [0.0], 'o', mfc='none', mec='k', ms=7)
    curve = bounce_curve(q)
    ax.plot(curve.index, curve.values, color='0.6', lw=0.8, ls=':', zorder=0)
    # Chained from 0 at the reference: the top bin passes through 0 at 70 deg, and each
    # lower bin starts where the bin above ends. The bounce does not place the segments.
    y_top = 0.0
    for i, (lo, hi) in reversed(list(enumerate(EL_BINS))):
        f = fit_of(q, f'{lo:g}-{hi:g}')
        x0 = BOUNCE_REF_EL_DEG if lo <= BOUNCE_REF_EL_DEG < hi else hi
        xx = np.linspace(lo, hi, 20)
        col = f'C{i}'
        ax.fill_between(xx, y_top + (f['slope'] - f['slope_err_cl']) * (xx - x0),
                        y_top + (f['slope'] + f['slope_err_cl']) * (xx - x0), color=col, alpha=0.25)
        ax.plot(xx, y_top + f['slope'] * (xx - x0), color=col, lw=2,
                label=f'{lo:g}-{hi:g} deg: {f["slope"]:+.3g} +- {f["slope_err_cl"]:.2g} '
                      f'{short_unit(unit)}/deg')
        y_top += f['slope'] * (lo - x0)
    ax.axhline(0, color='0.6', lw=0.5)
    ax.set_xlabel('elevation [deg] (bounce: B elevation; A = 70 deg, open circle)')
    ax.set_ylabel(f'{lab} [{unit}]')
    ax.set_title(f'{lab}: bounce B - A (points) and elevation-pair slopes (segments)', fontsize=9)
    ax.legend(fontsize=7)


with PdfPages(run.path / 'elevation_pairs_bins.pdf') as pdf:
    lines = [f'Elevation pairs in midpoint-elevation bins: 22/12 from {CWFS_VARIANT}', '',
             f'PLOTTED QUANTITY: {NEED}, the DOF needed beyond the',
             'nominal v23 LUT (stored S = -true S). Change = later visit minus earlier visit.',
             'DZ(k,j) = S(k,j) x 22 DOF: the 12-mode projection, not the full measured DZ.', '',
             f'Epoch {EPOCH}: day_obs {DAY_OBS_MIN} to {DAY_OBS_MAX}, less LUT-offset nights {LUT_OFFSET_NIGHTS}',
             f'Cuts: |dEl| >= {MIN_DELTA_EL_DEG:g} deg, no azimuth cut, |dRot| < {MAX_DELTA_ROT_DEG:g} deg, '
             f'same band, dt <= {MAX_DT_MIN:g} min, non-consecutive allowed',
             f'Pairs: {len(pairs)} found, {len(ps)} with a state at both visits, '
             f'{ps["day_obs"].nunique()} nights, {n_vis} distinct visits',
             'Bins by pair midpoint elevation (El1 + El2) / 2: '
             + ', '.join(f'{k} deg n = {int(v.sum())}' for k, v in samples.items() if k != 'all'),
             '',
             f'Errors: night-clustered sandwich over {ps["day_obs"].nunique()} nights ({t_cl:.1f} s).',
             f'  Check against a {N_BOOT_CHECK}-resample night bootstrap ({t_chk:.0f} s), slope error per deg:']
    lines += [f'    {s_:>6} {q:<6} clustered {a:.3e}, bootstrap {b:.3e} ({QLAB[q][1]})'
              for s_, q, a, b in boot_check]
    lines += ['', 'Huber slope per deg of elevation +- clustered error (clustered/formal error ratio,',
              'dimensionless). v1 dimensionless; DZ in um of wavefront.', '']
    head = f'  {"":<9}' + ''.join(f'{s:>27}' for s in samples) + f'{"|dEl|>=10, formal":>24}'
    lines.append(head)
    for q in ['v1'] + [f'dz1_{j}' for j in DZ_J]:
        txt = f'  {QLAB[q][0]:<9}'
        for s in samples:
            f = fit_of(q, s)
            txt += f'{f["slope"]:+11.3e} +-{f["slope_err_cl"]:8.1e} ({f["cl_over_formal"]:3.1f})'
        f = fit_of(q, 'abs_del_ge_10')
        txt += f'  {f["slope"]:+10.3e} +-{f["slope_err"]:7.1e}'
        lines.append(txt)
    fig = plt.figure(figsize=(16, 8.5))
    fig.text(0.03, 0.97, '\n'.join(lines), fontsize=7.5, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)

    lines = [f'Huber slope per deg of elevation of {NEED} +- night-clustered error',
             '(units: v-modes 1/deg; DZ um/deg; DOF um/deg, tilts deg/deg)', '',
             f'  {"quantity":<16}' + ''.join(f'{s:>26}' for s in samples)]
    for q, _, lab, u in QUANT:
        txt = f'  {lab:<16}'
        for s in samples:
            f = fit_of(q, s)
            txt += f'{f["slope"]:+11.3e} +-{f["slope_err_cl"]:8.1e} {f["signif"]:+5.1f}s'
        lines.append(txt)
    lines += ['', 's = slope / clustered error (dimensionless)']
    fig = plt.figure(figsize=(16, 8.5))
    fig.text(0.03, 0.97, '\n'.join(lines), fontsize=7.5, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)

    lines = ['Linearity: Huber slope per deg of elevation +- night-clustered error, refit in',
             'ranges of abs(dEl) inside each sample. v1 dimensionless; DZ in um of wavefront.', '']
    for s_ in samples:
        lines.append(f'{SAMPLE_TITLE[s_]}')
        lines.append(f'  {"":<9}' + ''.join(f'{f"|dEl| {lo:g}-{hi:g} deg":>28}' for lo, hi in DEL_RANGES))
        for q in lq:
            txt = f'  {QLAB[q][0]:<9}'
            for lo, hi in DEL_RANGES:
                r_ = lin[(lin['sample'] == s_) & (lin['quantity'] == q) & (lin['del_lo'] == lo)].iloc[0]
                txt += f'{r_["slope"]:+11.3e} +-{r_["slope_err_cl"]:8.1e} n={r_["n"]:<6d}'
            lines.append(txt)
        lines.append('')
    fig = plt.figure(figsize=(16, 8.5))
    fig.text(0.03, 0.97, '\n'.join(lines), fontsize=7.5, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    lv = sci_all[sci_all['day_obs'] >= 20251021]
    after = (lv['day_obs'] >= DAY_OBS_MIN) & ~lv['day_obs'].isin(LUT_OFFSET_NIGHTS)
    for ax, k in zip(axs, (5, 0)):
        ax.scatter(lv.loc[~after, 'altitude_deg'], lv.loc[~after, f'lut_dof{k}'], s=2, c='0.75',
                   label=f'before {DAY_OBS_MIN} or LUT-offset night')
        for ib, b_ in enumerate('ugrizy'):
            mb = after & (lv['band'] == b_)
            ax.scatter(lv.loc[mb, 'altitude_deg'], lv.loc[mb, f'lut_dof{k}'], s=2, c=f'C{ib}',
                       label=f'band {b_}')
        ax.set_xlabel('elevation [deg]')
        ax.set_ylabel(f'hexapod LUT {DOF_LABEL[k]} [um]')
        ax.set_title(f'LUT {DOF_LABEL[k]} against elevation; colour: band, used nights only', fontsize=9)
        ax.legend(fontsize=7, markerscale=4)
    fig.suptitle('Hexapod LUT check on the nights used: the camera dz branches are per-band focus '
                 'offsets; pairs keep the band fixed. Spread along a branch is the rotator-angle term.',
                 fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)

    for gname, bq in GROUPS.items():
        for p0 in range(0, len(bq), 4):
            fig, axs = plt.subplots(2, 2, figsize=(14, 10.5), layout='constrained')
            for ax, q in zip(axs.flat, bq[p0:p0 + 4]):
                bounce_panel(ax, q)
            for ax in list(axs.flat)[len(bq[p0:p0 + 4]):]:
                ax.axis('off')
            fig.suptitle(f'Bounce comparison, {gname}: A-B-A delta (B - A, A = 70 deg) against B elevation; '
                         f'bounce {BOUNCE_VARIANT} (22/12)\n'
                         f'segments = {NEED} slope per midpoint bin, +-1 sigma (night-clustered), '
                         'chained from 0 at 70 deg (each bin starts where the bin above ends)',
                         fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)

    for q, col, lab, unit in QUANT:
        fig, axs = plt.subplots(2, 3, figsize=(21, 10.5), layout='constrained')
        for ax, (s, m) in zip(axs.flat, samples.items()):
            f = fit_of(q, s)
            hexbin_panel(ax, fig, x[m], ps.loc[m, col].to_numpy(), f,
                         f'{lab} change, {NEED} [{unit}]',
                         fit_title(f'{lab}, {SAMPLE_TITLE[s]}', f, unit))
        fig.suptitle(f'{lab}: change against elevation change. {WHAT}', fontsize=9)
        pdf.savefig(fig)
        plt.close(fig)
print(f'Wrote {run.path}')

