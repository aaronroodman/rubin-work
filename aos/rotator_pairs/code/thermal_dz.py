"""Thermal focus change across the pairs and the bounces, and dz corrected for it.

The thermal focus look-up table (`rubinwork.thermal_focus.thermal_lut`) predicts, per visit,
the focus DOF the telescope needs from the TMA truss temperature and the four M1M3 thermal
gradients: v-mode 1 and its DOF content (M2 dz, Cam dz, and small M1M3 B3 and M2 B5 terms).
Across a pair, or an A-B-A, the change in that prediction is the focus change thermal drift
alone would make. It enters with the sign of the DOF needed beyond the LUT (module docstring
there), so the corrected change is

    d(need)_corrected = d(need) - d(thermal)

for the pairs (``need = R(Dev) + Pi(Trim + dLUT)``, 22/12) and for the bounce, where the Trim
is frozen and d(need) = dR(Dev). M2 dz and Cam dz are nearly degenerate in the recovery, so
their sum is shown as well as each one.

Pairs: the elevation and rotator pair sets cached by ``cross_term.py`` in run
``20261213_cross_term_22_12``, with the thermal features from value_added. Bounce: the
``bounce_aba`` legs re-formed from the FAM fit table with the same selection
(`rubinwork.bounce.aba.leg_tables`), the thermal prediction differenced A-B-A with the same
time interpolation, and set against the FAM and CWFS bounce builds. Writes
``thermal_pairs.csv``, ``thermal_bounce.csv`` and ``thermal_dz.pdf``.

    python aos/rotator_pairs/code/thermal_dz.py
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from rubinwork import visit_pairs as VP  # noqa: E402
from rubinwork.bounce import aba  # noqa: E402
from rubinwork.bounce import analysis as ba  # noqa: E402
from rubinwork.bounce import legs as bl  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.runs import data_root  # noqa: E402
from rubinwork.common.utils import nmad, repo_root, setup_plotting  # noqa: E402
from rubinwork.products import catalog  # noqa: E402
from rubinwork.products import value_added as efd_db  # noqa: E402
from rubinwork.products.bounce_aba import reader as bounce_aba  # noqa: E402
from rubinwork.thermal_focus import thermal_lut  # noqa: E402

CROSS_RUN = data_root() / 'studies' / 'aos' / 'rotator_pairs' / '20261213_cross_term_22_12'
EPOCHS = ('old', 'v23pre', 'v23post')
COLOR = {'old': 'C0', 'v23pre': 'C3', 'v23post': 'C4'}
DZ = {'M2 dz': [0], 'Cam dz': [5], 'M2 dz + Cam dz': [0, 5]}  # label -> DOF summed [um]
EL_BINS = [(25.0, 35.0), (35.0, 45.0), (45.0, 55.0), (55.0, 65.0), (65.0, 75.0)]  # [deg]
ROT_BINS = [(-90.0, -30.0), (-30.0, -5.0), (-5.0, 20.0), (20.0, 90.0)]           # [deg]
BOUNCES = {  # name -> (fam_tables variant, param_set, bounce, nights, FAM variant, CWFS variant)
    'elevation': ('d14-sparse', 'danish_1_4_sparse', 'T720_elevation',
                  [20260418, 20260419, 20260513, 20260709, 20260711, 20260713],
                  'd14s-batoid-22_12', 'd14s-cwfs-22_12'),
    'rotator old': ('d14-sparse', 'danish_1_4_sparse', 'T724_rotator', [20260420, 20260513],
                    'd14s-batoid-T724-22_12', 'd14s-cwfs-T724-22_12'),
    'rotator multi': ('d14-sparse_rotstab', 'danish_1_4_sparse_rotstab', 'T724_rotator_multi',
                      [20261205, 20261206], 'd14sr-batoid-T724multi-22_12',
                      'd14sr-cwfs-T724multi-22_12')}


def thermal_per_visit(lut):
    """value_added visits with the predicted thermal v1 and DOF (M2 dz, Cam dz) per visit."""
    vis = efd_db.visits(columns=['visit_id', 'day_obs', 'seq_num'] + list(
        thermal_lut.VALUE_ADDED_COLUMNS[1:]))
    vis = efd_db.join_consdb(vis, groups=('thermal',))
    d = lut.dofs_from_value_added(vis)
    vis['thermal_v1'] = lut.v1(*(vis[c].to_numpy(float) for c in thermal_lut.VALUE_ADDED_COLUMNS))
    for k in (0, 5):
        vis[f'thermal_dof{k}'] = d[:, k]
    return vis


def huber_slope(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    r = sm.RLM(y[ok], sm.add_constant(x[ok]), M=sm.robust.norms.HuberT()).fit()
    return r.params[1], r.bse[1], int(ok.sum())


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    setup_plotting()
    run = study_run('aos/rotator_pairs', 'thermal_dz', date='20261213')
    lut = thermal_lut.ThermalLUT()
    print(f'thermal LUT DOF content maps back to v1 = {thermal_lut.check_sign(lut):+.4f}')
    tv = thermal_per_visit(lut)
    tvi = tv.set_index('visit_id')

    # ---- pairs
    prow, pair_sets = [], {}
    for e in EPOCHS:
        ps = pd.read_parquet(CROSS_RUN / f'pairs_{e}.parquet')
        for k in (0, 5):
            ps[f'd_thermal_dof{k}'] = (tvi[f'thermal_dof{k}'].reindex(ps['visit_id_2']).to_numpy()
                                       - tvi[f'thermal_dof{k}'].reindex(ps['visit_id_1']).to_numpy())
        ps['el_mid_deg'] = ps['el_1_deg'] + 0.5 * ps['d_el_deg']
        ps['rot_mid_deg'] = ps['rot_1_deg'] + 0.5 * ps['d_rot_deg']
        pair_sets[e] = ps
        for kind, x, bins, mid in (('elevation', 'd_el_deg', EL_BINS, 'el_mid_deg'),
                                   ('rotator', 'd_rot_deg', ROT_BINS, 'rot_mid_deg')):
            m0 = (ps['kind'].eq(kind) | ps['in_both']).to_numpy()
            for lab, ks in DZ.items():
                y = sum(ps[f'd_need_dof{k}'] for k in ks).to_numpy(float)
                t = sum(ps[f'd_thermal_dof{k}'] for k in ks).to_numpy(float)
                for blo, bhi in [(None, None)] + bins:
                    m = m0.copy()
                    if blo is not None:
                        m &= ((ps[mid] >= blo) & (ps[mid] < bhi)).to_numpy()
                    xv = ps[x].to_numpy(float)
                    s0, e0, n = huber_slope(xv[m], y[m])
                    s1, e1, _ = huber_slope(xv[m], (y - t)[m])
                    st, et, nt = huber_slope(xv[m], t[m])
                    ok = m & np.isfinite(t)
                    prow.append(dict(epoch=e, kind=kind, dof=lab,
                                     bin='all' if blo is None else f'{blo:g}-{bhi:g}', n=n,
                                     n_thermal=int(ok.sum()), slope=s0, slope_err=e0,
                                     slope_corrected=s1, slope_corrected_err=e1,
                                     thermal_slope=st, thermal_slope_err=et,
                                     thermal_nmad=nmad(t[ok]), need_nmad=nmad(y[ok]),
                                     r_thermal_x=stats.pearsonr(xv[ok], t[ok])[0],
                                     rho_thermal_x=stats.spearmanr(xv[ok], t[ok])[0]))
    pt = pd.DataFrame(prow)
    pt.to_csv(run.path / 'thermal_pairs.csv', index=False, float_format='%.6g')

    # ---- bounces
    brow = []
    for name, (fam_v, pset, bname, nights, v_fam, v_cwfs) in BOUNCES.items():
        cfg = bl.resolve_config(pset, None, analysis_config=repo_root() / 'aos' / 'analysis_config.yaml')
        ft = ba.load_fit_table(catalog.path('fam_tables', fam_v) / 'fits.parquet', cfg,
                               min_detectors=160)
        bounce = next(x for x in cfg['bounces'] if x['name'] == bname)
        visits, _, legs = aba.leg_tables(ft, bounce, cfg['fit_prefix'], nights)
        keys = pd.DataFrame({'day_obs': np.asarray(ft['day_obs']).astype(int),
                             'seq_num': np.asarray(ft['seq_num']).astype(int)})
        th = keys.merge(tv[['day_obs', 'seq_num', 'thermal_dof0', 'thermal_dof5']],
                        on=['day_obs', 'seq_num'], how='left')
        T = th[['thermal_dof0', 'thermal_dof5']].to_numpy(float)
        fam = bounce_aba.load_table('aba_state', v_fam)
        cw = bounce_aba.load_table('aba_state', v_cwfs)
        bcol = 'b_rot_deg' if bounce.get('camera_hexapod_only') else 'b_elev_deg'
        for L in legs.itertuples():
            v = aba.leg_visits(visits, L.night, L.leg)
            M = aba.aba_matrix(v)
            dT = M @ T[v['row'].to_numpy()]
            dt = np.nanmedian(dT, 0) if np.isfinite(dT).any() else np.full(2, np.nan)
            n_ok = int(np.isfinite(dT).all(axis=1).sum())
            for lab, ks in DZ.items():
                tval = float(sum(dt[{0: 0, 5: 1}[k]] for k in ks))
                row = dict(bounce=name, night=int(L.night), leg=L.leg, b_deg=float(L.b_value_deg),
                           dof=lab, thermal=tval, n_aba=len(M), n_aba_thermal=n_ok)
                for src, tab in (('fam', fam), ('cwfs', cw)):
                    g = tab[(tab['kind'] == 'dof') & (tab['night'] == L.night)
                            & (tab['leg'] == L.leg) & tab['index'].isin(ks)]
                    if len(g) == len(ks):
                        row[src] = float(g['delta'].sum())
                        row[f'{src}_err'] = float(np.sqrt((g['err'] ** 2).sum()))
                    else:
                        row[src] = row[f'{src}_err'] = np.nan
                brow.append(row)
        print(f'{name}: {len(legs)} legs; b column {bcol}')
    bt = pd.DataFrame(brow)
    bt.to_csv(run.path / 'thermal_bounce.csv', index=False, float_format='%.6g')

    # ---- PDF
    with PdfPages(run.path / 'thermal_dz.pdf') as pdf:
        lines = ['Thermal focus change across the pairs and the bounces (22/12, um of DOF)', '',
                 'thermal = change in the thermal-LUT DOF; corrected = d(need) - thermal.',
                 'Pairs: Huber slope per deg of elevation (elevation pairs) or rotator (rotator '
                 'pairs), all bins pooled, formal errors.', '',
                 f'  {"epoch":<8}{"pairs":<10}{"DOF":<16}{"n":>8}{"n with thermal":>16}'
                 f'{"slope":>22}{"corrected":>22}{"thermal slope":>22}{"thermal nMAD":>14}'
                 f'{"need nMAD":>12}{"Pearson r(thermal, x)":>23}']
        for r in pt[pt['bin'] == 'all'].itertuples():
            lines.append(f'  {r.epoch:<8}{r.kind:<10}{r.dof:<16}{r.n:>8d}{r.n_thermal:>16d}'
                         f'{r.slope:>+12.4g} +-{r.slope_err:<8.2g}'
                         f'{r.slope_corrected:>+12.4g} +-{r.slope_corrected_err:<8.2g}'
                         f'{r.thermal_slope:>+12.3g} +-{r.thermal_slope_err:<8.2g}'
                         f'{r.thermal_nmad:>14.3g}{r.need_nmad:>12.3g}{r.r_thermal_x:>+23.3f}')
        lines += ['', 'Units: slopes um per deg; nMAD um.', '',
                  'Bounce, per (night, leg): A-B-A change, um; thermal from value_added at the FAM '
                  'visits (NaN where a feature is missing).', '',
                  f'  {"bounce":<14}{"night":>9}{"leg":>9}{"DOF":>16}{"thermal":>10}'
                  f'{"FAM":>16}{"FAM corr.":>11}{"CWFS":>16}{"CWFS corr.":>12}']
        for r in bt.itertuples():
            lines.append(f'  {r.bounce:<14}{r.night:>9d}{r.leg:>9}{r.dof:>16}{r.thermal:>+10.3g}'
                         f'{r.fam:>+9.4g} +-{r.fam_err:<4.2g}{r.fam - r.thermal:>+11.4g}'
                         f'{r.cwfs:>+9.4g} +-{r.cwfs_err:<4.2g}{r.cwfs - r.thermal:>+12.4g}')
        fig = plt.figure(figsize=(17, 11))
        fig.text(0.01, 0.99, '\n'.join(lines), fontsize=5.6, va='top', family='monospace')
        pdf.savefig(fig)
        plt.close(fig)

        # Pair slopes per bin, with and without the thermal correction.
        fig, axs = plt.subplots(len(DZ), 2, figsize=(15, 4.2 * len(DZ)), layout='constrained')
        for row, lab in zip(axs, DZ):
            for ax, kind, bins in ((row[0], 'elevation', EL_BINS), (row[1], 'rotator', ROT_BINS)):
                for e in EPOCHS:
                    g = pt[(pt['epoch'] == e) & (pt['kind'] == kind) & (pt['dof'] == lab)
                           & (pt['bin'] != 'all')]
                    xc = [0.5 * (lo + hi) for lo, hi in bins]
                    ax.errorbar(np.array(xc) - 1, g['slope'], yerr=g['slope_err'], fmt='o',
                                color=COLOR[e], ms=4, capsize=2, label=f'{e}')
                    ax.errorbar(np.array(xc) + 1, g['slope_corrected'],
                                yerr=g['slope_corrected_err'], fmt='o', mfc='w', color=COLOR[e],
                                ms=4, capsize=2, label=f'{e}, thermal-corrected')
                ax.axhline(0, color='0.6', lw=0.5)
                ax.set_xlabel(f'pair midpoint {"elevation" if kind == "elevation" else "camera rotator angle"} [deg]',
                              fontsize=8)
                ax.set_ylabel(f'd {lab} / d {"elevation" if kind == "elevation" else "rotator"} [um/deg]',
                              fontsize=8)
                ax.set_title(f'{lab}: {kind}-pair Huber slope per bin, raw (filled) and corrected '
                             '(open)', fontsize=9)
                ax.legend(fontsize=6, ncol=2)
        fig.suptitle('Pairs: dz slopes before and after subtracting the thermal-LUT change, 22/12',
                     fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)

        # Bounce dz against B position, FAM and CWFS, raw and corrected.
        fig, axs = plt.subplots(len(DZ), 2, figsize=(15, 4.2 * len(DZ)), layout='constrained')
        for row, lab in zip(axs, DZ):
            for ax, names, xl in ((row[0], ['elevation'], 'B elevation [deg] (A = 70 deg)'),
                                  (row[1], ['rotator old', 'rotator multi'],
                                   'B camera rotator angle [deg] (A = 0 deg)')):
                g = bt[bt['bounce'].isin(names) & (bt['dof'] == lab)]
                for src, col, off in (('fam', 'k', -1.0), ('cwfs', 'C1', 1.0)):
                    ax.errorbar(g['b_deg'] + off - 0.3, g[src], yerr=g[f'{src}_err'], fmt='o',
                                color=col, ms=4, capsize=2, label=f'{src.upper()}')
                    ax.errorbar(g['b_deg'] + off + 0.3, g[src] - g['thermal'], yerr=g[f'{src}_err'],
                                fmt='o', mfc='w', color=col, ms=4, capsize=2,
                                label=f'{src.upper()} thermal-corrected')
                ax.plot(g['b_deg'], g['thermal'], 'x', color='C3', ms=6, label='thermal change')
                ax.axhline(0, color='0.6', lw=0.5)
                ax.set_xlabel(xl, fontsize=8)
                ax.set_ylabel(f'{lab} B - A [um]', fontsize=8)
                ax.set_title(f'{lab}: bounce per (night, leg)', fontsize=9)
                ax.legend(fontsize=6, ncol=2)
        fig.suptitle('Bounce dz before and after subtracting the A-B-A change of the thermal-LUT '
                     'prediction; FAM fit (black) and in-focus corner sensors (orange), 22/12',
                     fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)
    print(pt[pt['bin'] == 'all'].to_string(index=False, float_format=lambda v: f'{v:+.4g}'))
    print(bt.to_string(index=False, float_format=lambda v: f'{v:+.4g}'))
    print(f'Wrote {run.path}')


if __name__ == '__main__':
    main()
