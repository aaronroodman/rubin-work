"""The rotator bounce recovered from the corner wavefront sensors, the way the pairs are.

The bounce (``bounce_aba``) recovers the camera hexapod from the full-array FAM fit; the
rotator pairs recover it from the four corner sensors. This script recovers the BLOCK-T724
bounce visits from their in-focus corner members (``cwfs_tables`` d14s-fam_infocus and
d14s-fam_infocus_rotstab), with the same corner deviation and the same ``sparse_with22``
5/5 and 22/12 recoveries as the pairs, and differences each B visit against the mean of
the A visits just before and after it. The visit selection is the bounce's: the FAM visit
passes `quality_visit_mask` at 160 detectors (blur cut kept). Writes ``corner_bounce.csv``
and ``corner_bounce.pdf`` into a dated run directory.

    python aos/rotator_pairs/code/corner_bounce.py
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rubinwork import aos_state  # noqa: E402
from rubinwork import visit_pairs as VP  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad, setup_plotting  # noqa: E402
from rubinwork.products import catalog  # noqa: E402
from rubinwork.products.bounce_aba import reader as bounce_aba  # noqa: E402
from rubinwork.products.fitted_smatrix import reader as fsm_reader  # noqa: E402

SETS = [  # (fam_tables variant, cwfs_tables variant, nights)
    ('d14-sparse', 'd14s-fam_infocus', [20260420, 20260513]),
    ('d14-sparse_rotstab', 'd14s-fam_infocus_rotstab', [20261205, 20261206])]
FSM = ('sparse_with22', '20261114')
NOLL = [4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 20, 21, 22, 27, 28]
LEGS_DEG = [-60.0, -30.0, 30.0, 60.0]
HALF_WIDTH_DEG = 3.0
MIN_DETECTORS = 160
BOUNCE = {'cam_5_5': ('d14s-batoid-T724-cam_5_5', 'd14sr-batoid-T724multi-cam_5_5'),
          '22_12': ('d14s-batoid-T724-22_12', 'd14sr-batoid-T724multi-22_12')}
CAM = [5, 6, 7, 8, 9]
LABEL = {5: 'Cam dz', 6: 'Cam dx', 7: 'Cam dy', 8: 'Cam rx', 9: 'Cam ry'}


def unit(k):
    return 'deg' if k in (8, 9) else 'um'


def corner_table(cwfs_variant, nights):
    """Per-visit corner deviation, in the `visit_pairs.corner_deviation` layout."""
    path = catalog.path('cwfs_tables', cwfs_variant)
    d = pd.read_parquet(path / 'donuts.parquet')
    d = d[d['day_obs'].isin(nights)]
    zk = np.stack(d['zk_OCS'].to_numpy()) - np.stack(d['zk_intrinsic_OCS'].to_numpy())
    cols = {f'z{j}': zk[:, i] for i, j in enumerate(NOLL)}
    df = pd.DataFrame(cols).assign(day_obs=d['day_obs'].to_numpy(),
                                   fam_seq_num=d['fam_seq_num'].to_numpy(),
                                   raft=d['detector'].str[:3].to_numpy(),
                                   half=d['detector'].to_numpy())
    # Median per half-chip, then the mean of the two halves, as for cwfs_science.
    half = df.groupby(['day_obs', 'fam_seq_num', 'raft', 'half']).median()
    raft = half.groupby(['day_obs', 'fam_seq_num', 'raft']).agg(['mean', 'size'])
    n = raft[(f'z{NOLL[0]}', 'size')]
    raft = raft.xs('mean', axis=1, level=1)[n == 2]
    wide = raft.unstack('raft')
    want = [(f'z{j}', r) for r in VP.RAFTS for j in NOLL]
    wide = wide.reindex(columns=pd.MultiIndex.from_tuples(want))
    wide.columns = [f'{z}_{r}' for z, r in want]
    wide = wide[np.isfinite(wide.to_numpy()).all(axis=1)].reset_index()
    return wide.rename(columns={'fam_seq_num': 'seq_num'})


def fam_selection(fam_variant, nights):
    from astropy.table import Table
    from lsst.ts.intrinsic.wavefront.intrinsics_lib import quality_visit_mask
    f = pd.read_parquet(catalog.path('fam_tables', fam_variant) / 'fits.parquet')
    f = f[f['day_obs'].isin(nights) & (f['science_program'] == 'BLOCK-T724')].reset_index(drop=True)
    keep = np.asarray(quality_visit_mask(Table.from_pandas(f), min_detectors_per_visit=MIN_DETECTORS,
                                         verbose=False), bool)
    f['bounce_keep'] = keep
    return f[['day_obs', 'seq_num', 'rotator_angle', 'mjd', 'bounce_keep']]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pairs-run', default=None,
                    help='a rotator_pairs_bins.py run directory of this study; its chained '
                         'pair values (chain.csv) are drawn with the bounce points')
    args = ap.parse_args()
    setup_plotting()
    run = study_run('aos/rotator_pairs', 'corner_bounce', date='20261209')
    se = {'cam_5_5': fsm_reader.state_estimator(*FSM, dof_set='camera_hexapod_5', n_modes=5),
          '22_12': fsm_reader.state_estimator(*FSM, dof_set='standard_22', n_modes=12)}
    rows = []
    for fam_v, cwfs_v, nights in SETS:
        z = corner_table(cwfs_v, nights)
        sel = fam_selection(fam_v, nights).merge(z, on=['day_obs', 'seq_num'], how='inner')
        print(f'{cwfs_v}: {len(sel)} T724 visits with corners, {int(sel.bounce_keep.sum())} pass '
              'the bounce selection')
        zcols = [c for c in z.columns if c.startswith('z')]
        zc = sel[zcols].to_numpy(float)
        for scheme, s in se.items():
            n_modes = 5 if scheme == 'cam_5_5' else 12
            dof = np.array([aos_state.recover_optical_state(v, s, n_modes=n_modes)[0] for v in zc])
            for k in CAM:
                sel[f'{scheme}_dof{k}'] = dof[:, k]
        for night, g in sel.groupby('day_obs'):
            g = g.sort_values('seq_num').reset_index(drop=True)
            for keep_name, gg in (('bounce', g[g['bounce_keep']]), ('all', g)):
                gg = gg.reset_index(drop=True)
                rot = gg['rotator_angle'].to_numpy()
                is_a = np.abs(rot) < HALF_WIDTH_DEG
                for leg in LEGS_DEG:
                    is_b = np.abs(rot - leg) < HALF_WIDTH_DEG
                    for i in np.nonzero(is_b)[0]:
                        before = [j for j in range(i - 1, -1, -1) if is_a[j]][:1]
                        after = [j for j in range(i + 1, len(gg)) if is_a[j]][:1]
                        if not before or not after:
                            continue
                        for scheme in se:
                            for k in CAM:
                                c = f'{scheme}_dof{k}'
                                a = 0.5 * (gg.at[before[0], c] + gg.at[after[0], c])
                                rows.append(dict(selection=keep_name, night=night, leg_deg=leg,
                                                 seq_num=gg.at[i, 'seq_num'], scheme=scheme,
                                                 index=k, delta=gg.at[i, c] - a))
    t = pd.DataFrame(rows)
    leg = t.groupby(['selection', 'scheme', 'index', 'night', 'leg_deg'])['delta'].agg(
        mean='median', err=lambda x: 1.253 * nmad(x) / np.sqrt(len(x)), n='size').reset_index()
    fam = []
    for scheme, vs in BOUNCE.items():
        for v in vs:
            st = bounce_aba.load_table('aba_state', v)
            st = st[(st['kind'] == 'dof') & st['index'].isin(CAM)]
            fam.append(st.assign(scheme=scheme)[['scheme', 'index', 'night', 'b_rot_deg', 'delta', 'err']]
                       .rename(columns={'b_rot_deg': 'leg_deg', 'delta': 'fam', 'err': 'fam_err'}))
    fam = pd.concat(fam, ignore_index=True)
    out = leg.merge(fam, on=['scheme', 'index', 'night', 'leg_deg'], how='left')
    out['label'] = out['index'].map(LABEL)
    out['unit'] = out['index'].map(unit)
    out['corner_over_fam'] = out['mean'] / out['fam']
    out.to_csv(run.path / 'corner_bounce.csv', index=False, float_format='%.6g')
    show = out[out['selection'] == 'bounce']
    print(show[['scheme', 'label', 'night', 'leg_deg', 'n', 'mean', 'err', 'fam', 'fam_err',
                'corner_over_fam']].to_string(index=False, float_format=lambda v: f'{v:+.4g}'))

    chain, chain_scheme = None, None
    if args.pairs_run:
        import pathlib
        chain = pd.read_csv(pathlib.Path(args.pairs_run) / 'chain.csv')
        chain_scheme = 'cam_5_5' if '_cam_5_5_' in pathlib.Path(args.pairs_run).name else '22_12'
    with PdfPages(run.path / 'corner_bounce.pdf') as pdf:
        for scheme in se:
            fig, axs = plt.subplots(1, 5, figsize=(22, 4.8), layout='constrained')
            for ax, k in zip(axs, CAM):
                g = show[(show['scheme'] == scheme) & (show['index'] == k)]
                ax.errorbar(g['leg_deg'] - 1.5, g['fam'], yerr=g['fam_err'], fmt='s', ms=5,
                            capsize=2, color='k', label='FAM full-array fit (bounce_aba)')
                ax.errorbar(g['leg_deg'] + 1.5, g['mean'], yerr=g['err'], fmt='o', ms=5,
                            capsize=2, color='C1', label='corner sensors, as the pairs')
                if chain is not None and chain_scheme == scheme:
                    c = chain[chain['quantity'] == f'dof{k}']
                    ax.errorbar(c['rot_deg'], c['pairs'], yerr=c['pairs_err'], fmt='D', ms=5,
                                capsize=2, color='C0', label='rotator pairs, chained from 0 deg')
                ax.axhline(0, color='0.6', lw=0.5)
                ax.set_xlabel('B camera rotator angle [deg] (A = 0 deg)')
                ax.set_title(f'{LABEL[k]} [{unit(k)}]', fontsize=9)
            axs[0].legend(fontsize=7)
            fig.suptitle(f'Rotator bounce B - A per night and leg, {scheme}: full-array FAM '
                         'recovery against the corner-sensor recovery of the same visits; '
                         'points offset by 1.5 deg for legibility', fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)
    print(f'Wrote {run.path}')


if __name__ == '__main__':
    main()
