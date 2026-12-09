"""Rotator-pair runs of three disjoint epochs against the rotator A-B-A bounce, one figure.

For each ``rotator_pairs_bins.py`` run (camera hexapod 5/5, epochs old, v23pre and v23post)
the bin slopes are chained from 0 at rotator 0 deg, the bounce reference. The -5 to +20 deg
bin passes through 0 there, and each outer bin starts where its inner neighbour ends. The
chains are drawn with the ``bounce_aba`` cam_5_5 points per night: BLOCK-T724 on 20260420
and 20260513 (+60 deg) and on 20261205-20261206 (-60, -30, +30, +60 deg). Writes
``rotator_hexapods.png`` and ``chain.csv`` into a dated run directory.

    python aos/rotator_pairs/code/rotator_compare.py
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.runs import data_root  # noqa: E402
from rubinwork.common.utils import setup_plotting  # noqa: E402
from rubinwork.products.bounce_aba import reader as bounce_aba  # noqa: E402

STUDY = data_root() / 'studies' / 'aos' / 'rotator_pairs'
EPOCHS = ('old', 'v23pre', 'v23post')
RUN_FMT = '20261209_bins4_d14s_cam_5_5_dt5min_drot2to15_del5_{}'
BOUNCES = ('d14s-batoid-T724-cam_5_5', 'd14sr-batoid-T724multi-cam_5_5')
ROT_BINS = [(-90.0, -30.0), (-30.0, -5.0), (-5.0, 20.0), (20.0, 90.0)]  # [deg]
ROT_REF_DEG = 0.0
KNOTS_DEG = [-70.0, -30.0, -5.0, ROT_REF_DEG, 20.0, 70.0]  # pairs reach -74 to +71 deg (1-99 pct)
COLOR = {'old': 'C0', 'v23pre': 'C3', 'v23post': 'C4'}
NIGHT_MARK = {20260420: 's', 20260513: 'D', 20261205: 'o', 20261206: '^'}
CAM = [5, 6, 7, 8, 9]
LABEL = {5: 'Cam dz', 6: 'Cam dx', 7: 'Cam dy', 8: 'Cam rx', 9: 'Cam ry'}


def unit(k):
    return 'deg' if k in (8, 9) else 'um'


def chain(slopes, q, rot):
    """Chained pair change from 0 deg to ``rot`` [deg] and its error (bins independent)."""
    lo_, hi_ = sorted((rot, ROT_REF_DEG))
    sign = 1.0 if rot > ROT_REF_DEG else -1.0
    val, var = 0.0, 0.0
    for lo, hi in ROT_BINS:
        overlap = max(0.0, min(hi, hi_) - max(lo, lo_))
        if overlap > 0:
            f = slopes[(slopes['quantity'] == q) & (slopes['sample'] == f'{lo:g}-{hi:g}')].iloc[0]
            val += sign * f['slope'] * overlap
            var += (f['slope_err_cl'] * overlap) ** 2
    return val, np.sqrt(var)


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    setup_plotting()
    run = study_run('aos/rotator_pairs', 'rotator_compare', date='20261209')
    slopes = {e: pd.read_csv(STUDY / RUN_FMT.format(e) / 'slopes.csv') for e in EPOCHS}
    npairs = {e: int(s[(s['quantity'] == 'dof6') & (s['sample'] == 'all')]['n'].iloc[0])
              for e, s in slopes.items()}
    st = pd.concat([bounce_aba.load_table('aba_state', v) for v in BOUNCES], ignore_index=True)
    st = st[(st['kind'] == 'dof') & st['index'].isin(CAM)]

    rows = []
    fig, axs = plt.subplots(1, 5, figsize=(24, 5.2), layout='constrained')
    for ax, k in zip(axs, CAM):
        q = f'dof{k}'
        for e in EPOCHS:
            ys, es = np.array([chain(slopes[e], q, r) for r in KNOTS_DEG]).T
            ax.plot(KNOTS_DEG, ys, '-', color=COLOR[e], lw=2, label=f'{e} ({npairs[e]} pairs)')
            ax.fill_between(KNOTS_DEG, ys - es, ys + es, color=COLOR[e], alpha=0.15)
            for r, y, err in zip(KNOTS_DEG, ys, es):
                rows.append(dict(epoch=e, quantity=q, label=LABEL[k], unit=unit(k), rot_deg=r,
                                 pairs=y, pairs_err=err))
        b = st[st['index'] == k]
        for night, g in b.groupby('night'):
            ax.errorbar(g['b_rot_deg'], g['delta'], yerr=g['err'], fmt=NIGHT_MARK.get(night, 'o'),
                        color='k', mfc='k' if night >= 20261205 else 'w', ms=5, capsize=2,
                        label=f'bounce B − A, {night}')
        ax.plot([ROT_REF_DEG], [0.0], 'o', mfc='none', mec='k', ms=7)
        ax.axhline(0, color='0.6', lw=0.5)
        for lo, _ in ROT_BINS[1:]:
            ax.axvline(lo, color='0.85', lw=0.5, zorder=0)
        ax.set_title(f'{LABEL[k]} [{unit(k)}]', fontsize=9)
        ax.set_xlabel('camera rotator angle [deg]', fontsize=8)
    axs[0].legend(fontsize=7)
    fig.suptitle('Camera hexapod DOF against camera rotator angle: bounce B − A per night (black; '
                 'A = 0 deg, open circle; elevation 70 deg) and R(Dev) + Pi(Trim + dLUT) rotator-pair '
                 'bin slopes (camera hexapod 5/5) chained from 0 at 0 deg, by epoch, band ±1σ '
                 'night-clustered; grey lines = bin edges', fontsize=10)
    fig.savefig(run.path / 'rotator_hexapods.png', dpi=130)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(run.path / 'chain.csv', index=False, float_format='%.6g')
    print(f'Wrote {run.path}')


if __name__ == '__main__':
    main()
