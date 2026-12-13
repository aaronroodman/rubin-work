"""Elevation-pair runs against the A-B-A bounce test, by epoch.

For each run of ``elevation_pairs_bins.py`` (``proj``: R(Dev) + Pi(Trim + dLUT)) the bin
slopes are chained from 0 at 70 deg, the bounce reference: the 65-75 deg bin passes through 0
at 70 deg and each lower bin starts where the bin above ends. The chain is compared with the
bounce B − A mean at each leg (75, 60, 50, 40 and 30 deg). The bounce plays no part in placing
the chain. Writes ``bounce_compare.csv``, ``chain_hexapods.png``, ``summary.md`` and
``elevation_{hexapods,m1m3_modes,m2_modes}{,_v23post}.png`` into a dated run directory. The
figures carry the bounce from the FAM fit and from the in-focus corner sensors (CWFS).

    python aos/elevation_pairs/code/bounce_compare.py
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.runs import data_root  # noqa: E402
from rubinwork.products.bounce_aba import reader as bounce_aba  # noqa: E402

STUDY = data_root() / 'studies' / 'aos' / 'elevation_pairs'
EPOCHS = ('old', 'v23', 'v23pre', 'v23post', 'all')
RUN_FMT = '20261209_bins5_d14s_22_12_dt5min_del2p5_noaz_{}_proj'
BOUNCE_VARIANT = 'd14s-batoid-22_12'
BOUNCE_CWFS = 'd14s-cwfs-22_12'  # the same bounce from the in-focus corner sensors
BOUNCE_REF_EL_DEG = 70.0
EL_BINS = [(25.0, 35.0), (35.0, 45.0), (45.0, 55.0), (55.0, 65.0), (65.0, 75.0)]  # [deg]
LEGS_DEG = [75.0, 60.0, 50.0, 40.0, 30.0]  # bounce B elevations
KNOTS_DEG = [75.0, 70.0, 65.0, 55.0, 45.0, 35.0, 25.0]  # where the chained curve bends
COLOR = {'old': 'C0', 'v23': 'C1', 'v23pre': 'C3', 'v23post': 'C4', 'all': 'C2'}
DOF_IDX = [*range(10), *range(10, 17), *range(30, 35)]
DOF_LABEL = {0: 'M2 dz', 1: 'M2 dx', 2: 'M2 dy', 3: 'M2 rx', 4: 'M2 ry',
             5: 'Cam dz', 6: 'Cam dx', 7: 'Cam dy', 8: 'Cam rx', 9: 'Cam ry',
             **{k: f'M1M3 B{k - 9}' for k in range(10, 30)},
             **{k: f'M2 B{k - 29}' for k in range(30, 50)}}
QUANTITIES = [f'v{m}' for m in range(1, 13)] + [f'dof{k}' for k in DOF_IDX]


def unit(q):
    if q.startswith('dof'):
        return 'deg' if int(q[3:]) in (3, 4, 8, 9) else 'um'
    return 'dimensionless'


def label(q):
    return DOF_LABEL[int(q[3:])] if q.startswith('dof') else q


def bounce_table():
    st = bounce_aba.load_table('aba_state', BOUNCE_VARIANT)
    st['quantity'] = np.where(st['kind'] == 'vmode', 'v' + st['index'].astype(str),
                              'dof' + st['index'].astype(str))
    # Per B elevation: mean over nights, error of the mean.
    c = st.groupby(['quantity', 'b_elev_deg']).agg(
        m=('delta', 'mean'), e=('err', lambda e: np.sqrt((e ** 2).sum()) / len(e))).reset_index()
    ref = pd.DataFrame({'quantity': c['quantity'].unique(), 'b_elev_deg': BOUNCE_REF_EL_DEG,
                        'm': 0.0, 'e': 0.0})
    return pd.concat([c, ref], ignore_index=True).set_index(['quantity', 'b_elev_deg']).sort_index()


def fit_of(slopes, q, s):
    return slopes[(slopes['quantity'] == q) & (slopes['sample'] == s)].iloc[0]


def chain(slopes, q, el):
    """Chained pair change from 70 deg to ``el`` [deg], and its error (bins independent)."""
    val, var = 0.0, 0.0
    lo_, hi_ = sorted((el, BOUNCE_REF_EL_DEG))
    sign = 1.0 if el > BOUNCE_REF_EL_DEG else -1.0
    for lo, hi in EL_BINS:
        overlap = max(0.0, min(hi, hi_) - max(lo, lo_))
        if overlap > 0:
            f = fit_of(slopes, q, f'{lo:g}-{hi:g}')
            val += sign * f['slope'] * overlap
            var += (f['slope_err_cl'] * overlap) ** 2
    return float(val), float(np.sqrt(var))


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    run = study_run('aos/elevation_pairs', 'bounce_compare_bins5', date='20261209')
    b = bounce_table()
    rows, meta, slopes_of = [], {}, {}
    for e in EPOCHS:
        d = STUDY / RUN_FMT.format(e)
        if not (d / 'slopes_bins.csv').exists():
            print(f'missing {d.name}; skipped')
            continue
        slopes = slopes_of[e] = pd.read_csv(d / 'slopes_bins.csv')
        pairs = pd.read_parquet(d / 'pairs_bins.parquet', columns=['day_obs', 'd_need_v1'])
        pairs = pairs[pairs['d_need_v1'].notna()]
        meta[e] = (len(pairs), pairs['day_obs'].nunique())
        for q in QUANTITIES:
            for el in LEGS_DEG:
                val, err = chain(slopes, q, el)
                bv, be = b.loc[(q, el), 'm'], b.loc[(q, el), 'e']
                rows.append(dict(epoch=e, quantity=q, label=label(q), unit=unit(q), leg_deg=el,
                                 pairs=val, pairs_err=err, bounce=bv, bounce_err=be,
                                 diff_over_err=(val - bv) / np.hypot(err, be)))
    res = pd.DataFrame(rows)
    res.to_csv(run.path / 'bounce_compare.csv', index=False, float_format='%.6g')

    # Sign agreement at legs where the bounce is above 3 sigma.
    sig = res[np.abs(res['bounce'] / res['bounce_err']) > 3].copy()
    sig['same'] = np.sign(sig['bounce']) == np.sign(sig['pairs'])
    sig['ratio'] = sig['pairs'] / sig['bounce']
    agg = sig.groupby('epoch').agg(n=('same', 'size'), same=('same', 'sum'),
                                   median_ratio=('ratio', 'median'))

    lines = ['# Elevation pairs against the bounce, by epoch', '',
             f'Bounce `bounce_aba` {BOUNCE_VARIANT}. Pair quantity R(Dev) + Pi(Trim + dLUT), no '
             'azimuth cut, five midpoint bins. Chain = bin slopes integrated from 0 at 70 deg; '
             'bounce = B − A mean over nights at each leg.', '',
             '| epoch | pairs | nights | (leg, quantity) with bounce > 3σ | same sign | '
             'median chain/bounce (dimensionless) |',
             '|---|---|---|---|---|---|']
    for e, (npair, nnight) in meta.items():
        a = agg.loc[e]
        lines.append(f'| {e} | {npair} | {nnight} | {int(a.n)} | {int(a.same)} | '
                     f'{a.median_ratio:+.2f} |')
    for grp, qs in (('hexapod DOF', [f'dof{k}' for k in range(10)]),
                    ('v-modes', [f'v{m}' for m in range(1, 13)]),
                    ('bending DOF', [f'dof{k}' for k in [*range(10, 17), *range(30, 35)]])):
        lines += ['', f'## Chain 70 → 30 deg, {grp}', '',
                  '| quantity | unit | bounce | ' + ' | '.join(meta) + ' |',
                  '|---|---|---|' + '---|' * len(meta)]
        for q in qs:
            r = res[(res['quantity'] == q) & (res['leg_deg'] == 30.0)].set_index('epoch')
            b0 = r.iloc[0]
            cells = [f'{r.loc[e, "pairs"]:+.3g} ± {r.loc[e, "pairs_err"]:.2g}' for e in meta]
            lines.append(f'| {label(q)} | {unit(q)} | {b0.bounce:+.3g} ± {b0.bounce_err:.2g} | '
                         + ' | '.join(cells) + ' |')
    (run.path / 'summary.md').write_text('\n'.join(lines) + '\n')

    # Hexapod chains to 30 deg: each epoch against the bounce 30 deg leg.
    qs = [f'dof{k}' for k in range(10)]
    fig, axs = plt.subplots(2, 5, figsize=(22, 7), layout='constrained')
    for ax, q in zip(axs.flat, qs):
        r = res[(res['quantity'] == q) & (res['leg_deg'] == 30.0)]
        for i, e in enumerate(meta):
            x = r[r['epoch'] == e].iloc[0]
            ax.errorbar(i, x.pairs, yerr=x.pairs_err, fmt='s', color=COLOR[e], ms=5, capsize=2)
        b0 = r.iloc[0]
        ax.axhspan(b0.bounce - b0.bounce_err, b0.bounce + b0.bounce_err, color='0.8', zorder=0)
        ax.axhline(b0.bounce, color='k', lw=1)
        ax.axhline(0, color='0.6', lw=0.5)
        ax.set_xticks(range(len(meta)), list(meta), fontsize=7)
        ax.set_title(f'{label(q)} [{unit(q)}]', fontsize=9)
    fig.suptitle('Change from 70 to 30 deg elevation of R(Dev) + Pi(Trim + dLUT), chained '
                 'elevation-pair slopes ±1σ night-clustered, by epoch; grey band = bounce 30 deg '
                 'leg ±1σ', fontsize=10)
    fig.savefig(run.path / 'chain_hexapods.png', dpi=130)
    plt.close(fig)

    # DOF against elevation: bounce points per night and the chained pair curves per epoch.
    st = bounce_aba.load_table('aba_state', BOUNCE_VARIANT)
    st['quantity'] = np.where(st['kind'] == 'vmode', 'v' + st['index'].astype(str),
                              'dof' + st['index'].astype(str))
    sc = bounce_aba.load_table('aba_state', BOUNCE_CWFS)
    sc['quantity'] = np.where(sc['kind'] == 'vmode', 'v' + sc['index'].astype(str),
                              'dof' + sc['index'].astype(str))
    all_epochs = [e for e in ('old', 'v23pre', 'v23post') if e in meta]
    figs = [(f'elevation_{name}{tag}.png', what, fq, shape, eps)
            for tag, eps in (('', all_epochs), ('_v23post', ['v23post']))
            for name, what, fq, shape in (
                ('hexapods', 'Hexapod DOF', qs, (2, 5)),
                ('m1m3_modes', 'M1M3 bending modes', [f'dof{k}' for k in range(10, 17)], (2, 4)),
                ('m2_modes', 'M2 bending modes', [f'dof{k}' for k in range(30, 35)], (1, 5)))]
    for fname, what, fq, (nr, nc), epochs in figs:
        fig, axs = plt.subplots(nr, nc, figsize=(4.4 * nc, 4 * nr), layout='constrained',
                                squeeze=False)
        for ax, q in zip(axs.flat, fq):
            for e in epochs:
                ys, es = np.array([chain(slopes_of[e], q, k) for k in KNOTS_DEG]).T
                ax.plot(KNOTS_DEG, ys, '-', color=COLOR[e], lw=2, label=e)
                ax.fill_between(KNOTS_DEG, ys - es, ys + es, color=COLOR[e], alpha=0.15)
            bq = st[st['quantity'] == q]
            ax.errorbar(bq['b_elev_deg'] - 0.6, bq['delta'], yerr=bq['err'], fmt='o', color='k',
                        ms=4, capsize=2, label='bounce B − A per night, FAM')
            cq = sc[sc['quantity'] == q]
            ax.errorbar(cq['b_elev_deg'] + 0.6, cq['delta'], yerr=cq['err'], fmt='D', color='C1',
                        mfc='w', ms=4, capsize=2, label='bounce B − A per night, in-focus CWFS')
            ax.plot([BOUNCE_REF_EL_DEG], [0.0], 'o', mfc='none', mec='k', ms=6)
            ax.axhline(0, color='0.6', lw=0.5)
            for lo, _ in EL_BINS[1:]:
                ax.axvline(lo, color='0.85', lw=0.5, zorder=0)
            ax.set_title(f'{label(q)} [{unit(q)}]', fontsize=9)
            ax.set_xlabel('elevation [deg]', fontsize=8)
        for ax in list(axs.flat)[len(fq):]:
            ax.axis('off')
        axs.flat[0].legend(fontsize=7)
        fig.suptitle(f'{what} against elevation: bounce B − A per night from the FAM fit (black) '
                     'and the in-focus corner sensors (orange; A = 70 deg, open circle), and\n'
                     'R(Dev) + Pi(Trim + dLUT) elevation-pair bin slopes chained from 0 at 70 deg, '
                     f'{", ".join(epochs)}, band ±1σ night-clustered; grey lines = bin edges',
                     fontsize=10)
        fig.savefig(run.path / fname, dpi=130)
        plt.close(fig)
    print((run.path / 'summary.md').read_text())
    print(f'Wrote {run.path}')


if __name__ == '__main__':
    main()
