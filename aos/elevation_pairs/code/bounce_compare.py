"""Elevation-pair runs against the A-B-A bounce test, by epoch and LUT term.

For each run of ``elevation_pairs_bins.py`` the bin slopes are chained from 0 at 70 deg down
to 30 deg and set against the bounce 30 deg leg (B − A, A = 70 deg). Bounce secants
(30–40, 40–50, 60–70 deg) above 3 sigma are compared in sign with the bin slopes. Writes
``bounce_compare.csv``, ``secants.csv``, ``chain_hexapods.png`` and ``summary.md`` into a dated
run directory.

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
CASES = [(e, t) for t in ('raw', 'proj') for e in ('old', 'v23', 'v23pre', 'v23post', 'all')]
RUN_FMT = '20261208_bins_d14s_22_12_dt5min_del2p5_need_{}_{}'
BOUNCE_VARIANT = 'd14s-batoid-22_12'
BOUNCE_REF_EL_DEG = 70.0
BIN_KEYS = ['25-40', '40-55', '55-75']
CHAIN_STEPS = [('55-75', 70 - 55), ('40-55', 55 - 40), ('25-40', 40 - 30)]  # (bin, deg)
SECANTS = {'25-40': (30, 40), '40-55': (40, 50), '55-75': (60, 70)}  # bin -> bounce legs [deg]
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


def chain(slopes, q):
    # Pair slopes integrated from 0 at 70 deg down to 30 deg.
    fs = [fit_of(slopes, q, k) for k, _ in CHAIN_STEPS]
    val = -sum(f['slope'] * d for f, (_, d) in zip(fs, CHAIN_STEPS))
    err = float(np.sqrt(sum((f['slope_err_cl'] * d) ** 2 for f, (_, d) in zip(fs, CHAIN_STEPS))))
    return float(val), err


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    run = study_run('aos/elevation_pairs', 'bounce_compare_need', date='20261208')
    b = bounce_table()
    rows, sec = [], []
    meta = {}
    for e, t in CASES:
        d = STUDY / RUN_FMT.format(e, t)
        if not (d / 'slopes_bins.csv').exists():
            print(f'missing {d.name}; skipped')
            continue
        slopes = pd.read_csv(d / 'slopes_bins.csv')
        pairs = pd.read_parquet(d / 'pairs_bins.parquet', columns=['day_obs', 'd_need_v1'])
        pairs = pairs[pairs['d_need_v1'].notna()]
        meta[(e, t)] = (len(pairs), pairs['day_obs'].nunique())
        for q in QUANTITIES:
            val, err = chain(slopes, q)
            bv, be = b.loc[(q, 30.0), 'm'], b.loc[(q, 30.0), 'e']
            rows.append(dict(epoch=e, lut_term=t, quantity=q, label=label(q), unit=unit(q),
                             pairs_70_30=val, pairs_err=err, bounce_70_30=bv, bounce_err=be,
                             diff_over_err=(val - bv) / np.hypot(err, be)))
            for key, (lo, hi) in SECANTS.items():
                bs = (b.loc[(q, float(hi)), 'm'] - b.loc[(q, float(lo)), 'm']) / (hi - lo)
                bse = np.hypot(b.loc[(q, float(hi)), 'e'], b.loc[(q, float(lo)), 'e']) / (hi - lo)
                f = fit_of(slopes, q, key)
                sec.append(dict(epoch=e, lut_term=t, quantity=q, bin=key, bounce_slope=bs,
                                bounce_slope_err=bse, pair_slope=f['slope'],
                                pair_slope_err=f['slope_err_cl']))
    res = pd.DataFrame(rows)
    sec = pd.DataFrame(sec)
    res.to_csv(run.path / 'bounce_compare.csv', index=False, float_format='%.6g')
    sec.to_csv(run.path / 'secants.csv', index=False, float_format='%.6g')

    # Secant sign agreement where the bounce secant is above 3 sigma.
    sig = sec[np.abs(sec['bounce_slope'] / sec['bounce_slope_err']) > 3].copy()
    sig['same'] = np.sign(sig['bounce_slope']) == np.sign(sig['pair_slope'])
    sig['ratio'] = sig['pair_slope'] / sig['bounce_slope']
    agg = sig.groupby(['epoch', 'lut_term']).agg(n=('same', 'size'), same=('same', 'sum'),
                                                 median_ratio=('ratio', 'median'))

    lines = ['# Elevation pairs against the bounce, by epoch and LUT term', '',
             f'Bounce `bounce_aba` {BOUNCE_VARIANT}. Pair quantity: R(Dev) + Trim + dLUT (raw) or '
             'R(Dev) + Pi(Trim + dLUT) (proj). Chain = pair bin slopes integrated from 0 at '
             '70 deg to 30 deg; bounce = the 30 deg leg, B − A.', '',
             '| epoch | LUT term | pairs | nights | secants > 3σ | same sign | median pair/bounce slope (dimensionless) |',
             '|---|---|---|---|---|---|---|']
    for (e, t), (npair, nnight) in meta.items():
        a = agg.loc[(e, t)]
        lines.append(f'| {e} | {t} | {npair} | {nnight} | {int(a.n)} | {int(a.same)} | '
                     f'{a.median_ratio:+.2f} |')
    for grp, qs in (('hexapod DOF', [f'dof{k}' for k in range(10)]),
                    ('v-modes', [f'v{m}' for m in range(1, 13)]),
                    ('bending DOF', [f'dof{k}' for k in [*range(10, 17), *range(30, 35)]])):
        lines += ['', f'## Chain 70 → 30 deg, {grp}', '',
                  '| quantity | unit | bounce | ' + ' | '.join(f'{e} {t}' for e, t in meta) + ' |',
                  '|---|---|---|' + '---|' * len(meta)]
        for q in qs:
            r = res[res['quantity'] == q]
            b0 = r.iloc[0]
            fmt = '{:+.3g}'
            cells = [f'{fmt.format(x.pairs_70_30)} ± {x.pairs_err:.2g}'
                     for _, x in r.set_index(['epoch', 'lut_term']).loc[list(meta)].iterrows()]
            lines.append(f'| {label(q)} | {unit(q)} | {fmt.format(b0.bounce_70_30)} ± '
                         f'{b0.bounce_err:.2g} | ' + ' | '.join(cells) + ' |')
    (run.path / 'summary.md').write_text('\n'.join(lines) + '\n')

    # Hexapod chains: each case against the bounce.
    qs = [f'dof{k}' for k in range(10)]
    fig, axs = plt.subplots(2, 5, figsize=(22, 7), layout='constrained')
    for ax, q in zip(axs.flat, qs):
        r = res[res['quantity'] == q]
        for i, (e, t) in enumerate(meta):
            x = r[(r['epoch'] == e) & (r['lut_term'] == t)].iloc[0]
            ax.errorbar(i, x.pairs_70_30, yerr=x.pairs_err, fmt='o' if t == 'raw' else 's',
                        color={'old': 'C0', 'v23': 'C1', 'v23pre': 'C3', 'v23post': 'C4', 'all': 'C2'}[e], ms=5, capsize=2)
        b0 = r.iloc[0]
        ax.axhspan(b0.bounce_70_30 - b0.bounce_err, b0.bounce_70_30 + b0.bounce_err,
                   color='0.8', zorder=0)
        ax.axhline(b0.bounce_70_30, color='k', lw=1)
        ax.axhline(0, color='0.6', lw=0.5)
        ax.set_xticks(range(len(meta)), [f'{e}\n{t}' for e, t in meta], fontsize=7)
        ax.set_title(f'{label(q)} [{unit(q)}]', fontsize=9)
    fig.suptitle('Change from 70 to 30 deg elevation of R(Dev) + Trim + dLUT (raw, circles) or '
                 'R(Dev) + Pi(Trim + dLUT) (proj, squares), chained elevation-pair slopes '
                 '±1σ night-clustered, by epoch; grey band = bounce 30 deg leg ±1σ', fontsize=10)
    fig.savefig(run.path / 'chain_hexapods.png', dpi=130)
    plt.close(fig)

    # DOF against elevation: bounce points and the chained pair curves, one curve per epoch.
    st = bounce_aba.load_table('aba_state', BOUNCE_VARIANT)
    st['quantity'] = np.where(st['kind'] == 'vmode', 'v' + st['index'].astype(str),
                              'dof' + st['index'].astype(str))
    epochs = [e for e in ('old', 'v23pre', 'v23post') if (e, 'proj') in meta]
    knots = [70.0, 55.0, 40.0, 30.0]
    fig, axs = plt.subplots(2, 5, figsize=(22, 8), layout='constrained')
    for ax, q in zip(axs.flat, qs):
        for ie, e in enumerate(epochs):
            for t, ls in (('proj', '-'), ('raw', ':')):
                if (e, t) == ('old', 'raw'):
                    continue  # mm-level unseen dLUT terms; shown in chain_hexapods.png
                slopes = pd.read_csv(STUDY / RUN_FMT.format(e, t) / 'slopes_bins.csv')
                y, v, ys, es = 0.0, 0.0, [0.0], [0.0]
                for (key, _), lo, hi in zip(CHAIN_STEPS, knots[1:], knots[:-1]):
                    f = fit_of(slopes, q, key)
                    y -= f['slope'] * (hi - lo)
                    v += (f['slope_err_cl'] * (hi - lo)) ** 2
                    ys.append(y)
                    es.append(np.sqrt(v))
                ys, es = np.array(ys), np.array(es)
                col = {'old': 'C0', 'v23pre': 'C3', 'v23post': 'C4'}[e]
                ax.plot(knots, ys, ls, color=col, lw=2 if t == 'proj' else 1.2,
                        label=f'{e} {t}')
                if t == 'proj':
                    ax.fill_between(knots, ys - es, ys + es, color=col, alpha=0.15)
        bq = st[st['quantity'] == q]
        ax.errorbar(bq['b_elev_deg'], bq['delta'], yerr=bq['err'], fmt='o', color='k', ms=4,
                    capsize=2, label='bounce B − A, per night')
        ax.plot([BOUNCE_REF_EL_DEG], [0.0], 'o', mfc='none', mec='k', ms=6)
        ax.axhline(0, color='0.6', lw=0.5)
        ax.set_title(f'{label(q)} [{unit(q)}]', fontsize=9)
        ax.set_xlabel('elevation [deg]', fontsize=8)
    axs.flat[0].legend(fontsize=7)
    fig.suptitle('Hexapod DOF against elevation: bounce B − A per night (points; A = 70 deg, open '
                 'circle) and elevation-pair bin slopes chained from 0 at 70 deg, by epoch. '
                 'Solid: R(Dev) + Pi(Trim + dLUT), band ±1σ night-clustered; dotted: '
                 'R(Dev) + Trim + dLUT (old raw left out: off scale)', fontsize=10)
    fig.savefig(run.path / 'elevation_hexapods.png', dpi=130)
    print((run.path / 'summary.md').read_text())
    print(f'Wrote {run.path}')


if __name__ == '__main__':
    main()
