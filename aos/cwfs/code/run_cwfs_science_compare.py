#!/usr/bin/env python
"""Compare two cwfs_science variants on the science visits they share.

The compared quantity is the corner value: per visit and corner raft, the mean over the
intra (SW1) and extra (SW0) half-chips of the quality-selected per-CCD median Zernike,
``zk_OCS_median_z<j>``, in µm of wavefront, OCS. Both sides must be present. The
per-side medians are also summarised, because a model change can move the two sides in
opposite directions and leave the corner mean unchanged.

Writes into a dated run directory of the aos/cwfs study:
``cwfs_science_compare.pdf`` (summary table, new against old per Noll, nightly medians
against date, donut counts and blur) and ``cwfs_science_compare_stats.csv``.

Usage::

    python aos/cwfs/code/run_cwfs_science_compare.py \\
        --new d14-sparse_rso1224 --old d13-blitz_rso1071
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products.cwfs_science import reader  # noqa: E402

RAFTS = ('R00', 'R04', 'R40', 'R44')
NEW_COLOR, OLD_COLOR = '#2a78d6', '#eb6834'
INK, MUTED = '#222222', '#888888'


def common_noll(new, old):
    nn = set(reader.variant_config(new)['noll'])
    return sorted(nn & set(reader.variant_config(old)['noll']))


def load_ccd(variant, build, noll):
    cols = (['visit', 'day_obs', 'detector', 'raft', 'defocal_offset_mm', 'n_quality',
             'blur_median', 'band']
            + [f'zk_OCS_median_z{j}' for j in noll])
    df = reader.load_table('ccd_visits', variant, build=build)
    df = df[cols].copy()
    df['side'] = np.where(df.defocal_offset_mm > 0, 'extra', 'intra')
    return df


def corner_values(ccd, noll):
    """Corner value per (visit, raft): mean of the two sides; NaN unless both exist."""
    zc = [f'zk_OCS_median_z{j}' for j in noll]
    g = ccd.groupby(['visit', 'raft'])
    out = g[zc].mean()
    out = out[g.side.nunique() == 2]
    out['day_obs'] = g.day_obs.first()
    return out


def stats_table(new_c, old_c, new_ccd, old_ccd, noll):
    m = new_c.join(old_c, lsuffix='_new', rsuffix='_old', how='inner')
    s = new_ccd.merge(old_ccd, on=['visit', 'detector'], suffixes=('_new', '_old'))
    rows = []
    for j in noll:
        c = f'zk_OCS_median_z{j}'
        for raft in RAFTS + ('all',):
            mm = m if raft == 'all' else m.xs(raft, level='raft', drop_level=False)
            ss = s if raft == 'all' else s[s.raft_new == raft]
            d = (mm[c + '_new'] - mm[c + '_old']).dropna()
            ok = mm[[c + '_new', c + '_old']].dropna()
            row = dict(noll=j, raft=raft, n_corner=len(d),
                       median_diff_um=d.median(), nmad_diff_um=nmad(d.to_numpy()),
                       pearson_r=stats.pearsonr(ok.iloc[:, 0], ok.iloc[:, 1])[0],
                       spearman_rho=stats.spearmanr(ok.iloc[:, 0], ok.iloc[:, 1])[0])
            for side in ('intra', 'extra'):
                sd = ss[ss.side_new == side]
                row[f'median_diff_{side}_um'] = (sd[c + '_new'] - sd[c + '_old']).median()
            rows.append(row)
    return pd.DataFrame(rows)


def page_table(pdf, st, title):
    t = st[st.raft == 'all']
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis('off')
    hdr = ['Noll', 'n corner', 'median new-old [um]', 'nMAD new-old [um]',
           'median intra [um]', 'median extra [um]', 'Pearson r', 'Spearman rho']
    cells = [[f'Z{r.noll}', f'{r.n_corner:,}', f'{r.median_diff_um:+.3f}',
              f'{r.nmad_diff_um:.3f}', f'{r.median_diff_intra_um:+.3f}',
              f'{r.median_diff_extra_um:+.3f}', f'{r.pearson_r:.3f}',
              f'{r.spearman_rho:.3f}'] for r in t.itertuples()]
    tab = ax.table(cellText=cells, colLabels=hdr, loc='upper center', cellLoc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.4)
    ax.set_title(title + '\ncorner value (mean of intra and extra), all four rafts, '
                 'OCS; intra/extra columns are per CCD; r and rho dimensionless',
                 fontsize=11, color=INK)
    pdf.savefig(fig)
    plt.close(fig)

    piv = st[st.raft != 'all'].pivot(index='noll', columns='raft', values='median_diff_um')
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis('off')
    cells = [[f'Z{j}'] + [f'{piv.loc[j, r]:+.3f}' for r in RAFTS] for j in piv.index]
    tab = ax.table(cellText=cells, colLabels=['Noll'] + list(RAFTS), loc='upper center',
                   cellLoc='center')
    tab.auto_set_font_size(False)
    tab.set_fontsize(10)
    tab.scale(1, 1.4)
    ax.set_title(title + '\nmedian(new - old) of the corner value by raft, um of '
                 'wavefront, OCS', fontsize=11, color=INK)
    pdf.savefig(fig)
    plt.close(fig)


def page_scatter(pdf, new_c, old_c, noll, labels, title):
    m = new_c.join(old_c, lsuffix='_new', rsuffix='_old', how='inner')
    ncol = 4
    nrow = int(np.ceil(len(noll) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 3.4 * nrow))
    for ax, j in zip(axes.flat, noll):
        c = f'zk_OCS_median_z{j}'
        ok = m[[c + '_new', c + '_old']].dropna()
        x, y = ok[c + '_old'].to_numpy(), ok[c + '_new'].to_numpy()
        lo, hi = np.percentile(np.r_[x, y], [0.5, 99.5])
        ax.hexbin(x, y, gridsize=60, extent=(lo, hi, lo, hi), bins='log', cmap='Blues',
                  mincnt=1)
        ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f'Z{j}: r={stats.pearsonr(x, y)[0]:.3f}, '
                     f'rho={stats.spearmanr(x, y)[0]:.3f}, n={len(x):,}', fontsize=9)
        ax.set_xlabel(f'{labels[1]} [um]', fontsize=8)
        ax.set_ylabel(f'{labels[0]} [um]', fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(noll):]:
        ax.axis('off')
    fig.suptitle(title + '\ncorner value per visit and raft, um of wavefront, OCS; '
                 'grey line is new = old; r and rho dimensionless', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    pdf.savefig(fig)
    plt.close(fig)


def nightly(c, noll):
    zc = [f'zk_OCS_median_z{j}' for j in noll]
    return c.reset_index().groupby(['raft', 'day_obs'])[zc].median()


def page_nightly(pdf, new_n, old_n, j, labels, title):
    c = f'zk_OCS_median_z{j}'
    fig, axes = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
    for ax, raft in zip(axes, RAFTS):
        for n, col, lab in ((old_n, OLD_COLOR, labels[1]), (new_n, NEW_COLOR, labels[0])):
            if raft not in n.index.get_level_values('raft'):
                continue
            s = n.loc[raft, c]
            t = pd.to_datetime(s.index.astype(str), format='%Y%m%d')
            ax.plot(t, s.to_numpy(), 'o', ms=3, color=col, label=lab)
        ax.set_ylabel(f'{raft} [um]', fontsize=9)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=8, loc='upper right')
    fig.suptitle(f'{title}\nZ{j}: nightly median over visits of the corner value, '
                 'um of wavefront, OCS', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    pdf.savefig(fig)
    plt.close(fig)


def page_counts(pdf, new_ccd, old_ccd, labels, title):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ccd, col, lab in ((old_ccd, OLD_COLOR, labels[1]), (new_ccd, NEW_COLOR, labels[0])):
        g = ccd.groupby('day_obs')
        t = pd.to_datetime(g.size().index.astype(str), format='%Y%m%d')
        axes[0].plot(t, g.visit.nunique().to_numpy(), 'o', ms=3, color=col, label=lab)
        axes[1].plot(t, g.n_quality.median().to_numpy(), 'o', ms=3, color=col)
        axes[2].plot(t, g.blur_median.median().to_numpy(), 'o', ms=3, color=col)
    axes[0].set_ylabel('visits per night\n[count]', fontsize=9)
    axes[1].set_ylabel('quality donuts per CCD\n(nightly median) [count]', fontsize=9)
    axes[2].set_ylabel('donut blur per CCD\n(nightly median) [arcsec]', fontsize=9)
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
    fig.suptitle(title + '\ncoverage, donut counts and blur, all corner CCDs', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--new', required=True, help='cwfs_science variant, new')
    ap.add_argument('--old', required=True, help='cwfs_science variant, reference')
    ap.add_argument('--new-build', default='current')
    ap.add_argument('--old-build', default='current')
    args = ap.parse_args()

    run = study_run('aos/cwfs', 'cwfs_science_compare')
    noll = common_noll(args.new, args.old)
    labels = (args.new, args.old)
    title = f'cwfs_science {args.new} against {args.old}'
    new_ccd = load_ccd(args.new, args.new_build, noll)
    old_ccd = load_ccd(args.old, args.old_build, noll)
    common = np.intersect1d(new_ccd.visit.unique(), old_ccd.visit.unique())
    print(f'visits: {args.new} {new_ccd.visit.nunique():,}, {args.old} '
          f'{old_ccd.visit.nunique():,}, common {len(common):,} (counts)')
    new_c, old_c = corner_values(new_ccd, noll), corner_values(old_ccd, noll)
    st = stats_table(new_c, old_c, new_ccd, old_ccd, noll)
    st.to_csv(run.path / 'cwfs_science_compare_stats.csv', index=False)
    print(st[st.raft == 'all'].to_string(index=False, float_format='%.4f'))

    with PdfPages(run.path / 'cwfs_science_compare.pdf') as pdf:
        page_table(pdf, st, title)
        page_scatter(pdf, new_c, old_c, noll, labels, title)
        page_counts(pdf, new_ccd, old_ccd, labels, title)
        new_n, old_n = nightly(new_c, noll), nightly(old_c, noll)
        for j in noll:
            page_nightly(pdf, new_n, old_n, j, labels, title)
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
