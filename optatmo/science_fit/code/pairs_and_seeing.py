"""Adjacent-pair repeatability of the fit and the CWFS, and the fit against the CWFS
split by donut blur, for the science visits of one ``optatmo_fits`` variant.

Pairs: two consecutive visits share the optics but not the atmosphere. For each
quantity q (corner Zernike deviation, v-mode amplitude, fitted atmosphere) the pair
difference gives the per-visit scatter ``nmad(q_a - q_b) / sqrt(2)``, and the pair
correlation ``r(q_a, q_b)`` is the repeatable fraction of the variance of q (its
reliability). If fit and CWFS measured the same thing, their correlation could be at
most ``sqrt(r_pair_fit * r_pair_cwfs)``.

Reads the corner table of a ``fit_vs_cwfs`` run, the pair list of a
``good_seeing_sample`` run, the survey table (donut blur) and the fit summaries. Writes
``pairs_and_seeing.pdf`` and three CSV tables to a ``pairs_seeing`` study run.

    python optatmo/science_fit/code/pairs_and_seeing.py --variant d14s-se22_12-ftf \\
        --corners optatmo/science_fit/output/20261230_fit_vs_cwfs_d14s_22_12/corners.parquet \\
        --sample optatmo/science_fit/output/20261229_good_seeing_sample/sample.parquet \\
        --survey optatmo/science_fit/output/20261202_survey/visits.parquet
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

from compare_d14s_corners import theil  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import optatmo_fits  # noqa: E402

NOLL = [4, 5, 6, 7, 8, 9, 10, 11]
NV = 12
BLUR_EDGES = [0.0, 0.65, 0.72, 0.80, 1.0, 9.0]          # arcsec
BLUR_LABELS = ['< 0.65', '0.65 - 0.72', '0.72 - 0.80', '0.80 - 1.00', '>= 1.00']


def pair_stats(a, b):
    """Per-visit scatter, spread and pair correlation of one quantity over pairs."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    return dict(n_pairs=int(m.sum()), scatter=float(nmad(a - b) / np.sqrt(2)),
                spread=float(nmad(np.r_[a, b])),
                r_pair=float(stats.pearsonr(a, b)[0]),
                rho_pair=float(stats.spearmanr(a, b)[0]))


def text_page(pdf, title, lines):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.06, 0.93, title, fontsize=14, weight='bold')
    fig.text(0.06, 0.88, '\n'.join(lines), fontsize=9.5, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)


def pair_scatter_page(pdf, cols, labels, title, unit):
    """Visit a against visit b, fit (top) and CWFS (bottom), one column per quantity."""
    n = len(labels)
    fig, axes = plt.subplots(2, n, figsize=(11, 6.2), squeeze=False)
    for k, lab in enumerate(labels):
        fa, fb, ca, cb = cols[k]
        lo, hi = np.nanpercentile(np.r_[fa, fb, ca, cb], [0.5, 99.5])
        for ax, (x, y), kind, color in zip(axes[:, k], [(fa, fb), (ca, cb)],
                                           ['fit', 'CWFS'], ['C0', 'C3']):
            ax.plot(x, y, '.', ms=2, alpha=0.4, color=color)
            ax.plot([lo, hi], [lo, hi], 'k', lw=0.5)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
            m = np.isfinite(x) & np.isfinite(y)
            ax.set_title(f'{lab} {kind}: r = {stats.pearsonr(x[m], y[m])[0]:.2f}', fontsize=9)
            ax.tick_params(labelsize=6)
    axes[1, 0].set_xlabel(f'first visit of the pair ({unit})', fontsize=8)
    axes[1, 0].set_ylabel(f'second visit ({unit})', fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def pair_bar_page(pdf, t, title, unit):
    """Scatter against spread, and the correlations, for each quantity."""
    x = np.arange(len(t))
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    w = 0.2
    for k, (col, lab, c) in enumerate([
            ('fit_spread', 'fit: spread over visits', 'C0'),
            ('fit_scatter', 'fit: per-visit scatter from pairs', 'C9'),
            ('cwfs_spread', 'CWFS: spread over visits', 'C3'),
            ('cwfs_scatter', 'CWFS: per-visit scatter from pairs', 'C1')]):
        axes[0].bar(x + (k - 1.5) * w, t[col], w, label=lab, color=c)
    axes[0].set_ylabel(f'nMAD ({unit})')
    axes[0].legend(fontsize=8)
    for k, (col, lab, c) in enumerate([
            ('fit_r_pair', 'fit: pair correlation (reliability)', 'C0'),
            ('cwfs_r_pair', 'CWFS: pair correlation (reliability)', 'C3'),
            ('r_max', 'largest fit-CWFS r the two reliabilities allow', '0.6'),
            ('r_fit_cwfs', 'fit-CWFS Pearson r, same visits', 'k')]):
        axes[1].bar(x + (k - 1.5) * w, t[col], w, label=lab, color=c)
    axes[1].axhline(0, color='k', lw=0.5)
    axes[1].set_ylabel('Pearson r (dimensionless)')
    axes[1].legend(fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(t.label)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def split_page(pdf, t, labels, title):
    """Theil-Sen slope and Pearson r of fit against CWFS in each donut-blur bin."""
    n = len(labels)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(11, 2.7 * nrow + 0.6), squeeze=False,
                             sharex=True, sharey=True)
    xb = np.arange(len(BLUR_LABELS))
    for ax, lab in zip(axes.ravel(), labels):
        g = t[t.label == lab].set_index('blur_bin').reindex(BLUR_LABELS)
        ax.plot(xb, g.slope, 'o-', color='C0', label='Theil-Sen slope')
        ax.plot(xb, g.pearson, 's-', color='C3', label='Pearson r')
        ax.axhline(0, color='k', lw=0.5); ax.axhline(1, color='k', lw=0.5, ls=':')
        ax.set_title(lab, fontsize=10)
        ax.set_xticks(xb); ax.set_xticklabels(BLUR_LABELS, fontsize=6, rotation=30)
    for ax in axes.ravel()[n:]:
        ax.axis('off')
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].set_ylim(-0.3, 1.4)
    fig.supxlabel('donut blur FWHM bin (arcsec)', fontsize=9)
    fig.supylabel('slope (fit per CWFS) and r (dimensionless)', fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--corners', required=True, help='fit_vs_cwfs corners.parquet')
    ap.add_argument('--sample', required=True, help='good_seeing_sample sample.parquet')
    ap.add_argument('--survey', required=True, help='survey visits.parquet')
    args = ap.parse_args()
    V = args.variant
    c = pd.read_parquet(args.corners)
    c = c[(c.set == 'science') & c.noll.isin(NOLL)]
    summ = optatmo_fits.summary_table(V).set_index('visit')
    blur = pd.read_parquet(args.survey).set_index('visit').donut_blur_fwhm
    sci = sorted(c.visit.unique())

    # ---- pairs ----------------------------------------------------------------------
    s = pd.read_parquet(args.sample)
    s = s[(s.pair >= 0) & s.visit.isin(sci)].sort_values('visit')
    pairs = [tuple(g.visit) for _, g in s.groupby(['day_obs', 'pair']) if len(g) == 2]
    va, vb = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])

    wide = c.pivot_table(index='visit', columns=['noll', 'corner'], values=['psf', 'cwfs'])
    zrows, zcols = [], []
    for j in NOLL:
        fa, fb = wide['psf'][j].loc[va].to_numpy().ravel(), wide['psf'][j].loc[vb].to_numpy().ravel()
        ca, cb = wide['cwfs'][j].loc[va].to_numpy().ravel(), wide['cwfs'][j].loc[vb].to_numpy().ravel()
        f, w = pair_stats(fa, fb), pair_stats(ca, cb)
        r = theil(np.r_[ca, cb], np.r_[fa, fb])
        dd = theil(ca - cb, fa - fb)
        zrows.append(dict(label=f'Z{j}', n_pairs=f['n_pairs'],
                          **{f'fit_{k}': v for k, v in f.items() if k != 'n_pairs'},
                          **{f'cwfs_{k}': v for k, v in w.items() if k != 'n_pairs'},
                          r_max=float(np.sqrt(max(f['r_pair'], 0) * max(w['r_pair'], 0))),
                          r_fit_cwfs=r['pearson'], r_diff=dd['pearson']))
        zcols.append((fa, fb, ca, cb))
    zt = pd.DataFrame(zrows)

    vrows, vcols = [], []
    for i in range(1, NV + 1):
        fa, fb = summ[f'full_v{i}'].loc[va].to_numpy(), summ[f'full_v{i}'].loc[vb].to_numpy()
        ca, cb = summ[f'v{i}_init'].loc[va].to_numpy(), summ[f'v{i}_init'].loc[vb].to_numpy()
        f, w = pair_stats(fa, fb), pair_stats(ca, cb)
        r = theil(np.r_[ca, cb], np.r_[fa, fb])
        dd = theil(ca - cb, fa - fb)
        vrows.append(dict(label=f'v{i}', n_pairs=f['n_pairs'],
                          **{f'fit_{k}': v for k, v in f.items() if k != 'n_pairs'},
                          **{f'cwfs_{k}': v for k, v in w.items() if k != 'n_pairs'},
                          r_max=float(np.sqrt(max(f['r_pair'], 0) * max(w['r_pair'], 0))),
                          r_fit_cwfs=r['pearson'], r_diff=dd['pearson']))
        vcols.append((fa, fb, ca, cb))
    vt = pd.DataFrame(vrows)
    atm = pd.DataFrame([dict(label=lab, **pair_stats(summ[col].loc[va], summ[col].loc[vb]))
                        for col, lab in [('full_fwhm', 'atmosphere FWHM (arcsec)'),
                                         ('full_g1', 'atmosphere g1 (dimensionless)'),
                                         ('full_g2', 'atmosphere g2 (dimensionless)')]])

    # ---- donut blur split -----------------------------------------------------------
    c = c.assign(blur=c.visit.map(blur))
    c['blur_bin'] = pd.cut(c.blur, BLUR_EDGES, labels=BLUR_LABELS, right=False)
    srows = []
    for (b, j), g in c.groupby(['blur_bin', 'noll'], observed=True):
        srows.append(dict(kind='corner Zernike', label=f'Z{j}', blur_bin=b,
                          n_visits=g.visit.nunique(), **theil(g.cwfs, g.psf)))
    vb_bin = pd.cut(blur.reindex(sci), BLUR_EDGES, labels=BLUR_LABELS, right=False)
    for b in BLUR_LABELS:
        vs = vb_bin.index[vb_bin == b]
        for i in range(1, NV + 1):
            srows.append(dict(kind='v-mode', label=f'v{i}', blur_bin=b, n_visits=len(vs),
                              **theil(summ[f'v{i}_init'].reindex(vs),
                                      summ[f'full_v{i}'].reindex(vs))))
    sp = pd.DataFrame(srows)
    sp = sp[['kind', 'label', 'blur_bin', 'n_visits', 'n', 'slope', 'pearson', 'spearman',
             'nmad_resid']]
    nbin = sp[sp.kind == 'v-mode'].groupby('blur_bin', observed=True).n_visits.first()

    run = study_run('optatmo/science_fit', 'pairs_seeing_' + V.split('-')[0] + '_'
                    + V.split('-')[1].removeprefix('se'))
    zt.to_csv(run.path / 'pair_corner_zernikes.csv', index=False)
    vt.to_csv(run.path / 'pair_vmodes.csv', index=False)
    atm.to_csv(run.path / 'pair_atmosphere.csv', index=False)
    sp.to_csv(run.path / 'blur_split.csv', index=False)

    fmt = lambda t: t.to_string(index=False, float_format=lambda x: f'{x:.3f}')  # noqa: E731
    with PdfPages(run.path / 'pairs_and_seeing.pdf') as pdf:
        text_page(pdf, f'Adjacent pairs and donut-blur split: {V}, science visits', [
            f'{len(sci)} science visits (count); {len(pairs)} adjacent pairs (count) with both '
            'visits fitted.',
            '',
            'Pairs. Two consecutive visits share the optics but not the atmosphere.',
            '  scatter = nmad(q_a - q_b) / sqrt(2): per-visit scatter of one measurement.',
            '  spread  = nmad(q) over all pair visits.',
            '  r_pair  = Pearson r(q_a, q_b): repeatable fraction of the variance.',
            '  r_max   = sqrt(r_pair_fit * r_pair_cwfs): the largest fit-CWFS correlation',
            '            the two reliabilities allow if both measured the same quantity.',
            '  r_fit_cwfs = fit-CWFS Pearson r on the same visits.',
            '  r_diff  = Pearson r of the fit pair difference against the CWFS pair difference.',
            'Every fit starts from the CWFS wavefront of its own visit, so the fit r_pair is',
            'not independent of the CWFS r_pair.',
            '',
            'Corner Zernike deviations from the MIW (um); 4 corners per visit:',
            fmt(zt[['label', 'n_pairs', 'fit_spread', 'fit_scatter', 'fit_r_pair',
                    'cwfs_spread', 'cwfs_scatter', 'cwfs_r_pair', 'r_max', 'r_fit_cwfs',
                    'r_diff']]),
        ])
        text_page(pdf, 'Pairs: v-modes and atmosphere', [
            'v-mode amplitudes (StateEstimator units); CWFS = the start of the fit:',
            fmt(vt[['label', 'n_pairs', 'fit_spread', 'fit_scatter', 'fit_r_pair',
                    'cwfs_spread', 'cwfs_scatter', 'cwfs_r_pair', 'r_max', 'r_fit_cwfs',
                    'r_diff']]),
            '',
            'Fitted atmosphere:',
            fmt(atm),
        ])
        pair_bar_page(pdf, zt, 'Corner Zernike deviation: spread, per-visit scatter from '
                      'adjacent pairs, and correlations (fit and CWFS)', 'um')
        pair_scatter_page(pdf, zcols[:4], [f'Z{j}' for j in NOLL[:4]],
                          'Corner Zernike deviation, first against second visit of each '
                          'adjacent pair', 'um')
        pair_scatter_page(pdf, zcols[4:], [f'Z{j}' for j in NOLL[4:]],
                          'Corner Zernike deviation, first against second visit of each '
                          'adjacent pair', 'um')
        pair_bar_page(pdf, vt, 'v-mode amplitude: spread, per-visit scatter from adjacent '
                      'pairs, and correlations (fit and CWFS start)', 'StateEstimator units')
        for k in range(0, NV, 4):
            pair_scatter_page(pdf, vcols[k:k + 4], [f'v{i}' for i in range(k + 1, k + 5)],
                              'v-mode amplitude, first against second visit of each '
                              'adjacent pair', 'StateEstimator units')
        text_page(pdf, 'Fit against CWFS, split by donut blur FWHM', [
            'Science visits in bins of donut blur FWHM (arcsec); visits (count) per bin:',
            '  ' + ',  '.join(f'{b}: {int(nbin.get(b, 0))}' for b in BLUR_LABELS),
            'Theil-Sen slope (dimensionless, fit per CWFS), Pearson r, Spearman rho.',
            '',
            fmt(sp[sp.kind == 'corner Zernike'].drop(columns='kind')),
        ])
        split_page(pdf, sp[sp.kind == 'corner Zernike'], [f'Z{j}' for j in NOLL],
                   'Corner Zernike deviation, fit against CWFS: Theil-Sen slope and '
                   'Pearson r by donut blur FWHM')
        split_page(pdf, sp[sp.kind == 'v-mode'], [f'v{i}' for i in range(1, NV + 1)],
                   'v-mode amplitude, fit against CWFS start: Theil-Sen slope and '
                   'Pearson r by donut blur FWHM')
    pd.set_option('display.width', 250)
    print(fmt(zt)); print(fmt(vt)); print(fmt(atm))
    print(fmt(sp[sp.label.isin(['Z4', 'Z5', 'Z6', 'Z7', 'Z8', 'Z11', 'v1', 'v6', 'v7'])]))
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
