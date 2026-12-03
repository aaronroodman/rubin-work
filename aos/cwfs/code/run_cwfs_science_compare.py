#!/usr/bin/env python
"""Compare two cwfs_science variants on the science visits they share.

The compared quantity is the corner value: per visit and corner raft, the mean over the
intra (SW1) and extra (SW0) half-chips of the quality-selected per-CCD median Zernike,
``zk_OCS_median_z<j>``, in µm of wavefront, OCS. Both sides must be present. The
per-side medians are also summarised, because a model change can move the two sides in
opposite directions and leave the corner mean unchanged.

The family fit models each new-variant (sparse) term as a linear function of the
old-variant (dense) terms of the same azimuthal order and parity, for example
Z6_sparse = c0 + Z6_dense + c2 Z12_dense + c3 Z24_dense, with the own-term coefficient
fixed at 1, two ways (`METHODS`): a Huber fit (statsmodels ``RLM``, ``HuberT``) and the
other c chosen to minimise the residual nMAD directly. All on the deviation,
``zk - zk_intrinsic``, because the
sparse fit holds the terms it does not fit at the intrinsic, so what leaks into a fitted
term is the deviation of the unfitted ones. Fitted on the corner value by raft and over
all rafts, and on the per-CCD values by side.

Writes into a dated run directory of the aos/cwfs study:
``cwfs_science_compare.pdf`` (summary table, new against old per Noll, nightly medians
against date, donut counts and blur), ``cwfs_science_compare_stats.csv``, and
``cwfs_science_family_fit_<frame>.pdf`` / ``.csv``.

Usage::

    python aos/cwfs/code/run_cwfs_science_compare.py \\
        --new d14-sparse_rso1224 --old d13-blitz_rso1071
"""
import argparse

import matplotlib
import matplotlib.colors  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
import galsim  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products.cwfs_science import reader  # noqa: E402

RAFTS = ('R00', 'R04', 'R40', 'R44')
NEW_COLOR, OLD_COLOR = '#2a78d6', '#eb6834'
INK, MUTED = '#222222', '#888888'
YLIM_UM = 1.0
PCT_FAMILY = (0.5, 99.5)
HEATMAP_METHOD = 'own_slope_1_nmad'


def common_noll(new, old):
    nn = set(reader.variant_config(new)['noll'])
    return sorted(nn & set(reader.variant_config(old)['noll']))


def load_ccd(variant, build, noll, deviation_noll=(), frame='OCS'):
    """Per-CCD rows; ``dev_z<j>`` = zk - zk_intrinsic (µm, in `frame`) for `deviation_noll`."""
    cols = (['visit', 'day_obs', 'detector', 'raft', 'defocal_offset_mm', 'n_quality',
             'blur_median', 'band']
            + [f'zk_OCS_median_z{j}' for j in noll]
            + [f'zk_{frame}_median_z{j}' for j in deviation_noll if frame != 'OCS' or j not in noll]
            + [f'zk_intrinsic_{frame}_median_z{j}' for j in deviation_noll])
    df = reader.load_table('ccd_visits', variant, build=build)
    df = df[cols].copy()
    df['side'] = np.where(df.defocal_offset_mm > 0, 'extra', 'intra')
    for j in deviation_noll:
        df[f'dev_z{j}'] = (df[f'zk_{frame}_median_z{j}']
                           - df[f'zk_intrinsic_{frame}_median_z{j}'])
    return df


def corner_values(ccd, noll, prefix='zk_OCS_median_z'):
    """Corner value per (visit, raft): mean of the two sides; NaN unless both exist."""
    zc = [f'{prefix}{j}' for j in noll]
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
            v = s.to_numpy()
            inside = np.abs(v) <= YLIM_UM
            ax.plot(t[inside], v[inside], 'o', ms=3, color=col, label=lab)
            # Engineering nights (hexapod excursions, sensitivity blocks) leave the range;
            # draw them at the edge so they still show.
            for sgn, mk in ((1, '^'), (-1, 'v')):
                out = sgn * v > YLIM_UM
                ax.plot(t[out], np.full(out.sum(), sgn * YLIM_UM), mk, ms=4, mfc='none',
                        color=col, clip_on=False)
        ax.set_ylim(-YLIM_UM, YLIM_UM)
        ax.set_ylabel(f'{raft} [um]', fontsize=9)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=8, loc='upper right')
    fig.suptitle(f'{title}\nZ{j}: nightly median over visits of the corner value, '
                 f'um of wavefront, OCS; triangles: beyond +-{YLIM_UM:g} um', fontsize=11)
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


def families(sparse_noll, dense_noll):
    """``{j: [dense terms of the same signed azimuthal order m]}``, from galsim's Noll map."""
    m = {j: galsim.zernike.noll_to_zern(j)[1] for j in set(sparse_noll) | set(dense_noll)}
    out = {}
    for j in sparse_noll:
        fam = [k for k in dense_noll if m[k] == m[j]]
        if j in fam:
            out[j] = fam
    return out


def huber(y, X):
    """Huber RLM with intercept; returns coefficients, standard errors, residuals."""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    res = sm.RLM(y[ok], sm.add_constant(X[ok], has_constant='add'),
                 M=sm.robust.norms.HuberT()).fit()
    return res.params, res.bse, res.resid, int(ok.sum())


METHODS = ('own_slope_1', 'own_slope_1_nmad')
"""Family-fit methods: ``own_slope_1`` Huber RLM
of (sparse - own dense term) on the other family terms, own coefficient fixed at 1;
``own_slope_1_nmad`` the same model with the other coefficients chosen to minimise the
nMAD of the residual directly (Nelder-Mead), so the scatter about the slope-1 line is what
is minimised. A free Huber fit of sparse on the whole family was dropped: the noisy dense
terms shrink its coefficients (regression dilution), leaving near-vertical point clouds. Huber is robust in y but not in X, so the large engineering-night values can
steer it; nMAD is not. A robust orthogonal (total least squares) fit was tried and
dropped: it diverges where a dense term has a small spread (Z8 on Z16, c = -489)."""


def nmad_slope_1(y, X, own):
    """Own coefficient 1; others minimise nMAD(y - X c); c0 the median residual."""
    from scipy.optimize import minimize
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    base = y - X[:, own]
    others = [i for i in range(X.shape[1]) if i != own]
    Xo = X[:, others]
    if not others:
        c = np.array([])
    else:
        best = None
        for start in (np.zeros(len(others)), np.ones(len(others))):
            res = minimize(lambda c: nmad(base - Xo @ c), start, method='Nelder-Mead',
                           options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000))
            if best is None or res.fun < best.fun:
                best = res
        c = best.x
    r = base - Xo @ c
    c0 = np.median(r)
    full = np.insert(np.r_[c0, c], own + 1, 1.0)
    return full, r - c0, int(ok.sum())


def fit_family(y, X, own, method):
    """One family fit; returns (coefficients incl. c0, errors, vertical residuals, n, extra)."""
    if method == 'own_slope_1':
        others = [i for i in range(X.shape[1]) if i != own]
        p, e, r, n = huber(y - X[:, own], X[:, others])
        full = np.insert(p, own + 1, 1.0)
        errs = np.insert(e, own + 1, 0.0)
        return full, errs, r, n, {}
    p, r, n = nmad_slope_1(y, X, own)
    return p, np.full(len(p), np.nan), r, n, {}


def family_fits(new_ccd, old_ccd, fams):
    """Each sparse term on its dense family, by scope and method."""
    jn = sorted(fams)
    jo = sorted({k for f in fams.values() for k in f})
    new_c = corner_values(new_ccd, jn, prefix='dev_z')
    old_c = corner_values(old_ccd, jo, prefix='dev_z')
    corner = new_c.add_suffix('_new').join(old_c.add_suffix('_old'), how='inner')
    key = ['visit', 'detector']
    ccd = new_ccd.set_index(key).add_suffix('_new').join(
        old_ccd.set_index(key).add_suffix('_old'), how='inner')
    scopes = [('corner', 'all', corner)]
    scopes += [('corner', r, corner.xs(r, level='raft', drop_level=False)) for r in RAFTS]
    scopes += [('ccd', side, ccd[ccd.side_new == side]) for side in ('intra', 'extra')]
    rows, points = [], {}
    for j in jn:
        fam = fams[j]
        own = fam.index(j)
        for kind, scope, df in scopes:
            y = df[f'dev_z{j}_new'].to_numpy()
            X = df[[f'dev_z{k}_old' for k in fam]].to_numpy()
            ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
            for method in METHODS:
                p, e, r, n, extra = fit_family(y, X, own, method)
                row = dict(noll=j, family=' '.join(f'Z{k}' for k in fam), kind=kind,
                           scope=scope, method=method, n=n, c0_um=p[0], c0_err_um=e[0],
                           nmad_resid_family_um=nmad(r),
                           nmad_diff_own_um=nmad((y - X[:, own])[ok]),
                           nmad_sparse_um=nmad(y[ok]), **extra)
                for i, k in enumerate(fam):
                    row[f'c_Z{k}'] = p[i + 1]
                    row[f'c_Z{k}_err'] = e[i + 1]
                rows.append(row)
                if kind == 'corner' and scope == 'all':
                    points[(method, j)] = (y[ok], p[0] + X[ok] @ p[1:],
                                           df.index.get_level_values('raft')[ok])
    return pd.DataFrame(rows), points


def coef_text(r, fam):
    def one(k):
        c, e = r[f'c_{k}'], r[f'c_{k}_err']
        return f'{c:+.3f}' if not np.isfinite(e) or e == 0 else f'{c:+.3f}({e:.3f})'
    return ' '.join(one(k) for k in fam.split())


def page_family_table(pdf, ft, method, scope_kind, scopes, title, subtitle):
    fig, ax = plt.subplots(figsize=(11, 8.5))
    ax.axis('off')
    hdr = ['sparse', 'dense family', 'scope', 'n', 'c0 [um]',
           'c per dense term (err), dimensionless', 'nMAD sparse-dense [um]',
           'nMAD family [um]']
    cells = []
    sel = (ft.method == method) & (ft.kind == scope_kind) & ft.scope.isin(scopes)
    for r in ft[sel].itertuples():
        d = r._asdict()
        cells.append([f'Z{r.noll}', r.family, r.scope, f'{r.n:,}', f'{r.c0_um:+.3f}',
                      coef_text(d, r.family), f'{r.nmad_diff_own_um:.4f}',
                      f'{r.nmad_resid_family_um:.4f}'])
    tab = ax.table(cellText=cells, colLabels=hdr, loc='upper center', cellLoc='center',
                   colWidths=[0.06, 0.11, 0.06, 0.08, 0.07, 0.38, 0.12, 0.12])
    tab.auto_set_font_size(False)
    tab.set_fontsize(7 if len(cells) > 20 else 8)
    tab.scale(1, 1.25)
    ax.set_title(f'{title}\nmethod {method}: {subtitle}', fontsize=10, color=INK)
    pdf.savefig(fig)
    plt.close(fig)


def page_family_heatmaps(pdf, points, ft, method, labels, title, frame):
    """One page per corner raft: sparse against the fitted dense combination, as heat maps.

    The fit is the one over all rafts. Per Zernike term the x and y ranges are the
    0.5-99.5 percentiles over all four rafts, so the pages share ranges; points outside
    are put in the edge bins.
    """
    js = sorted(j for m, j in points if m == method)
    lims = {}
    for j in js:
        y, yhat, _ = points[(method, j)]
        lims[j] = (np.percentile(yhat, PCT_FAMILY), np.percentile(y, PCT_FAMILY))
    ncol = 4
    nrow = int(np.ceil(len(js) / ncol))
    for rr in RAFTS:
        fig, axes = plt.subplots(nrow, ncol, figsize=(15, 3.6 * nrow))
        for ax, j in zip(axes.flat, js):
            y, yhat, raft = points[(method, j)]
            sel = raft == rr
            (xlo, xhi), (ylo, yhi) = lims[j]
            h = ax.hist2d(np.clip(yhat[sel], xlo, xhi), np.clip(y[sel], ylo, yhi), bins=80,
                          range=[[xlo, xhi], [ylo, yhi]], cmap='Blues', cmin=1,
                          norm=matplotlib.colors.LogNorm())
            fig.colorbar(h[3], ax=ax, pad=0.01).ax.tick_params(labelsize=6)
            lo, hi = max(xlo, ylo), min(xhi, yhi)
            ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1)
            pooled = ft[(ft.noll == j) & (ft.scope == 'all') & (ft.method == method)].iloc[0]
            own = ft[(ft.noll == j) & (ft.scope == rr) & (ft.method == method)].iloc[0]
            res = y[sel] - yhat[sel]
            ax.set_title(f'Z{j} on {pooled.family}; median resid {np.median(res):+.3f} um\n'
                         f'nMAD resid {nmad(res):.3f} um (fit on {rr} alone '
                         f'{own.nmad_resid_family_um:.3f})', fontsize=7)
            ax.set_xlabel(f'fit on {labels[1]} family [um]', fontsize=7)
            ax.set_ylabel(f'{labels[0]} Z{j} [um]', fontsize=7)
            ax.tick_params(labelsize=6)
        for ax in list(axes.flat)[len(js):]:
            ax.axis('off')
        fig.suptitle(f'{title}, method {method}, raft {rr}\n'
                     f'deviation (zk - intrinsic) of the corner value, um of wavefront, {frame}; '
                     'fit over all rafts; ranges 0.5-99.5% over all rafts, outside points in the '
                     'edge bins; colour is count per bin; grey line is equality', fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        pdf.savefig(fig)
        plt.close(fig)


def run_family(args, run, labels, title):
    sparse = reader.variant_config(args.new)['noll']
    dense = reader.variant_config(args.old)['noll']
    fams = families(sparse, dense)
    print('families:', {f'Z{j}': [f'Z{k}' for k in f] for j, f in fams.items()})
    jn = sorted(fams)
    jo = sorted({k for f in fams.values() for k in f})
    new_ccd = load_ccd(args.new, args.new_build, [], deviation_noll=jn, frame=args.frame)
    old_ccd = load_ccd(args.old, args.old_build, [], deviation_noll=jo, frame=args.frame)
    ft, points = family_fits(new_ccd, old_ccd, fams)
    ft.to_csv(run.path / f'cwfs_science_family_fit_{args.frame}.csv', index=False)
    a = ft[ft.scope == 'all']
    for method in METHODS:
        am = a[a.method == method]
        print(f'--- {method}')
        print(am[['noll', 'family', 'n', 'c0_um', 'nmad_diff_own_um',
                  'nmad_resid_family_um']].to_string(index=False, float_format='%.4f'))
        for r in am.itertuples():
            print(f'  Z{r.noll}: {coef_text(r._asdict(), r.family)}')
    ftitle = f'Family fit, {args.frame}: {args.new} (sparse) on {args.old} (dense)'
    note = ('deviation (zk - intrinsic) of the corner value, {}; c per dense term '
            'dimensionless (err; none for the nMAD fit); nMAD of residuals; sparse-dense = '
            'own term at slope 1, no fit')
    with PdfPages(run.path / f'cwfs_science_family_fit_{args.frame}.pdf') as pdf:
        for method in METHODS:
            page_family_table(pdf, ft, method, 'corner', ['all'], ftitle,
                              note.format(f'all rafts, {args.frame}'))
            page_family_table(pdf, ft, method, 'corner', list(RAFTS), ftitle,
                              note.format(f'by raft, {args.frame}'))
            page_family_table(pdf, ft, method, 'ccd', ['intra', 'extra'], ftitle,
                              note.format(f'per CCD by side, {args.frame}'))
            if method == HEATMAP_METHOD:
                page_family_heatmaps(pdf, points, ft, method, labels, ftitle, args.frame)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--new', required=True, help='cwfs_science variant, new')
    ap.add_argument('--old', required=True, help='cwfs_science variant, reference')
    ap.add_argument('--new-build', default='current')
    ap.add_argument('--old-build', default='current')
    ap.add_argument('--run-date', default=None,
                    help='YYYYMMDD of the run directory to write into; today by default')
    ap.add_argument('--frame', default='OCS', choices=['OCS', 'CCS'],
                    help='frame of the family fit')
    ap.add_argument('--family-only', action='store_true',
                    help='only the family fit, not the comparison pages')
    args = ap.parse_args()

    run = study_run('aos/cwfs', 'cwfs_science_compare', date=args.run_date)
    noll = common_noll(args.new, args.old)
    labels = (args.new, args.old)
    title = f'cwfs_science {args.new} against {args.old}'
    run_family(args, run, labels, title)
    if args.family_only:
        return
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
