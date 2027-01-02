"""Correlate the PSF-moment fit targets with the telemetry predictors of an ``assemble``
run, and write ``fit_telemetry.pdf`` and the tables to a ``correlate`` study run.

Each column is winsorized at its 0.5 and 99.5 percentiles within a visit set (science,
FAM in-focus, pooled). Four analyses per set:

- ``all``: every visit;
- ``all, elevation removed``: every column minus its least-squares fit to
  ``[1, sin(el), cos(el)]``, the gravity dependence;
- ``between nights``: night medians (nights with at least 3 visits), elevation removed;
- ``within nights``: each visit minus its night median, elevation removed.

Statistics per target and predictor: Pearson r, Spearman rho, n. The visits of a night
are not independent, so the error on rho comes from resampling whole nights
(``--n-boot`` night-block bootstrap); p is two-sided from rho / SE, and q is the
Benjamini-Hochberg false-discovery rate over all pairs of one set and analysis. The
strongest pairs get a Theil-Sen line, and each target with a q < 0.05 predictor gets a
Huber fit (statsmodels RLM, HuberT) on up to four standardized predictors.

    python optatmo/fit_telemetry/code/correlate.py \\
        --assemble optatmo/fit_telemetry/output/20270101_assemble
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

from rubinwork.common import study_run  # noqa: E402

SETS = ['science', 'FAM in-focus', 'pooled']
ANALYSES = ['all', 'all, elevation removed', 'between nights', 'within nights']
Q_CUT = 0.05


# --- statistics ----------------------------------------------------------------------

def winsorize(a, lo=0.5, hi=99.5):
    a = a.copy()
    for c in a.columns:
        v = a[c].to_numpy(float)
        m = np.isfinite(v)
        if m.sum() > 10:
            p0, p1 = np.percentile(v[m], [lo, hi])
            a[c] = np.clip(v, p0, p1)
    return a


def remove_elevation(a, el):
    """Each column minus its least-squares fit to [1, sin(el), cos(el)]."""
    e = np.deg2rad(np.asarray(el, float))
    G = np.c_[np.ones_like(e), np.sin(e), np.cos(e)]
    out = a.copy()
    for c in a.columns:
        y = a[c].to_numpy(float)
        m = np.isfinite(y) & np.isfinite(e)
        if m.sum() > 10:
            beta = np.linalg.lstsq(G[m], y[m], rcond=None)[0]
            out[c] = y - G @ beta
    return out


def ranks(a):
    return a.rank(axis=0, na_option='keep')


def corr_w(X, Y, w=None):
    """Pairwise-complete weighted Pearson r of every column of X with every column of Y."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    w = np.ones(len(X)) if w is None else np.asarray(w, float)
    mx, my = np.isfinite(X), np.isfinite(Y)
    X0, Y0 = np.where(mx, X, 0.0), np.where(my, Y, 0.0)
    wx, wX = w[:, None] * mx, w[:, None] * X0
    n = wx.T @ my
    sx, sy = wX.T @ my, wx.T @ Y0
    sxx, syy, sxy = (wX * X0).T @ my, wx.T @ (Y0 * Y0), wX.T @ Y0
    with np.errstate(invalid='ignore', divide='ignore'):
        cov = sxy / n - sx * sy / n ** 2
        vx, vy = sxx / n - (sx / n) ** 2, syy / n - (sy / n) ** 2
        r = cov / np.sqrt(vx * vy)
    return r, (mx.T.astype(float) @ my)


def bh(p):
    p = np.asarray(p, float)
    q = np.full_like(p, np.nan)
    m = np.isfinite(p)
    ps = p[m]
    o = np.argsort(ps)
    adj = ps[o] * len(ps) / np.arange(1, len(ps) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    qq = np.empty_like(ps)
    qq[o] = np.minimum(adj, 1)
    q[m] = qq
    return q


def theil(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return np.nan, np.nan
    b, a = stats.theilslopes(y[m], x[m])[:2]
    return float(b), float(a)


# --- analysis ------------------------------------------------------------------------

def frames(d, tg, pr, analysis):
    """Target and predictor frames and the night of each row, for one analysis."""
    cols = tg + pr
    a = d[cols]
    if analysis == 'all':
        return a[tg], a[pr], d.day_obs.to_numpy()
    if analysis == 'all, elevation removed':
        a = remove_elevation(a, d.elevation)
        a['elevation'] = d.elevation.to_numpy()
        return a[tg], a[pr], d.day_obs.to_numpy()
    if analysis == 'between nights':
        g = d.groupby('day_obs')
        keep = g.size()[g.size() >= 3].index
        med = g[cols].median().loc[keep]
        el = med.elevation.copy()
        med = remove_elevation(med, el)
        med['elevation'] = el.to_numpy()
        return med[tg], med[pr], med.index.to_numpy()
    med = d.groupby('day_obs')[cols].transform('median')
    a = remove_elevation(a - med, d.elevation - med.elevation)
    a['elevation'] = (d.elevation - med.elevation).to_numpy()
    return a[tg], a[pr], d.day_obs.to_numpy()


def correlate(T, P, nights, n_boot, rng):
    r, n = corr_w(P, T)
    rho, _ = corr_w(ranks(P), ranks(T))
    un, inv = np.unique(nights, return_inverse=True)
    RP, RT = ranks(P).to_numpy(), ranks(T).to_numpy()
    boots = np.empty((n_boot,) + rho.shape)
    for b in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(un), len(un)), minlength=len(un))
        boots[b] = corr_w(RP, RT, cnt[inv])[0]
    se = np.nanstd(boots, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        p = 2 * stats.norm.sf(np.abs(rho / se))
    out = pd.DataFrame({
        'predictor': np.repeat(P.columns, T.shape[1]),
        'target': np.tile(T.columns, P.shape[1]),
        'pearson': r.ravel(), 'spearman': rho.ravel(), 'spearman_se': se.ravel(),
        'p': p.ravel(), 'n': n.ravel().astype(int)})
    out['q'] = bh(out.p)
    out['n_nights'] = len(un)
    return out


def huber_fits(T, P, nights, res, n_boot, rng, max_pred=4):
    """Huber fit of each target with a q < 0.05 predictor on its strongest predictors."""
    rows = []
    corrP = P.corr(method='spearman').abs()
    for t in T.columns:
        s = res[(res.target == t) & (res.q < Q_CUT)].reindex(
            res[(res.target == t) & (res.q < Q_CUT)].spearman.abs().sort_values(
                ascending=False).index)
        chosen = []
        for pname in s.predictor:
            if all(corrP.loc[pname, c] < 0.8 for c in chosen):
                chosen.append(pname)
            if len(chosen) == max_pred:
                break
        if not chosen:
            continue
        df = pd.concat([T[[t]], P[chosen]], axis=1).dropna()
        if len(df) < 50:
            continue
        sd = df[chosen].std()
        X = sm.add_constant((df[chosen] - df[chosen].mean()) / sd)
        fit = sm.RLM(df[t], X, M=sm.robust.norms.HuberT()).fit()
        night_of = pd.Series(nights, index=T.index).loc[df.index].to_numpy()
        un2, inv2 = np.unique(night_of, return_inverse=True)
        bc = []
        for _ in range(n_boot):
            pick = rng.integers(0, len(un2), len(un2))
            idx = np.concatenate([np.flatnonzero(inv2 == k) for k in pick])
            try:
                bc.append(sm.RLM(df[t].iloc[idx].to_numpy(), X.iloc[idx].to_numpy(),
                                 M=sm.robust.norms.HuberT()).fit().params[1:])
            except Exception:
                pass
        se = np.std(bc, axis=0) if bc else np.full(len(chosen), np.nan)
        resid = df[t] - fit.fittedvalues
        for k, c in enumerate(chosen):
            rows.append(dict(target=t, predictor=c, coef_per_sd=fit.params[c],
                             coef_se_nightboot=se[k], predictor_sd=sd[c],
                             z=fit.params[c] / se[k] if se[k] > 0 else np.nan,
                             n=len(df), n_nights=len(un2),
                             target_nmad=float(stats.median_abs_deviation(
                                 df[t], scale='normal')),
                             resid_nmad=float(stats.median_abs_deviation(
                                 resid, scale='normal'))))
    return pd.DataFrame(rows)


# --- pages ---------------------------------------------------------------------------

def text_page(pdf, title, lines, size=9):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.94, title, fontsize=14, weight='bold')
    fig.text(0.05, 0.89, '\n'.join(lines), fontsize=size, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)


def heat_page(pdf, res, tg, pr, groups, title):
    R = res.pivot(index='target', columns='predictor', values='spearman').loc[tg, pr]
    Q = res.pivot(index='target', columns='predictor', values='q').loc[tg, pr]
    fig, ax = plt.subplots(figsize=(11, 8.5))
    im = ax.imshow(R.to_numpy(), cmap='RdBu_r', vmin=-0.6, vmax=0.6, aspect='auto')
    yy, xx = np.nonzero(Q.to_numpy() < Q_CUT)
    ax.plot(xx, yy, 'k.', ms=2.5)
    ax.set_xticks(range(len(pr))); ax.set_xticklabels(pr, rotation=90, fontsize=5)
    ax.set_yticks(range(len(tg))); ax.set_yticklabels(tg, fontsize=5)
    edges = [i for i in range(1, len(pr)) if groups[pr[i]] != groups[pr[i - 1]]]
    for e in edges:
        ax.axvline(e - 0.5, color='k', lw=0.6)
    for e in [12, 24, 36]:
        ax.axhline(e - 0.5, color='k', lw=0.6)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=6)
    cb.set_label('Spearman rho (dimensionless)', fontsize=7)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def scatter_pages(pdf, pairs, T, P, units, title):
    for k in range(0, len(pairs), 8):
        fig, axes = plt.subplots(2, 4, figsize=(11, 6.5))
        for ax, (_, row) in zip(axes.ravel(), pairs.iloc[k:k + 8].iterrows()):
            x, y = P[row.predictor].to_numpy(float), T[row.target].to_numpy(float)
            m = np.isfinite(x) & np.isfinite(y)
            xl = np.percentile(x[m], [0.5, 99.5]); yl = np.percentile(y[m], [0.5, 99.5])
            ax.hist2d(x[m], y[m], bins=40, range=[xl, yl], cmap='Greys', cmin=1)
            b, a = theil(x, y)
            xs = np.linspace(*xl, 2)
            ax.plot(xs, a + b * xs, 'C3', lw=1)
            ax.set_xlabel(f'{row.predictor} ({units[row.predictor]})', fontsize=7)
            ax.set_ylabel(f'{row.target} ({units[row.target]})', fontsize=7)
            ax.set_title(f'rho {row.spearman:+.2f} +- {row.spearman_se:.2f}, '
                         f'r {row.pearson:+.2f}\nslope {b:.3g}, n {row.n}', fontsize=7)
            ax.tick_params(labelsize=6)
        for ax in axes.ravel()[len(pairs.iloc[k:k + 8]):]:
            ax.axis('off')
        fig.suptitle(title, fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--assemble', required=True, help='assemble run directory')
    ap.add_argument('--n-boot', type=int, default=500)
    ap.add_argument('--n-boot-huber', type=int, default=200)
    args = ap.parse_args()
    rng = np.random.default_rng(1)
    A = Path(args.assemble)
    d0 = pd.read_parquet(A / 'visits.parquet')
    cols = pd.read_csv(A / 'columns.csv')
    tg = [f'{k}_v{i}' for k in ['fit', 'dfit', 'cwfs'] for i in range(1, 13)] + \
        ['atm_fwhm', 'atm_g1', 'atm_g2']
    pcols = cols[cols.group != 'target']
    pr = pcols.name.tolist()
    groups = dict(zip(pcols.name, pcols.group))
    units = dict(zip(cols.name, cols.units))
    run = study_run('optatmo/fit_telemetry', 'correlate')

    allres, huber = [], []
    data = {}
    for s in SETS:
        d = d0 if s == 'pooled' else d0[d0.set == s]
        d = pd.concat([d[['visit', 'day_obs', 'set']],
                       winsorize(d[tg + pr])], axis=1).reset_index(drop=True)
        for an in ANALYSES:
            T, P, nights = frames(d, tg, pr, an)
            res = correlate(T, P, nights, args.n_boot, rng)
            res['set'], res['analysis'] = s, an
            allres.append(res)
            data[s, an] = (T, P)
            if an != 'all':
                h = huber_fits(T, P, nights, res, args.n_boot_huber, rng)
                if len(h):
                    h['set'], h['analysis'] = s, an
                    huber.append(h)
            print(f'{s} / {an}: {len(T)} rows, {res.n_nights.iloc[0]} nights, '
                  f'{(res.q < Q_CUT).sum()} pairs with q < {Q_CUT}', flush=True)
    res = pd.concat(allres, ignore_index=True)
    huber = pd.concat(huber, ignore_index=True) if huber else pd.DataFrame()
    res.to_csv(run.path / 'correlations.csv', index=False)
    huber.to_csv(run.path / 'huber_fits.csv', index=False)

    nsig = (res[res.q < Q_CUT].groupby(['set', 'analysis']).size()
            .unstack().reindex(index=SETS, columns=ANALYSES).fillna(0).astype(int))
    best = (res[res.q < Q_CUT].assign(a=lambda x: x.spearman.abs())
            .sort_values('a', ascending=False))

    def tops(s, an, k=16, prefix=None):
        b = best[(best.set == s) & (best.analysis == an)]
        if prefix:
            b = b[b.target.str.startswith(prefix)]
        return b.head(k)

    fmt = lambda t: t.to_string(index=False, float_format=lambda x: f'{x:.3f}')  # noqa: E731
    show = ['target', 'predictor', 'spearman', 'spearman_se', 'pearson', 'q', 'n']
    with PdfPages(run.path / 'fit_telemetry.pdf') as pdf:
        text_page(pdf, 'PSF-moment fit against telemetry: summary', [
            f'optatmo_fits d14s-se22_12-ftf; {len(d0)} visits (count): '
            f'{(d0.set == "science").sum()} science, {(d0.set == "FAM in-focus").sum()} FAM '
            f'in-focus, {d0.day_obs.nunique()} nights.',
            'Targets (StateEstimator units, OCS): fit_v<i> fitted v-mode, cwfs_v<i> CWFS '
            'start, dfit_v<i> fit minus CWFS;',
            'atm_fwhm (arcsec), atm_g1, atm_g2 (OCS, dimensionless). '
            f'{len(tg)} targets x {len(pr)} predictors.',
            'Columns winsorized at 0.5 / 99.5 %. Elevation removed = minus the least-squares '
            'fit to [1, sin el, cos el].',
            'Spearman rho error from a night-block bootstrap; q = Benjamini-Hochberg false '
            f'discovery rate; significant = q < {Q_CUT}.',
            '',
            f'Pairs (count) with q < {Q_CUT}, of {len(tg) * len(pr)} per set and analysis:',
            nsig.to_string(),
            '',
            'Strongest pairs, pooled, all visits with elevation removed:',
            fmt(tops('pooled', 'all, elevation removed', 14)[show]),
        ], size=7.5)
        text_page(pdf, 'Strongest pairs by target kind, pooled, elevation removed', [
            'fit minus CWFS (dfit):',
            fmt(tops('pooled', 'all, elevation removed', 10, 'dfit')[show]),
            '', 'fitted v-modes (fit):',
            fmt(tops('pooled', 'all, elevation removed', 10, 'fit')[show]),
            '', 'atmosphere:',
            fmt(tops('pooled', 'all, elevation removed', 8, 'atm')[show]),
        ], size=7.5)
        text_page(pdf, 'Strongest pairs between nights and within nights, pooled', [
            'between nights (night medians, elevation removed):',
            fmt(tops('pooled', 'between nights', 12)[show]),
            '', 'within nights (minus night median, elevation removed):',
            fmt(tops('pooled', 'within nights', 12)[show]),
        ], size=7.5)
        text_page(pdf, 'Correlation maps', [
            'One page per visit set and analysis: Spearman rho of each target (rows) with each '
            'predictor (columns).',
            'Rows in four blocks: fit_v1-12, dfit_v1-12, cwfs_v1-12, atmosphere. Columns '
            'grouped: ' + ', '.join(dict.fromkeys(groups.values())) + '.',
            f'A black dot marks q < {Q_CUT}. Colour range -0.6 to +0.6.',
        ])
        for s in SETS:
            for an in ANALYSES:
                r = res[(res.set == s) & (res.analysis == an)]
                heat_page(pdf, r, tg, pr, groups,
                          f'Spearman rho of fit targets against telemetry: {s}, {an} '
                          f'({r.n_nights.iloc[0]} nights)')
        text_page(pdf, 'Strongest pairs: heat-map scatter plots', [
            'Pooled visits. Theil-Sen line in red. Three groups: all visits with elevation '
            'removed (16 pairs),',
            'between nights (8), within nights (8). Axes are the analysed quantities, so with '
            'elevation removed they are residuals.',
        ])
        for an, k in [('all, elevation removed', 16), ('between nights', 8),
                      ('within nights', 8)]:
            T, P = data['pooled', an]
            scatter_pages(pdf, tops('pooled', an, k), T, P, units,
                          f'Fit targets against telemetry, pooled, {an}')
        if len(huber):
            hs = huber[(huber.set == 'pooled') & (huber.analysis == 'all, elevation removed')]
            hs = hs.assign(a=hs.z.abs()).sort_values(['target', 'a'], ascending=[True, False])
            text_page(pdf, 'Huber fits on up to four predictors, pooled, elevation removed', [
                'coef_per_sd: target change (target units) per one standard deviation of the '
                'predictor, others held fixed;',
                'SE from a night-block bootstrap; z = coef / SE. Predictors chosen by |rho| '
                'with q < 0.05, skipping any with |rho| > 0.8 to one already chosen.',
                '',
                fmt(hs[['target', 'predictor', 'coef_per_sd', 'coef_se_nightboot', 'z',
                        'target_nmad', 'resid_nmad', 'n']].head(60)),
            ], size=6.5)
    print(nsig.to_string())
    for an in ['all, elevation removed', 'between nights', 'within nights']:
        print(f'--- pooled, {an}')
        print(fmt(tops('pooled', an, 15)[show]))
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
