"""PSF-moment fit against its CWFS start, and data against model, for one optatmo_fits variant.

For each fitted visit of ``--variant``, split into FAM in-focus (``--fam-list``) and
science visits:

- visits with stars on fewer than ``--min-detectors`` detectors (default 150 of 189) are
  dropped;
- corner Zernikes: the fitted wavefront at the CWFS corner positions against the CWFS
  total wavefront minus the fit's MIW, on the Noll terms the Danish fit solved for;
- v-modes: the full-stage amplitudes against the fit's CWFS start (the corner wavefront
  minus the MIW, least-squares projected on the 34 v-modes), in StateEstimator units;
- for ``--n-gallery`` visits per set (seed 0, or ``--gallery-visits``): one page each,
  data, model, model minus data and model against data, per fitted bin, for FWHM and the
  ellipticity, coma and trefoil whiskers.

Per term and mode: Theil-Sen line, Pearson r, Spearman rho, robust scatter about the
line; for corner terms with per-donut CWFS values, the gain corrected for CWFS noise. Writes
``fit_vs_cwfs.pdf``, ``corner_terms.csv``, ``vmode_stats.csv`` and ``gallery.txt``
to a ``fit_vs_cwfs_<short code>[_<scheme>]`` study run (``d14s``, ``d13_22_12``); the
scheme is added unless it is 50/34.

    python optatmo/science_fit/code/fit_vs_cwfs.py --variant d14s-se50_34-ftf \\
        --fam-list optatmo/science_fit/output/20261206_d14s_visit_lists/fam_infocus_visits.txt
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from compare_d14s_corners import corner_rows, decile_medians, pages, theil  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.optatmo.jax_optatmo import MOMENT_LABELS  # noqa: E402
from rubinwork.optatmo.miw import MIWCombined  # noqa: E402
from rubinwork.products import optatmo_fits, psf_star_moments  # noqa: E402
from rubinwork.products.optatmo_fits.builders.build import _miw  # noqa: E402
from rubinwork.products.optatmo_fits.builders.cwfs_start import CwfsStart  # noqa: E402

CWFS_LABEL = {'d14s': 'Danish 1.4 sparse CWFS minus d14s MIW',
              'd13': 'Danish 1.3 dense CWFS minus d13 dense21 MIW'}
FP_R = 1.75
SPAN_MIN_UM = 0.01      # corner response per unit v-mode amplitude below which a term is
#                         outside the basis span (50/34: at least 0.015 µm, on Z22)


def outside_span(basis, noll):
    """Noll terms the basis cannot produce at the corners: root sum over v-modes of the
    rms over four corner points (1.66 deg, OCS) of Z_j per unit amplitude."""
    from rubinwork.optatmo.vmode_fit import wavefront_at
    a = np.deg2rad([45, 135, 225, 315])
    cx, cy = 1.66 * np.cos(a), 1.66 * np.sin(a)
    n = len(basis['dofs'])
    w = np.array([wavefront_at(np.eye(n)[i], basis, cx, cy, jmax=28) for i in range(n)])
    resp = np.sqrt((w ** 2).mean(axis=1).sum(axis=0))
    return [j for j in noll if resp[j] < SPAN_MIN_UM]


def lims(*arrs, pct=(0.5, 99.5)):
    v = np.concatenate([np.asarray(a, float).ravel() for a in arrs])
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, pct)
    pad = 0.05 * (hi - lo + 1e-12)
    return lo - pad, hi + pad


def heat_page(pdf, X, Y, labels, ncol, title, xlab, ylab, size):
    n = len(labels)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=size)
    gs = 30 if len(X) > 400 else 18
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis('off')
            continue
        x, y = X[:, i], Y[:, i]
        lo, hi = lims(x, y)
        ax.hexbin(x, y, gridsize=gs, extent=(lo, hi, lo, hi), mincnt=1, cmap='viridis',
                  bins='log')
        ax.plot([lo, hi], [lo, hi], 'k:', lw=0.7)
        h = theil(x, y)
        if np.isfinite(h['slope']):
            ax.plot([lo, hi], h['intercept'] + h['slope'] * np.array([lo, hi]), 'r-', lw=0.8)
            decile_medians(ax, x, y)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
        ax.set_title(f'{labels[i]}\nslope {h["slope"]:.2f}, r {h["pearson"]:.2f}, '
                     f'rho {h["spearman"]:.2f}', fontsize=6)
        ax.tick_params(labelsize=4)
    fig.supxlabel(xlab, fontsize=9)
    fig.supylabel(ylab, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def stats_rows(X, Y, labels, kind, vset):
    return [dict(set=vset, kind=kind, index=i + 1, label=lab,
                 nmad_diff=float(nmad((Y[:, i] - X[:, i])[np.isfinite(Y[:, i] - X[:, i])])),
                 nmad_cwfs=float(nmad(X[:, i][np.isfinite(X[:, i])])),
                 nmad_fit=float(nmad(Y[:, i][np.isfinite(Y[:, i])])),
                 **theil(X[:, i], Y[:, i])) for i, lab in enumerate(labels)]


def stats_page(pdf, st, kind, title):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, key, lab in zip(axes, ['slope', 'pearson', 'spearman'],
                            ['Theil-Sen slope (dimensionless, fit per CWFS)',
                             'Pearson r (dimensionless)', 'Spearman rho (dimensionless)']):
        for k, (s, g) in enumerate(st[st.kind == kind].groupby('set')):
            ax.plot(g['index'] + (k - 0.5) * 0.25, g[key], 'os'[k], ms=4, label=s)
        ax.axhline(0, color='k', lw=0.5)
        ax.axhline(1 if key == 'slope' else 0, color='k', lw=0.5, ls=':')
        ax.set_ylabel(lab, fontsize=8)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel(f'{kind} index')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


# --- gallery -------------------------------------------------------------------------

def _fwhm(m):
    return np.sqrt(np.clip(m[:, MOMENT_LABELS.index('e0')], 0, None) * np.log(256.0))


def _comp(m, a, b, spin):
    ia, ib = MOMENT_LABELS.index(a), MOMENT_LABELS.index(b)
    if spin == 2:
        e0 = m[:, MOMENT_LABELS.index('e0')]
        return m[:, ia] / e0, m[:, ib] / e0
    return m[:, ia], m[:, ib]


def _frame(ax, title):
    ax.add_patch(plt.Circle((0, 0), FP_R, fill=False, ls='--', color='0.5', lw=0.6))
    ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.9, 1.9); ax.set_aspect('equal')
    ax.set_title(title, fontsize=7)
    ax.tick_params(labelsize=5)


def _whisk(ax, x, y, c1, c2, spin, scale, title, color):
    """Whiskers at atan2(c2, c1) / spin; spin 1 and 3 drawn as arrows, as their sign
    is not 180-degree symmetric."""
    ang = np.arctan2(c2, c1) / spin
    amp = np.hypot(c1, c2)
    head = dict(headlength=0, headaxislength=0, headwidth=0) if spin == 2 else \
        dict(headlength=4, headaxislength=3.5, headwidth=3)
    ax.quiver(x, y, amp * np.cos(ang), amp * np.sin(ang), angles='xy', scale_units='xy',
              scale=scale, pivot='mid', width=0.004, color=color, **head)
    _frame(ax, title)


def _scatter(ax, d, m, xlab, colors=('C0',), labels=(None,)):
    lo, hi = lims(*d, *m, pct=(1, 99))
    for dd, mm, c, lab in zip(d, m, colors, labels):
        ax.scatter(dd, mm, s=3, alpha=0.5, color=c, edgecolors='none', label=lab)
    ax.plot([lo, hi], [lo, hi], 'k:', lw=0.7)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xlabel(f'data {xlab}', fontsize=6); ax.set_ylabel('model', fontsize=6)
    ax.tick_params(labelsize=5)
    if labels[0]:
        ax.legend(fontsize=5, markerscale=3, loc='upper left')


WHISKERS = [('e1', 'e2', 2, 'ellipticity (e1, e2 over e0)', 'dimensionless'),
            ('M21', 'M12', 1, 'coma (M21, M12)', 'arcsec^3'),
            ('M30', 'M03', 3, 'trefoil (M30, M03)', 'arcsec^3')]


def gallery_page(pdf, v, vset, variant):
    f = optatmo_fits.load_fit(v, variant)
    x, y = f['thx'], f['thy']
    d, m = f['data_mom'], f['model_mom'][-1]
    fwhm_atm = float(f['atm'][-1][list(f['atm_names']).index('fwhm')])
    nb = len(x)
    chi2 = float(f['chi2'][-1])
    dof = nb * len(f['fit_moments']) - len(f['A'][-1]) - len(f['atm_names'])
    fig, axes = plt.subplots(4, 4, figsize=(11, 11.5), layout='constrained')
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.01, hspace=0.01)
    # FWHM row
    fd, fm = _fwhm(d), _fwhm(m)
    lo, hi = lims(fd, fm, pct=(1, 99))
    r = fm - fd
    rl = np.percentile(np.abs(r[np.isfinite(r)]), 99)
    kw = dict(s=9, marker='s', edgecolors='none')
    sc = axes[0, 0].scatter(x, y, c=fd, cmap='viridis', vmin=lo, vmax=hi, **kw)
    _frame(axes[0, 0], 'data FWHM')
    axes[0, 1].scatter(x, y, c=fm, cmap='viridis', vmin=lo, vmax=hi, **kw)
    _frame(axes[0, 1], 'model FWHM')
    sr = axes[0, 2].scatter(x, y, c=r, cmap='RdBu_r', vmin=-rl, vmax=rl, **kw)
    _frame(axes[0, 2], f'model - data, rms {np.sqrt(np.nanmean(r ** 2)):.3g} arcsec')
    for m_, a_ in ((sc, axes[0, 1]), (sr, axes[0, 2])):
        cb = fig.colorbar(m_, ax=a_, shrink=0.75, fraction=0.04, pad=0.01)
        cb.ax.tick_params(labelsize=5)
    _scatter(axes[0, 3], [fd], [fm], 'FWHM (arcsec)')
    for row, (a, b, spin, lab, unit) in enumerate(WHISKERS, start=1):
        dc, mc = _comp(d, a, b, spin), _comp(m, a, b, spin)
        ref = np.nanpercentile(np.hypot(*dc), 95)
        scale = ref / 0.25                  # 95th-percentile data whisker drawn 0.25 deg
        _whisk(axes[row, 0], x, y, *dc, spin, scale,
               f'data {lab}\n95th pct {ref:.3g} {unit} = 0.25 deg', 'k')
        _whisk(axes[row, 1], x, y, *mc, spin, scale, f'model {lab}', 'C0')
        r1, r2 = mc[0] - dc[0], mc[1] - dc[1]
        _whisk(axes[row, 2], x, y, r1, r2, spin, scale,
               f'model - data, rms |r| {np.sqrt(np.nanmean(r1 ** 2 + r2 ** 2)):.3g} {unit}',
               'C3')
        _scatter(axes[row, 3], [dc[0], dc[1]], [mc[0], mc[1]], f'({unit})',
                 colors=('C0', 'C1'), labels=(a, b))
    fig.suptitle(f'{vset} visit {v}, optatmo_fits {variant}: data against full-stage model '
                 f'per fitted bin ({nb} bins, count), OCS field angle (deg)\n'
                 'whiskers at atan2(b, a) / spin (ellipticity 2, coma 1, trefoil 3); chi2/dof '
                 f'{chi2:.0f}/{dof} = {chi2 / dof:.2f}; atmosphere FWHM '
                 f'{fwhm_atm:.2f} arcsec', fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def summary_page(pdf, variant, ct, st, nsets, gal, cut_line):
    label = CWFS_LABEL[variant.split('-')[0]]
    lines = [f'optatmo_fits {variant}: fit against its CWFS start ({label})',
             '', 'Visits used (count): ' + ', '.join(f'{s} {n}' for s, n in nsets.items()),
             cut_line,
             '', 'Corner Zernikes (fit at corner against CWFS minus MIW):',
             '  slope: Theil-Sen, fit per CWFS (dimensionless); gain corr: slope corrected for '
             'the CWFS noise of the corner median', '  (from the donut scatter); scatter: '
             'nmad(fit - line)',
             f'  {"set":14s} {"Noll":5s} {"slope":>6s} {"gain corr":>10s} '
             f'{"intercept (µm)":>15s} {"Pearson r":>10s} {"Spearman rho":>13s} '
             f'{"scatter (µm)":>13s} {"n (count)":>10s}']
    for (s, j), u in ct.set_index(['set', 'noll']).iterrows():
        if j <= 11:
            lines.append(f'  {s:14s} Z{j:<4d} {u.slope:6.2f} {u.gain_corr:10.2f} '
                         f'{u.intercept:15.3f} {u.pearson:10.2f} {u.spearman:13.2f} '
                         f'{u.nmad_resid:13.3f} {int(u.n):10d}')
    lines += ['', 'v-modes 1 to 8 (StateEstimator units):',
              f'  {"set":14s} {"mode":5s} {"TS slope":>11s} {"Pearson r":>10s} '
              f'{"Spearman rho":>13s} {"nmad CWFS":>10s} {"nmad fit":>9s}']
    for _, u in st[(st.kind == 'v-mode') & (st['index'] <= 8)].iterrows():
        lines.append(f'  {u.set:14s} v{u["index"]:<4d} {u.slope:11.2f} {u.pearson:10.2f} '
                     f'{u.spearman:13.2f} {u.nmad_cwfs:10.3f} {u.nmad_fit:9.3f}')
    lines += ['', 'Gallery visits: ' + '; '.join(f'{s}: {len(v)}' for s, v in gal.items())]
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.04, 0.96, '\n'.join(lines), va='top', family='monospace', fontsize=7.5)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', required=True)
    ap.add_argument('--fam-list', required=True, help='FAM in-focus visit ids, one per line')
    ap.add_argument('--n-gallery', type=int, default=20, help='gallery visits per set')
    ap.add_argument('--min-detectors', type=int, default=150,
                    help='keep visits with stars on at least this many detectors')
    ap.add_argument('--gallery-visits', type=int, nargs='+',
                    help='gallery visits instead of a seed-0 draw')
    args = ap.parse_args()
    V = args.variant
    code, scheme = V.split('-')[:2]
    run = study_run('optatmo/science_fit', f'fit_vs_cwfs_{code}' +
                    ('' if scheme == 'se50_34' else '_' + scheme.removeprefix('se')))
    fam = {int(x) for x in open(args.fam_list).read().split()}
    vcfg = optatmo_fits.variant_config(V)
    miw = MIWCombined(_miw(vcfg['miw'], vcfg['miw_filter'])[0],
                      _miw(vcfg['miw_fallback'], vcfg['miw_filter'])[0])
    cs = CwfsStart(vcfg.get('cwfs_tables'), vcfg.get('cwfs_science'),
                   vcfg.get('cwfs_science_estimator', 'mtaos'))
    visits = optatmo_fits.visits(V)
    ndet = psf_star_moments.visit_table(vcfg['psf_star_moments']).set_index('visit').n_detectors
    cut = [v for v in visits if ndet.get(v, 0) < args.min_detectors]
    visits = [v for v in visits if v not in set(cut)]
    cut_line = (f'Cut: stars on at least {args.min_detectors} detectors (count); '
                f'{len(cut)} visits dropped ({sum(v in fam for v in cut)} FAM in-focus)')
    basis = optatmo_fits.load_basis(visits[0], V)
    vset = {v: 'FAM in-focus' if v in fam else 'science' for v in visits}
    rows, A, A0 = [], {}, {}
    for k, v in enumerate(visits):
        rows += corner_rows(v, cs, miw, basis, vset[v], variant=V)
        f = optatmo_fits.load_fit(v, V)
        A[v], A0[v] = f['A'][-1], f['A_init']
        if k % 200 == 0:
            print(f'{k} of {len(visits)}', flush=True)
    c = pd.DataFrame(rows)
    ct = pd.DataFrame([dict(set=s, noll=j, **theil(g.cwfs, g.psf, g.cwfs_err))
                       for (s, j), g in c.groupby(['set', 'noll'])])
    sets = sorted(set(vset.values()))
    vlab = [f'v{i + 1}' for i in range(len(basis['dofs']))]
    st, mats = [], {}
    for s in sets:
        vs = [v for v in visits if vset[v] == s]
        X = np.array([A0[v] for v in vs]); Y = np.array([A[v] for v in vs])
        mats[s] = (X, Y)
        st += stats_rows(X, Y, vlab, 'v-mode', s)
    st = pd.DataFrame(st)
    rng = np.random.default_rng(0)
    gal = {}
    for s in sets:
        vs = [v for v in visits if vset[v] == s]
        if args.gallery_visits:
            gal[s] = [v for v in args.gallery_visits if v in vs]
        else:
            gal[s] = sorted(rng.choice(vs, min(args.n_gallery, len(vs)), replace=False)
                            .tolist())
    nsets = {s: sum(1 for v in visits if vset[v] == s) for s in sets}

    c.to_parquet(run.path / 'corners.parquet', index=False)
    ct.to_csv(run.path / 'corner_terms.csv', index=False)
    st.to_csv(run.path / 'vmode_stats.csv', index=False)
    (run.path / 'gallery.txt').write_text(
        ''.join(f'{s}\t{v}\n' for s in sets for v in gal[s]))
    xl = 'CWFS start: corners minus MIW projected on the v-modes'
    with PdfPages(run.path / 'fit_vs_cwfs.pdf') as pdf:
        summary_page(pdf, V, ct, st, nsets, gal, cut_line)
        outside = outside_span(basis, sorted(c.noll.unique()))
        pages(pdf, c, ct, variant=V, cwfs_label=CWFS_LABEL[code], outside=outside)
        stats_page(pdf, st, 'v-mode', f'{V}: full-stage v-modes against the CWFS start, '
                   'per visit set')
        for s in sets:
            X, Y = mats[s]
            heat_page(pdf, X, Y, vlab, 6 if len(vlab) > 16 else 4,
                      f'{s} visits ({nsets[s]}, count), {V}: v-mode amplitudes '
                      '(StateEstimator units), log counts; red Theil-Sen line, white points decile medians, dotted y = x',
                      xl, 'PSF-moment fit, full stage', (11, 11))
        for s in sets:
            for v in gal[s]:
                gallery_page(pdf, v, s, V)
    print(ct[ct.noll <= 11].round(3).to_string(index=False))
    print(st[(st.kind == 'v-mode') & (st['index'] <= 8)].round(3).to_string(index=False))
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
