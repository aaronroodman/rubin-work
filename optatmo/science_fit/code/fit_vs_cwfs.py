"""PSF-moment fit against its CWFS start, and data against model, for one optatmo_fits variant.

For each fitted visit of ``--variant``, split into FAM in-focus (``--fam-list``) and
science visits:

- corner Zernikes: the fitted wavefront at the CWFS corner positions against the CWFS
  total wavefront minus the fit's MIW, on the Noll terms the Danish fit solved for;
- v-modes and DOFs: the full-stage amplitudes against the fit's CWFS start (the corner
  wavefront minus the MIW, least-squares projected on the 34 v-modes), in StateEstimator
  units; DOFs are amplitudes times the basis DOF vectors (µm; hexapod tilts deg);
- the same DOFs from v1 to v12 only, as the higher modes are not constrained;
- for ``--n-gallery`` visits per set (seed 0, or ``--gallery-visits``): one page each,
  data, model, model minus data and model against data, per fitted bin, for FWHM and the
  ellipticity, coma and trefoil whiskers.

Per term, mode and DOF: Huber fit (free intercept), Pearson r, Spearman rho. Writes
``fit_vs_cwfs.pdf``, ``corner_terms.csv``, ``vmode_dof_stats.csv`` and ``gallery.txt``
to a ``fit_vs_cwfs_<short code>`` study run (``d14s``, ``d13``).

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

from compare_d14s_corners import corner_rows, huber, pages  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.optatmo.jax_optatmo import MOMENT_LABELS  # noqa: E402
from rubinwork.optatmo.miw import MIWCombined  # noqa: E402
from rubinwork.products import optatmo_fits  # noqa: E402
from rubinwork.products.optatmo_fits.builders.build import _miw  # noqa: E402
from rubinwork.products.optatmo_fits.builders.cwfs_start import CwfsStart  # noqa: E402

CWFS_LABEL = {'d14s-se50_34-ftf': 'Danish 1.4 sparse CWFS minus d14s MIW',
              'd13-se50_34-ftf': 'Danish 1.3 dense CWFS minus d13 dense21 MIW'}
FP_R = 1.75
N_LOW = 12          # DOFs also from v1 to v12 only; the higher modes are not constrained


def dof_labels():
    from lsst.ts.intrinsic.wavefront.ofc_svd import LABELS_50DOF
    units = ['µm'] * 3 + ['deg'] * 2 + ['µm'] * 3 + ['deg'] * 2 + ['µm'] * 40
    return [f'{lab} ({u})' for lab, u in zip(LABELS_50DOF, units)]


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
        h = huber(x, y)
        if np.isfinite(h['slope']):
            ax.plot([lo, hi], h['intercept'] + h['slope'] * np.array([lo, hi]), 'r-', lw=0.8)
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
                 **huber(X[:, i], Y[:, i])) for i, lab in enumerate(labels)]


def stats_page(pdf, st, kind, title):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, key, lab in zip(axes, ['slope', 'pearson', 'spearman'],
                            ['Huber slope (dimensionless, fit per CWFS)',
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
    fig.colorbar(sc, ax=axes[0, :2], shrink=0.8, label='FWHM (arcsec)')
    fig.colorbar(sr, ax=axes[0, 2], shrink=0.8, label='model - data (arcsec)')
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


def summary_page(pdf, variant, ct, st, nsets, gal):
    lines = [f'optatmo_fits {variant}: fit against its CWFS start ({CWFS_LABEL[variant]})',
             '', 'Visits fitted (count): ' + ', '.join(f'{s} {n}' for s, n in nsets.items()),
             '', 'Corner Zernikes (fit at corner against CWFS minus MIW):',
             f'  {"set":14s} {"Noll":5s} {"Huber slope":>11s} {"intercept (µm)":>15s} '
             f'{"Pearson r":>10s} {"Spearman rho":>13s} {"n (count)":>10s}']
    for (s, j), u in ct.set_index(['set', 'noll']).iterrows():
        if j <= 11:
            lines.append(f'  {s:14s} Z{j:<4d} {u.slope:11.2f} {u.intercept:15.3f} '
                         f'{u.pearson:10.2f} {u.spearman:13.2f} {int(u.n):10d}')
    lines += ['', 'v-modes 1 to 8 (StateEstimator units):',
              f'  {"set":14s} {"mode":5s} {"Huber slope":>11s} {"Pearson r":>10s} '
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
    ap.add_argument('--gallery-visits', type=int, nargs='+',
                    help='gallery visits instead of a seed-0 draw')
    args = ap.parse_args()
    V = args.variant
    run = study_run('optatmo/science_fit', f'fit_vs_cwfs_{V.split("-")[0]}')
    fam = {int(x) for x in open(args.fam_list).read().split()}
    vcfg = optatmo_fits.variant_config(V)
    miw = MIWCombined(_miw(vcfg['miw'], vcfg['miw_filter'])[0],
                      _miw(vcfg['miw_fallback'], vcfg['miw_filter'])[0])
    cs = CwfsStart(vcfg.get('cwfs_tables'), vcfg.get('cwfs_science'))
    visits = optatmo_fits.visits(V)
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
    ct = pd.DataFrame([dict(set=s, noll=j, nmad_diff_um=float(nmad((g.psf - g.cwfs).dropna()
                                                                   .to_numpy())),
                            **huber(g.cwfs.to_numpy(), g.psf.to_numpy()))
                       for (s, j), g in c.groupby(['set', 'noll'])])
    sets = sorted(set(vset.values()))
    vlab = [f'v{i + 1}' for i in range(len(basis['dofs']))]
    dlab = dof_labels()
    st, mats = [], {}
    for s in sets:
        vs = [v for v in visits if vset[v] == s]
        X = np.array([A0[v] for v in vs]); Y = np.array([A[v] for v in vs])
        d12 = basis['dofs'][:N_LOW]
        mats[s] = (X, Y, X @ basis['dofs'], Y @ basis['dofs'],
                   X[:, :N_LOW] @ d12, Y[:, :N_LOW] @ d12)
        st += (stats_rows(X, Y, vlab, 'v-mode', s) + stats_rows(*mats[s][2:4], dlab, 'DOF', s)
               + stats_rows(*mats[s][4:], dlab, f'DOF v1-{N_LOW}', s))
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
    st.to_csv(run.path / 'vmode_dof_stats.csv', index=False)
    (run.path / 'gallery.txt').write_text(
        ''.join(f'{s}\t{v}\n' for s in sets for v in gal[s]))
    xl = 'CWFS start: corners minus MIW projected on the v-modes'
    with PdfPages(run.path / 'fit_vs_cwfs.pdf') as pdf:
        summary_page(pdf, V, ct, st, nsets, gal)
        pages(pdf, c, ct, variant=V, cwfs_label=CWFS_LABEL[V])
        stats_page(pdf, st, 'v-mode', f'{V}: full-stage v-modes against the CWFS start, '
                   'per visit set')
        for s in sets:
            X, Y = mats[s][:2]
            heat_page(pdf, X, Y, vlab, 6,
                      f'{s} visits ({nsets[s]}, count), {V}: v-mode amplitudes '
                      '(StateEstimator units), log counts; red Huber fit, dotted y = x',
                      xl, 'PSF-moment fit, full stage', (11, 11))
        stats_page(pdf, st, 'DOF', f'{V}: DOFs (v-mode amplitudes times the basis DOF '
                   'vectors) against the CWFS start, per visit set')
        for s in sets:
            DX, DY = mats[s][2:4]
            heat_page(pdf, DX, DY, dlab, 8,
                      f'{s} visits ({nsets[s]}, count), {V}: DOFs from all 34 v-modes (µm; '
                      'hexapod tilts deg), log counts; red Huber fit, dotted y = x',
                      xl + ', times the DOF vectors', 'PSF-moment fit, full stage', (14, 13))
        stats_page(pdf, st, f'DOF v1-{N_LOW}', f'{V}: DOFs from v1 to v{N_LOW} only '
                   'against the CWFS start, per visit set')
        for s in sets:
            DX, DY = mats[s][4:]
            heat_page(pdf, DX, DY, dlab, 8,
                      f'{s} visits ({nsets[s]}, count), {V}: DOFs from v1 to v{N_LOW} only '
                      '(µm; hexapod tilts deg), log counts; red Huber fit, dotted y = x',
                      xl + f', v1 to v{N_LOW} times their DOF vectors',
                      'PSF-moment fit, full stage', (14, 13))
        for s in sets:
            for v in gal[s]:
                gallery_page(pdf, v, s, V)
    print(ct[ct.noll <= 11].round(3).to_string(index=False))
    print(st[(st.kind == 'v-mode') & (st['index'] <= 8)].round(3).to_string(index=False))
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
