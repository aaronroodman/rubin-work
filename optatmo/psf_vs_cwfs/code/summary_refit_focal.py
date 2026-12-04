"""Summary PDF of the ``refit_focal`` run: the old basis against the focal-term variants.

Three settings of ``refit_diag.py --start old_table --rot old``: ``old_long`` (old basis,
focal k 1 to 6), ``k6_long`` (modes from the SVD over focal k 1 to 6, wavefront to k 30)
and ``full_long`` (the ``StateEstimator`` basis).

- Corner wavefront, PSF fit against the Danish 1.2 corners minus the MIW, for every
  fitted pupil Noll term: Huber slope, Pearson r, Spearman rho, and scatter plots.
- For ``--visits``: data against model, per fitted bin, for FWHM, ellipticity, coma and
  trefoil whiskers and the 4th moment M22, with residuals. The run saved only the
  v-mode amplitudes and the FWHM, so the atmosphere (FWHM, g1, g2) is refit here with the
  v-modes held at their fitted values; its cost is checked against the saved one.

Writes ``summary.pdf``, ``corner_terms.csv`` and ``model_cells_<visit>.npy`` (the refit
model moments, reused on a rerun) to a ``summary_refit_focal`` study run.

    python optatmo/psf_vs_cwfs/code/summary_refit_focal.py \\
        --refit-dir optatmo/psf_vs_cwfs/output/20261204_refit_focal \\
        --visits 2026040400225 2026032500584
"""
import argparse

import jax
jax.config.update('jax_enable_x64', True)
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from compare_rerun import huber, old_fits  # noqa: E402
from refit_diag import old_basis  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.optatmo import fit as fitmod, staged_fit  # noqa: E402
from rubinwork.optatmo.config import ParamLayout, load_config  # noqa: E402
from rubinwork.optatmo.jax_optatmo import MOMENT_LABELS  # noqa: E402
from rubinwork.optatmo.miw import MIWCalib  # noqa: E402
from rubinwork.optatmo.vmode_basis import unit_basis, vmode_basis  # noqa: E402
from rubinwork.optatmo.vmode_fit import NOLL_CWFS  # noqa: E402
from rubinwork.products import catalog, optatmo_fits, psf_star_moments  # noqa: E402

VARIANT = 'se50_34-ftf'
SETTINGS = ['old_long', 'k6_long', 'full_long']
TITLES = {'old_long': 'old basis (k 1-6)', 'k6_long': 'SVD k 1-6, wavefront k 1-30',
          'full_long': 'StateEstimator (full)'}
FP_R = 1.75


def lims(*arrs, pct=(0.5, 99.5)):
    v = np.concatenate([np.asarray(a, float).ravel() for a in arrs])
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, pct)
    pad = 0.05 * (hi - lo + 1e-12)
    return lo - pad, hi + pad


def corner_terms(c):
    rows = []
    for (s, j), g in c[c.setting.isin(SETTINGS)].groupby(['setting', 'noll']):
        h = huber(g.cwfs.to_numpy(), g.psf.to_numpy())
        rows.append(dict(setting=s, noll=j, nmad_diff_um=float(nmad((g.psf - g.cwfs)
                                                                    .dropna().to_numpy())),
                         **h))
    return pd.DataFrame(rows)


def corner_pages(pdf, c, t):
    c = c[c.setting.isin(SETTINGS)]
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    for ax, key, lab in zip(axes, ['slope', 'pearson', 'spearman', 'nmad_diff_um'],
                            ['Huber slope (dimensionless, fit per CWFS)', 'Pearson r',
                             'Spearman rho', 'nmad(fit - CWFS) (µm)']):
        for k, s in enumerate(SETTINGS):
            u = t[t.setting == s]
            ax.plot(np.arange(len(u)) + (k - 1) * 0.2, u[key], 'os^'[k], ms=4,
                    label=TITLES[s])
        ax.axhline(0, color='k', lw=0.5)
        if key == 'slope':
            ax.axhline(1, color='k', lw=0.5, ls=':')
        ax.set_ylabel(lab, fontsize=8)
    axes[-1].set_xticks(range(len(NOLL_CWFS)), [f'Z{j}' for j in NOLL_CWFS], fontsize=7)
    axes[0].legend(fontsize=8)
    fig.suptitle('Corner wavefront: PSF fit against Danish 1.2 corners minus MIW, '
                 f'{c.visit.nunique()} FAM in-focus visits x 4 corners (count)', fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    for page in range(0, len(NOLL_CWFS), 7):
        js = NOLL_CWFS[page:page + 7]
        fig, axes = plt.subplots(len(js), 3, figsize=(8.5, 2.6 * len(js) + 0.6))
        axes = np.atleast_2d(axes)
        for r, j in enumerate(js):
            g = c[c.noll == j]
            lo, hi = lims(g.cwfs, g.psf)
            for k, s in enumerate(SETTINGS):
                ax = axes[r, k]
                u = g[g.setting == s]
                ax.scatter(u.cwfs, u.psf, s=7, alpha=0.6, edgecolors='none')
                ax.plot([lo, hi], [lo, hi], 'k:', lw=0.7)
                h = huber(u.cwfs.to_numpy(), u.psf.to_numpy())
                ax.plot([lo, hi], h['intercept'] + h['slope'] * np.array([lo, hi]), 'r-',
                        lw=0.8)
                ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
                ax.set_title(f'Z{j} {s}: slope {h["slope"]:.2f}, r {h["pearson"]:.2f}, '
                             f'rho {h["spearman"]:.2f}', fontsize=6.5)
                ax.tick_params(labelsize=5)
        fig.supxlabel('Danish 1.2 corner minus MIW (µm)', fontsize=8)
        fig.supylabel('PSF-moment fit at the corner (µm)', fontsize=8)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def model_cells(v, fits, ctx):
    """Data and per-setting model moments in the fitted bins, atmosphere refit."""
    cfg, miw, model, olds = ctx['cfg'], ctx['miw'], ctx['model'], ctx['olds']
    old = np.load(olds[v])
    rot = float(old['rot'])
    stars = psf_star_moments.load_stars(v, optatmo_fits.variant_config(VARIANT)
                                        ['psf_star_moments'])
    prep, cat = staged_fit.prepare_visit(stars, rot, cfg)
    staged_fit.PLANS['atm_only'] = [staged_fit.Stage('atm', [], True)]
    out = dict(thx=cat['thx_deg'], thy=cat['thy_deg'], data=cat['moments'], rot=rot)
    for s in SETTINGS:
        basis = ctx['bases'][s]
        row = fits[(fits.visit == v) & (fits.setting == s)].iloc[0]
        names = [f'v{i + 1}' for i in range(basis['U_eff'].shape[1])]
        layout = ParamLayout({**cfg, 'moment_offsets': {'moments': [], 'init': 0.0}},
                             names)
        res = staged_fit.fit_visit(prep, cat, basis, miw, model, layout, cfg,
                                   plan='atm_only', A_init=np.asarray(row.A_unit),
                                   label=f'{v} {s} atm')
        out[s] = dict(model=res['model_mom'][-1], atm=res['atm'][-1],
                      cost=float(res['cost'][-1]), cost_saved=float(row.cost))
        print(f'{v} {s}: cost {out[s]["cost"]:.3f} (saved {row.cost:.3f}), '
              f'atm {np.round(res["atm"][-1], 4)}', flush=True)
    return out


def _map(ax, x, y, val, lo, hi, cmap, title):
    sc = ax.scatter(x, y, c=val, s=9, marker='s', cmap=cmap, vmin=lo, vmax=hi,
                    edgecolors='none')
    ax.add_patch(plt.Circle((0, 0), FP_R, fill=False, ls='--', color='0.5', lw=0.6))
    ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.9, 1.9); ax.set_aspect('equal')
    ax.set_title(title, fontsize=7)
    ax.tick_params(labelsize=5)
    return sc


def scalar_page(pdf, v, mc, fn, label, unit):
    d = fn(mc['data'])
    ms = {s: fn(mc[s]['model']) for s in SETTINGS}
    lo, hi = lims(d, *ms.values(), pct=(1, 99))
    r = {s: ms[s] - d for s in SETTINGS}
    rl = np.percentile(np.abs(np.concatenate(list(r.values()))), 99)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6), layout='constrained')
    sc = _map(axes[0, 0], mc['thx'], mc['thy'], d, lo, hi, 'viridis', f'data {label}')
    for k, s in enumerate(SETTINGS):
        _map(axes[0, k + 1], mc['thx'], mc['thy'], ms[s], lo, hi, 'viridis',
             f'model, {TITLES[s]}')
        sr = _map(axes[1, k + 1], mc['thx'], mc['thy'], r[s], -rl, rl, 'RdBu_r',
                  f'model - data, rms {np.sqrt(np.mean(r[s] ** 2)):.3g} {unit}')
    fig.colorbar(sc, ax=axes[0, :], shrink=0.8, label=f'{label} ({unit})')
    fig.colorbar(sr, ax=axes[1, 1:], shrink=0.8, label=f'model - data ({unit})')
    ax = axes[1, 0]
    for k, s in enumerate(SETTINGS):
        ax.scatter(d, ms[s], s=3, alpha=0.4, label=s, edgecolors='none')
    ax.plot([lo, hi], [lo, hi], 'k:', lw=0.7)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xlabel(f'data ({unit})', fontsize=6); ax.set_ylabel(f'model ({unit})', fontsize=6)
    ax.legend(fontsize=5, markerscale=3); ax.tick_params(labelsize=5)
    fig.suptitle(f'visit {v}: {label} per fitted bin, OCS field angle (deg)', fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)


def _components(m, a, b, spin2):
    i0, ia, ib = (MOMENT_LABELS.index(k) for k in ('e0', a, b))
    if spin2:
        return m[:, ia] / m[:, i0], m[:, ib] / m[:, i0]
    return m[:, ia], m[:, ib]


def _whisk(ax, x, y, c1, c2, spin2, scale, title, color='k'):
    ang = 0.5 * np.arctan2(c2, c1) if spin2 else np.arctan2(c2, c1)
    amp = np.hypot(c1, c2)
    ax.quiver(x, y, amp * np.cos(ang), amp * np.sin(ang), angles='xy', scale_units='xy',
              scale=scale, pivot='mid', headlength=0, headaxislength=0, width=0.004,
              color=color)
    ax.add_patch(plt.Circle((0, 0), FP_R, fill=False, ls='--', color='0.5', lw=0.6))
    ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.9, 1.9); ax.set_aspect('equal')
    ax.set_title(title, fontsize=7)
    ax.tick_params(labelsize=5)


def whisker_page(pdf, v, mc, a, b, spin2, label, unit):
    x, y = mc['thx'], mc['thy']
    dc = _components(mc['data'], a, b, spin2)
    mcs = {s: _components(mc[s]['model'], a, b, spin2) for s in SETTINGS}
    ref = np.percentile(np.hypot(*dc), 95)
    scale = ref / 0.25                      # 95th-percentile data whisker = 0.25 deg
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.6), layout='constrained')
    _whisk(axes[0, 0], x, y, *dc, spin2, scale, f'data {label}')
    for k, s in enumerate(SETTINGS):
        m1, m2 = mcs[s]
        _whisk(axes[0, k + 1], x, y, m1, m2, spin2, scale, f'model, {TITLES[s]}',
               color='C0')
        r1, r2 = m1 - dc[0], m2 - dc[1]
        _whisk(axes[1, k + 1], x, y, r1, r2, spin2, scale,
               f'model - data, rms |r| {np.sqrt(np.mean(r1 ** 2 + r2 ** 2)):.3g} {unit}',
               color='C3')
    ax = axes[1, 0]
    lo, hi = lims(dc[0], dc[1], *[c for s in SETTINGS for c in mcs[s]], pct=(1, 99))
    for k, s in enumerate(SETTINGS):
        ax.scatter(np.r_[dc[0], dc[1]], np.r_[mcs[s][0], mcs[s][1]], s=3, alpha=0.4,
                   label=s, edgecolors='none')
    ax.plot([lo, hi], [lo, hi], 'k:', lw=0.7)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
    ax.set_xlabel(f'data {a}, {b} ({unit})', fontsize=6)
    ax.set_ylabel(f'model ({unit})', fontsize=6)
    ax.legend(fontsize=5, markerscale=3); ax.tick_params(labelsize=5)
    fig.suptitle(f'visit {v}: {label} whiskers per fitted bin; 95th-percentile data '
                 f'whisker = {ref:.3g} {unit} drawn 0.25 deg long; OCS field angle (deg)',
                 fontsize=9)
    pdf.savefig(fig)
    plt.close(fig)


def summary_page(pdf, fits, t, mcs):
    c = fits.pivot(index='visit', columns='setting', values='cost')
    lines = ['refit_focal: 20 FAM in-focus visits, Danish 1.2 corner start, old rotator angle,',
             'iteration limit 5000, all converged.', '',
             'Final cost over the old famcwfs_prod cost (dimensionless): median (10th-90th pct)']
    for s in SETTINGS:
        r = c[s] / c.old_prod
        lines.append(f'  {s:10s} {TITLES[s]:30s} {r.median():.3f} '
                     f'({np.percentile(r, 10):.3f}-{np.percentile(r, 90):.3f})')
    lines += ['', 'Corner Z4 to Z8 against Danish 1.2 minus MIW (n = 80 corner values):',
              '  setting     Noll  Huber slope  Pearson r  Spearman rho  nmad diff (µm)']
    for s in SETTINGS:
        for j in (4, 5, 6, 7, 8):
            u = t[(t.setting == s) & (t.noll == j)].iloc[0]
            lines.append(f'  {s:10s}  Z{j:<3d} {u.slope:10.2f} {u.pearson:10.2f} '
                         f'{u.spearman:12.2f} {u.nmad_diff_um:14.3f}')
    lines += ['', 'Atmosphere refit with v-modes fixed (cost refit / saved, dimensionless):']
    for v, mc in mcs.items():
        lines.append(f'  {v}: ' + ', '.join(f'{s} {mc[s]["cost"] / mc[s]["cost_saved"]:.6f}'
                                           for s in SETTINGS))
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.95, '\n'.join(lines), va='top', family='monospace', fontsize=8.5)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refit-dir', required=True)
    ap.add_argument('--visits', type=int, nargs='+', default=[2026040400225, 2026032500584])
    args = ap.parse_args()
    fits = pd.read_parquet(f'{args.refit_dir}/fits.parquet')
    corners = pd.read_parquet(f'{args.refit_dir}/corners.parquet')
    vcfg = optatmo_fits.variant_config(VARIANT)
    cfg = staged_fit.apply_model_overrides(load_config(), vcfg['config_overrides'])
    man = catalog.manifest('miw', vcfg['miw'], build='external')
    ctx = dict(cfg=cfg, miw=MIWCalib(man['location'], physical_filter=vcfg['miw_filter']),
               model=fitmod.build_model(cfg), olds=old_fits(),
               bases={'old_long': old_basis(),
                      'k6_long': unit_basis(vmode_basis(svd_focal_max=6)),
                      'full_long': unit_basis(vmode_basis())})
    run = study_run('optatmo/psf_vs_cwfs', 'summary_refit_focal')
    mcs = {}
    for v in args.visits:
        cache = run.path / f'model_cells_{v}.npy'
        if cache.exists():                 # the atmosphere refit is slow on a CPU
            mcs[v] = np.load(cache, allow_pickle=True).item()
        else:
            mcs[v] = model_cells(v, fits, ctx)
            np.save(cache, mcs[v], allow_pickle=True)
    t = corner_terms(corners)
    t.to_csv(run.path / 'corner_terms.csv', index=False)
    fwhm = lambda m: np.sqrt(np.clip(m[:, 0], 0, None) * np.log(256.0))  # noqa: E731
    with PdfPages(run.path / 'summary.pdf') as pdf:
        summary_page(pdf, fits, t, mcs)
        corner_pages(pdf, corners, t)
        for v, mc in mcs.items():
            scalar_page(pdf, v, mc, fwhm, 'FWHM', 'arcsec')
            whisker_page(pdf, v, mc, 'e1', 'e2', True, 'ellipticity (e1, e2 over e0)',
                         'dimensionless')
            whisker_page(pdf, v, mc, 'M21', 'M12', False, 'coma (M21, M12)', 'arcsec^3')
            whisker_page(pdf, v, mc, 'M30', 'M03', False, 'trefoil (M30, M03)', 'arcsec^3')
            scalar_page(pdf, v, mc, lambda m: m[:, MOMENT_LABELS.index('M22')], 'M22',
                        'arcsec^4')
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
