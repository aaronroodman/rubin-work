"""Corner wavefront of the d14s optatmo fits against the Danish 1.4 sparse CWFS.

For each visit of ``optatmo_fits`` ``d14s-se50_34-ftf``, the fitted deviation wavefront
(v-modes times the basis) is evaluated at the four corner positions of its CWFS table
(``cwfs_tables`` ``d14s-fam_infocus`` for FAM in-focus visits, else ``cwfs_science``
``d14-sparse_rso1224``) and compared with the CWFS total wavefront minus the fit's MIW
(d14s MIW on its 15 terms), on the Noll terms the Danish fit solved for. Per term and
visit set: Theil-Sen line, Pearson r, Spearman rho, scatter about the line.
Writes ``corners.parquet``, ``terms.csv`` and ``compare.pdf`` to a ``compare_d14s_corners``
study run.

    python optatmo/science_fit/code/compare_d14s_corners.py \\
        --fam-list optatmo/science_fit/output/20261206_d14s_visit_lists/fam_infocus_visits.txt
"""
import argparse
import functools

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.optatmo.miw import MIWCombined  # noqa: E402
from rubinwork.optatmo.vmode_fit import wavefront_at  # noqa: E402
from rubinwork.products import optatmo_fits  # noqa: E402
from rubinwork.products.optatmo_fits.builders.build import _miw  # noqa: E402
from rubinwork.products.optatmo_fits.builders.cwfs_start import CwfsStart  # noqa: E402

VARIANT = 'd14s-se50_34-ftf'


def theil(x, y, xerr=None):
    """Theil-Sen line of y on x, Pearson r, Spearman rho, and the robust scatter about the
    line. With `xerr` (per-point noise of x), also the gain corrected for the dilution by
    that noise: slope / (1 - mean(xerr**2) / nmad(x)**2)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    out = dict(slope=np.nan, intercept=np.nan, pearson=np.nan, spearman=np.nan,
               nmad_resid=np.nan, gain_corr=np.nan, dilution=np.nan, n=int(m.sum()))
    if m.sum() < 10:
        return out
    x, y = x[m], y[m]
    b, a = stats.theilslopes(y, x)[:2]
    out.update(slope=float(b), intercept=float(a), pearson=float(stats.pearsonr(x, y)[0]),
               spearman=float(stats.spearmanr(x, y)[0]),
               nmad_resid=float(nmad(y - a - b * x)))
    if xerr is not None:
        e = np.asarray(xerr, float)[m]
        if np.isfinite(e).mean() > 0.5:
            d = 1 - np.nanmean(e ** 2) / nmad(x) ** 2
            out.update(dilution=float(d), gain_corr=float(b / d) if d > 0 else np.nan)
    return out


def decile_medians(ax, x, y, color='w'):
    """Median y in each decile of x, drawn as points."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    k = np.digitize(x, np.percentile(x, np.arange(10, 100, 10)))
    ax.plot([np.median(x[k == i]) for i in range(10)],
            [np.median(y[k == i]) for i in range(10)], 'o', ms=3, mfc=color, mec='k',
            mew=0.5)


@functools.lru_cache(maxsize=1)
def _camera():
    from lsst.obs.lsst import LsstCam
    return LsstCam.getCamera()


def corner_rows(v, cs, miw, basis, vset, variant=VARIANT):
    t, noll, _, _ = cs.table(v)
    if t is None:
        return []
    f = optatmo_fits.load_fit(v, variant)
    rot = np.deg2rad(float(f['rot']))
    t = t.assign(corner=t.detector.str[:3])
    g = t.groupby('corner')
    cx = np.degrees(g.thx_OCS.median().to_numpy())
    cy = np.degrees(g.thy_OCS.median().to_numpy())
    w = wavefront_at(f['A'][-1], basis, cx, cy, jmax=28)
    ids = [_camera()[f'{c}_SW0'].getId() for c in g.groups]
    mz = miw.zernikes(cx, cy, rot, 28, ids)
    rows = []
    for k, c in enumerate(g.groups):
        sub = g.get_group(c)
        for i, j in enumerate(noll):
            z = sub[f'ztot_{i}'].to_numpy(float)
            z = z[np.isfinite(z)]
            # noise of the corner median, from the donut-to-donut scatter
            err = 1.2533 * nmad(z) / np.sqrt(len(z)) if len(z) >= 3 else np.nan
            rows.append(dict(visit=v, set=vset, corner=c, noll=j, psf=w[k, j],
                             cwfs=float(np.median(z)) - mz[k, j] if len(z) else np.nan,
                             cwfs_err=err))
    return rows


def pages(pdf, c, t, variant=VARIANT,
          cwfs_label='Danish 1.4 sparse CWFS minus d14s MIW', outside=()):
    """Corner Zernike summary and hexbin pages; `outside` lists the Noll terms the fit
    basis cannot produce, whose panels are shaded and labelled."""
    sets = list(t.set.unique())
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    js = sorted(t.noll.unique())
    for ax, key, lab in zip(axes, ['slope', 'pearson', 'spearman', 'nmad_resid'],
                            ['Theil-Sen slope (dimensionless, fit per CWFS)', 'Pearson r',
                             'Spearman rho', 'nmad(fit - Theil-Sen line) (µm)']):
        for k, s in enumerate(sets):
            u = t[t.set == s].set_index('noll').reindex(js)
            ax.plot(np.arange(len(js)) + (k - 0.5) * 0.2, u[key], 'os'[k], ms=4,
                    label=f'{s} ({c[c.set == s].visit.nunique()} visits, count)')
        ax.axhline(0, color='k', lw=0.5)
        if key == 'slope':
            ax.axhline(1, color='k', lw=0.5, ls=':')
        ax.set_ylabel(lab, fontsize=8)
    axes[-1].set_xticks(range(len(js)), [f'Z{j}' for j in js], fontsize=7)
    axes[0].legend(fontsize=8)
    fig.suptitle(f'Corner wavefront, optatmo_fits {variant} against {cwfs_label}, '
                 '4 corners per visit', fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)
    for s in sets:
        cs = c[c.set == s]
        nc = int(np.ceil(np.sqrt(len(js))))
        fig, axes = plt.subplots(nc, nc, figsize=(11, 11))
        for ax, j in zip(axes.flat, js):
            g = cs[cs.noll == j]
            v = np.r_[g.cwfs, g.psf]
            v = v[np.isfinite(v)]
            lo, hi = np.percentile(v, [0.5, 99.5])
            ax.hexbin(g.cwfs, g.psf, gridsize=40, extent=(lo, hi, lo, hi), mincnt=1,
                      cmap='viridis', bins='log')
            h = t[(t.set == s) & (t.noll == j)].iloc[0]
            ax.plot([lo, hi], [lo, hi], 'w:', lw=0.8)
            ax.plot([lo, hi], h.intercept + h.slope * np.array([lo, hi]), 'r-', lw=0.8)
            decile_medians(ax, g.cwfs, g.psf)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
            gc = f', gain corr {h.gain_corr:.2f}' if np.isfinite(h.gain_corr) else ''
            ax.set_title(f'Z{j}: Theil-Sen slope {h.slope:.2f}{gc}\nr {h.pearson:.2f}, '
                         f'rho {h.spearman:.2f}, n {h.n}', fontsize=7)
            if j in outside:
                ax.set_facecolor('0.85')
                ax.text(0.5, 0.06, 'outside the basis span', transform=ax.transAxes,
                        ha='center', fontsize=7, color='C3')
            ax.tick_params(labelsize=5)
        for ax in axes.flat[len(js):]:
            ax.axis('off')
        fig.supxlabel(f'{cwfs_label} (µm)', fontsize=9)
        fig.supylabel('PSF-moment fit at the corner (µm)', fontsize=9)
        fig.suptitle(f'{s} visits: corner Zernikes, fit against CWFS (log counts); red Theil-Sen '
                     'line, white points decile medians, dotted y = x', fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fam-list', required=True, help='FAM in-focus visit ids, one per line')
    args = ap.parse_args()
    fam = {int(x) for x in open(args.fam_list).read().split()}
    vcfg = optatmo_fits.variant_config(VARIANT)
    miw = MIWCombined(_miw(vcfg['miw'], vcfg['miw_filter'])[0],
                      _miw(vcfg['miw_fallback'], vcfg['miw_filter'])[0])
    cs = CwfsStart(vcfg['cwfs_tables'], vcfg['cwfs_science'])
    visits = optatmo_fits.visits(VARIANT)
    basis = optatmo_fits.load_basis(visits[0], VARIANT)
    rows = []
    for k, v in enumerate(visits):
        rows += corner_rows(v, cs, miw, basis, 'FAM in-focus' if v in fam else 'science')
        if k % 200 == 0:
            print(f'{k} of {len(visits)}', flush=True)
    c = pd.DataFrame(rows)
    t = pd.DataFrame([dict(set=s, noll=j, **theil(g.cwfs, g.psf, g.cwfs_err))
                      for (s, j), g in c.groupby(['set', 'noll'])])
    run = study_run('optatmo/science_fit', 'compare_d14s_corners')
    c.to_parquet(run.path / 'corners.parquet', index=False)
    t.to_csv(run.path / 'terms.csv', index=False)
    with PdfPages(run.path / 'compare.pdf') as pdf:
        pages(pdf, c, t)
    print(t.round(3).to_string(index=False))
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
