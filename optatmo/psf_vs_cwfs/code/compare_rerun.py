"""Compare the famcwfs_prod fits (2026-08, old SVD basis) with their optatmo_fits rerun.

The famcwfs_prod fits are this study's ``famcwfs_prod`` run, and their inputs (the old
corner tables and SVD basis) its ``famcwfs_inputs`` run.

Per visit, both fits' deviation wavefront (fit minus MIW) is evaluated at the four
corner sensors, at the corner positions of the old corner table
(``cwfs/cwfs_<visit>.parquet`` in ``famcwfs_inputs``), and compared with that table's CWFS
wavefront minus the MIW: the same reference for both. Per Noll term, a Huber fit
(free intercept) of PSF fit against CWFS, with Pearson r and Spearman rho, for old and
new; and old against new directly. Also cost, atmosphere FWHM and v1. Writes
``compare.parquet``, ``terms.csv`` and ``compare.pdf`` to a ``compare_rerun`` run.

Write the rerun's visit list (old fits that have a psf_star_moments partition)::

    python optatmo/psf_vs_cwfs/code/compare_rerun.py --write-list

Compare, once the rerun exists::

    python optatmo/psf_vs_cwfs/code/compare_rerun.py
"""
import argparse
import glob
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

from rubinwork.common import latest_run, study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.optatmo.vmode_fit import NOLL_CWFS, wavefront_at  # noqa: E402
from rubinwork.products import optatmo_fits, psf_star_moments  # noqa: E402

STUDY = 'optatmo/psf_vs_cwfs'
CORNERS = ['R00', 'R04', 'R40', 'R44']
MIW_COLL = 'u/gmegias/calib/DM-55048/intrinsicZernikes.v3'
JMAX = 26


def old_cwfs_path(visit):
    """The old Danish 1.2 corner table of one visit, from the ``famcwfs_inputs`` run."""
    return latest_run(STUDY, 'famcwfs_inputs') / 'cwfs' / f'cwfs_{visit}.parquet'


def old_svd_path(svd_file):
    """The old SVD basis a famcwfs_prod fit names.

    The fits store it as ``data/svd/<name>``, relative to ``optatmo/``; the file is now in
    the ``famcwfs_inputs`` run's ``svd/``.
    """
    return latest_run(STUDY, 'famcwfs_inputs') / 'svd' / pathlib.PurePosixPath(svd_file).name


def old_fits():
    """{visit: npz path} of the famcwfs_prod fits."""
    out = {}
    runs = latest_run(STUDY, 'famcwfs_prod')
    for f in glob.glob(str(runs / '*' / 'fits' / 'vmodefit_*.npz')):
        day = int(f.split('/')[-3])
        seq = int(f.split('_')[-1][:-4])
        out[day * 100000 + seq] = f
    return out


def corner_positions(visit):
    """{corner: (thx_deg, thy_deg, detector name)} from the old corner table, OCS."""
    cw = pd.read_parquet(old_cwfs_path(visit))
    cw['corner'] = cw.detector.str[:3]
    pos = {}
    for c in CORNERS:
        sub = cw[cw.corner == c]
        if len(sub):
            pos[c] = (float(np.degrees(np.median(sub.thx_OCS))),
                      float(np.degrees(np.median(sub.thy_OCS))),
                      sub.detector.iloc[0],
                      {j: float(np.median(sub[f'ztot_{i}'])) for i, j in enumerate(NOLL_CWFS)
                       if f'ztot_{i}' in sub.columns})
    return pos


def visit_rows(visit, old_path, miw, name2id):
    old = np.load(old_path)
    new = optatmo_fits.load_fit(visit)
    basis = optatmo_fits.load_basis(visit)
    svd = str(old_svd_path(old['svd_file'].item()))
    pos = corner_positions(visit)
    rot = np.deg2rad(float(old['rot']))
    rows = []
    stages = [str(s) for s in new['stage_names']]
    for si, stage in enumerate(stages):
        cx = np.array([p[0] for p in pos.values()])
        cy = np.array([p[1] for p in pos.values()])
        w_old = wavefront_at(old['A'][si], svd, cx, cy, jmax=JMAX)
        w_new = wavefront_at(new['A'][si], basis, cx, cy, jmax=JMAX)
        for k, (c, p) in enumerate(pos.items()):
            miwc = np.nan_to_num(miw.zernikes(p[0], p[1], rot, JMAX,
                                              [name2id.get(p[2], -1)])[0])
            for j in NOLL_CWFS:
                rows.append(dict(visit=visit, stage=stage, corner=c, noll=j,
                                 psf_old=w_old[k, j], psf_new=w_new[k, j],
                                 cwfs=p[3].get(j, np.nan) - miwc[j]))
    summ = dict(visit=visit, rot_old_deg=float(old['rot']), rot_new_deg=float(new['rot']))
    for si, stage in enumerate(stages):
        summ.update({f'{stage}_cost_old': float(old['cost'][si]),
                     f'{stage}_cost_new': float(new['cost'][si]),
                     f'{stage}_fwhm_old': float(old['atm'][si][0]),
                     f'{stage}_fwhm_new': float(new['atm'][si][0]),
                     f'{stage}_v1unit_old': float(old['A'][si][0]),
                     f'{stage}_v1unit_new': float(new['A_unit'][si][0])})
    return rows, summ


def huber(x, y):
    """Huber fit y = a + b x; returns slope, intercept, Pearson r, Spearman rho, n."""
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10:
        return dict(slope=np.nan, intercept=np.nan, pearson=np.nan, spearman=np.nan, n=len(x))
    fit = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
    return dict(slope=float(fit.params[1]), intercept=float(fit.params[0]),
                pearson=float(stats.pearsonr(x, y)[0]),
                spearman=float(stats.spearmanr(x, y)[0]), n=int(len(x)))


def term_table(rows):
    out = []
    for (stage, j), g in rows.groupby(['stage', 'noll']):
        for label, x, y in (('old_vs_cwfs', g.cwfs, g.psf_old),
                            ('new_vs_cwfs', g.cwfs, g.psf_new),
                            ('new_vs_old', g.psf_old, g.psf_new)):
            h = huber(x.to_numpy(), y.to_numpy())
            out.append(dict(stage=stage, noll=j, pair=label,
                            nmad_diff_um=float(nmad((y - x).dropna().to_numpy())), **h))
    return pd.DataFrame(out)


def pages(rows, summ, terms, pdf):
    full = terms[terms.stage == 'full']
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, key, lab in zip(axes, ['slope', 'pearson', 'spearman'],
                            ['Huber slope (dimensionless, PSF per CWFS)',
                             'Pearson r (dimensionless)', 'Spearman rho (dimensionless)']):
        for pair, mk in (('old_vs_cwfs', 'o'), ('new_vs_cwfs', 's'), ('new_vs_old', '^')):
            t = full[full.pair == pair]
            ax.plot(t.noll, t[key], mk, label=pair)
        ax.set_ylabel(lab, fontsize=8)
        ax.axhline(0, color='k', lw=0.5)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel('Noll j (corner wavefront, µm, minus MIW)')
    fig.suptitle(f'famcwfs_prod old vs optatmo_fits rerun, stage full, {summ.visit.nunique()} '
                 f'visits (count) x 4 corners', fontsize=11)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, (a, b, lab) in zip(axes.flat, [
            ('full_cost_old', 'full_cost_new', 'cost, chi2 sum (dimensionless)'),
            ('full_fwhm_old', 'full_fwhm_new', 'atmosphere FWHM (arcsec)'),
            ('focus_v1unit_old', 'focus_v1unit_new', 'v1, unit-norm amplitude, focus stage'),
            ('full_v1unit_old', 'full_v1unit_new', 'v1, unit-norm amplitude, full stage')]):
        ax.scatter(summ[a], summ[b], s=6, alpha=0.4, edgecolors='none')
        ax.set_xlabel(f'old: {lab}', fontsize=8)
        ax.set_ylabel(f'new: {lab}', fontsize=8)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

    g = rows[(rows.stage == 'full') & (rows.noll == 4)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, col in zip(axes, ['psf_old', 'psf_new']):
        ax.scatter(g.cwfs, g[col], s=6, alpha=0.4, edgecolors='none')
        h = huber(g.cwfs.to_numpy(), g[col].to_numpy())
        ax.set_title(f'{col}: slope {h["slope"]:.2f}, intercept {h["intercept"]:+.3f} µm, '
                     f'r {h["pearson"]:.2f}, rho {h["spearman"]:.2f}, n {h["n"]}', fontsize=8)
        ax.set_xlabel('CWFS Z4 minus MIW (µm)')
        ax.set_ylabel('PSF fit Z4 (µm)')
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--write-list', action='store_true')
    args = ap.parse_args()
    olds = old_fits()
    if args.write_list:
        have = set(psf_star_moments.visits())
        vis = sorted(v for v in olds if v in have)
        run = study_run('optatmo/psf_vs_cwfs', 'rerun_list')
        (run.path / 'rerun_visits.txt').write_text('\n'.join(str(v) for v in vis) + '\n')
        print(f'{len(vis)} of {len(olds)} old fits (count) have stars; wrote '
              f'{run.path / "rerun_visits.txt"}')
        return

    from lsst.obs.lsst import LsstCam
    from rubinwork.optatmo.miw import MIWCalib
    miw = MIWCalib(MIW_COLL, physical_filter='i_39')
    name2id = {d.getName(): d.getId() for d in LsstCam.getCamera()}
    done = [v for v in optatmo_fits.visits() if v in olds]
    rows, summ = [], []
    for v in done:
        r, s = visit_rows(v, olds[v], miw, name2id)
        rows += r
        summ.append(s)
    rows, summ = pd.DataFrame(rows), pd.DataFrame(summ)
    terms = term_table(rows)
    run = study_run('optatmo/psf_vs_cwfs', 'compare_rerun')
    rows.to_parquet(run.path / 'compare.parquet', index=False)
    summ.to_parquet(run.path / 'visits.parquet', index=False)
    terms.to_csv(run.path / 'terms.csv', index=False)
    with PdfPages(run.path / 'compare.pdf') as pdf:
        pages(rows, summ, terms, pdf)
    print(terms[(terms.stage == 'full') & (terms.noll.isin([4, 5, 6, 7, 8]))]
          .round(3).to_string(index=False))
    print(f'{len(done)} visits (count); wrote {run.path}')


if __name__ == '__main__':
    main()
