"""Fitted v-modes and DOFs against the CWFS ones, for the FAM in-focus rerun.

For each ``optatmo_fits`` visit in the list, the full-stage v-mode amplitudes against the
fit's CWFS start: the least-squares v-mode amplitudes reproducing the ConsDB corner
wavefront minus the MIW (and minus the CWFS offsets, Z4 -0.11, Z11 -0.07, Z14 +0.13 µm).
Both in StateEstimator units; DOFs are amplitudes times the basis ``dofs`` (µm; hexapod
tilts deg). Per mode and DOF a Huber fit (free intercept), Pearson r and Spearman rho.
The old ``famcwfs_prod`` fits (old basis, against their own CWFS start) are shown for
reference on the v-mode summary; their v-modes are not the same modes. Writes
``vmode_vs_cwfs.pdf`` and ``stats.csv`` to a ``vmode_vs_cwfs`` study run.

    python optatmo/psf_vs_cwfs/code/plot_vmode_vs_cwfs.py \\
        --visit-file optatmo/psf_vs_cwfs/output/20261202_rerun_list/rerun_visits.txt
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from compare_rerun import huber, old_fits  # noqa: E402
from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products import optatmo_fits  # noqa: E402

VARIANT = 'se50_34-ftf'


def dof_labels():
    from lsst.ts.intrinsic.wavefront.ofc_svd import LABELS_50DOF
    units = ['µm'] * 3 + ['deg'] * 2 + ['µm'] * 3 + ['deg'] * 2 + ['µm'] * 40
    return [f'{lab} ({u})' for lab, u in zip(LABELS_50DOF, units)]


def lims(x, y):
    v = np.concatenate([x, y])
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [0.5, 99.5])
    pad = 0.05 * (hi - lo)
    return lo - pad, hi + pad


def grid(pdf, X, Y, labels, title, xlab, ylab, idx):
    fig, axes = plt.subplots(4, 4, figsize=(11, 11))
    for ax, i in zip(axes.flat, idx):
        x, y = X[:, i], Y[:, i]
        lo, hi = lims(x, y)
        ax.scatter(x, y, s=4, alpha=0.35, edgecolors='none')
        ax.plot([lo, hi], [lo, hi], 'k:', lw=0.7)
        h = huber(x, y)
        if np.isfinite(h['slope']):
            xx = np.array([lo, hi])
            ax.plot(xx, h['intercept'] + h['slope'] * xx, 'r-', lw=0.8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
        ax.set_title(f'{labels[i]}\nslope {h["slope"]:.2f}, r {h["pearson"]:.2f}, '
                     f'rho {h["spearman"]:.2f}', fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axes.flat[len(idx):]:
        ax.axis('off')
    fig.supxlabel(xlab, fontsize=9)
    fig.supylabel(ylab, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def stats_table(X, Y, labels, kind, run_label):
    rows = []
    for i, lab in enumerate(labels):
        h = huber(X[:, i], Y[:, i])
        rows.append(dict(run=run_label, kind=kind, index=i + 1, label=lab,
                         nmad_diff=float(nmad(Y[:, i] - X[:, i])),
                         rms_cwfs=float(np.nanstd(X[:, i])), **h))
    return pd.DataFrame(rows)


def summary_page(pdf, st, kind, title):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True)
    for ax, key, lab in zip(axes, ['slope', 'pearson', 'spearman'],
                            ['Huber slope (dimensionless, fit per CWFS)',
                             'Pearson r (dimensionless)', 'Spearman rho (dimensionless)']):
        for run_label, mk in (('new', 's'), ('old', 'o')):
            t = st[(st.kind == kind) & (st.run == run_label)]
            if len(t):
                ax.plot(t['index'], t[key], mk, ms=4, label=run_label)
        ax.axhline(0, color='k', lw=0.5)
        ax.axhline(1 if key == 'slope' else 0, color='k', lw=0.5, ls=':')
        ax.set_ylabel(lab, fontsize=8)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel(f'{kind} index')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--visit-file', required=True)
    args = ap.parse_args()
    want = [int(x) for x in open(args.visit_file).read().split()]
    have = set(optatmo_fits.visits(VARIANT))
    visits = [v for v in want if v in have]
    A, A0 = [], []
    for v in visits:
        f = optatmo_fits.load_fit(v, VARIANT)
        A.append(f['A'][-1]); A0.append(f['A_init'])
    A, A0 = np.array(A), np.array(A0)
    dofs = optatmo_fits.load_basis(visits[0], VARIANT)['dofs']          # (34, 50)
    D, D0 = A @ dofs, A0 @ dofs
    olds = old_fits()
    oA, oA0 = [], []
    for v in visits:
        if v in olds:
            o = np.load(olds[v])
            oA.append(o['A'][-1]); oA0.append(o['A_init'])
    oA, oA0 = np.array(oA), np.array(oA0)

    vlab = [f'v{i + 1}' for i in range(A.shape[1])]
    dlab = dof_labels()
    st = pd.concat([stats_table(A0, A, vlab, 'v-mode', 'new'),
                    stats_table(oA0, oA, vlab, 'v-mode', 'old'),
                    stats_table(D0, D, dlab, 'DOF', 'new')], ignore_index=True)
    run = study_run('optatmo/psf_vs_cwfs', 'vmode_vs_cwfs')
    st.to_csv(run.path / 'stats.csv', index=False)
    n = len(visits)
    xl = 'CWFS start (ConsDB corners minus MIW, projected on the v-modes)'
    with PdfPages(run.path / 'vmode_vs_cwfs.pdf') as pdf:
        summary_page(pdf, st, 'v-mode',
                     f'FAM in-focus visits, full-stage v-modes against the CWFS start; '
                     f'new: optatmo_fits {VARIANT} ({n} visits, count); old: famcwfs_prod, '
                     f'old basis ({len(oA)} visits, count)')
        for idx in (range(0, 16), range(16, 32), range(32, 34)):
            grid(pdf, A0, A, vlab, f'{VARIANT}: v-mode amplitudes (StateEstimator units), '
                 f'{n} FAM in-focus visits (count); red: Huber fit, dotted: y = x',
                 xl, 'PSF-moment fit, full stage', list(idx))
        summary_page(pdf, st[st.run == 'new'], 'DOF',
                     f'{VARIANT}: DOFs (v-mode amplitudes times the basis DOF vectors) '
                     f'against the CWFS start, {n} visits (count)')
        for idx in (range(0, 10), range(10, 26), range(26, 30), range(30, 46),
                    range(46, 50)):
            grid(pdf, D0, D, dlab, f'{VARIANT}: DOFs (µm; hexapod tilts deg), {n} FAM '
                 f'in-focus visits (count); red: Huber fit, dotted: y = x',
                 xl, 'PSF-moment fit, full stage', list(idx))
    t = st[st.run == 'new']
    print(t[t.kind == 'v-mode'].head(12).round(3).to_string(index=False))
    print(t[t.kind == 'DOF'].head(10).round(3).to_string(index=False))
    print(f'wrote {run.path}')


if __name__ == '__main__':
    main()
