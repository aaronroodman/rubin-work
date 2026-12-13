"""A-B-A bounce results from the FAM fit and from the in-focus corner sensors, side by side.

The ``bounce_aba`` builds of the Danish 1.4 sparse fit on the ``sparse_with22`` matrix, for
the BLOCK-T720 elevation bounce (A = 70 deg) and the BLOCK-T724 rotator bounce (A = rotator
0 deg, elevation 70 deg; the 2026-04/05 nights at +60 deg and the 2026-12 nights at -60,
-30, +30 and +60 deg). Each bounce is reduced twice from the same visits and legs: from the
full-array FAM Double-Zernike fit (``source`` fam) and from the corner wavefront of the
triplet's in-focus member (``source`` cwfs). Writes one PDF per (bounce, source):
``elevation_fam.pdf``, ``elevation_cwfs.pdf``, ``rotator_fam.pdf`` and ``rotator_cwfs.pdf``,
plus ``fam_vs_cwfs.pdf`` and ``bounce_points.csv``, into a dated run directory.

    python aos/bounce/code/bounce_report.py
"""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import setup_plotting  # noqa: E402
from rubinwork.products.bounce_aba import reader as bounce_aba  # noqa: E402

# (bounce, source, scheme) -> bounce_aba variants
VARIANTS = {
    ('elevation', 'fam', '22_12'): ['d14s-batoid-22_12'],
    ('elevation', 'cwfs', '22_12'): ['d14s-cwfs-22_12'],
    ('rotator', 'fam', '22_12'): ['d14s-batoid-T724-22_12', 'd14sr-batoid-T724multi-22_12'],
    ('rotator', 'cwfs', '22_12'): ['d14s-cwfs-T724-22_12', 'd14sr-cwfs-T724multi-22_12'],
    ('rotator', 'fam', 'cam_5_5'): ['d14s-batoid-T724-cam_5_5', 'd14sr-batoid-T724multi-cam_5_5'],
    ('rotator', 'cwfs', 'cam_5_5'): ['d14s-cwfs-T724-cam_5_5', 'd14sr-cwfs-T724multi-cam_5_5'],
}
LABEL = {0: 'M2 dz', 1: 'M2 dx', 2: 'M2 dy', 3: 'M2 rx', 4: 'M2 ry',
         5: 'Cam dz', 6: 'Cam dx', 7: 'Cam dy', 8: 'Cam rx', 9: 'Cam ry',
         **{k: f'M1M3 B{k - 9}' for k in range(10, 30)},
         **{k: f'M2 B{k - 29}' for k in range(30, 50)}}
HEX = list(range(10))
BEND = [*range(10, 17), *range(30, 35)]
SOURCE_TXT = {'fam': 'FAM full-array DZ fit', 'cwfs': 'in-focus corner sensors (CWFS)'}


def unit(k):
    return 'deg' if k in (3, 4, 8, 9) else 'um'


def load(bounce, source, scheme):
    out = []
    for v in VARIANTS[(bounce, source, scheme)]:
        st = bounce_aba.load_table('aba_state', v)
        st = st[st['kind'] == 'dof'].copy()
        st['variant'], st['bounce'], st['source'], st['scheme'] = v, bounce, source, scheme
        st['b_deg'] = st['b_elev_deg'] if bounce == 'elevation' else st['b_rot_deg']
        out.append(st)
    return pd.concat(out, ignore_index=True)


def leg_means(t):
    rows = []
    for (k, b), g in t.groupby(['index', 'b_deg']):
        w = 1.0 / g['err'] ** 2
        m = float((w * g['delta']).sum() / w.sum())
        chi2 = float((((g['delta'] - m) / g['err']) ** 2).sum())
        rows.append(dict(index=k, b_deg=b, mean=m, err=float(np.sqrt(1.0 / w.sum())),
                         n_nights=len(g), chi2=chi2, dof=len(g) - 1))
    return pd.DataFrame(rows)


def summary_page(pdf, t, title, ks):
    lm = leg_means(t)
    legs = sorted(lm['b_deg'].unique())
    lines = [title, '', 'Weighted mean over nights +- error, per B position; chi2/dof between '
             'nights where more than one night.', '',
             f'  {"DOF":<10}' + ''.join(f'{f"B = {b:+.0f} deg":>32}' for b in legs)]
    for k in ks:
        txt = f'  {LABEL[k]:<10}'
        for b in legs:
            r = lm[(lm['index'] == k) & (lm['b_deg'] == b)]
            if not len(r):
                txt += f'{"":>32}'
                continue
            r = r.iloc[0]
            c = f' chi2/dof {r.chi2:.1f}/{r.dof}' if r.dof else ''
            txt += f'{r["mean"]:>+10.4g} +- {r.err:<8.2g}{c:<12}'
        lines.append(txt + f'  [{unit(k)}]')
    fig = plt.figure(figsize=(17, 11))
    fig.text(0.02, 0.98, '\n'.join(lines), fontsize=6.5, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)


def dof_page(pdf, t, ks, title, xlabel, ref):
    nights = sorted(t['night'].unique())
    ncol = 5
    nrow = int(np.ceil(len(ks) / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(22, 4.2 * nrow), layout='constrained',
                            squeeze=False)
    for ax, k in zip(axs.flat, ks):
        g = t[t['index'] == k]
        for i, night in enumerate(nights):
            h = g[g['night'] == night]
            ax.errorbar(h['b_deg'] + 1.0 * (i - (len(nights) - 1) / 2), h['delta'], yerr=h['err'],
                        fmt='o', ms=4, capsize=2, color=f'C{i}', label=str(night))
        ax.plot([ref], [0.0], 'o', mfc='none', mec='k', ms=7)
        ax.axhline(0, color='0.6', lw=0.5)
        ax.set_title(f'{LABEL[k]} [{unit(k)}]', fontsize=9)
        ax.set_xlabel(xlabel, fontsize=8)
    for ax in list(axs.flat)[len(ks):]:
        ax.axis('off')
    axs.flat[0].legend(fontsize=6)
    fig.suptitle(title, fontsize=10)
    pdf.savefig(fig)
    plt.close(fig)


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    setup_plotting()
    run = study_run('aos/bounce', 'bounce_report_fam_cwfs', date='20261213')
    allt = pd.concat([load(*key) for key in VARIANTS], ignore_index=True)
    allt.to_csv(run.path / 'bounce_points.csv', index=False, float_format='%.6g')

    for bounce, ref, xlabel in (('elevation', 70.0, 'B elevation [deg] (A = 70 deg, open circle)'),
                                ('rotator', 0.0, 'B camera rotator angle [deg] (A = 0 deg)')):
        for source in ('fam', 'cwfs'):
            with PdfPages(run.path / f'{bounce}_{source}.pdf') as pdf:
                for scheme in ('22_12', 'cam_5_5'):
                    if (bounce, source, scheme) not in VARIANTS:
                        continue
                    t = allt[(allt['bounce'] == bounce) & (allt['source'] == source)
                             & (allt['scheme'] == scheme)]
                    ks = sorted(t['index'].unique())
                    head = (f'{bounce} bounce, {SOURCE_TXT[source]}, {scheme} recovery: '
                            f'{", ".join(VARIANTS[(bounce, source, scheme)])}')
                    summary_page(pdf, t, head, ks)
                    hk = [k for k in HEX if k in ks]
                    dof_page(pdf, t, hk, f'{head}\nhexapod DOF, B - A per night', xlabel, ref)
                    bk = [k for k in BEND if k in ks]
                    if bk:
                        dof_page(pdf, t, bk, f'{head}\nbending modes, B - A per night', xlabel, ref)

    # FAM against CWFS, per (night, leg, DOF).
    with PdfPages(run.path / 'fam_vs_cwfs.pdf') as pdf:
        rows = []
        for bounce, scheme in (('elevation', '22_12'), ('rotator', '22_12'), ('rotator', 'cam_5_5')):
            a = allt[(allt['bounce'] == bounce) & (allt['scheme'] == scheme)]
            f = a[a['source'] == 'fam'].set_index(['night', 'leg', 'index'])
            c = a[a['source'] == 'cwfs'].set_index(['night', 'leg', 'index'])
            j = f[['delta', 'err', 'b_deg']].join(c[['delta', 'err']], rsuffix='_cwfs', how='inner')
            j = j.reset_index()
            ks = [k for k in HEX if k in set(j['index'])]
            fig, axs = plt.subplots(2, 5, figsize=(22, 8.5), layout='constrained', squeeze=False)
            for ax, k in zip(axs.flat, ks):
                g = j[j['index'] == k]
                ax.errorbar(g['delta'], g['delta_cwfs'], xerr=g['err'], yerr=g['err_cwfs'],
                            fmt='o', ms=4, capsize=2)
                for _, r in g.iterrows():
                    ax.annotate(f'{r.b_deg:+.0f}', (r['delta'], r['delta_cwfs']), fontsize=5,
                                xytext=(2, 2), textcoords='offset points')
                lim = 1.1 * np.nanmax(np.abs(np.r_[g['delta'], g['delta_cwfs']]))
                ax.plot([-lim, lim], [-lim, lim], color='0.6', lw=0.8)
                ax.set_xlim(-lim, lim)
                ax.set_ylim(-lim, lim)
                ax.set_xlabel(f'FAM B - A [{unit(k)}]', fontsize=8)
                ax.set_ylabel(f'CWFS B - A [{unit(k)}]', fontsize=8)
                # CWFS / FAM: weighted least-squares slope through 0, legs with FAM > 3 sigma.
                s = g[np.abs(g['delta'] / g['err']) > 3]
                if len(s):
                    w = 1.0 / (s['err_cwfs'] ** 2)
                    ratio = float((w * s['delta'] * s['delta_cwfs']).sum() / (w * s['delta'] ** 2).sum())
                    rows.append(dict(bounce=bounce, scheme=scheme, index=k, label=LABEL[k],
                                     n_legs=len(s), cwfs_over_fam=ratio))
                    ax.plot([-lim, lim], [-ratio * lim, ratio * lim], ':', color='C3', lw=1)
                    ttl = f'{LABEL[k]}: CWFS/FAM slope {ratio:+.2f} over {len(s)} legs'
                else:
                    ttl = f'{LABEL[k]}: no leg with FAM > 3 sigma'
                ax.set_title(ttl, fontsize=9)
            for ax in list(axs.flat)[len(ks):]:
                ax.axis('off')
            fig.suptitle(f'{bounce} bounce, {scheme}: B - A from the in-focus corner sensors '
                         'against the FAM full-array fit, each (night, leg), labelled with the B '
                         'position [deg]; grey = equality, red dotted = weighted slope through 0 '
                         '(legs with FAM > 3 sigma; CWFS/FAM, dimensionless)', fontsize=9)
            pdf.savefig(fig)
            plt.close(fig)
        ratios = pd.DataFrame(rows)
        ratios.to_csv(run.path / 'fam_vs_cwfs_ratios.csv', index=False, float_format='%.4g')
        lines = ['CWFS / FAM: weighted slope through 0 of CWFS B - A against FAM B - A over legs '
                 'with FAM above 3 sigma (dimensionless)', '']
        for (bounce, scheme), g in ratios.groupby(['bounce', 'scheme'], sort=False):
            lines.append(f'{bounce} bounce, {scheme}:')
            lines += [f'  {r.label:<8} {r.cwfs_over_fam:+.2f}  ({r.n_legs} legs)' for r in g.itertuples()]
            lines.append('')
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.03, 0.97, '\n'.join(lines), fontsize=8, va='top', family='monospace')
        pdf.savefig(fig)
        plt.close(fig)
    print(ratios.to_string(index=False))
    print(f'Wrote {run.path}')


if __name__ == '__main__':
    main()
