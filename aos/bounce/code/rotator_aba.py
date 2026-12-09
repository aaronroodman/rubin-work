"""Camera rotator A-B-A bounce: camera hexapod DOF against rotator angle, all T724 nights.

Reads the ``bounce_aba`` rotator builds: BLOCK-T724 on 20260420 and 20260513 (rotator +60
against 0 deg) and the multi-angle BLOCK-T724 on 20261205-20261206 (-60, -30, +30, +60
against 0 deg), all at 70 deg elevation, on the Danish 1.4 sparse fit and the
``sparse_with22`` matrix. The camera hexapod 5/5 recovery is the main one, since the rotator
LUT covers only the camera hexapod; 22/12 is the check. Writes ``rotator_aba.pdf``,
``rotator_aba.csv`` (per night and leg) and ``rotator_aba_legs.csv`` (leg means and the
night-to-night chi2/dof) into a dated run directory.

    python aos/bounce/code/rotator_aba.py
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

VARIANTS = {  # scheme -> (old two nights, multi-angle nights)
    'cam_5_5': ('d14s-batoid-T724-cam_5_5', 'd14sr-batoid-T724multi-cam_5_5'),
    '22_12': ('d14s-batoid-T724-22_12', 'd14sr-batoid-T724multi-22_12')}
CAM = [5, 6, 7, 8, 9]
M2 = [0, 1, 2, 3, 4]
LABEL = {0: 'M2 dz', 1: 'M2 dx', 2: 'M2 dy', 3: 'M2 rx', 4: 'M2 ry',
         5: 'Cam dz', 6: 'Cam dx', 7: 'Cam dy', 8: 'Cam rx', 9: 'Cam ry'}


def unit(k):
    return 'deg' if k in (3, 4, 8, 9) else 'um'


def load(scheme):
    out = []
    for v in VARIANTS[scheme]:
        st = bounce_aba.load_table('aba_state', v)
        lg = bounce_aba.load_table('aba_legs', v)[['night', 'leg', 'n_aba', 'resid_chi2_dof']]
        st = st[st['kind'] == 'dof'].merge(lg, on=['night', 'leg'], how='left')
        st['variant'], st['scheme'] = v, scheme
        out.append(st)
    return pd.concat(out, ignore_index=True)


def leg_means(t):
    # Weighted mean over nights per (scheme, DOF, B angle), with chi2/dof between nights.
    rows = []
    for (scheme, k, b), g in t.groupby(['scheme', 'index', 'b_rot_deg']):
        w = 1.0 / g['err'] ** 2
        m = float((w * g['delta']).sum() / w.sum())
        e = float(np.sqrt(1.0 / w.sum()))
        chi2 = float((((g['delta'] - m) / g['err']) ** 2).sum())
        rows.append(dict(scheme=scheme, index=k, label=LABEL[k], unit=unit(k), b_rot_deg=b,
                         mean=m, err=e, n_nights=len(g), chi2=chi2, dof=len(g) - 1))
    return pd.DataFrame(rows)


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    setup_plotting()
    run = study_run('aos/bounce', 'rotator_aba_multi', date='20261209')
    t = pd.concat([load(s) for s in VARIANTS], ignore_index=True)
    t = t[t['index'] < 10]
    lm = leg_means(t)
    t.to_csv(run.path / 'rotator_aba.csv', index=False, float_format='%.6g')
    lm.to_csv(run.path / 'rotator_aba_legs.csv', index=False, float_format='%.6g')

    nights = sorted(t['night'].unique())
    color = {n: f'C{i}' for i, n in enumerate(nights)}
    with PdfPages(run.path / 'rotator_aba.pdf') as pdf:
        lines = ['Camera rotator A-B-A bounce, BLOCK-T724, elevation 70 deg, A = rotator 0 deg',
                 '', f'Variants: {VARIANTS}', 'Danish 1.4 sparse fit, batoid intrinsic, '
                 'sparse_with22 matrix. Delta = B - A, A interpolated in time.', '',
                 'A-B-A triplets per night and leg (n_aba) and the DZ residual chi2/dof after '
                 'the recovery:']
        for (night, leg), g in t[t['scheme'] == 'cam_5_5'].groupby(['night', 'leg']):
            r = g.iloc[0]
            lines.append(f'  {night} {leg:<8} n_aba = {int(r.n_aba):3d}   resid chi2/dof '
                         f'(cam_5_5) = {r.resid_chi2_dof:.2f}')
        for scheme in VARIANTS:
            lines += ['', f'{scheme}: weighted mean over nights +- error; chi2/dof between '
                          'nights where more than one night', f'  {"DOF":<7}'
                      + ''.join(f'{f"B = {b:+.0f} deg":>34}' for b in sorted(lm['b_rot_deg'].unique()))]
            for k in (CAM if scheme == 'cam_5_5' else CAM + M2):
                txt = f'  {LABEL[k]:<7}'
                for b in sorted(lm['b_rot_deg'].unique()):
                    r = lm[(lm['scheme'] == scheme) & (lm['index'] == k) & (lm['b_rot_deg'] == b)]
                    if not len(r):
                        txt += f'{"":>34}'
                        continue
                    r = r.iloc[0]
                    c = f' chi2/dof {r.chi2:.1f}/{r.dof}' if r.dof else ''
                    txt += f'{r["mean"]:>+11.4g} +- {r.err:<8.2g}{c:<14}'
                lines.append(txt + f'  [{unit(k)}]')
        fig = plt.figure(figsize=(17, 11))
        fig.text(0.02, 0.98, '\n'.join(lines), fontsize=6.5, va='top', family='monospace')
        pdf.savefig(fig)
        plt.close(fig)

        for scheme, ks in (('cam_5_5', CAM), ('22_12', CAM + M2)):
            fig, axs = plt.subplots(2 if len(ks) > 5 else 1, 5, figsize=(22, 8 if len(ks) > 5 else 4.5),
                                    layout='constrained', squeeze=False)
            for ax, k in zip(axs.flat, ks):
                g = t[(t['scheme'] == scheme) & (t['index'] == k)]
                for i, (night, h) in enumerate(g.groupby('night')):
                    ax.errorbar(h['b_rot_deg'] + 2.0 * (i - 1.5), h['delta'], yerr=h['err'],
                                fmt='o' if night >= 20261205 else 's', color=color[night], ms=5,
                                capsize=2, label=str(night))
                ax.plot([0.0], [0.0], 'o', mfc='none', mec='k', ms=7)
                ax.axhline(0, color='0.6', lw=0.5)
                ax.set_xlabel('camera rotator angle of B [deg]')
                ax.set_title(f'{LABEL[k]} [{unit(k)}]', fontsize=9)
            axs.flat[0].legend(fontsize=7)
            fig.suptitle(f'Rotator bounce B - A per night, {scheme} recovery: hexapod DOF against '
                         'B rotator angle (A = 0 deg, open circle); squares 2026-04/05, circles '
                         '2026-12; points offset by 2 deg per night for legibility', fontsize=10)
            pdf.savefig(fig)
            plt.close(fig)

        # cam_5_5 against 22/12 camera DOF, per night and leg.
        fig, axs = plt.subplots(1, 5, figsize=(22, 4.5), layout='constrained')
        a = t[t['scheme'] == 'cam_5_5'].set_index(['night', 'leg', 'index'])
        b = t[t['scheme'] == '22_12'].set_index(['night', 'leg', 'index'])
        j = a[['delta', 'err', 'b_rot_deg']].join(b[['delta', 'err']], rsuffix='_22', how='inner')
        for ax, k in zip(axs, CAM):
            g = j.xs(k, level='index')
            ax.errorbar(g['delta'], g['delta_22'], xerr=g['err'], yerr=g['err_22'], fmt='o', ms=4,
                        capsize=2)
            lim = np.nanmax(np.abs(np.r_[g['delta'], g['delta_22']])) * 1.1
            ax.plot([-lim, lim], [-lim, lim], color='0.6', lw=0.8)
            ax.set_xlabel(f'cam_5_5 [{unit(k)}]')
            ax.set_ylabel(f'22/12 [{unit(k)}]')
            ax.set_title(f'{LABEL[k]}: B - A, each night and leg', fontsize=9)
        fig.suptitle('Rotator bounce camera hexapod DOF: camera-only 5/5 recovery against 22/12; '
                     'line = equality', fontsize=10)
        pdf.savefig(fig)
        plt.close(fig)
    print(lm[lm['scheme'] == 'cam_5_5'].to_string(index=False, float_format=lambda v: f'{v:.4g}'))
    print(f'Wrote {run.path}')


if __name__ == '__main__':
    main()
