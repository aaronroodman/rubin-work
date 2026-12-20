"""PSF shape against elevation, rotator angle, azimuth and angle into the wind.

Targets, per exposure, from existing value-added columns only:

- ``psf_shape``: medians over 189 CCDs of ε1 and ε2 (Az/El), the modulus of the two
  medians, and the median of per-CCD |ε|;
- ``psf_field`` a00 terms (about the mean over 181 CCDs) of ε, Tε, coma, trefoil and e4,
  components in Az/El and in the pixel frame (rotated by exp(−isψ)) and modulus; kurtosis
  and T a00 and the ε fit fraction;
- every other ``psf_field`` coefficient, real and imaginary parts and modulus.

Drivers: elevation [deg], rotator angle [deg] (ConsDB physical_rotator_angle), azimuth
[deg] and angle into the wind [deg] (value-added ``into_wind_deg``).

Statistics, per target and driver:

- elevation and rotator: Pearson r and Spearman ρ over all exposures and within night
  (nightly medians removed from both);
- all four drivers, harmonic: Huber fit y = c + a·cos(kφ) + b·sin(kφ), k = 1 (k = spin for
  the rotator when the target carries spin), amplitude hypot(a, b), phase, and the fraction
  of robust power (nmad², dimensionless) it removes;
- joint: one Huber fit of y on elevation, rotator angle and the cos/sin of azimuth and
  angle into the wind, standardized coefficients, and its fraction of robust power.

    python nightlyiq/psf_field_drivers/code/pointing.py
"""
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import stats  # noqa: E402

from rubinwork.common import study_run  # noqa: E402
from rubinwork.common.utils import nmad  # noqa: E402
from rubinwork.products.value_added import reader  # noqa: E402

CACHE = pathlib.Path(__file__).resolve().parents[1] / 'output' / 'cache'
DRIVERS = {'elevation': ('altitude_deg', 'elevation [deg]'),
           'rotator': ('rotator_angle_deg', 'rotator angle [deg]'),
           'azimuth': ('azimuth_deg', 'azimuth [deg]'),
           'into_wind': ('into_wind_deg', 'angle into the wind [deg]')}
SPIN = {'eps': 2, 'teps': 2, 'coma': 1, 'tref': 3, 'e4': 2}
UNITS = {'eps': '', 'teps': 'arcsec^2', 'coma': '', 'tref': '', 'e4': '', 'kurt': '',
         't': 'arcsec^2'}
N_FIT = 40000
RNG = np.random.default_rng(20261220)


PSF_SHAPE = ('psf_e1_azel_p50', 'psf_e2_azel_p50', 'psf_e_azel_p50')


def psf_shape():
    """Value-added ``psf_shape`` medians over 189 CCDs, Az/El, no Jacobian."""
    con = reader.open_db(reader.catalog_db_path(build='live'))
    try:
        return con.execute(f'SELECT visit_id, {", ".join(PSF_SHAPE)} '
                           f'FROM visit_telemetry').df()
    finally:
        con.close()


def load():
    d = pd.read_parquet(CACHE / 'inputs.parquet').merge(psf_shape(), on='visit_id', how='left')
    return d[np.isfinite(d['altitude_deg'])].reset_index(drop=True)


def frames(t, name, z, s, u, psi):
    """Az/El components, pixel-frame components (z·exp(−isψ)) and modulus of z."""
    zp = z * np.exp(-1j * s * psi)
    t[f'{name} azel 1'], t[f'{name} azel 2'] = (z.real, s, u), (z.imag, s, u)
    t[f'{name} pix 1'], t[f'{name} pix 2'] = (zp.real, s, u), (zp.imag, s, u)
    t[f'{name} mag'] = (np.abs(z), 0, u)


def targets(d):
    """name -> (values, spin, units); units '' means dimensionless.

    The pixel frame is the Az/El value rotated by exp(−isψ), exact for psf_shape's
    component medians up to the median's non-linearity and exact for a00.
    """
    psi = np.deg2rad(d['pf_psi_deg'].to_numpy(float))
    t = {}
    frames(t, 'psf_shape eps p50', d['psf_e1_azel_p50'].to_numpy(float)
           + 1j * d['psf_e2_azel_p50'].to_numpy(float), 2, '', psi)
    t['psf_shape p50 of |e|'] = (d['psf_e_azel_p50'].to_numpy(float), 0, '')
    for q, s in SPIN.items():
        z = d[f'pf_{q}_a00_re'].to_numpy(float) + 1j * d[f'pf_{q}_a00_im'].to_numpy(float)
        frames(t, f'{q} a00', z, s, UNITS[q], psi)
    t['kurt a00'] = (d['pf_kurt_a00'].to_numpy(float), 0, '')
    t['T a00'] = (d['pf_t_a00'].to_numpy(float), 0, 'arcsec^2')
    t['eps frac'] = (d['pf_eps_frac'].to_numpy(float), 0, '')
    for col in sorted(c for c in d.columns if c.startswith('pf_') and c.endswith('_re')):
        base = col[:-3]
        field, term = base[3:].split('_', 1)
        if term == 'a00':
            continue
        s = SPIN.get(field, 0) - int(term[1]) + int(term[2])
        z = d[col].to_numpy(float) + 1j * d[base + '_im'].to_numpy(float)
        u = UNITS.get(field, '')
        t[f'psf_field {field} {term} re'] = (z.real, s, u)
        t[f'psf_field {field} {term} im'] = (z.imag, s, u)
        t[f'psf_field {field} {term} mag'] = (np.abs(z), 0, u)
    for col in ('pf_t_a11', 'pf_kurt_a11'):
        t[f'psf_field {col[3:]}'] = (d[col].to_numpy(float), 0, UNITS[col[3:].split('_')[0]])
    return t


def within_night(v, nights):
    s = pd.Series(v)
    return (s - s.groupby(nights).transform('median')).to_numpy()


def robust_frac(y, r):
    return 1 - nmad(r) ** 2 / nmad(y) ** 2


def huber(y, X):
    return sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit(maxiter=40).params


def subsample(ok):
    idx = np.flatnonzero(ok)
    return RNG.choice(idx, N_FIT, replace=False) if len(idx) > N_FIT else idx


def harmonic(y, phi_deg, k):
    ok = np.isfinite(y) & np.isfinite(phi_deg)
    if ok.sum() < 500:
        return None
    i = subsample(ok)
    ph = np.deg2rad(phi_deg[i]) * k
    X = np.column_stack([np.ones(len(i)), np.cos(ph), np.sin(ph)])
    p = huber(y[i], X)
    amp, phase = np.hypot(p[1], p[2]), np.degrees(np.arctan2(p[2], p[1])) / k
    proj = np.cos(np.deg2rad(phi_deg[ok]) * k - np.deg2rad(phase) * k)
    return dict(amp=amp, phase_deg=phase, frac=robust_frac(y[i], y[i] - X @ p),
                rho_proj=stats.spearmanr(proj, y[ok])[0], n_h=int(ok.sum()))


def joint(y, d):
    cols = {'elevation': d['altitude_deg'].to_numpy(float),
            'rotator': d['rotator_angle_deg'].to_numpy(float)}
    for nm in ('azimuth', 'into_wind'):
        a = np.deg2rad(d[DRIVERS[nm][0]].to_numpy(float))
        cols[f'cos {nm}'], cols[f'sin {nm}'] = np.cos(a), np.sin(a)
    X = np.column_stack(list(cols.values()))
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if ok.sum() < 500:
        return None
    i = subsample(ok)
    Xs = (X[i] - X[i].mean(0)) / X[i].std(0)
    p = huber(y[i], sm.add_constant(Xs))
    out = {f'beta {k}': v for k, v in zip(cols, p[1:])}
    out['frac_joint'] = robust_frac(y[i], y[i] - sm.add_constant(Xs) @ p)
    Xe = sm.add_constant(Xs[:, :1])
    out['frac_el_only'] = robust_frac(y[i], y[i] - Xe @ huber(y[i], Xe))
    out['n_joint'] = int(ok.sum())
    return out


def stats_table(d, tg):
    nights = d['day_obs'].to_numpy()
    rows = []
    for name, (y, s, u) in tg.items():
        if np.isfinite(y).sum() < 1000:
            continue
        row = dict(target=name, units=u or 'dimensionless', spin=s,
                   n=int(np.isfinite(y).sum()), median=np.nanmedian(y), nmad=nmad(y[np.isfinite(y)]))
        wy = within_night(y, nights)
        for dn in ('elevation', 'rotator'):
            x = d[DRIVERS[dn][0]].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            wx = within_night(x, nights)
            okw = ok & np.isfinite(wx) & np.isfinite(wy)
            row[f'r {dn}'] = stats.pearsonr(x[ok], y[ok])[0]
            row[f'rho {dn}'] = stats.spearmanr(x[ok], y[ok])[0]
            row[f'rho {dn} within'] = stats.spearmanr(wx[okw], wy[okw])[0]
        for dn, (col, _l) in DRIVERS.items():
            k = abs(s) if (dn == 'rotator' and s != 0 and not name.endswith('mag')) else 1
            h = harmonic(y, d[col].to_numpy(float), k)
            if h:
                for kk, v in h.items():
                    row[f'{kk} {dn}'] = v
        j = joint(y, d)
        if j:
            row.update(j)
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- PDF

def text_page(pdf, title, lines, size=9):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.04, 0.95, title, fontsize=14, weight='bold', va='top')
    fig.text(0.04, 0.90, '\n'.join(lines), fontsize=size, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)


SHORT = {'rho elevation': 'rho_el', 'rho elevation within': 'rho_el_wn',
         'rho rotator': 'rho_rot', 'rho rotator within': 'rho_rot_wn',
         'frac azimuth': 'f_az', 'frac into_wind': 'f_wind', 'frac rotator': 'f_rot',
         'frac_el_only': 'f_el', 'frac_joint': 'f_joint', 'beta elevation': 'b_el',
         'beta rotator': 'b_rot', 'beta cos azimuth': 'b_cos_az', 'beta sin azimuth': 'b_sin_az',
         'beta cos into_wind': 'b_cos_wnd', 'beta sin into_wind': 'b_sin_wnd'}
LEGEND = ['rho_el, rho_rot: Spearman rho against elevation, rotator angle; _wn: within night',
          '  (nightly medians removed). f_*: fraction of robust power (nmad^2, dimensionless)',
          '  removed by a Huber fit: f_az, f_wind: c + a cos(phi) + b sin(phi) in azimuth, angle',
          '  into the wind; f_rot: the same in k x rotator angle, k = spin (1 for moduli);',
          '  f_el: linear in elevation; f_joint: elevation, rotator angle, cos/sin azimuth and',
          '  cos/sin angle into the wind together. pix: CCD pixel frame; azel: Az/El frame.']


def fmt_table(df, cols, widths):
    out = [' '.join(f'{SHORT.get(c, c)[:w]:>{w}}' for c, w in zip(cols, widths))]
    out.append('-' * len(out[0]))
    for _, r in df.iterrows():
        cells = []
        for c, w in zip(cols, widths):
            v = r[c]
            cells.append(f'{v:>{w}.3f}' if isinstance(v, (float, np.floating))
                         else f'{str(v)[:w]:>{w}}')
        out.append(' '.join(cells))
    return out


def heat_page(pdf, d, tg, names, title):
    fig, axes = plt.subplots(len(names), 4, figsize=(11, 2.3 * len(names) + 0.8),
                             squeeze=False)
    for i, nm in enumerate(names):
        y, _s, u = tg[nm]
        for j, (dn, (col, lab)) in enumerate(DRIVERS.items()):
            ax = axes[i, j]
            x = d[col].to_numpy(float)
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() < 500:
                ax.axis('off')
                continue
            xl = np.percentile(x[ok], [0.5, 99.5])
            yl = np.percentile(y[ok], [0.5, 99.5])
            ax.hist2d(x[ok], y[ok], bins=[50, 50], range=[xl, yl], cmap='Greys',
                      norm=matplotlib.colors.LogNorm())
            e = np.linspace(*xl, 21)
            k = np.digitize(x[ok], e)
            med = [np.median(y[ok][k == b]) if (k == b).sum() > 50 else np.nan
                   for b in range(1, len(e))]
            ax.plot(0.5 * (e[1:] + e[:-1]), med, 'r-', lw=1.5)
            rho = stats.spearmanr(x[ok], y[ok])[0]
            ax.set_title(f'{nm}  ρ={rho:.2f}', fontsize=7)
            ax.tick_params(labelsize=6)
            if i == len(names) - 1:
                ax.set_xlabel(lab, fontsize=7)
            if j == 0:
                ax.set_ylabel(f'[{u or "dimensionless"}]', fontsize=7)
    fig.suptitle(title + '; red: median per bin', fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    pdf.savefig(fig)
    plt.close(fig)


def el_rot_page(pdf, d, tg, names):
    fig, axes = plt.subplots(2, 3, figsize=(11, 8.5))
    el, rot = d['altitude_deg'].to_numpy(float), d['rotator_angle_deg'].to_numpy(float)
    eb, rb = np.arange(20, 91, 5), np.arange(-90, 91, 10)
    for ax, nm in zip(axes.flat, names):
        y = tg[nm][0]
        ok = np.isfinite(y) & np.isfinite(el) & np.isfinite(rot)
        s = stats.binned_statistic_2d(rot[ok], el[ok], y[ok], 'median', bins=[rb, eb])
        n = stats.binned_statistic_2d(rot[ok], el[ok], y[ok], 'count', bins=[rb, eb])
        img = np.where(n.statistic >= 30, s.statistic, np.nan).T
        lim = np.nanpercentile(np.abs(img), 99) if np.isfinite(img).any() else 1
        pos = nm.endswith('mag') or '|e|' in nm
        cm = 'viridis' if pos else 'RdBu_r'
        vmin = 0 if pos else -lim
        im = ax.pcolormesh(rb, eb, img, cmap=cm, vmin=vmin, vmax=lim)
        fig.colorbar(im, ax=ax, label='median [dimensionless]')
        ax.set_title(nm, fontsize=9)
        ax.set_xlabel('rotator angle [deg]')
        ax.set_ylabel('elevation [deg]')
    fig.suptitle('Median of the psf_shape median ε per (rotator angle, elevation) bin, '
                 'bins with at least 30 exposures')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)


def main():
    d = load()
    tg = targets(d)
    print(f'{len(d)} exposures, {len(tg)} targets')
    st = stats_table(d, tg)
    run = study_run('nightlyiq/psf_field_drivers', 'pointing')
    st.to_csv(run.path / 'pointing_stats.csv', index=False)

    with PdfPages(run.path / 'psf_pointing.pdf') as pdf:
        st['max |rho|'] = st[['rho elevation', 'rho rotator']].abs().max(axis=1)
        main_t = st[~st.target.str.startswith('psf_field')]
        cols = ['target', 'n', 'median', 'rho elevation', 'rho elevation within',
                'rho rotator', 'rho rotator within', 'frac rotator', 'frac azimuth',
                'frac into_wind', 'frac_el_only', 'frac_joint']
        w = [24, 7, 8] + [9] * 9
        lines = [f'{len(d)} exposures, day_obs {d.day_obs.min()} to {d.day_obs.max()}.']
        lines += LEGEND + ['', 'psf_shape eps p50: medians over 189 CCDs of e1, e2; mag is the',
                           'modulus of the two medians. "<q> a00": the psf_field constant term',
                           '(about the mean over 181 CCDs). median column in target units',
                           '(arcsec^2 for teps and T, else dimensionless):', '']
        lines += fmt_table(main_t, cols, w)
        text_page(pdf, 'PSF shape against pointing: summary', lines, size=6.5)

        pf = st[st.target.str.startswith('psf_field')].sort_values('max |rho|',
                                                                  ascending=False)
        lines = LEGEND + [''] + fmt_table(
            pf.head(60), ['target', 'n', 'rho elevation', 'rho elevation within',
                          'rho rotator', 'rho rotator within', 'frac rotator',
                          'frac azimuth', 'frac into_wind', 'frac_el_only', 'frac_joint'],
            [26, 7] + [9] * 9)
        text_page(pdf, 'psf_field coefficients, 60 with the largest |rho| against elevation '
                  'or rotator', lines, size=6.5)


        bcols = ['target', 'beta elevation', 'beta rotator', 'beta cos azimuth',
                 'beta sin azimuth', 'beta cos into_wind', 'beta sin into_wind', 'frac_joint']
        lines = ['Joint Huber fit, standardized drivers: beta is the change in the target '
                 '[target units] per 1 sd of the driver.', '']
        lines += fmt_table(main_t, bcols, [24, 10, 10, 10, 10, 10, 10, 10])
        text_page(pdf, 'Joint fit: which pointing driver carries the trend', lines, size=6.5)

        text_page(pdf, 'Ellipticity against pointing', [
            'Heat maps (log counts) of the ellipticity against the four drivers:',
            'psf_shape median eps in the pixel frame, then Az/El, then the psf_field Teps a00',
            'term in both frames. In the pixel frame a telescope-fixed ellipticity turns with',
            'the rotator; in Az/El a camera-fixed one does.',
            'Then the (rotator, elevation) map of the median eps: an elevation trend that is',
            'the same at every rotator angle in Az/El is fixed to the telescope.'])
        for nm in ('psf_shape eps p50', 'teps a00'):
            for fr in ('pix', 'azel'):
                heat_page(pdf, d, tg, [f'{nm} {fr} 1', f'{nm} {fr} 2', f'{nm} mag'],
                          f'{nm} ({fr} frame) against pointing')
        el_rot_page(pdf, d, tg, [f'psf_shape eps p50 {fr} {c}' for fr in ('pix', 'azel')
                                 for c in ('1', '2')] + ['psf_shape eps p50 mag',
                                                         'psf_shape p50 of |e|'])

        text_page(pdf, 'Higher-order moments against pointing', [
            'Modulus of the psf_field a00 terms of coma, trefoil and e4, then kurtosis and T;',
            'coma, trefoil, e4 and kurtosis exist from 202603 only.'])
        heat_page(pdf, d, tg, ['coma a00 mag', 'tref a00 mag', 'e4 a00 mag'],
                  'psf_field higher-order a00 moduli')
        heat_page(pdf, d, tg, ['kurt a00', 'T a00'], 'psf_field kurtosis and T a00')
    print(run.path)


if __name__ == '__main__':
    main()
