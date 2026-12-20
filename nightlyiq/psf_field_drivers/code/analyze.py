"""Correlate the psf_field coefficients with wavefront, pointing, airflow and thermal drivers.

Reads ``output/cache/inputs.parquet`` from ``fetch_inputs.py`` and writes one PDF and the
CSVs into a dated run directory. Four parts:

1. rotator decomposition: a = A + B·exp(iσψ) per elevation bin, A fixed to the telescope
   (Az/El), B fixed to the camera, ψ = −(90° + rotator angle), σ the coefficient spin;
2. the telescope-fixed part against tan z, per band;
3. spin-matched complex correlations with the corner wavefront (ConsDB beside Danish 1.4
   sparse, d14s) and with the 22/12 optical-state DOF;
4. the environment on what parts 1 to 3 leave: Spearman ρ all-night and within-night,
   Huber forward selection with night-grouped folds, and a variance budget.

    python nightlyiq/psf_field_drivers/code/analyze.py [--max-rows N]
"""
import argparse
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

CACHE = pathlib.Path(__file__).resolve().parents[1] / 'output' / 'cache'
RNG = np.random.default_rng(20261220)
FIELD_NORM_DEG = 1.75
#: Corner wavefront sensor field points [deg, OCS].
CORNERS = {'R00': (-1.1903, -1.1903), 'R04': (-1.1903, 1.1903),
           'R40': (1.1903, -1.1903), 'R44': (1.1903, 1.1903)}
SOURCES = {'cdb': ('cdbtot', 'ConsDB'), 'd14': ('d14tot', 'd14s')}
BANDS = ['u', 'g', 'r', 'i', 'z', 'y']
EL_BINS = [20, 40, 50, 60, 70, 80, 90]

#: Targets: name -> (field, term, spin σ, complex, units).
TARGETS = {
    'teps_a00': ('teps', 'a00', 2, True, 'arcsec^2'),
    'teps_a10': ('teps', 'a10', 1, True, 'arcsec^2'),
    'teps_a20': ('teps', 'a20', 0, True, 'arcsec^2'),
    't_a00': ('t', 'a00', 0, False, 'arcsec^2'),
    't_a10': ('t', 'a10', -1, True, 'arcsec^2'),
    't_a11': ('t', 'a11', 0, False, 'arcsec^2'),
    'coma_a00': ('coma', 'a00', 1, True, 'dimensionless'),
    'coma_a10': ('coma', 'a10', 0, True, 'dimensionless'),
    'tref_a00': ('tref', 'a00', 3, True, 'dimensionless'),
    'kurt_a00': ('kurt', 'a00', 0, False, 'dimensionless'),
    'eps_frac': ('eps', 'frac', 0, False, 'dimensionless'),
}


# ----------------------------------------------------------------------------- inputs

def target_values(d, name):
    """Target in Az/El [units of TARGETS]; complex for spin-carrying coefficients."""
    field, term, _s, cplx, _u = TARGETS[name]
    if term == 'frac':
        return d[f'pf_{field}_frac'].to_numpy(float)
    if cplx:
        return (d[f'pf_{field}_{term}_re'].to_numpy(float)
                + 1j * d[f'pf_{field}_{term}_im'].to_numpy(float))
    return d[f'pf_{field}_{term}'].to_numpy(float)


def corner_features(d, prefix):
    """Field terms of the corner wavefront [µm of wavefront, OCS].

    Complex Zernike pairs: astigmatism α = Z6 + iZ5 (spin 2), coma κ = Z8 + iZ7 (spin 1),
    trefoil τ = Z10 + iZ9 (spin 3). The sensors ride on the camera, so each corner's OCS
    field position is its rotator-zero position times exp(+i·rotator angle); that sign
    is the one that makes the design w² astigmatism independent of rotator angle.
    w = (x + iy)/1.75 deg. The four corners give α = α0 + α1·w + αm1·w̄ + α2·w²,
    exactly, and Z4 = mean + Re(conj(G)·w) plus a saddle. Returns name -> (values, spin).
    """
    w0 = np.array([complex(*CORNERS[r]) for r in CORNERS]) / FIELD_NORM_DEG
    rot = np.deg2rad(d['rotator_angle_deg'].to_numpy(float))
    w = w0[None, :] * np.exp(1j * rot[:, None])

    def z(j):
        return np.column_stack([d[f'{prefix}_z{j}_{r}'].to_numpy(float) for r in CORNERS])

    z4, z11 = z(4), z(11)
    alpha, kappa, tau = z(6) + 1j * z(5), z(8) + 1j * z(7), z(10) + 1j * z(9)
    ww = np.sum(np.abs(w0) ** 2)
    f = {
        'Z4': (z4.mean(1), 0),
        'Z4 grad G': (2 * (z4 * w).sum(1) / ww, 1),
        'Z11': (z11.mean(1), 0),
        'astig a0': (alpha.mean(1), 2),
        'astig a1 (w)': ((alpha * np.conj(w)).sum(1) / ww, 1),
        'astig am1 (wbar)': ((alpha * w).sum(1) / ww, 3),
        'astig a2 (w^2)': ((alpha * np.conj(w ** 2)).sum(1) / np.sum(np.abs(w0) ** 4), 0),
        'coma k0': (kappa.mean(1), 1),
        'tref t0': (tau.mean(1), 3),
    }
    a0, k0, z4m = f['astig a0'][0], f['coma k0'][0], f['Z4'][0]
    f.update({
        'Z4 x a0': (z4m * a0, 2),
        'k0^2': (k0 ** 2, 2),
        'Z4 x k0': (z4m * k0, 1),
        'a0 x conj(k0)': (a0 * np.conj(k0), 1),
        'Z4 x G': (z4m * f['Z4 grad G'][0], 1),
        'a0 x conj(a1)': (a0 * np.conj(f['astig a1 (w)'][0]), 1),
        'a0 x k0': (a0 * k0, 3),
        'Z4^2': (z4m ** 2, 0),
        '|a0|^2': (np.abs(a0) ** 2, 0),
        '|k0|^2': (np.abs(k0) ** 2, 0),
    })
    return f


def dof_features(d, tag):
    """22/12 optical-state DOF [µm, deg]; decentres and tilts as complex x + iy (spin 1)."""
    def c(j):
        return d.get(f'{tag}_dof{j}', pd.Series(np.nan, index=d.index)).to_numpy(float)

    return {'M2 dz': (c(0), 0), 'M2 dx+i dy': (c(1) + 1j * c(2), 1),
            'M2 rx+i ry': (c(3) + 1j * c(4), 1), 'cam dz': (c(5), 0),
            'cam dx+i dy': (c(6) + 1j * c(7), 1), 'cam rx+i ry': (c(8) + 1j * c(9), 1),
            'fwhm_cwfs': (d.get(f'{tag}_fwhm_cwfs_arcsec',
                                pd.Series(np.nan, index=d.index)).to_numpy(float), 0)}


def environment(d):
    """Scalar airflow, thermal and timing drivers [units in the column names]."""
    e = {}
    keep = [c for c in d.columns if c.startswith(('sonic', 'cam_', 'm1m3_', 'm1_', 'm3_'))
            and not c.endswith(('_n_samp', '_names'))
            and not c.startswith(('m1m3_air', 'cam_air', 'cam_hex'))]
    keep += [c for c in ('louvers_n_open', 'louvers_open_sum', 'wind_speed_ms',
                         'min_after_twilight', 'outside_temp', 'm1m3_air_temp',
                         'm2_air_temp', 'cam_air_temp', 'tma_truss_temp_pxpy',
                         'tma_truss_temp_mxmy') if c in d.columns]
    for c in keep:
        v = pd.to_numeric(d[c], errors='coerce').to_numpy(float)
        if np.isfinite(v).mean() > 0.3 and np.nanstd(v) > 0:
            e[c] = v
    if 'into_wind_deg' in d and 'wind_speed_ms' in d:
        a = np.deg2rad(d['into_wind_deg'].to_numpy(float))
        e['wind_head_ms'] = d['wind_speed_ms'].to_numpy(float) * np.cos(a)
        e['wind_cross_ms'] = d['wind_speed_ms'].to_numpy(float) * np.abs(np.sin(a))
    if 'outside_temp' in d:
        for c in ('m1m3_air_temp', 'm2_air_temp', 'cam_air_temp', 'tma_truss_temp_pxpy'):
            if c in d:
                e[f'{c}-outside'] = d[c].to_numpy(float) - d['outside_temp'].to_numpy(float)
    return e


# ----------------------------------------------------------------------------- fits

def complex_huber(y, X, n_iter=30, k=1.345):
    """Complex linear fit y = X·c by Huber IRLS on |r|; returns (c, residual)."""
    c = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(n_iter):
        r = y - X @ c
        s = 1.4826 * np.median(np.abs(r)) + 1e-30
        u = np.abs(r) / s
        wt = np.where(u <= k, 1.0, k / u)
        sw = np.sqrt(wt)
        c_new = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        if np.allclose(c_new, c, rtol=1e-6, atol=1e-12):
            c = c_new
            break
        c = c_new
    return c, y - X @ c


def real_huber(y, X):
    res = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    return res.params, y - X @ res.params


def correlate(y, x, cplx):
    """Fit y = c·x + d (Huber) and give Pearson r, Spearman ρ and n.

    Rows beyond 6 robust sigma in either variable are dropped first.
    Complex: r is |Σ ỹ·conj(x̃)| / sqrt(Σ|ỹ|²·Σ|x̃|²) (dimensionless, mean-subtracted);
    ρ is Spearman over the stacked real and imaginary parts of (c·x, y). Both x and
    conj(x) are tried, since a mirrored axis convention only shows as a conjugate.
    """
    ok = np.isfinite(y) & np.isfinite(x)
    ok[ok] = inliers(y[ok]) & inliers(x[ok])
    n = int(ok.sum())
    if n < 200:
        return None
    y, x = y[ok], x[ok]
    if not cplx:
        X = np.column_stack([x, np.ones(n)])
        p, _ = real_huber(y, X)
        return dict(n=n, slope=p[0], phase_deg=0.0, conj=False,
                    r=stats.pearsonr(x, y)[0], rho=stats.spearmanr(x, y)[0])
    best = None
    for conj in (False, True):
        xx = np.conj(x) if conj else x
        xt, yt = xx - xx.mean(), y - y.mean()
        r = np.abs(np.sum(yt * np.conj(xt))) / np.sqrt(np.sum(np.abs(yt) ** 2)
                                                       * np.sum(np.abs(xt) ** 2))
        if best is None or r > best['r']:
            best = dict(r=r, conj=conj, xx=xx)
    xx = best.pop('xx')
    c, _ = complex_huber(y, np.column_stack([xx, np.ones(n, complex)]))
    u = c[0] * xx
    rho = stats.spearmanr(np.r_[u.real, u.imag], np.r_[y.real, y.imag])[0]
    return dict(n=n, slope=np.abs(c[0]), phase_deg=np.degrees(np.angle(c[0])),
                rho=rho, **best)


def inliers(v, k=6.0):
    """Within k robust sigma of the median, per real component."""
    keep = np.ones(len(v), bool)
    for c in ((v.real, v.imag) if np.iscomplexobj(v) else (v,)):
        s = nmad(c)
        if s > 0:
            keep &= np.abs(c - np.median(c)) < k * s
    return keep


def robust_power(v):
    v = v[np.isfinite(v)]
    if np.iscomplexobj(v):
        return nmad(v.real) ** 2 + nmad(v.imag) ** 2
    return nmad(v) ** 2


# ----------------------------------------------------------------------------- parts

def part1_rotator(d, name):
    """a_AzEl = A + B·exp(iσψ) per elevation bin [target units]."""
    _f, _t, s, cplx, _u = TARGETS[name]
    y = target_values(d, name)
    psi = np.deg2rad(d['pf_psi_deg'].to_numpy(float))
    el = d['altitude_deg'].to_numpy(float)
    rows = []
    for lo, hi in zip(EL_BINS[:-1], EL_BINS[1:]):
        m = np.isfinite(y) & np.isfinite(psi) & (el >= lo) & (el < hi)
        if m.sum() < 200:
            continue
        if s == 0:
            A = np.median(y[m].real) + (1j * np.median(y[m].imag) if cplx else 0)
            rows.append(dict(target=name, el_lo=lo, el_hi=hi, n=int(m.sum()), A=np.abs(A),
                             A_phase_deg=np.degrees(np.angle(A)), B=np.nan,
                             B_phase_deg=np.nan, frac_power_B=np.nan))
            continue
        X = np.column_stack([np.ones(m.sum(), complex), np.exp(1j * s * psi[m])])
        c, r = complex_huber(y[m].astype(complex), X)
        tot = robust_power(y[m] - np.median(y[m].real) - 1j * np.median(y[m].imag))
        rows.append(dict(target=name, el_lo=lo, el_hi=hi, n=int(m.sum()), A=np.abs(c[0]),
                         A_phase_deg=np.degrees(np.angle(c[0])), B=np.abs(c[1]),
                         B_phase_deg=np.degrees(np.angle(c[1])),
                         frac_power_B=1 - robust_power(r) / tot))
    return rows


def camera_fixed(d, name):
    """Global camera-fixed term B·exp(iσψ) [target units]; 0 for σ = 0."""
    _f, _t, s, _c, _u = TARGETS[name]
    y = target_values(d, name)
    if s == 0:
        return np.zeros(len(d))
    psi = np.deg2rad(d['pf_psi_deg'].to_numpy(float))
    m = np.isfinite(y) & np.isfinite(psi)
    X = np.column_stack([np.ones(m.sum(), complex), np.exp(1j * s * psi[m])])
    c, _ = complex_huber(y[m].astype(complex), X)
    return c[1] * np.exp(1j * s * psi)


def part2_tanz(d, name, ycorr):
    """Telescope-fixed part against tan z per band: y = A0 + A1·tan z [target units]."""
    _f, _t, _s, cplx, _u = TARGETS[name]
    tanz = np.tan(np.deg2rad(90 - d['altitude_deg'].to_numpy(float)))
    rows = []
    for b in BANDS:
        m = (d['band'] == b).to_numpy() & np.isfinite(ycorr) & np.isfinite(tanz)
        if m.sum() < 200:
            continue
        X = np.column_stack([np.ones(m.sum()), tanz[m]])
        if cplx:
            c, _ = complex_huber(ycorr[m].astype(complex), X.astype(complex))
            yr = (ycorr[m] * np.exp(-1j * np.angle(c[1]))).real
        else:
            c, _ = real_huber(ycorr[m], X)
            yr = ycorr[m]
        rows.append(dict(target=name, band=b, n=int(m.sum()), A0=np.abs(c[0]),
                         A0_phase_deg=np.degrees(np.angle(c[0])), A1=np.abs(c[1]),
                         A1_phase_deg=np.degrees(np.angle(c[1])),
                         r=stats.pearsonr(tanz[m], yr)[0],
                         rho=stats.spearmanr(tanz[m], yr)[0]))
    return rows


def ocs(y, cplx):
    return np.conj(y) if cplx else y


def part3_wavefront(d, name, y_ocs, feats_by_src):
    """Spin-matched correlations of the OCS target with every feature of matching spin."""
    _f, _t, s, cplx, _u = TARGETS[name]
    rows = []
    for src, feats in feats_by_src.items():
        for fname, (x, fs) in feats.items():
            want = s if s >= 0 else -s
            xv = x if s >= 0 else np.conj(x)
            if fs != want:
                continue
            fcplx = np.iscomplexobj(xv)
            if cplx != fcplx:
                if cplx and s == 0:
                    xv = xv.astype(complex)
                elif not cplx and fcplx:
                    continue
            res = correlate(y_ocs, xv, cplx)
            if res:
                rows.append(dict(target=name, source=src, feature=fname, spin=fs, **res))
    return rows


def common_mask(feats_by_src):
    m = None
    for src in ('cdb', 'd14'):
        mm = np.isfinite(feats_by_src[f'{src} corner']['Z4'][0])
        m = mm if m is None else m & mm
    return m


def wavefront_model(y, feats):
    """Huber fit of y on the given complex/real features plus a constant; returns residual."""
    X = np.column_stack(feats + [np.ones(len(y))])
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    r = np.full(len(y), np.nan, dtype=y.dtype)
    if ok.sum() < 200:
        return r, ok
    if np.iscomplexobj(y) or np.iscomplexobj(X):
        c, rr = complex_huber(y[ok].astype(complex), X[ok].astype(complex))
        r = r.astype(complex)
    else:
        c, rr = real_huber(y[ok], X[ok])
    r[ok] = rr
    return r, ok


def forward_select(y, env, groups, max_terms=6, min_gain=0.005, n_fit=10000):
    """Huber forward selection with night-grouped 5-fold validation.

    Score: robust R² = 1 − nmad(held-out residual)² / nmad(y)² (fraction of power,
    dimensionless). Features standardized, rows with any NaN in the chosen set dropped.
    """
    names = list(env)
    chosen, score, path = [], 0.0, []
    ok0 = np.isfinite(y)
    idx = np.flatnonzero(ok0)
    if len(idx) > n_fit:
        idx = RNG.choice(idx, n_fit, replace=False)
    nights = np.unique(groups[idx])
    fold_of = {n: i % 5 for i, n in enumerate(RNG.permutation(nights))}
    fold = np.array([fold_of[g] for g in groups[idx]])
    for _ in range(max_terms):
        best = None
        for nm in names:
            if nm in chosen:
                continue
            cols = chosen + [nm]
            X = np.column_stack([env[c][idx] for c in cols])
            ok = np.all(np.isfinite(X), axis=1)
            if ok.sum() < 2000:
                continue
            Xs = (X[ok] - X[ok].mean(0)) / X[ok].std(0)
            yy, ff = y[idx][ok], fold[ok]
            res = np.empty(ok.sum())
            for k in range(5):
                tr, te = ff != k, ff == k
                if te.sum() == 0 or tr.sum() < 500:
                    res[te] = np.nan
                    continue
                p = sm.RLM(yy[tr], sm.add_constant(Xs[tr]),
                           M=sm.robust.norms.HuberT()).fit(maxiter=30).params
                res[te] = yy[te] - sm.add_constant(Xs[te], has_constant='add') @ p
            sc = 1 - nmad(res[np.isfinite(res)]) ** 2 / nmad(yy) ** 2
            if best is None or sc > best[1]:
                best = (nm, sc, int(ok.sum()))
        if best is None or best[1] - score < min_gain:
            break
        chosen.append(best[0])
        score = best[1]
        path.append(dict(step=len(chosen), feature=best[0], cv_r2=score, n=best[2]))
    return path


def within_night(v, groups):
    s = pd.Series(v)
    return (s - s.groupby(groups).transform('median')).to_numpy()


# ----------------------------------------------------------------------------- PDF

def text_page(pdf, title, lines, size=10):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.95, title, fontsize=15, weight='bold', va='top')
    fig.text(0.05, 0.89, '\n'.join(lines), fontsize=size, va='top', family='monospace')
    pdf.savefig(fig)
    plt.close(fig)


def table_lines(df, cols, fmt):
    head = ' '.join(f'{c:>{w}}' for c, (w, _f) in zip(cols, fmt))
    out = [head, '-' * len(head)]
    for _, r in df.iterrows():
        out.append(' '.join(
            f'{r[c]:>{w}{f}}' if isinstance(r[c], (float, np.floating)) else f'{str(r[c]):>{w}}'
            for c, (w, f) in zip(cols, fmt)))
    return out


def plot_rotator(pdf, p1):
    fig, axes = plt.subplots(2, 4, figsize=(11, 8.5))
    spun = [t for t in TARGETS if TARGETS[t][2] != 0]
    for ax, t in zip(axes.flat, spun):
        g = p1[p1.target == t]
        x = 0.5 * (g.el_lo + g.el_hi)
        ax.plot(x, g.A, 'o-', label='|A| telescope-fixed')
        ax.plot(x, g.B, 's-', label='|B| camera-fixed')
        ax.set_title(f'{t} (σ={TARGETS[t][2]})', fontsize=10)
        ax.set_xlabel('elevation [deg]')
        ax.set_ylabel(f'|coefficient| [{TARGETS[t][4]}]', fontsize=8)
    for ax in axes.flat[len(spun):]:
        ax.axis('off')
    axes.flat[0].legend(fontsize=8)
    fig.suptitle('Telescope-fixed |A| and camera-fixed |B| of psf_field coefficients '
                 'vs elevation (Huber, Az/El)')
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


ELEV_PANELS = (('T a00', 'pf_t_a00', 'arcsec^2'),
               ('Teps a00 e1 (+Az / -El)', 'pf_teps_a00_re', 'arcsec^2'),
               ('eps a00 e1 (+Az / -El)', 'pf_eps_a00_re', 'dimensionless'),
               ('eps a00 e2 (diagonal)', 'pf_eps_a00_im', 'dimensionless'))


def plot_elevation(pdf, d):
    """psf_field a00 terms against elevation: heat maps with Huber line, then per band."""
    el = d['altitude_deg'].to_numpy(float)
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    for ax, (lab, col, u) in zip(axes.flat, ELEV_PANELS):
        y = d[col].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(el)
        yl = np.percentile(y[ok], [0.5, 99.5])
        ax.hist2d(el[ok], y[ok], bins=[70, 70], range=[[15, 90], yl], cmap='Greys',
                  norm=matplotlib.colors.LogNorm())
        e = np.arange(15, 91, 5)
        k = np.digitize(el[ok], e)
        med = [np.median(y[ok][k == b]) if (k == b).sum() > 50 else np.nan
               for b in range(1, len(e))]
        ax.plot(0.5 * (e[1:] + e[:-1]), med, 'ro-', ms=3, lw=1.5, label='median per 5 deg')
        p, _ = real_huber(y[ok], np.column_stack([el[ok], np.ones(ok.sum())]))
        xx = np.array([15, 90])
        ax.plot(xx, p[0] * xx + p[1], 'c--', lw=1.5,
                label=f'Huber: {p[0]:+.2e} [{u}/deg]')
        r, rho = stats.pearsonr(el[ok], y[ok])[0], stats.spearmanr(el[ok], y[ok])[0]
        rows.append(dict(quantity=lab, units=u, n=int(ok.sum()), slope_per_deg=p[0],
                         at_30deg=p[0] * 30 + p[1], at_80deg=p[0] * 80 + p[1], r=r, rho=rho))
        ax.axhline(0, color='k', lw=0.5)
        ax.set_title(f'{lab}: r={r:.2f}, rho={rho:.2f}, n={ok.sum()}', fontsize=9)
        ax.set_xlabel('elevation [deg]')
        ax.set_ylabel(f'[{u}]')
        ax.legend(fontsize=7, loc='best')
    fig.suptitle('psf_field a00 (Az/El) against elevation, all bands: '
                 'heat map (log counts), median per bin, Huber line')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    e = np.arange(20, 91, 5)
    for ax, (lab, col, u) in zip(axes.flat, ELEV_PANELS):
        y = d[col].to_numpy(float)
        for b in BANDS:
            m = (d['band'] == b).to_numpy() & np.isfinite(y) & np.isfinite(el)
            if m.sum() < 500:
                continue
            k = np.digitize(el[m], e)
            med = [np.median(y[m][k == i]) if (k == i).sum() > 30 else np.nan
                   for i in range(1, len(e))]
            rho = stats.spearmanr(el[m], y[m])[0]
            ax.plot(0.5 * (e[1:] + e[:-1]), med, 'o-', ms=3, label=f'{b} rho={rho:.2f}')
        ax.axhline(0, color='k', lw=0.5)
        ax.set_title(f'{lab}: median per 5 deg bin, per band', fontsize=9)
        ax.set_xlabel('elevation [deg]')
        ax.set_ylabel(f'[{u}]')
        ax.legend(fontsize=7, ncol=2)
    fig.suptitle('psf_field a00 (Az/El) against elevation, per band')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    pdf.savefig(fig)
    plt.close(fig)
    return pd.DataFrame(rows)


def plot_tanz(pdf, d, ycorr_all):
    tanz = np.tan(np.deg2rad(90 - d['altitude_deg'].to_numpy(float)))
    names = ['t_a00', 'teps_a00', 'teps_a20', 'coma_a00', 'kurt_a00', 'tref_a00']
    fig, axes = plt.subplots(2, 3, figsize=(11, 8.5))
    edges = np.linspace(0, 1.8, 13)
    for ax, t in zip(axes.flat, names):
        y = ycorr_all[t]
        for b in BANDS:
            m = (d['band'] == b).to_numpy() & np.isfinite(y) & np.isfinite(tanz)
            if m.sum() < 500:
                continue
            yy = np.abs(y[m]) if np.iscomplexobj(y) else y[m]
            k = np.digitize(tanz[m], edges)
            med = [np.median(yy[k == i]) if (k == i).sum() > 30 else np.nan
                   for i in range(1, len(edges))]
            ax.plot(0.5 * (edges[1:] + edges[:-1]), med, 'o-', ms=3, label=b)
        lab = '|a|' if TARGETS[t][3] else 'a'
        ax.set_title(f'{t}: median {lab} per tan z bin', fontsize=10)
        ax.set_xlabel('tan z (dimensionless)')
        ax.set_ylabel(f'[{TARGETS[t][4]}]', fontsize=8)
    axes.flat[0].legend(fontsize=8, ncol=2)
    fig.suptitle('Telescope-fixed part (camera-fixed term removed) vs tan z, per band')
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_best_wavefront(pdf, d, p3, feats_by_src, y_ocs_all):
    best = (p3.sort_values('r', ascending=False).groupby(['target', 'source']).head(1))
    targets = [t for t in TARGETS if t in set(best.target)]
    src_pair = ('cdb corner', 'd14 corner')
    for chunk in (targets[:6], targets[6:]):
        if not chunk:
            continue
        fig, axes = plt.subplots(6, 2, figsize=(8.5, 11))
        for ax in axes[len(chunk):].flat:
            ax.axis('off')
        for i, t in enumerate(chunk):
            for j, src in enumerate(src_pair):
                ax = axes[i, j]
                b = best[(best.target == t) & (best.source == src)]
                if b.empty:
                    ax.axis('off')
                    continue
                b = b.iloc[0]
                x, _s = feats_by_src[src][b.feature]
                s = TARGETS[t][2]
                x = np.conj(x) if s < 0 else x
                x = np.conj(x) if b.conj else x
                y = y_ocs_all[t]
                ok = np.isfinite(x) & np.isfinite(y)
                if np.iscomplexobj(y) and np.iscomplexobj(x):
                    ph = np.exp(-1j * np.radians(b.phase_deg))
                    xx = np.r_[x[ok].real, x[ok].imag]
                    yy = np.r_[(y[ok] * ph).real, (y[ok] * ph).imag]
                elif np.iscomplexobj(y):
                    xx = x[ok].real
                    yy = (y[ok] * np.exp(-1j * np.radians(b.phase_deg))).real
                else:
                    xx, yy = x[ok].real, y[ok]
                lo = np.nanpercentile(xx, [1, 99])
                ly = np.nanpercentile(yy, [1, 99])
                ax.hexbin(xx, yy, gridsize=60, extent=(*lo, *ly), bins='log', mincnt=1,
                          cmap='viridis')
                ax.set_title(f'{t} vs {src}: {b.feature}  r={b.r:.2f} ρ={b.rho:.2f} '
                             f'n={b.n}', fontsize=7)
                ax.tick_params(labelsize=6)
        fig.suptitle('Best spin-matched corner-wavefront feature per target, ConsDB (left) '
                     'and d14s (right)\ncomplex: Re and Im stacked, target rotated by the '
                     'fitted phase; units: target as in TARGETS, wavefront um', fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        pdf.savefig(fig)
        plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-rows', type=int, default=0, help='subsample for a quick test')
    a = ap.parse_args()
    d = pd.read_parquet(CACHE / 'inputs.parquet')
    if a.max_rows and len(d) > a.max_rows:
        d = d.sample(a.max_rows, random_state=1).reset_index(drop=True)
    d = d[np.isfinite(d['altitude_deg'])].reset_index(drop=True)
    print(f'{len(d)} exposures')
    run = study_run('nightlyiq/psf_field_drivers', 'drivers')
    nights = d['day_obs'].to_numpy()

    feats_by_src = {}
    for tag, (prefix, _lab) in SOURCES.items():
        feats_by_src[f'{tag} corner'] = corner_features(d, prefix)
        feats_by_src[f'{tag} dof'] = dof_features(d, tag)
    for tag in ('cdb', 'd14'):
        feats_by_src[f'{tag} corner']['aos_fwhm' if tag == 'cdb' else 'fwhm_cwfs'] = (
            (d['aos_fwhm'].to_numpy(float) if tag == 'cdb'
             else d['d14_fwhm_cwfs_arcsec'].to_numpy(float)), 0)
    blur = d['donut_blur_fwhm'].to_numpy(float)
    feats_by_src['cdb corner']['donut_blur'] = (np.where(blur > 0, blur, np.nan), 0)
    common = common_mask(feats_by_src)
    print(f'common corner-wavefront sample: {int(common.sum())} exposures')

    p1, p2, p3, p3c, p4s, p4f, budget = [], [], [], [], [], [], []
    ycorr_all, y_ocs_all = {}, {}
    env = environment(d)
    tanz = np.tan(np.deg2rad(90 - d['altitude_deg'].to_numpy(float)))
    for t, (_f, _term, s, cplx, units) in TARGETS.items():
        y = target_values(d, t)
        if np.isfinite(y).sum() < 1000:
            continue
        p1 += part1_rotator(d, t)
        cam = camera_fixed(d, t)
        ycorr = y - cam if cplx else y
        ycorr_all[t] = ycorr
        p2 += part2_tanz(d, t, ycorr)
        y_ocs = ocs(y, cplx)
        y_ocs_all[t] = y_ocs
        p3 += part3_wavefront(d, t, y_ocs, feats_by_src)
        yc = np.where(common, y_ocs, np.nan)
        p3c += part3_wavefront(d, t, yc, {k: v for k, v in feats_by_src.items()
                                          if k.endswith('corner')})

        # Variance budget and environment residual, in OCS.
        tot = robust_power(y_ocs)
        band_dummies = [(d['band'] == b).to_numpy(float) for b in BANDS[1:]]
        stage1 = ([np.conj(np.exp(1j * s * np.deg2rad(d['pf_psi_deg'].to_numpy(float))))]
                  if s != 0 else [])
        X1 = stage1 + [tanz] + band_dummies
        r1, _ = wavefront_model(y_ocs, X1)
        rows = [p for p in p3 if p['target'] == t and p['source'].endswith('corner')]
        if rows:
            src = max(rows, key=lambda p: p['r'])['source']
            rows = [p for p in rows if p['source'] == src]
        best = sorted(rows, key=lambda p: -p['r'])[:3]
        X2 = list(X1)
        for b in best:
            x, _sp = feats_by_src[b['source']][b['feature']]
            x = np.conj(x) if s < 0 else x
            X2.append(np.conj(x) if b['conj'] else x)
        r2, _ = wavefront_model(y_ocs, X2)
        budget.append(dict(target=t, units=units, n=int(np.isfinite(y_ocs).sum()),
                           rms_total=np.sqrt(tot),
                           frac_rot_tanz_band=1 - robust_power(r1) / tot,
                           frac_plus_wavefront=1 - robust_power(r2) / tot,
                           wavefront_terms='; '.join(f"{b['source']}:{b['feature']}"
                                                     for b in best)))
        comps = [('re', r2.real), ('im', r2.imag)] if cplx else [('', r2.real)]
        for cname, rr in comps:
            tag = f'{t}_{cname}' if cname else t
            for nm, v in env.items():
                ok = np.isfinite(rr) & np.isfinite(v)
                if ok.sum() < 1000:
                    continue
                wr, wv = within_night(rr, nights), within_night(v, nights)
                okw = ok & np.isfinite(wr) & np.isfinite(wv)
                p4s.append(dict(target=tag, driver=nm, n=int(ok.sum()),
                                rho_all=stats.spearmanr(v[ok], rr[ok])[0],
                                r_all=stats.pearsonr(v[ok], rr[ok])[0],
                                rho_within=stats.spearmanr(wv[okw], wr[okw])[0]))
            ranked = sorted((p for p in p4s if p['target'] == tag),
                            key=lambda p: -abs(p['rho_within']))[:15]
            path = forward_select(rr, {p['driver']: env[p['driver']] for p in ranked},
                                  nights)
            for p in path:
                p4f.append(dict(target=tag, **p))
            if path:
                budget[-1][f'frac_env_cv_{cname or "real"}'] = path[-1]['cv_r2']
        print(f'{t}: done', flush=True)

    p1, p2, p3, p3c = map(pd.DataFrame, (p1, p2, p3, p3c))
    p4s, p4f, budget = map(pd.DataFrame, (p4s, p4f, budget))
    for nm, df in (('rotator', p1), ('tanz', p2), ('wavefront', p3),
                   ('wavefront_common', p3c), ('env_spearman', p4s),
                   ('env_forward', p4f), ('budget', budget)):
        df.to_csv(run.path / f'{nm}.csv', index=False)

    write_pdf(run, d, p1, p2, p3, p3c, p4s, p4f, budget, feats_by_src, ycorr_all,
              y_ocs_all, int(common.sum()))
    print(run.path)


def write_pdf(run, d, p1, p2, p3, p3c, p4s, p4f, budget, feats_by_src, ycorr_all,
              y_ocs_all, n_common):
    best = (p3.sort_values('r', ascending=False).groupby(['target', 'source']).head(1)
            .pivot(index='target', columns='source', values=['feature', 'r', 'n']))
    with PdfPages(run.path / 'psf_field_drivers.pdf') as pdf:
        lines = [f'{len(d)} exposures, day_obs {d.day_obs.min()} to {d.day_obs.max()}; '
                 f'{n_common} with both ConsDB and d14s corner wavefronts.', '',
                 'Variance budget (fractions of robust power = nmad^2, dimensionless):', '']
        cols = ['target', 'n', 'rms_total', 'frac_rot_tanz_band', 'frac_plus_wavefront']
        cols += [c for c in budget.columns if c.startswith('frac_env')]
        lines += table_lines(budget, cols, [(9, '')] + [(7, '')] + [(10, '.4g')]
                             + [(19, '.3f')] * (len(cols) - 3))
        lines += ['', 'rms_total in target units (arcsec^2 for teps, t; dimensionless '
                  'otherwise).', 'frac_env_cv: night-grouped 5-fold robust R^2 of the '
                  'environment on what rotator, tan z, band and wavefront leave.', '',
                  'Best spin-matched corner-wavefront feature per target, complex '
                  'Pearson r (dimensionless):', '']
        for t in best.index:
            parts = []
            for src in ('cdb corner', 'd14 corner', 'cdb dof', 'd14 dof'):
                if ('feature', src) in best.columns and isinstance(best.loc[t, ('feature', src)], str):
                    parts.append(f"{src}: {best.loc[t, ('feature', src)]} "
                                 f"r={best.loc[t, ('r', src)]:.2f}")
            lines.append(f'{t:>9}  ' + ' | '.join(parts))
        text_page(pdf, 'psf_field drivers: summary', lines, size=7.5)

        text_page(pdf, 'Part 1: rotator decomposition', [
            'Each Az/El coefficient of spin sigma is fit as a = A + B exp(i sigma psi),',
            'psi = -(90 deg + rotator angle). A is fixed to the telescope, B to the camera.',
            'Complex Huber IRLS on |residual|, per elevation bin. Spin-0 terms have no B.',
            'frac_power_B: fraction of the bin robust power (nmad^2) the B term removes.'])
        plot_rotator(pdf, p1)
        sub = p1[np.isfinite(p1.B)]
        text_page(pdf, 'Part 1: table', table_lines(
            sub, ['target', 'el_lo', 'el_hi', 'n', 'A', 'A_phase_deg', 'B', 'B_phase_deg',
                  'frac_power_B'],
            [(9, ''), (5, '.0f'), (5, '.0f'), (6, ''), (9, '.4f'), (11, '.0f'), (9, '.4f'),
             (11, '.0f'), (12, '.3f')]), size=7)

        text_page(pdf, 'Ellipticity, anisotropy and size against elevation', [
            'psf_field a00 terms in Az/El (+x azimuth, +y elevation): e1 > 0 is a PSF',
            'stretched along azimuth, e1 < 0 along elevation (altitude), e2 the 45 deg',
            'diagonal. T a00 [arcsec^2] is the size, Teps a00 [arcsec^2] the anisotropy,',
            'eps a00 = about Teps/T (dimensionless). Huber line in elevation [deg];',
            'r Pearson, rho Spearman, over all exposures, then median curves per band.'])
        el_tab = plot_elevation(pdf, d)
        el_tab.to_csv(run.path / 'elevation.csv', index=False)
        text_page(pdf, 'Elevation fits', table_lines(
            el_tab, ['quantity', 'units', 'n', 'slope_per_deg', 'at_30deg', 'at_80deg', 'r',
                     'rho'],
            [(24, ''), (13, ''), (7, ''), (13, '.3e'), (9, '.4f'), (9, '.4f'), (6, '.2f'),
             (6, '.2f')]) + ['', 'slope_per_deg in units per deg; at_30deg, at_80deg: the '
                             'Huber line at elevation 30 and 80 deg, in units.'])

        text_page(pdf, 'Part 2: telescope-fixed part against tan z', [
            'The global camera-fixed term is removed; y = A0 + A1 tan z per band (Huber).',
            'Complex targets: r and rho are for the component along the fitted A1 phase.',
            'A0, A1 in target units; tan z dimensionless.'])
        plot_tanz(pdf, d, ycorr_all)
        text_page(pdf, 'Part 2: table', table_lines(
            p2, ['target', 'band', 'n', 'A0', 'A0_phase_deg', 'A1', 'A1_phase_deg', 'r',
                 'rho'],
            [(9, ''), (4, ''), (6, ''), (9, '.4f'), (12, '.0f'), (9, '.4f'), (12, '.0f'),
             (6, '.2f'), (6, '.2f')]), size=6.5)

        text_page(pdf, 'Part 3: spin-matched wavefront correlations', [
            'Targets converted to OCS (a_OCS = conj(a_AzEl)). Corner wavefront: total',
            'Zernikes, OCS, um of wavefront; astig a = Z6 + iZ5, coma k = Z8 + iZ7,',
            'trefoil t = Z10 + iZ9; field terms from the four corners at (+-1.19, +-1.19) deg.',
            'Corner OCS positions turn with the rotator: w = w(rot 0) exp(+i rot).',
            'Rows beyond 6 robust sigma in either variable are dropped before each fit.',
            'Each target is paired only with features of its spin. Complex r = |<y conj(x)>|',
            '/ (sd sd); conj=True means conj(x) fit better (a mirrored axis convention).',
            'ConsDB: ccdvisit1_quicklook corner Zernikes and v22_12__batoid__consdb_v1;',
            'd14s: cwfs_science d14-sparse_rso1224 and v22_12__miw__d14s_rso1224.',
            'Each target uses its largest overlap; the second table repeats on the common',
            'sample.'])
        plot_best_wavefront(pdf, d, p3, feats_by_src, y_ocs_all)
        top = p3.sort_values('r', ascending=False).groupby(['target', 'source']).head(3)
        top = top.sort_values(['target', 'source', 'r'], ascending=[True, True, False])
        fmt = [(9, ''), (10, ''), (17, ''), (6, ''), (6, '.2f'), (6, '.2f'), (5, ''),
               (10, '.3g'), (9, '.0f')]
        cols = ['target', 'source', 'feature', 'n', 'r', 'rho', 'conj', 'slope', 'phase_deg']
        lines = table_lines(top, cols, fmt)
        for i in range(0, len(lines), 70):
            text_page(pdf, 'Part 3: top three features per target and source', lines[i:i + 70],
                      size=6.5)
        topc = p3c.sort_values('r', ascending=False).groupby(['target', 'source']).head(1)
        text_page(pdf, 'Part 3: best feature on the common sample', table_lines(
            topc.sort_values(['target', 'source']), cols, fmt), size=7)

        text_page(pdf, 'Part 4: environment on the residuals', [
            'Residual: OCS target minus a Huber fit of camera-fixed term, tan z, band and',
            'the three best corner-wavefront features. Complex targets: Re and Im apart.',
            'Spearman rho over all exposures and within night (nightly medians removed).',
            'Forward selection: Huber, standardized drivers, night-grouped 5-fold CV,',
            'score robust R^2 = 1 - nmad(held-out residual)^2 / nmad(y)^2, 10000 exposures,'
            ' over the 15 drivers with the largest within-night |rho|.',
            'n falls when a driver with less coverage (the sonics) enters, so later',
            'steps are scored on fewer exposures.'])
        top = (p4s.assign(a=p4s.rho_within.abs()).sort_values('a', ascending=False)
               .groupby('target').head(4).sort_values(['target', 'a'], ascending=[True, False]))
        text_page(pdf, 'Part 4: largest within-night Spearman rho per target', table_lines(
            top, ['target', 'driver', 'n', 'rho_all', 'r_all', 'rho_within'],
            [(12, ''), (34, ''), (7, ''), (8, '.3f'), (8, '.3f'), (10, '.3f')]), size=6.5)
        if len(p4f):
            text_page(pdf, 'Part 4: forward selection path', table_lines(
                p4f, ['target', 'step', 'feature', 'cv_r2', 'n'],
                [(12, ''), (5, ''), (34, ''), (8, '.3f'), (7, '')]), size=7)


if __name__ == '__main__':
    main()
