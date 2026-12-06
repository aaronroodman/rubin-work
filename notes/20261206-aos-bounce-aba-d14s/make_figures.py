"""Figures and numbers for the Danish 1.4 sparse (d14s) A–B–A bounce note.

Reads the ``bounce_aba`` product: the d14s variants (22/12 batoid, RBR 50/50 MIW and the
BLOCK-T724 camera-hexapod 5/5) and, for comparison, the Danish 1.3 (d13) 22/12 variant.
Reruns the A–B–A reduction through `rubinwork.bounce.aba` for what the product does not
hold: the per-visit DZ, the variogram, the 50/34 truncated recovery and the per-leg MC
draws. Every d14s recovery uses the fitted ``sparse_with22`` sensitivity matrix. Writes
PNG and PDF into ``figures/`` and the numbers the note quotes into
``figures/numbers.json``.

    python make_figures.py
"""
import json
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from scipy import stats

from rubinwork import aos_state
from rubinwork.bounce import aba
from rubinwork.bounce import analysis as ba
from rubinwork.bounce import legs as bl
from rubinwork.common.utils import repo_root
from rubinwork.products import bounce_aba, catalog
from rubinwork.products.bounce_aba import reader
from rubinwork.products.fitted_smatrix import reader as fsm_reader

HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE / 'figures'
PARAM_SET = 'danish_1_4_sparse'
V22 = 'd14s-batoid-22_12'
VRBR = 'd14s-A_50_50_i_rbr_fsm_with22-rbr_50_50'
VROT = 'd14s-batoid-T724-cam_5_5'
V22_D13 = 'd13-batoid-22_12'
D13_NUMBERS = HERE.parent / '20261122-aos-bounce-aba' / 'figures' / 'numbers.json'
NIGHT_COLOR = {20260418: 'C0', 20260419: 'C1', 20260513: 'C2', 20260709: 'C3',
               20260711: 'C4', 20260713: 'C5'}
SCHEME_COLOR = {'50/34': 'C3', 'RBR 50/50': 'C1', '22/12': 'C0'}
NUM = {}


def save(fig, name):
    fig.savefig(FIG / f'{name}.png', dpi=130, bbox_inches='tight')
    fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    print('wrote', name)


def xoff(legs):
    """Small horizontal offset so the three 40 deg nights do not overlap, deg."""
    off = np.zeros(len(legs))
    for b, g in legs.groupby('b_elev_deg'):
        if len(g) > 1:
            off[g.index] = np.linspace(-0.8, 0.8, len(g))
    return legs.b_elev_deg.to_numpy() + off


# ---------------------------------------------------------------- reduction inputs
def setup(variant):
    vc = reader.variant_config(variant)
    cfg = bl.resolve_config(PARAM_SET, None,
                            analysis_config=repo_root() / 'aos' / 'analysis_config.yaml')
    prod, pvar = reader.fits_input(variant)
    ft = ba.load_fit_table(catalog.path(prod, pvar) / 'fits.parquet', cfg,
                           min_detectors=int(vc['min_detectors']))
    bounce = next(x for x in cfg['bounces'] if x['name'] == vc['bounce'])
    visits, pairs, legs = aba.leg_tables(ft, bounce, cfg['fit_prefix'], list(vc['day_obs']))
    legs = legs.rename(columns={'b_value_deg': 'b_elev_deg'})
    ofc_dir = fsm_reader.ofc_config_dir(*reader.fitted_smatrix(variant))
    return vc, cfg, ft, bounce, visits, pairs, legs, ofc_dir


def recovery_50_34(cfg, ofc_dir):
    """The default 50-DOF, 34-mode truncated recovery, as an `aba.Recovery`."""
    from lsst.ts.intrinsic.wavefront.ofc_svd import build_ofc_svd
    kr = cfg['focal_k_range']
    svd = build_ofc_svd(list(cfg['pupil_j_range']), int(min(kr)), int(max(kr)),
                        int(cfg['n_keep']), n_dof=cfg['n_dof'],
                        ofc_normalization_yaml=cfg['ofc_normalization_yaml'],
                        ofc_config_dir=str(ofc_dir))
    inv_t = bl.rbr_module().invert_truncated
    P = np.array([inv_t(e, svd) for e in np.eye(len(svd.kj_grid))]).T
    se = aos_state.make_state_estimator(config_dir=str(ofc_dir), dof_set='all_50',
                                        n_modes=int(cfg['n_keep']))
    T_V = aos_state.vmodes_from_dofs(np.eye(50), se, n_modes=int(cfg['n_keep']))
    return aba.Recovery('50_34', svd, None, P, T_V, range(50))


def huber_through(x, y):
    """Huber slope of y on x with an intercept; Pearson r and Spearman rho."""
    res = sm.RLM(y, sm.add_constant(x), M=sm.robust.norms.HuberT()).fit()
    return {'slope': float(res.params[1]), 'slope_err': float(res.bse[1]),
            'r': float(stats.pearsonr(x, y)[0]), 'rho': float(stats.spearmanr(x, y)[0]),
            'n': int(len(x))}


# ---------------------------------------------------------------- figures
def fig_noise(noise, red, kj, sw13):
    sw = noise['sigma_w']
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(10, 3.6))
    common = [t for t in kj if t in sw13]
    x = np.array([sw13[t] for t in common])
    y = np.array([sw[kj.index(t)] for t in common])
    k = np.array([t[0] for t in common])
    for kk in sorted(set(k)):
        m = k == kk
        a0.plot(x[m], y[m], 'o', ms=4, label=f'k = {kk}')
    lim = [0.5 * min(x.min(), y.min()), 2 * max(x.max(), y.max())]
    a0.plot(lim, lim, color='0.6', lw=0.8)
    a0.set_xscale('log')
    a0.set_yscale('log')
    a0.set_xlim(lim)
    a0.set_ylim(lim)
    a0.set_aspect('equal')
    a0.set_xlabel('d13 white σ per visit (µm)')
    a0.set_ylabel('d14s white σ per visit (µm)')
    a0.set_title(f'White σ per DZ term, d14s against d13 ({len(common)} common terms)',
                 fontsize=9)
    a0.legend(fontsize=7, ncol=2)
    i14 = kj.index((1, 4))
    tau = np.linspace(0.5, 130, 200)
    D = 2 * sw[i14] ** 2 + red['sigma_r'] ** 2 * (tau / 10.0) ** red['alpha']
    a1.errorbar(red['lag_min'], red['D'], red['D'] * np.sqrt(2 / red['n']), fmt='o',
                color='k', label='same-setting differences')
    a1.plot(tau, D, 'C3', label=(f'2σ_W² + σ_R² (τ/10 min)^α\nσ_W = {sw[i14]:.3f} µm, '
                                  f'σ_R = {red["sigma_r"]:.3f} µm, α = {red["alpha"]:.2f}'))
    a1.set_xscale('log')
    a1.set_yscale('log')
    a1.set_xlabel('lag τ (min)')
    a1.set_ylabel('DZ(1,4) structure function D(τ) (µm²)')
    a1.set_title(f'd14s DZ(1,4) red noise: chi2/dof = {red["chi2"]:.2f}/{red["dof"]}',
                 fontsize=9)
    a1.legend(fontsize=7)
    fig.tight_layout()
    save(fig, 'fig01_noise')
    ratio = y / x
    NUM['noise'] = {'sigma_w_dz14_um': float(sw[i14]),
                    'sigma_w_dz14_d13_um': float(sw13[(1, 4)]),
                    'sigma_w_median_um': float(np.median(sw)),
                    'ratio_d14s_over_d13_median': float(np.median(ratio)),
                    'ratio_d14s_over_d13_range': [float(ratio.min()), float(ratio.max())],
                    'n_common_terms': len(common),
                    'shrink': noise['shrink'], 'sigma_r_um': red['sigma_r'],
                    'sigma_r_err_um': red['sigma_r_err'], 'alpha': red['alpha'],
                    'alpha_err': red['alpha_err'], 'red_chi2': red['chi2'],
                    'red_dof': red['dof']}


def per_leg_points(ax, legs, val, err, dx=0.0, **kw):
    x = xoff(legs) + dx
    for i, L in enumerate(legs.itertuples()):
        ax.errorbar(x[i], val[i], err[i], fmt='o', ms=4, color=NIGHT_COLOR[L.night], **kw)
    ax.axhline(0, color='0.6', lw=0.6)


def night_legend(fig, extra=()):
    h = [plt.Line2D([], [], marker='o', ls='', color=c, label=str(n))
         for n, c in NIGHT_COLOR.items()]
    fig.legend(handles=h + list(extra), loc='upper center', ncol=len(h) + len(extra),
               fontsize=8, bbox_to_anchor=(0.5, 1.02))


def leg_rows(df, legs):
    return df.set_index(['night', 'leg']).loc[list(zip(legs.night, legs.leg))]


D13_HANDLES = (plt.Line2D([], [], marker='o', ls='', color='k', label='d14s'),
               plt.Line2D([], [], marker='o', ls='', mfc='none', color='k', label='d13'))


def overlay(ax, legs, new, old):
    per_leg_points(ax, legs, new.delta.to_numpy(), new.err.to_numpy(), dx=0.35)
    x = xoff(legs) - 0.35
    for i, L in enumerate(legs.itertuples()):
        ax.errorbar(x[i], old.delta.iloc[i], old.err.iloc[i], fmt='o', ms=4, mfc='none',
                    color=NIGHT_COLOR[L.night])


def fig_dz_compare(dz, dz13, legs, terms, name, title):
    nc = 4
    nr = int(np.ceil(len(terms) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(11, 2.3 * nr), sharex=True)
    for ax, t in zip(axs.flat, terms):
        overlay(ax, legs, leg_rows(dz[dz.name == t], legs), leg_rows(dz13[dz13.name == t], legs))
        ax.set_title(f'Δ{t} (µm)', fontsize=9)
    for ax in axs.flat[len(terms):]:
        ax.set_visible(False)
    for ax in axs[-1]:
        ax.set_xlabel('B elevation (deg)')
    night_legend(fig, D13_HANDLES)
    fig.suptitle(title, fontsize=10, y=1.05)
    fig.tight_layout()
    save(fig, name)


def fig_range(res, ranges, legs, labels):
    fig, axs = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True)
    out = {}
    for ax, (sch, (r, idx)) in zip(axs, res.items()):
        rat = np.abs(np.array([x['dof'] for x in r])) / ranges[idx][None, :]
        for i, L in enumerate(legs.itertuples()):
            ax.plot(np.array(idx) + (i - 3) * 0.08, rat[i], 'o', ms=3,
                    color=NIGHT_COLOR[L.night])
        ax.axhline(1, color='k', lw=1)
        ax.set_yscale('log')
        ax.set_ylim(1e-4, 50)
        n_over = int((rat > 1).sum())
        ax.set_title(f'{sch}: {n_over} of {rat.size} (leg, DOF) values over range; '
                     f'largest |ΔDOF|/range = {rat.max():.2f}', fontsize=9)
        ax.set_ylabel('|ΔDOF| / range')
        over = sorted({labels[idx[j]] for j in np.nonzero((rat > 1).any(0))[0]},
                      key=labels.index)
        out[sch] = {'n_over': n_over, 'n': int(rat.size), 'max_ratio': float(rat.max()),
                    'max_dof': labels[idx[int(rat.max(0).argmax())]], 'dof_over': over}
    axs[-1].set_xticks(range(50))
    axs[-1].set_xticklabels(labels, rotation=90, fontsize=6)
    night_legend(fig)
    fig.tight_layout()
    save(fig, 'fig03_dof_over_range')
    NUM['range'] = out


def fig_hexapod(res, legs):
    """M2 dz against camera dz per leg, with the MC cloud, for each scheme."""
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    out = {}
    for ax, (sch, (r, idx)) in zip(axs, res.items()):
        i2, ic = list(idx).index(0), list(idx).index(5)
        out[sch] = []
        for i, L in enumerate(legs.itertuples()):
            mc = r[i]['dof_mc']
            ax.plot(mc[::5, i2], mc[::5, ic], '.', ms=1, alpha=0.3,
                    color=NIGHT_COLOR[L.night])
            ax.plot(r[i]['dof'][i2], r[i]['dof'][ic], 'o', ms=6, mec='k',
                    color=NIGHT_COLOR[L.night])
            ax.annotate(f'{L.b_elev_deg:.0f}', (r[i]['dof'][i2], r[i]['dof'][ic]),
                        fontsize=7, xytext=(4, 4), textcoords='offset points')
            out[sch].append({'night': L.night, 'leg': L.leg,
                             'm2_dz_um': float(r[i]['dof'][i2]),
                             'cam_dz_um': float(r[i]['dof'][ic]),
                             'mc_r': float(np.corrcoef(mc[:, i2], mc[:, ic])[0, 1]),
                             'sum_um': float(r[i]['dof'][i2] + r[i]['dof'][ic]),
                             'sum_err_um': float((mc[:, i2] + mc[:, ic]).std(ddof=1))})
        lim = np.abs(np.array(ax.get_xlim() + ax.get_ylim())).max()
        ax.plot([-lim, lim], [lim, -lim], color='0.6', lw=0.6)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect('equal')
        ax.set_xlabel('ΔM2_dz (µm)')
        ax.set_ylabel('ΔCam_dz (µm)')
        med_r = np.median([o['mc_r'] for o in out[sch]])
        ax.set_title(f'{sch}: median MC r = {med_r:+.2f}', fontsize=9)
    night_legend(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, 'fig04_hexapod_dz')
    NUM['hexapod_dz'] = out


def fig_power(res, legs, d13):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    w = 0.27
    out = {}
    lab = [f'{L.night}\n{L.leg}' for L in legs.itertuples()]
    for j, (sch, (r, _)) in enumerate(res.items()):
        f = np.array([(x['resid'] ** 2).sum() / (x['dz'] ** 2).sum() for x in r])
        tot = sum((x['resid'] ** 2).sum() for x in r) / sum((x['dz'] ** 2).sum() for x in r)
        ax.bar(np.arange(len(r)) + (j - 1) * w, f, w, color=SCHEME_COLOR[sch],
               label=f'{sch}: all legs {tot:.3f} (d13 {d13["power_left"][sch]["all"]:.3f})')
        out[sch] = {'per_leg': f.tolist(), 'all': float(tot)}
    ax.set_xticks(range(len(lab)))
    ax.set_xticklabels(lab, fontsize=7)
    ax.set_ylabel('ΔDZ power left after fit\n(Σ resid² / Σ ΔDZ², dimensionless)', fontsize=8)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, 'fig05_power_left')
    NUM['power_left'] = out


def fig_state_compare(st, st13, legs, names, name, title):
    nc = 5
    nr = int(np.ceil(len(names) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(12, 2.2 * nr), sharex=True)
    for ax, nm in zip(axs.flat, names):
        g = leg_rows(st[(st.kind == 'dof') & (st.name == nm)], legs)
        h = leg_rows(st13[(st13.kind == 'dof') & (st13.name == nm)], legs)
        overlay(ax, legs, g, h)
        u = g.unit.iloc[0]
        ax.set_title(f'Δ{nm} ({u.replace("um", "µm")})', fontsize=9)
    for ax in axs.flat[len(names):]:
        ax.set_visible(False)
    for ax in axs[-1]:
        ax.set_xlabel('B elevation (deg)')
    night_legend(fig, D13_HANDLES)
    fig.suptitle(title, fontsize=10, y=1.05)
    fig.tight_layout()
    save(fig, name)


def fig_vmodes(st, legs):
    fig, axs = plt.subplots(3, 4, figsize=(11, 6.6), sharex=True)
    for ax, m in zip(axs.flat, range(1, 13)):
        g = leg_rows(st[(st.kind == 'vmode') & (st['index'] == m)], legs)
        per_leg_points(ax, legs, g.delta.to_numpy(), g.err.to_numpy())
        ax.set_title(f'Δv{m}', fontsize=9)
    for ax in axs[-1]:
        ax.set_xlabel('B elevation (deg)')
    night_legend(fig)
    fig.suptitle('d14s 22/12 Δv-modes on the sparse_with22 basis (dimensionless)',
                 fontsize=10, y=1.05)
    fig.tight_layout()
    save(fig, 'fig08_vmode22')


def compare_dof(st, st13, legs, labels):
    """Per 22/12 DOF over the 7 legs: Huber slope of d14s on d13, r, rho, and pull."""
    out = {}
    for nm in labels:
        a = leg_rows(st[(st.kind == 'dof') & (st.name == nm)], legs)
        b = leg_rows(st13[(st13.kind == 'dof') & (st13.name == nm)], legs)
        fit = huber_through(b.delta.to_numpy(), a.delta.to_numpy())
        # The two use the same visits, so their noise is correlated; this pull treats
        # them as independent and so understates the significance of a difference.
        pull = (a.delta.to_numpy() - b.delta.to_numpy()) / np.hypot(a.err, b.err).to_numpy()
        out[nm] = {**fit, 'unit': a.unit.iloc[0], 'pull_rms': float(np.sqrt((pull ** 2).mean())),
                   'd14s_30': float(a.loc[(20260713, 'Elev=30')].delta),
                   'd14s_30_err': float(a.loc[(20260713, 'Elev=30')].err),
                   'd13_30': float(b.loc[(20260713, 'Elev=30')].delta),
                   'd13_30_err': float(b.loc[(20260713, 'Elev=30')].err)}
    return out


def elevation_slopes(st):
    """Error-weighted Huber slope of each 22/12 ΔDOF on (elevation - 70 deg), through zero.

    All 7 legs, the three 40 deg nights included. chi2 uses the MC errors (dof = n - 1).
    Pearson r and Spearman rho are of ΔDOF against elevation.
    """
    d = st[st.kind == 'dof']
    out = {}
    for (i, name, unit), g in d.groupby(['index', 'name', 'unit'], sort=True):
        x = g.b_elev_deg.to_numpy() - 70.0
        y, e = g.delta.to_numpy(), g.err.to_numpy()
        fit = sm.RLM(y / e, (x / e)[:, None], M=sm.robust.norms.HuberT()).fit()
        s, se = float(fit.params[0]), float(fit.bse[0])
        out[name] = {'unit': unit, 'slope_per_10deg': 10 * s, 'slope_err_per_10deg': 10 * se,
                     'chi2': float(np.sum(((y - s * x) / e) ** 2)), 'dof': len(y) - 1,
                     'r': float(stats.pearsonr(g.b_elev_deg, y)[0]),
                     'rho': float(stats.spearmanr(g.b_elev_deg, y)[0]), 'n': int(len(y))}
    return out


def chi2_40(st, kind):
    """chi2 of the three 40 deg nights about their weighted mean, per quantity (dof 2)."""
    g = st[(st.kind == kind) & (st.leg == 'Elev=40')]
    out = {}
    for nm, h in g.groupby('name', sort=False):
        w = 1 / h.err ** 2
        m = (w * h.delta).sum() / w.sum()
        out[nm] = float((((h.delta - m) / h.err) ** 2).sum())
    return out


def chi2_40_dz(dz):
    out = {}
    for nm, h in dz[dz.leg == 'Elev=40'].groupby('name', sort=False):
        w = 1 / h.err ** 2
        m = (w * h.delta).sum() / w.sum()
        out[nm] = float((((h.delta - m) / h.err) ** 2).sum())
    return out


def summarize_chi2(c):
    return {k: {'median': float(np.median(list(v.values()))),
                'frac_over_9p21': float(np.mean(np.array(list(v.values())) > 9.21)),
                'n': len(v), 'values': v} for k, v in c.items()}


# ---------------------------------------------------------------- BLOCK-T724
def rotator(ft_rot, visits, legs, st, dz, noise_cfg):
    """Rotator visit sequence and camera hexapod ΔDOF per night."""
    rot = np.asarray(ft_rot['rotator_angle'], float)
    nights = list(legs.night)
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.1])
    for c, n in enumerate(nights):
        ax = fig.add_subplot(gs[0, c * 2:(c + 1) * 2 + (1 if c == len(nights) - 1 else 0)])
        v = visits[visits.night == n].sort_values('t_min')
        for s, col, mk in (('A', 'C0', 'o'), ('B', 'C3', 's'), ('other', '0.6', '.')):
            g = v[v.setting == s]
            ax.plot(g.t_min, rot[g.row], mk, color=col, ms=4,
                    label={'A': 'A (Rot=0)', 'B': 'B (Rot=60)', 'other': 'other'}[s])
        ax.plot(v.t_min, rot[v.row], '-', color='0.8', lw=0.7, zorder=0)
        ax.set_xlabel('time since first bounce visit (min)')
        ax.set_ylabel('camera rotator angle (deg)')
        ax.set_title(f'BLOCK-T724 {n}', fontsize=9)
        ax.legend(fontsize=7)
    names = ['Cam_dz', 'Cam_dx', 'Cam_dy', 'Cam_rx', 'Cam_ry']
    rows = []
    for c, nm in enumerate(names):
        ax = fig.add_subplot(gs[1, c])
        g = st[(st.kind == 'dof') & (st.name == nm)]
        for i, r in enumerate(g.itertuples()):
            ax.errorbar(i, r.delta, r.err, fmt='o', color=f'C{i}', ms=5)
            rows.append({'night': int(r.night), 'name': nm, 'unit': r.unit,
                         'delta': float(r.delta), 'err': float(r.err)})
        w = 1 / g.err ** 2
        m = float((w * g.delta).sum() / w.sum())
        chi = float((((g.delta - m) / g.err) ** 2).sum())
        ax.axhline(0, color='0.6', lw=0.6)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([str(n) for n in g.night], fontsize=7)
        ax.set_xlim(-0.6, len(g) - 0.4)
        u = g.unit.iloc[0].replace('um', 'µm')
        ax.set_title(f'Δ{nm} ({u})\nchi2/dof = {chi:.1f}/{len(g) - 1}', fontsize=8)
    fig.suptitle('BLOCK-T724 rotator bounce, d14s camera hexapod 5/5: '
                 'visits (top) and A–B–A ΔDOF, Rot=60 minus Rot=0 (bottom)', fontsize=10)
    fig.tight_layout()
    save(fig, 'fig10_rotator')
    leg_tab = bounce_aba.load_table('aba_legs', VROT)
    NUM['rotator'] = {'dof': rows, 'legs': leg_tab.to_dict(orient='records'),
                      'noise': noise_cfg}
    rms = dz.groupby('name', sort=False).delta.apply(lambda x: np.sqrt((x ** 2).mean()))
    top = list(rms.sort_values(ascending=False).index[:8])
    fig, axs = plt.subplots(2, 4, figsize=(11, 4.6), sharex=True)
    for ax, t in zip(axs.flat, top):
        g = dz[dz.name == t]
        for i, r in enumerate(g.itertuples()):
            ax.errorbar(i - 0.1, r.delta, r.err, fmt='o', color=f'C{i}', ms=4)
            ax.errorbar(i + 0.1, r.fit, r.fit_err, fmt='_', color='k', ms=10, mew=1.5)
        ax.axhline(0, color='0.6', lw=0.6)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([str(n) for n in g.night], fontsize=7)
        ax.set_xlim(-0.6, len(g) - 0.4)
        ax.set_title(f'Δ{t} (µm)', fontsize=9)
    fig.suptitle('BLOCK-T724 A–B–A ΔDZ, the 8 terms with the largest RMS over nights (µm); '
                 'black bar = camera hexapod 5/5 fit', fontsize=10)
    fig.tight_layout()
    save(fig, 'fig11_rotator_dz')
    NUM['rotator']['dz_rms_top'] = {t: float(rms[t]) for t in top}


def fig_rotator_noise(W, visits, pairs, kj, vc):
    i14 = kj.index((1, 4))
    noise = aba.white_noise(W, pairs)
    red = aba.red_noise(W, visits, i14, noise['sigma_w'][i14], list(vc['lag_bins_min']),
                        float(vc['t0_min']))
    sw = noise['sigma_w'][i14]
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    tau = np.linspace(0.5, 130, 200)
    ax.errorbar(red['lag_min'], red['D'], red['D'] * np.sqrt(2 / red['n']), fmt='o',
                color='k', label='same-setting differences')
    ax.plot(tau, 2 * sw ** 2 + red['sigma_r'] ** 2 * (tau / 10.0) ** red['alpha'], 'C3',
            label=(f'σ_W = {sw:.3f} µm, σ_R = {red["sigma_r"]:.3f} µm, '
                   f'α = {red["alpha"]:.2f}'))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('lag τ (min)')
    ax.set_ylabel('DZ(1,4) structure function D(τ) (µm²)')
    ax.set_title(f'BLOCK-T724 DZ(1,4) red noise: chi2/dof = {red["chi2"]:.1f}/{red["dof"]}',
                 fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, 'fig12_rotator_noise')
    return {'sigma_w_dz14_um': float(sw), 'sigma_r_um': red['sigma_r'],
            'alpha': red['alpha'], 'red_chi2': red['chi2'], 'red_dof': red['dof'],
            'lag_min': np.asarray(red['lag_min']).tolist(), 'D_um2': np.asarray(red['D']).tolist(),
            'n': np.asarray(red['n']).tolist(), 'n_pairs': noise['n_pairs']}


def main():
    FIG.mkdir(exist_ok=True)
    d13 = json.loads(D13_NUMBERS.read_text())
    from lsst.ts.intrinsic.wavefront.ofc_svd import LABELS_50DOF, project_dz_table

    # ---- BLOCK-T720 elevation sweep
    vc, cfg, ft, bounce, visits, pairs, legs, ofc_dir = setup(V22)
    NUM['n_visits_after_cut'] = len(ft)
    NUM['pupil_j'] = list(cfg['pupil_j_range'])
    r22 = aba.make_recovery('22_12', cfg, ofc_config_dir=ofc_dir)
    r34 = recovery_50_34(cfg, ofc_dir)
    rrb = aba.make_recovery('rbr_50_50', cfg, ofc_config_dir=ofc_dir)
    kj = list(r22.kj)
    W = project_dz_table(ft, cfg['fit_prefix'], r22.svd)[3]
    i14 = kj.index((1, 4))
    noise = aba.white_noise(W, pairs)
    red = aba.red_noise(W, visits, i14, noise['sigma_w'][i14], list(vc['lag_bins_min']),
                        float(vc['t0_min']))
    kw = dict(n_mc=int(vc['n_mc']), seed=int(vc['seed']), t0_min=float(vc['t0_min']))
    res = {'50/34': (aba.run(W, visits, legs, r34, noise, red, i14, **kw), r34.dof_index),
           'RBR 50/50': (aba.run(W, visits, legs, rrb, noise, red, i14, **kw), rrb.dof_index),
           '22/12': (aba.run(W, visits, legs, r22, noise, red, i14, **kw), r22.dof_index)}

    # The product must agree with this rerun for the 22/12 batoid variant. The RBR
    # variant reads the MIW refit, not this table, so it is checked only through the product.
    lg22, dz22, st22, nz22 = bounce_aba.load(V22)
    d = st22[st22.kind == 'dof']
    mine = np.concatenate([x['dof'] for x in res['22/12'][0]])
    assert np.allclose(d.delta.to_numpy(), mine, rtol=1e-9, atol=1e-12), 'product mismatch'
    NUM['legs'] = lg22.to_dict(orient='records')

    _, dz13, st13, nz13 = bounce_aba.load(V22_D13)
    sw13 = {(int(r.k), int(r.j)): float(r.sigma_w_um) for r in nz13.itertuples()}
    fig_noise(noise, red, kj, sw13)

    ranges = bl.rbr_module().dof_range_vector(r34.svd)
    common = [f'DZ({k},{j})' for k, j in kj if (k, j) in sw13]
    rms = dz22.groupby('name', sort=False).delta.apply(lambda x: np.sqrt((x ** 2).mean()))
    top = [t for t in rms.sort_values(ascending=False).index if t in common][:16]
    NUM['dz_rms_top'] = {t: float(rms[t]) for t in top}
    fig_dz_compare(dz22, dz13, legs, top, 'fig02_dz_top16',
                   'A–B–A ΔDZ, the 16 common terms with the largest d14s RMS over legs (µm)')
    d = {}
    for t in common:
        a = leg_rows(dz22[dz22.name == t], legs)
        b = leg_rows(dz13[dz13.name == t], legs)
        d[t] = huber_through(b.delta.to_numpy(), a.delta.to_numpy())
    NUM['dz_compare'] = d
    NUM['dz14_d14s_vs_d13'] = {
        'd14s': leg_rows(dz22[dz22.name == 'DZ(1,4)'], legs)[['delta', 'err']].to_numpy().tolist(),
        'd13': leg_rows(dz13[dz13.name == 'DZ(1,4)'], legs)[['delta', 'err']].to_numpy().tolist()}

    fig_range(res, ranges, legs, LABELS_50DOF)
    fig_hexapod(res, legs)
    fig_power(res, legs, d13)

    hexn = [LABELS_50DOF[i] for i in r22.dof_index[:10]]
    bend = [LABELS_50DOF[i] for i in r22.dof_index[10:]]
    fig_state_compare(st22, st13, legs, hexn, 'fig06_dof22_hexapods',
                      '22/12 ΔDOF, d14s (filled) and d13 (open): M2 and camera hexapods '
                      '(translations µm, tilts deg)')
    fig_state_compare(st22, st13, legs, bend, 'fig07_dof22_bending',
                      '22/12 ΔDOF, d14s (filled) and d13 (open): M1M3 B1_1–B1_7 and '
                      'M2 B2_1–B2_5 (µm)')
    fig_vmodes(st22, legs)
    cmp = compare_dof(st22, st13, legs, hexn + bend)
    NUM['dof_compare'] = cmp
    fig_dof_compare(cmp)

    c = {'dof': chi2_40(st22, 'dof'), 'vmode': chi2_40(st22, 'vmode'), 'dz': chi2_40_dz(dz22)}
    NUM['chi2_40deg'] = summarize_chi2(c)
    NUM['elevation_slopes'] = elevation_slopes(st22)
    NUM['dof22'] = st22.to_dict(orient='records')
    NUM['rbr_resid_chi2'] = bounce_aba.load_table('aba_legs', VRBR)[
        ['night', 'leg', 'resid_chi2', 'resid_chi2_dof', 'frac_power_left']].to_dict(
            orient='records')
    NUM['resid_chi2_22'] = lg22[['night', 'leg', 'resid_chi2', 'resid_chi2_dof']].to_dict(
        orient='records')

    # ---- BLOCK-T724 rotator bounce
    vr, cfg_r, ft_r, bounce_r, visits_r, pairs_r, legs_r, ofc_r = setup(VROT)
    rr = aba.make_recovery('cam_5_5', cfg_r, ofc_config_dir=ofc_r)
    Wr = project_dz_table(ft_r, cfg_r['fit_prefix'], rr.svd)[3]
    nr = fig_rotator_noise(Wr, visits_r, pairs_r, list(rr.kj), vr)
    _, dzr, str_, _ = bounce_aba.load(VROT)
    rotator(ft_r, visits_r, legs_r, str_, dzr, nr)

    (FIG / 'numbers.json').write_text(json.dumps(NUM, indent=1, default=str))
    print('wrote numbers.json')


def fig_dof_compare(cmp):
    """d14s and d13 22/12 ΔDOF at 30 deg, each in units of its own MC error."""
    names = list(cmp)
    fig, ax = plt.subplots(figsize=(11, 3.4))
    x = np.arange(len(names))
    a = np.array([cmp[n]['d14s_30'] / cmp[n]['d14s_30_err'] for n in names])
    b = np.array([cmp[n]['d13_30'] / cmp[n]['d13_30_err'] for n in names])
    ax.bar(x - 0.2, a, 0.4, color='C0', label='d14s')
    ax.bar(x + 0.2, b, 0.4, color='0.6', label='d13')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_ylabel('ΔDOF at 30 deg / own MC σ\n(dimensionless)', fontsize=8)
    ax.set_title('22/12 ΔDOF significance, 20260713 Elev=30 minus Elev=70: ΔDOF over its own MC error',
                 fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, 'fig09_dof30_compare')


if __name__ == '__main__':
    main()
