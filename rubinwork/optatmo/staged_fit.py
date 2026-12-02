"""The staged v-mode fit of one visit: MIW + v-mode wavefront + atmosphere.

Fits wavefront = MIW(OCS) + G_v @ A (v-mode amplitudes A) plus a von Kármán
atmosphere (fwhm, g1, g2) to the OCS-rotated, per-detector sub-CCD-binned HSM
moments of one visit.

A fit is a PLAN, an ordered list of STAGES. Each stage frees a subset of the
v-modes (and optionally the atmosphere) and warm-starts from the previous
stage's optimum; stage 1 starts from ``A_init``. Plans:

    full             1 stage: all v-modes + atmosphere
    focus            1 stage: v1 (focus) + atmosphere
    focus_then_full  stage 1 v1 + atmosphere, then stage 2 frees all v-modes

The minimizer is scipy L-BFGS-B (``lbfgsb``) or iminuit MIGRAD (``migrad``).
MIGRAD needs jax float64 (``jax.config.update('jax_enable_x64', True)`` before
anything is traced): at a cost of about 1e4, float32 gives only about 1e-3
absolute precision and MIGRAD stalls.
"""
from collections import namedtuple
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from rubinwork.optatmo import data_fit
from rubinwork.optatmo.fit_monitor import FitMonitor
from rubinwork.optatmo.model import Forward
from rubinwork.optatmo.vmode_fit import build_vmode_design

__all__ = ["Stage", "PLANS", "MODEL_OVERRIDES", "apply_model_overrides",
           "prepare_visit", "fit_visit", "run_migrad"]

Stage = namedtuple('Stage', 'name free_vmodes free_atm')   # free_vmodes: 'all' | [ints]
PLANS = {
    'full': [Stage('full', 'all', True)],
    'focus': [Stage('focus', [1], True)],
    'focus_then_full': [Stage('focus', [1], True), Stage('full', 'all', True)],
}

#: The forward-model settings the production fits ran with, over config.yaml.
MODEL_OVERRIDES = {'geometry': {'stamp': 24, 'oversample': 12},
                   'atmosphere': {'kernel': 'VonKarman', 'fit': ['fwhm', 'g1', 'g2']}}


def apply_model_overrides(cfg, overrides=MODEL_OVERRIDES):
    """Overlay ``overrides`` (two-level dict) onto ``cfg`` in place; returns cfg."""
    for sec, kv in (overrides or {}).items():
        cfg.setdefault(sec, {}).update(kv)
    return cfg


def run_migrad(vg, p0, bnds, mon, maxcall=200000):
    """Minimize with iminuit MIGRAD using the jax value_and_grad (exact grads).

    Records every unique evaluation into `mon` and returns a scipy-like result
    (x, fun, nfev, njev, nit, success). Bounds with lo == hi are fixed params.
    """
    from iminuit import Minuit
    last = {'k': None}

    def _both(par):
        par = np.asarray(par, float)
        key = par.tobytes()
        if key != last['k']:
            v, g = vg(jnp.asarray(par))
            last.update(k=key, v=float(v), g=np.asarray(g, float))
            mon.costs.append(float(v)); mon.params.append(par.copy())
            if mon.verbose:
                print(f'[{mon.label}] eval {len(mon.costs):4d}  cost {float(v):.6g}'
                      f'  t {mon._elapsed():6.0f}s', flush=True)
        return last

    m = Minuit(lambda p: _both(p)['v'], np.asarray(p0, float),
               grad=lambda p: _both(p)['g'])
    m.errordef = 1.0
    # Strategy 0 trusts the exact gradient and skips the numerical-Hessian probing
    # (about 2*npar evaluations before the first step, about 30x slower overall).
    m.strategy = 0
    for i, (lo, hi) in enumerate(bnds):
        lo_f = None if (lo is None or not np.isfinite(lo)) else float(lo)
        hi_f = None if (hi is None or not np.isfinite(hi)) else float(hi)
        if lo_f is not None and hi_f is not None and lo_f == hi_f:
            m.values[i] = lo_f; m.fixed[i] = True
        else:
            m.limits[i] = (lo_f, hi_f)
    m.migrad(ncall=maxcall)
    mon.iter_evals.append(len(mon.costs))
    return SimpleNamespace(x=np.array(m.values, float), fun=float(m.fval),
                           nfev=int(m.nfcn), njev=int(m.ngrad), nit=int(m.nfcn),
                           success=bool(m.valid))


def _minimize_stage(vg, p, bnds, mon, minimizer, maxiter=300):
    if minimizer == 'migrad':
        return run_migrad(vg, p, bnds, mon)
    return minimize(mon.objective(vg), p, jac=True, method='L-BFGS-B',
                    bounds=bnds, callback=mon.callback, options={'maxiter': maxiter})


def prepare_visit(stars, rot_deg, cfg, sign=1):
    """Clip, rotate to OCS and bin one visit's stars.

    Parameters
    ----------
    stars : `pandas.DataFrame` or `str`
        Per-star moments (DVCS, arcsec**n), as `psf_star_moments` writes them.
    rot_deg : `float`
        Camera rotator angle (deg) used for CCS to OCS.
    cfg : `dict`
        Fit configuration (``fit.cell_deg``, ``fit.min_n``).

    Returns
    -------
    prep, catalog : `dict`
        Per-star OCS arrays and the binned catalog `fit.assemble` takes.
    """
    prep = data_fit.load_and_prep(stars, sign=sign, rot_deg=rot_deg)
    binned = data_fit.bin_grid(prep, cell_deg=cfg['fit'].get('cell_deg', 0.10),
                               min_n=cfg['fit'].get('min_n', 3))
    return prep, data_fit.to_catalog(binned)


def fit_visit(prep, cat, basis, miw, model, layout, cfg, plan='focus_then_full',
              A_init=None, minimizer='lbfgsb', reg=None, G_reg=None, reg_w=None,
              label='fit', checkpoint=None, fp_radius=1.75):
    """Run one visit's staged fit.

    Parameters
    ----------
    prep, cat : `dict`
        From `prepare_visit`.
    basis : `dict` or `str`
        v-mode basis (`vmode_basis.vmode_basis`) or the path of its ``.npz``.
    miw : `miw.MIWCalib`
        Intrinsic wavefront.
    model : `jax_optatmo.JaxOptAtmoPSF`
    layout : `config.ParamLayout`
    cfg : `dict`
        Fit configuration, with `MODEL_OVERRIDES` applied.
    plan : `str`
        Key into `PLANS`.
    A_init : `numpy.ndarray`, optional
        Starting v-mode amplitudes (zero by default).
    reg : `dict`, optional
        ``lambda``, ``mode``, ``form``, ``power``, ``knee``; regularization is
        off when absent or ``lambda`` is 0.
    G_reg, reg_w : `numpy.ndarray`, optional
        Wavefront-mode regularization design and weights.

    Returns
    -------
    result : `dict`
        Per-stage ``A``, ``atm``, ``offsets``, ``model_mom``, ``chi2``, ``reg``,
        ``cost``, ``success``, ``mask`` (stacked over stages), plus the fit
        monitor (``monitor``) and the last stage's optimizer result (``res``).
    """
    jmax = cfg['geometry']['jmax']
    fit_moments = cfg['fit']['moments']
    weights = cfg['fit'].get('weights', {}) or {}
    reg = reg or {}
    n_v = layout.n_dz
    n_atm = len(layout.atm_free)

    G_v, _, _ = build_vmode_design(basis, cat['thx_deg'], cat['thy_deg'], jmax,
                                   fp_radius=fp_radius)
    z0 = np.nan_to_num(miw.zernikes(cat['thx_deg'], cat['thy_deg'],
                                    cat['rotator_rad'], jmax, cat['detector']))
    fwd = Forward(model, layout, z0, G_v, cat['moments'], cat['errors'],
                  fit_moments, weights, reg_lambda=float(reg.get('lambda', 0.0)),
                  reg_mode=reg.get('mode', 'vmode'), G_reg=G_reg, reg_w=reg_w,
                  reg_form=reg.get('form', 'quadratic'),
                  reg_power=float(reg.get('power', 2.0)),
                  reg_knee=float(reg.get('knee', 1.0)))
    vg = jax.jit(jax.value_and_grad(fwd.cost))

    p0 = np.array(layout.initial(), float)
    base = list(layout.bounds())
    lo = np.array([b[0] if b[0] is not None else -np.inf for b in base])
    hi = np.array([b[1] if b[1] is not None else np.inf for b in base])
    if 'fwhm' in layout.atm_free:
        med = float(np.nanmedian(np.sqrt(np.clip(prep['mom'][:, 0], 0, None)
                                         * np.log(256.0))))
        fw_i = layout.n_dz + layout.atm_free.index('fwhm')
        flo, fhi = layout.atm_bounds['fwhm']
        p0[fw_i] = min(max(med, flo), fhi)
    A_init = np.zeros(n_v) if A_init is None else np.asarray(A_init, float)
    p0[layout.i_dz] = A_init
    p0 = np.clip(p0, lo, hi)
    dz_idx = (list(range(*layout.i_dz.indices(len(p0))))
              if isinstance(layout.i_dz, slice) else list(np.atleast_1d(layout.i_dz)))
    atm_idx = [layout.n_dz + i for i in range(n_atm)]

    mon = FitMonitor(label=label, verbose=True, checkpoint=checkpoint)
    mon.start()
    p = p0.copy()
    stages = []
    stage_evals = []
    for st in PLANS[plan]:
        free_v = (set(range(1, n_v + 1)) if st.free_vmodes == 'all'
                  else set(st.free_vmodes))
        b = list(base)
        for k, i in enumerate(dz_idx):
            if (k + 1) not in free_v:
                b[i] = (float(p[i]), float(p[i]))          # frozen at the warm start
        if not st.free_atm:
            for i in atm_idx:
                b[i] = (float(p[i]), float(p[i]))
        res = _minimize_stage(vg, p, b, mon, minimizer,
                              maxiter=int(cfg.get('optimizer', {}).get('maxiter', 300)))
        p = np.array(res.x, float)
        stage_evals.append(len(mon.costs))
        chi2_s = float(fwd.chi2(jnp.asarray(p)))
        reg_s = float(fwd.reg(jnp.asarray(p)))
        stages.append(dict(
            name=st.name, A=p[layout.i_dz].copy(),
            atm=np.array([p[layout.n_dz + i] for i in range(n_atm)]),
            offsets=np.array(layout.offset_vector(p)),
            model_mom=np.array(fwd.moments(jnp.asarray(p))),
            chi2=chi2_s, reg=reg_s, cost=chi2_s + reg_s, success=bool(res.success),
            mask=np.array([(k + 1) in free_v for k in range(n_v)]), res=res))
        print(f'  [{label}] stage {st.name}: free v-modes '
              f'{"all" if st.free_vmodes == "all" else sorted(free_v)}  '
              f'cost={chi2_s + reg_s:.3f} (chi2={chi2_s:.3f}) '
              f'nit={res.nit} ok={res.success}')
    mon.stop()

    out = {k: np.stack([s[k] for s in stages])
           for k in ('A', 'atm', 'offsets', 'model_mom', 'mask')}
    out.update({k: np.array([s[k] for s in stages])
                for k in ('chi2', 'reg', 'cost', 'success')})
    out.update(stage_names=np.array([s['name'] for s in stages]),
               stage_evals=np.array(stage_evals), A_init=A_init, monitor=mon,
               res=stages[-1]['res'], atm_idx=atm_idx)
    return out
