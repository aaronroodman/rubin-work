"""
Batched forward model + cost for the OptAtmo moment fit.

Assembles, for a set of stars, the model HSM moments as a differentiable
function of the flat parameter vector p = [dz, atm_free, moment_offsets]:

    z_i   = z0_i (MIW baseline)  +  G_i @ dz          (per-star wavefront)
    m_i   = JaxOptAtmoPSF.moments_adaptive(z_i, atm)  +  offsets
    cost  = sum_i sum_{m in fit} w_m ((d_im - m_im) / e_im)^2  / n_stars

Everything is jax; use jax.value_and_grad(cost) for the optimiser.
"""

import numpy as np
import jax
import jax.numpy as jnp

from rubinwork.optatmo.jax_optatmo import MOMENT_LABELS


class Forward:
    def __init__(self, model, layout, z0, G, data, err,
                 fit_moments, weights, reg_lambda=0.0,
                 reg_mode='vmode', G_reg=None, reg_w=None,
                 reg_form='quadratic', reg_power=2.0, reg_knee=1.0):
        self.model = model
        self.layout = layout
        self.z0 = jnp.asarray(z0)                 # (n_stars, jmax+1)
        self.G = jnp.asarray(G)                   # (n_stars, jmax+1, n_dz)
        self.n_dz = layout.n_dz

        self.d = jnp.asarray(data)                # (n_stars, 12)
        self.e = jnp.asarray(err)
        self.sel = jnp.asarray([MOMENT_LABELS.index(m) for m in fit_moments])
        self.w = jnp.asarray([weights.get(m, 1.0) for m in fit_moments])

        # static index maps for assembling atm[3] and offsets[12] from p
        self.atm_init = jnp.asarray([layout.atm_init[a]
                                     for a in ['fwhm', 'g1', 'g2']])
        self.atm_free_pos = [(['fwhm', 'g1', 'g2'].index(a), layout.n_dz + i)
                             for i, a in enumerate(layout.atm_free)]
        self.off_pos = [(MOMENT_LABELS.index(m), layout.i_off.start + i)
                        for i, m in enumerate(layout.offset_moments)]
        self.reg_lambda = float(reg_lambda)   # Tikhonov / MAP prior strength
        # reg_mode 'vmode'     -> L2 on v-mode amplitudes A
        #          'wavefront' -> Gaussian prior on the wavefront deviation
        #             G_reg @ A at field points (corners), width sigma_j:
        #             reg = lambda * mean_pt sum_j reg_w_j (G_reg[pt] @ A)_j^2
        #             with reg_w_j = 1/sigma_j^2  (0 for j not constrained).
        self.reg_mode = reg_mode
        self.G_reg = None if G_reg is None else jnp.asarray(G_reg)   # (n_pt,jmax+1,n_dz)
        self.reg_w = None if reg_w is None else jnp.asarray(reg_w)   # 1/sigma_j^2
        # penalty shape on the standardized deviation s_j = dev_j/sigma_j:
        #   'quadratic' -> sum s^2               (standard Gaussian prior)
        #   'power'     -> sum |s|^p              (p>2: flat near 0, steep past sigma)
        #   'hinge'     -> sum max(|s|-knee,0)^p  (FREE inside +/-knee*sigma, costly
        #                  outside; knee=2 => no cost until the deviation exceeds 2 sigma)
        self.reg_form = reg_form
        self.reg_power = float(reg_power)
        self.reg_knee = float(reg_knee)

    def _atm(self, p):
        atm = self.atm_init
        for ai, pi in self.atm_free_pos:
            atm = atm.at[ai].set(p[pi])
        return atm

    def _offsets(self, p):
        off = jnp.zeros(len(MOMENT_LABELS))
        for mi, pi in self.off_pos:
            off = off.at[mi].set(p[pi])
        return off

    def moments(self, p):
        dz = p[:self.n_dz]
        Z = self.z0 + jnp.einsum('skp,p->sk', self.G, dz)
        atm = self._atm(p)
        M = jax.vmap(lambda z: self.model.moments_adaptive(z, atm))(Z)
        return M + self._offsets(p)[None, :]

    def residuals(self, p):
        M = self.moments(p)
        r = (self.d[:, self.sel] - M[:, self.sel]) / self.e[:, self.sel]
        return r * jnp.sqrt(self.w)[None, :]

    def chi2(self, p):
        """Moment data term only (no regularization)."""
        r = self.residuals(p)
        return jnp.sum(r ** 2) / r.shape[0]

    def reg(self, p):
        """Regularization term only."""
        A = p[:self.n_dz]
        if self.reg_mode == 'wavefront':
            # standardized wavefront deviation s_j = dev_j/sigma_j at the corners
            dev = jnp.einsum('pjv,v->pj', self.G_reg, A)       # (n_pt, jmax+1)
            s = dev * jnp.sqrt(self.reg_w)[None, :]            # 0 where unconstrained
            if self.reg_form == 'hinge':
                pen = jnp.maximum(jnp.abs(s) - self.reg_knee, 0.0) ** self.reg_power
            elif self.reg_form == 'power':
                pen = jnp.abs(s) ** self.reg_power
            else:                                              # quadratic
                pen = s ** 2
            return self.reg_lambda * jnp.mean(jnp.sum(pen, axis=1))
        return self.reg_lambda * jnp.sum(A ** 2)              # L2 on v-modes

    def cost(self, p):
        return self.chi2(p) + self.reg(p)
