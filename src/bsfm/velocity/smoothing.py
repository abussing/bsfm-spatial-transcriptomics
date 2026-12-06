"""Interweaving update for the velocity-warp smoothing parameter (experimental).

NUTS moves rho = log(lambda) jointly with NON-centered coefficients u. When a factor's data pin
some modes down sharply, that parameterization can mix slowly in rho; the CENTERED conditional
of rho given the physical coefficients beta is then cheap and well behaved. Alternating the two
(ancillarity-sufficiency interweaving) keeps mixing good in both regimes.

Centered step: hold beta fixed (so the likelihood and the warp are unchanged) and draw rho from

    p(rho | beta)  propto  N(rho; rho_mean, rho_sd^2) * lambda^(r/2) * exp(-lambda/2 * sum_j p_j beta_j^2),

r = number of penalized coefficients (both velocity components); then re-express
u_j = beta_j * sqrt(lambda p_j). Quadratic fields do not depend on lambda and are untouched.
This is an exact Gibbs update of the same posterior, written in the centered coordinates.

rho as a Gibbs block (optional): rho can instead be removed from NUTS entirely. NUTS then moves
(log vs, affine, u) given rho through `RhoFixedView`, and rho is updated by BOTH halves of the
interweaving: the non-centered conditional p(rho | u, rest) by slice sampling (`rho_given_u`;
beta moves with rho, so each slice evaluation is one likelihood value, no gradient), then the
centered step above. Both are exact Gibbs updates. This takes the rho-u funnel, which no fixed
NUTS metric can absorb, out of the geometry NUTS sees.
"""
import numpy as np
from ..sampler.flat_method_audit import slice_one


def centered_log_density(rho, energy, r, rho_mean, rho_sd):
    return -.5 * ((rho - rho_mean) / rho_sd) ** 2 + .5 * r * rho - .5 * np.exp(rho) * energy


def interweave_rho(target, q, rng, *, width=1., max_steps=16, max_shrink=256):
    q = np.asarray(q, float).copy()
    beta, _, _ = target.coefficients(q)
    mask = np.tile(target.pen_mask, 2); p = np.tile(target.p, 2)
    energy = float(np.sum(p[mask] * beta[mask] ** 2)); r = int(mask.sum())
    rho, cost = slice_one(lambda v: centered_log_density(v, energy, r, target.rho_mean, target.rho_sd),
                          q[1], rng, width=width, max_steps=max_steps, max_shrink=max_shrink)
    u = q[5:].copy()
    u[mask] = beta[mask] * np.sqrt(np.exp(rho) * p[mask])
    q[1] = rho; q[5:] = u
    return q, cost


class RhoFixedView:
    """The conditional of (log vs, affine, u) given rho: the target with coordinate 1 held fixed."""

    def __init__(self, target, rho):
        self.target, self.rho = target, float(rho)

    @property
    def calls(self):
        return self.target.calls

    @property
    def last_nugget_gradient(self):
        return self.target.last_nugget_gradient

    def full(self, r):
        return np.insert(np.asarray(r, float), 1, self.rho)

    def reduced(self, q):
        return np.delete(np.asarray(q, float), 1)

    def value_gradient(self, r, *, nugget=None, gradient=True):
        out = self.target.value_gradient(self.full(r), nugget=nugget, gradient=gradient)
        if not gradient:
            return out
        value, grad = out
        return value, np.delete(grad, 1)


def rho_given_u(target, q, rng, *, width=1., max_steps=16, max_shrink=256):
    """Exact slice update of rho from p(rho | u, rest) (non-centered: beta moves with rho)."""
    q = np.asarray(q, float).copy()

    def log_density(rho):
        trial = q.copy(); trial[1] = rho
        return target.value_gradient(trial, gradient=False)

    q[1], cost = slice_one(log_density, q[1], rng, width=width, max_steps=max_steps, max_shrink=max_shrink)
    return q, cost
