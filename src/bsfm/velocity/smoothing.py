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
