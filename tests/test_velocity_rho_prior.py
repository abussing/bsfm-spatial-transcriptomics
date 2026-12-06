"""Priors on rho = log(lambda) for the velocity warp."""
import math
import numpy as np
import pytest
from scipy.integrate import quad
from bsfm.velocity.rho_prior import PCRhoPrior, NormalRhoPrior, from_recipe, default_rho_prior


@pytest.mark.parametrize('prior', [PCRhoPrior.from_floor(-3., .01), PCRhoPrior(.4), NormalRhoPrior(.39, 2.5)])
def test_density_cdf_gradient_and_median_are_consistent(prior):
    pdf = lambda r: math.exp(prior.logpdf(r))
    assert abs(quad(pdf, -60, 400, limit=400)[0] - 1) < 1e-8
    for r in (-4., -1., 0., 2., 6.):
        assert abs(quad(pdf, -60, r, limit=400)[0] - prior.cdf(r)) < 1e-8
        h = 1e-6
        assert abs((prior.logpdf(r + h) - prior.logpdf(r - h)) / (2 * h) - prior.grad(r)) < 1e-6
    assert abs(prior.cdf(prior.median) - .5) < 1e-12
    for level in (.01, .3, .9):
        assert abs(prior.cdf(prior.ppf(level)) - level) < 1e-12


def test_pc_calibration_statement_holds():
    p = PCRhoPrior.from_floor(-3., .01)
    assert abs(p.cdf(-3.) - .01) < 1e-12                        # P(rho < floor) = probability
    # equivalently an exponential prior on the wind scale sigma = exp(-rho / 2)
    sig = np.random.default_rng(0).exponential(1 / p.theta, 200000)
    assert abs(np.mean(-2 * np.log(sig) < -3.) - .01) < .002
    d = default_rho_prior(); assert d.kind == 'pc' and abs(d.cdf(-3.) - .01) < 1e-12


def test_pc_tails_thin_toward_rough_winds_only():
    pc, normal = PCRhoPrior.from_floor(-3., .01), NormalRhoPrior(.39, 2.5)
    assert pc.cdf(-4.) < 1e-3 < normal.cdf(-4.)                 # rough winds: double-exponential decay
    assert 1 - pc.cdf(6.) > 1 - normal.cdf(6.)                  # stiff winds (no warp) stay reachable


def test_recipe_block_must_state_every_choice():
    assert from_recipe(dict(type='pc', floor=-3., floor_probability=.01)).kind == 'pc'
    assert from_recipe(dict(type='normal', mean=.39, sd=2.5)).kind == 'normal'
    for bad in (dict(type='pc', floor=-3.), dict(type='pc', floor=-3., floor_probability=.01, extra=1),
                dict(type='normal', mean=0.), dict(type='laplace'), dict(type='pc', floor=-3., floor_probability=1.5), []):
        with pytest.raises(ValueError):
            from_recipe(bad)
