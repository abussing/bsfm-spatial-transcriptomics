"""Interweaving smoothing update (bsfm.velocity.smoothing)."""
from pathlib import Path
import numpy as np
from bsfm.velocity.geometry import ThinPlateBasis, VelocityGeometry
from bsfm.velocity.target import VelocityFactorTarget
from bsfm.velocity.smoothing import interweave_rho

FIX = Path(__file__).parent / 'fixtures' / 'velocity_basis'


def target():
    basis = ThinPlateBasis(FIX / 'k16_m3')
    s = np.loadtxt(FIX / 'cells.csv', delimiter=',', skiprows=1)[:60]
    t = VelocityFactorTarget(VelocityGeometry(s, basis), genes=10, types=2, rho_mean=np.log(50.), rho_sd=1.5)
    rng = np.random.default_rng(0); u = rng.uniform(.5, 2, 60)
    t.set_context(u, rng.normal(size=60) * u, penalty=3., nugget=-1.)
    return t


def test_centered_step_leaves_warp_and_likelihood_unchanged():
    t = target(); rng = np.random.default_rng(3)
    q = np.r_[-.3, np.log(80.), 0., 0., 0., rng.normal(0, .4, t.dimension - 5)]
    q2, _ = interweave_rho(t, q, rng)
    np.testing.assert_allclose(t.coefficients(q2)[0], t.coefficients(q)[0], atol=1e-12)
    prior = lambda qq: t.prior(qq, t.nugget)[0]
    np.testing.assert_allclose(t.value_gradient(q2, gradient=False) - prior(q2),
                               t.value_gradient(q, gradient=False) - prior(q), atol=1e-9)
    np.testing.assert_allclose(q2[[0, 2, 3, 4]], q[[0, 2, 3, 4]])


def test_interweaving_composition_preserves_the_prior():
    # No data: the non-centered conditionals are exact draws (u ~ N(0, I); rho | u = prior, which in
    # the full sampler NUTS provides). Composing them with the centered step must keep the prior
    # N(rho_mean, rho_sd^2) stationary. (The centered step ALONE mixes slowly here, as expected.)
    t = target(); rng = np.random.default_rng(11)
    q = np.r_[0., t.rho_mean, 0., 0., 0., np.zeros(t.dimension - 5)]
    draws = []
    for it in range(4000):
        q[5:] = rng.standard_normal(t.dimension - 5)          # non-centered: u | rho
        q[1] = rng.normal(t.rho_mean, t.rho_sd)                # non-centered: rho | u (= prior, no data)
        q, _ = interweave_rho(t, q, rng)                       # centered: rho | beta
        if it >= 200:
            draws.append(q[1])
    draws = np.array(draws)
    assert abs(draws.mean() - t.rho_mean) < .08 and abs(draws.std() - t.rho_sd) < .08


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('PASS', name)


def test_rho_fixed_view_is_the_target_with_rho_held_fixed():
    from bsfm.velocity.smoothing import RhoFixedView
    t = target()
    rng = np.random.default_rng(3)
    q = np.r_[-.3, t.rho_mean + .4, .1, -.05, .2, rng.normal(0, .3, t.dimension - 5)]
    view = RhoFixedView(t, q[1])
    r = view.reduced(q)
    np.testing.assert_array_equal(view.full(r), q)
    v, g = t.value_gradient(q); vr, gr = view.value_gradient(r)
    assert v == vr and np.array_equal(np.delete(g, 1), gr)
    assert view.value_gradient(r, gradient=False) == t.value_gradient(q, gradient=False)


def test_rho_given_u_samples_the_exact_conditional():
    from bsfm.velocity.smoothing import rho_given_u
    t = target()
    rng = np.random.default_rng(4)
    q = np.r_[-.3, t.rho_mean, .1, -.05, .2, rng.normal(0, .5, t.dimension - 5)]
    grid = np.linspace(q[1] - 8, q[1] + 8, 801)
    lp = np.array([t.value_gradient(np.r_[q[0], g, q[2:]], gradient=False) for g in grid])
    p = np.exp(lp - lp.max()); p /= p.sum()
    mean = float(grid @ p); sd = float(np.sqrt(((grid - mean) ** 2) @ p))
    x, draws = q.copy(), []
    for _ in range(1200):
        x, _ = rho_given_u(t, x, rng); draws.append(x[1])
        assert np.array_equal(x[[0, 2, 3, 4]], q[[0, 2, 3, 4]]) and np.array_equal(x[5:], q[5:])   # only rho moves
    draws = np.array(draws[100:])
    assert abs(draws.mean() - mean) < .15 * sd and abs(draws.std() / sd - 1) < .15
