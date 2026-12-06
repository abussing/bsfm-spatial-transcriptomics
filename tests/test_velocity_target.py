"""Unit tests for the collapsed velocity-warp factor conditional (bsfm.velocity.target)."""
from pathlib import Path
import numpy as np
from scipy.stats import multivariate_normal
from bsfm.velocity.geometry import ThinPlateBasis, VelocityGeometry, SCALE
from bsfm.velocity.target import VelocityFactorTarget, QUAD_SD
from bsfm.harmonic.target import FactorTarget

FIX = Path(__file__).parent / 'fixtures' / 'velocity_basis'


def make(seed=0, ncell=120):
    basis = ThinPlateBasis(FIX / 'k16_m3')
    s = np.loadtxt(FIX / 'cells.csv', delimiter=',', skiprows=1)
    rng = np.random.default_rng(seed)
    s = s[rng.choice(len(s), ncell, replace=False)]          # small n keeps finite differences cheap
    t = VelocityFactorTarget(VelocityGeometry(s, basis), genes=10, types=2)
    u = rng.uniform(.5, 3., ncell); ct = rng.normal(0, 1, ncell) * u
    t.set_context(u, ct, penalty=4.2, nugget=-1.3)
    q = np.r_[-.4, np.log(100.), rng.normal(0, .2, 3), rng.normal(0, .3, t.dimension - 5)]
    q[2:5] += np.arctanh(np.array([np.log(.35), 0., np.log(.35)]) / np.array([1.5, 2.5, 1.5]))
    return t, q


def test_identity_warp_at_zero_coefficients():
    t, q = make()
    q[5:] = 0
    z = t.geometry(q)[0]
    np.testing.assert_allclose(z, SCALE * t.g.s @ t.affine(q).T, atol=1e-10, rtol=0)


def test_noncentered_coefficient_map():
    t, q = make()
    beta, dbu, dbr = t.coefficients(q)
    lam = np.exp(q[1]); b = t.g.basis
    u = q[5:].reshape(2, t.q_coef)
    np.testing.assert_allclose(beta.reshape(2, -1)[:, :b.n_penalized], u[:, :b.n_penalized] / np.sqrt(lam * b.penalty))
    np.testing.assert_allclose(beta.reshape(2, -1)[:, b.n_penalized:], t.quad_sd * u[:, b.n_penalized:])


def test_loading_prior_terms_match_harmonic_target():
    # The non-warp prior terms (log spatial variance and nugget) must equal the harmonic target's.
    t, q = make()
    h = FactorTarget.__new__(FactorTarget)
    h.loading_dimension, h.penalty, h.model = t.loading_dimension, t.penalty, 'harmonic'
    qh = np.zeros(5 + 2); qh[0] = q[0]
    v, g, gn = t.prior(q, t.nugget); vh, gh, gnh = h.prior(qh, t.nugget)
    # harmonic extra terms vanish at rho = 0, beta = 0, affine v = 0; ours are removed explicitly
    warp_terms = -.5 * q[5:] @ q[5:] + t.rho_prior.logpdf(q[1])
    aff = np.sum(2 * (np.log(2) - abs(q[2:5]) - np.log1p(np.exp(-2 * abs(q[2:5])))))
    np.testing.assert_allclose(v - warp_terms - aff, vh, atol=1e-10)
    np.testing.assert_allclose(g[0], gh[0], atol=1e-12); np.testing.assert_allclose(gn, gnh, atol=1e-12)


def test_collapsed_value_is_gaussian_log_density():
    t, q = make()
    v = t.value_gradient(q, gradient=False)
    C = t.covariance(q, t.nugget) + np.diag(1 / t.u)
    ll = multivariate_normal(np.zeros(len(t.u)), C).logpdf(t.ct / t.u) + .5 * len(t.u) * np.log(2 * np.pi)
    np.testing.assert_allclose(v - t.prior(q, t.nugget)[0], ll, rtol=0, atol=1e-8)


def test_gradient_matches_finite_differences():
    t, q = make()
    v, g = t.value_gradient(q)
    rng = np.random.default_rng(7)
    idx = np.r_[0, 1, 2, 3, 4, 5 + rng.choice(len(q) - 5, 8, replace=False)]
    for j in idx:
        e = np.zeros_like(q); e[j] = 1e-5
        fd = (t.value_gradient(q + e, gradient=False) - t.value_gradient(q - e, gradient=False)) / 2e-5
        np.testing.assert_allclose(g[j], fd, rtol=2e-5, atol=2e-6)
    n0 = t.nugget
    fdn = (t.value_gradient(q, nugget=n0 + 1e-5, gradient=False) - t.value_gradient(q, nugget=n0 - 1e-5, gradient=False)) / 2e-5
    np.testing.assert_allclose(t.last_nugget_gradient, fdn, rtol=2e-5, atol=2e-6)


def test_explosive_flow_is_rejected_not_raised():
    t, q = make()
    nq = t.g.basis.n_quadratic; q[5:] = 0; q[5 + t.q_coef - nq:5 + t.q_coef] = 400.   # huge quadratic x-velocity: blow-up
    v = t.value_gradient(q)
    assert v[0] == -np.inf and np.all(v[1] == 0) and t.invalid == 1


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('PASS', name)


def test_cholesky_inverse_matches_the_explicit_inverse():
    from scipy.linalg import cho_factor
    from bsfm.velocity.target import cholesky_inverse
    rng = np.random.default_rng(5); X = rng.normal(size=(60, 60)); V = X @ X.T / 60 + np.eye(60)
    inv = cholesky_inverse(cho_factor(V, lower=True)[0])
    np.testing.assert_allclose(inv, np.linalg.inv(V), atol=1e-12)
    np.testing.assert_array_equal(inv, inv.T)
