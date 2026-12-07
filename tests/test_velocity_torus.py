"""Torus Fourier-feature engine vs the exact dense engine (bsfm.velocity.torus / target)."""
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import pytest
from bsfm.velocity.geometry import ThinPlateBasis, VelocityGeometry, SCALE
from bsfm.velocity.target import VelocityFactorTarget
from bsfm.velocity import torus

FIX = Path(__file__).parent / 'fixtures' / 'velocity_basis'
FEATURES = 401


def pair(seed=0, ncell=600, scale=.45):
    # Torus features only pay off with fewer features than cells, so test on enough cells
    # (uniform inside the fixture's basis box) that the low-rank form is actually used.
    basis = ThinPlateBasis(FIX / 'k16_m3')
    rng = np.random.default_rng(seed); s = rng.uniform(-.47, .47, (ncell, 2))
    g = VelocityGeometry(s, basis)
    dense = VelocityFactorTarget(g, genes=10, types=2, engine='dense')
    tor = VelocityFactorTarget(g, genes=10, types=2, engine='torus')
    u = rng.uniform(.5, 3., ncell); ct = rng.normal(0, 1, ncell) * u
    for t in (dense, tor): t.set_context(u, ct, penalty=4.2, nugget=-1.3)
    q = np.r_[-.4, np.log(100.), np.arctanh(np.array([np.log(scale), .1, np.log(scale)]) / np.array([1.5, 2.5, 1.5])),
              rng.normal(0, .5, dense.dimension - 5)]
    tor.use_features(FEATURES)
    return dense, tor, q


def test_woodbury_equals_dense_on_same_features():
    rng = np.random.default_rng(1); n, R = 60, 25
    Phi = rng.normal(size=(n, R)) / 5; u = rng.uniform(.5, 2, n); obs = rng.normal(size=n)
    from scipy.stats import multivariate_normal
    C = np.exp(.3) * Phi @ Phi.T + np.diag(np.exp(-1.) + 1 / u)
    ref = multivariate_normal(np.zeros(n), C).logpdf(obs) + .5 * n * np.log(2 * np.pi)
    np.testing.assert_allclose(float(torus.woodbury_loglik(jnp.asarray(Phi), .3, -1., jnp.asarray(u), jnp.asarray(obs))), ref, atol=1e-9)


def test_observation_form_equals_woodbury_both_shapes():
    rng = np.random.default_rng(2)
    for n, R in ((60, 25), (30, 70)):
        Phi = jnp.asarray(rng.normal(size=(n, R)) / 5); u = jnp.asarray(rng.uniform(.5, 2, n)); obs = jnp.asarray(rng.normal(size=n))
        a = float(torus.woodbury_loglik(Phi, .3, -1., u, obs)); b = float(torus.observation_loglik(Phi, .3, -1., u, obs))
        np.testing.assert_allclose(a, b, atol=1e-9)
        np.testing.assert_allclose(float(torus.feature_loglik(Phi, .3, -1., u, obs)), a, atol=1e-9)


def test_torus_matches_dense_value_and_gradient():
    dense, tor, q = pair()
    assert tor.torus_active and 2 * len(tor.idx) + 1 < 600
    vd, gd = dense.value_gradient(q); vt, gt = tor.value_gradient(q)
    assert abs(vt - vd) < 2e-3
    np.testing.assert_allclose(gt, gd, atol=5e-3 * (1 + np.abs(gd).max()), rtol=0)
    np.testing.assert_allclose(tor.last_nugget_gradient, dense.last_nugget_gradient, atol=2e-3)
    cert = tor.torus_certificates(q)
    assert cert['coverage'] >= torus.PAD and cert['reach'] >= 4.0


def test_box_follows_dilation_without_ghosts():
    # Grow the global scale after fixing the index set: coverage must stay >= PAD (box follows),
    # accuracy degrades only through reach (frequency truncation), never through wrap-around.
    dense, tor, q = pair(scale=.45)
    assert tor.torus_active
    for factor in (1.0, 1.25, 1.5):
        qq = q.copy(); A = np.array([np.log(.45 * factor), .1, np.log(.45 * factor)])
        qq[2:5] = np.arctanh(A / np.array([1.5, 2.5, 1.5]))
        cert = tor.torus_certificates(qq)
        assert cert['coverage'] >= torus.PAD
        diff = abs(tor.value_gradient(qq, gradient=False) - dense.value_gradient(qq, gradient=False))
        if cert['reach'] >= 4.0:
            assert diff < 5e-3, (factor, cert, diff)


def test_feature_heavy_reference_uses_exact_dense_kernel():
    dense, tor, q = pair(ncell=120)
    assert tor.torus_active is False and tor.idx is None
    vd, gd = dense.value_gradient(q); vt, gt = tor.value_gradient(q)
    assert vt == vd and np.array_equal(gt, gd)
    assert tor.torus_certificates(q)['exact_dense']


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('PASS', name)


def test_hand_derived_woodbury_gradient_matches_autodiff():
    rng = np.random.default_rng(9)
    n, R = 80, 31
    Phi = jnp.asarray(rng.normal(size=(n, R)) / 4); u = jnp.asarray(rng.uniform(.5, 2, n)); obs = jnp.asarray(rng.normal(size=n))
    args = (Phi, jnp.asarray(.3), jnp.asarray(-1.2), u, obs)
    assert abs(float(torus.woodbury_loglik_fast(*args)) - float(torus.woodbury_loglik(*args))) < 1e-12
    ref = jax.grad(torus.woodbury_loglik, argnums=(0, 1, 2))(*args)
    new = jax.grad(torus.woodbury_loglik_fast, argnums=(0, 1, 2))(*args)
    for a, b in zip(ref, new):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-9, atol=1e-11)
    # composed with an upstream map, as in the target (features of coordinates)
    W = jnp.asarray(rng.normal(size=(2, R)))
    f_ref = lambda z: torus.woodbury_loglik(jnp.cos(z @ W), .3, -1.2, u, obs)
    f_new = lambda z: torus.woodbury_loglik_fast(jnp.cos(z @ W), .3, -1.2, u, obs)
    z = jnp.asarray(rng.normal(size=(n, 2)))
    np.testing.assert_allclose(np.asarray(jax.grad(f_new)(z)), np.asarray(jax.grad(f_ref)(z)), rtol=1e-9, atol=1e-11)


def test_structured_algebra_is_the_same_likelihood_without_phi():
    """Difference-grid (Toeplitz-plus-Hankel) assembly = Phi^T D^-1 Phi, and the full target agrees."""
    rng = np.random.default_rng(4); n = 500
    wz = jnp.asarray(rng.uniform(-6, 6, (n, 2)) * np.array([1.6, .7]))          # elongated tissue
    A = jnp.asarray([[1.1, 0.], [.25, .8]])                                      # sheared affine
    idx = torus.index_from_count(np.ptp(np.asarray(wz), axis=0), 201); st = torus.structure(idx); idx = jnp.asarray(idx)
    d = jnp.asarray(rng.uniform(.2, 2., n)); y = jnp.asarray(rng.standard_normal(n))
    a, G, Bd = torus.structured_gram(wz, A, idx, st, d, d * y)
    Phi = torus.features(wz, A, idx)
    np.testing.assert_allclose(a[:, None] * G * a[None], Phi.T @ (d[:, None] * Phi), atol=1e-12)
    np.testing.assert_allclose(a * Bd, Phi.T @ (d * y), atol=1e-12)
    # target level: value and gradient in every coordinate of q (through the flow) and the nugget
    _, tor, q = pair()
    ref = VelocityFactorTarget(tor.g, genes=10, types=2, engine='torus', torus_algebra='structured')
    ref.use_features(FEATURES); ref.set_context(tor.u, tor.ct, tor.penalty, tor.nugget)
    v0, g0 = tor.value_gradient(q); v1, g1 = ref.value_gradient(q)
    np.testing.assert_allclose(v1, v0, rtol=1e-12)
    np.testing.assert_allclose(g1, g0, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(ref.last_nugget_gradient, tor.last_nugget_gradient, rtol=1e-10, atol=1e-10)
    with pytest.raises(ValueError):
        VelocityFactorTarget(tor.g, genes=10, types=2, engine='torus', torus_algebra='nufft')


def test_fixed_index_set_has_the_requested_size_and_lowest_physical_frequencies():
    extent = np.array([1.6, .7])                                                 # elongated tissue
    for count in (3, 101, 1200, 1201):
        idx = torus.index_from_count(extent, count)
        assert 2 * len(idx) + 1 == count - (1 - count % 2)                       # count, rounded down to odd
        assert np.all((idx[:, 0] > 0) | ((idx[:, 0] == 0) & (idx[:, 1] > 0)))     # one of each +-k pair
        assert len(set(map(tuple, idx))) == len(idx)
    small, big = torus.index_from_count(extent, 301), torus.index_from_count(extent, 1201)
    assert set(map(tuple, small)) <= set(map(tuple, big))                         # nested in the count
    E = extent / extent.max(); key = lambda k: ((k / E) ** 2).sum(1)
    box = np.array([(a, b) for a in range(0, 60) for b in range(-60, 61) if a > 0 or b > 0], float)
    assert key(big).max() <= np.sort(key(box))[len(big)] + 1e-12                  # nothing lower was left out
    with pytest.raises(ValueError):
        torus.index_from_count(extent, 2)


def test_captured_variance_is_the_feature_norm_and_falls_as_the_range_gets_fine():
    rng = np.random.default_rng(12)
    wz = jnp.asarray(rng.uniform(-6, 6, (300, 2)) * np.array([1.6, .7]))
    idx = jnp.asarray(torus.index_from_count(np.ptp(np.asarray(wz), axis=0), 401))
    captured = []
    for scale in (.4, .8, 1.6, 3.2):                                              # A grows: finer outer range
        A = jnp.asarray(np.array([[scale, 0.], [.1, .8 * scale]]))
        Phi = np.asarray(torus.features(wz, A, idx))
        c = float(torus.captured_variance(wz, A, idx))
        np.testing.assert_allclose((Phi ** 2).sum(1), c, rtol=1e-12)             # same for every cell
        cert = torus.certificates(np.asarray(wz) @ np.asarray(A).T, wz, A, np.asarray(idx))
        assert cert['captured_variance'] == pytest.approx(c)
        assert c <= 1 + 1e-9 and c >= 1 - np.exp(-cert['reach'] ** 2 / 2) - .02  # ~ 1 - exp(-reach^2/2)
        captured.append(c)
    assert captured[0] > .999 and np.all(np.diff(captured) < 0) and captured[-1] < torus.CAPTURED_ALERT


def test_coverage_certificate_matches_brute_force():
    rng = np.random.default_rng(14)
    wz = jnp.asarray(rng.uniform(-5, 5, (200, 2))); A = np.array([[.9, 0.], [.2, .8]]); z = np.asarray(wz) @ A.T
    idx = torus.index_from_count((1., 1.), 91); cert = torus.certificates(z, wz, A, idx)
    P = np.asarray(torus.periods(wz, jnp.asarray(np.linalg.inv(A))))
    brute = min(float(np.sqrt(((z[:, None] - z[None] + A @ (P * np.array(m))) ** 2).sum(-1)).min())
                for m in [(1, 0), (0, 1), (1, 1), (1, -1)])
    assert abs(cert['coverage'] - brute) < 1e-12
