"""Torus Fourier-feature engine vs the exact dense engine (bsfm.velocity.torus / target)."""
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from bsfm.velocity.geometry import ThinPlateBasis, VelocityGeometry, SCALE
from bsfm.velocity.target import VelocityFactorTarget
from bsfm.velocity import torus

FIX = Path(__file__).parent / 'fixtures' / 'velocity_basis'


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
    tor.prepare_torus(q)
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


def test_index_size_is_known_before_allocation():
    dense, tor, q = pair()
    beta, _, _ = tor.coefficients(q); wz0 = SCALE * tor.g.cells(beta)
    n = torus.lattice_radius(wz0, tor.affine(q))
    assert 2 * len(tor.idx) + 1 <= torus.feature_count(n)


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


def test_ellipse_index_set_is_exactly_the_needed_frequencies():
    rng = np.random.default_rng(12)
    wz = jnp.asarray(rng.uniform(-6, 6, (300, 2)) * np.array([1.6, .7]))       # elongated tissue
    A = np.array([[1.2, 0.], [.3, .55]])                                        # anisotropic affine
    Sigma = torus.shape(wz, A); idx = torus.index_from_shape(Sigma)
    Ai = np.linalg.inv(A); P = np.asarray(torus.periods(wz, jnp.asarray(Ai)))
    mag = lambda k: np.sqrt((((2 * np.pi * k / P) @ Ai) ** 2).sum(1))
    assert np.all(mag(idx) <= torus.REACH + 1e-9)                                # everything inside is needed
    box = np.array([(a, b) for a in range(0, 40) for b in range(-40, 41) if a > 0 or b > 0], float)
    needed = box[mag(box) <= torus.REACH]
    assert len(needed) == len(idx)                                              # and nothing needed is missing
    assert 2 * len(idx) + 1 <= torus.shape_feature_bound(Sigma)
    disc = torus.index_from_radius(torus.lattice_radius(wz, A))
    assert len(idx) < .6 * len(disc)                                            # the disc over-covers
    cert = torus.certificates(np.asarray(wz) @ A.T, wz, A, idx)
    assert cert['reach'] >= torus.REACH - 1e-9                                  # set-agnostic certificate


def test_covering_shape_contains_every_ellipse():
    rng = np.random.default_rng(13)
    shapes = []
    for _ in range(12):
        M = rng.normal(size=(2, 2)); shapes.append(M @ M.T + .5 * np.eye(2))
    C = torus.covering_shape(shapes, 1.)
    for S in shapes:
        assert np.linalg.eigvalsh(C - S).min() >= -1e-9
    assert np.allclose(torus.covering_shape(shapes, 1.3), 1.69 * C)


def test_coverage_certificate_matches_brute_force():
    rng = np.random.default_rng(14)
    wz = jnp.asarray(rng.uniform(-5, 5, (200, 2))); A = np.array([[.9, 0.], [.2, .8]]); z = np.asarray(wz) @ A.T
    idx = torus.index_from_radius(5); cert = torus.certificates(z, wz, A, idx)
    P = np.asarray(torus.periods(wz, jnp.asarray(np.linalg.inv(A))))
    brute = min(float(np.sqrt(((z[:, None] - z[None] + A @ (P * np.array(m))) ** 2).sum(-1)).min())
                for m in [(1, 0), (0, 1), (1, 1), (1, -1)])
    assert abs(cert['coverage'] - brute) < 1e-12
