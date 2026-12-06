"""Unit tests for the velocity-field warp geometry (bsfm.velocity.geometry).

Fixture: mgcv bs="tp", k=16, m=3, max.knots=300 on a jittered 20x20 grid, exported by
src/bsfm/velocity/export_basis.R (tests/fixtures/velocity_basis/k16_m3).
"""
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from bsfm.velocity.geometry import ThinPlateBasis, VelocityGeometry

FIX = Path(__file__).parent / 'fixtures' / 'velocity_basis'


def load():
    basis = ThinPlateBasis(FIX / 'k16_m3')
    s = np.loadtxt(FIX / 'cells.csv', delimiter=',', skiprows=1)
    return basis, s


def test_basis_reproduces_predictmat():
    basis, _ = load()
    t = np.loadtxt(FIX / 'test_points.csv', delimiter=',', skiprows=1)
    P = np.loadtxt(FIX / 'k16_m3' / 'predictmat.csv', delimiter=',', skiprows=1)
    mine = np.asarray(basis.raw(jnp.array(t))) @ basis.UZ
    np.testing.assert_allclose(mine, P, atol=1e-9, rtol=0)


def test_null_space_structure():
    basis, _ = load()
    assert basis.n_quadratic == 3                       # x^2, xy, y^2 kept (bending fields)
    assert basis.q == 16 - 3                            # constant + linear dropped
    assert basis.n_penalized == 16 - 6 and np.all(basis.penalty > 0)


def test_quadratic_span_is_rotation_invariant():
    # Any rotated quadratic velocity component lies in the kept quadratic span (no axis preference).
    basis, s = load()
    Bq = np.asarray(basis(jnp.array(s)))[:, basis.n_penalized:]
    th = np.pi / 5; u = s @ np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    target = u[:, 0] ** 2 - .3 * u[:, 0] * u[:, 1]
    lin = np.c_[np.ones(len(s)), s]
    X = np.c_[Bq, lin]                                  # quadratic modes up to the dropped affine part
    res = target - X @ np.linalg.lstsq(X, target, rcond=None)[0]
    assert np.max(np.abs(res)) < 1e-8


def test_zero_coefficients_give_identity():
    basis, s = load()
    g = VelocityGeometry(s, basis)
    np.testing.assert_allclose(g.cells(np.zeros(2 * g.q)), s, atol=1e-12, rtol=0)
    assert g.geom(np.zeros(2 * g.q))['flips'] == 0


def random_beta(g, scale, seed):
    rng = np.random.default_rng(seed)
    beta = rng.normal(0, 1, 2 * g.q)
    v = np.asarray(g.velocity(jnp.array(beta), jnp.array(g.s)))
    return beta * scale / np.sqrt(np.mean(np.sum(v ** 2, 1)))   # RMS speed = scale (tissue units per unit time)


def test_flow_does_not_fold_and_converges_in_steps():
    basis, s = load()
    g = VelocityGeometry(s, basis, steps=4)
    for seed in range(5):
        beta = random_beta(g, .08, seed)
        assert g.geom(beta)['flips'] == 0
        coarse = g.flow(beta, s, steps=4); fine = g.flow(beta, s, steps=32)
        assert np.max(np.abs(coarse - fine)) < 2e-4


def test_vjp_matches_finite_differences():
    basis, s = load()
    g = VelocityGeometry(s, basis)
    beta = random_beta(g, .06, 11); rng = np.random.default_rng(5)
    ct = rng.normal(size=s.shape)
    grad = g.cells_vjp(beta, ct)
    for _ in range(3):
        d = rng.normal(size=beta.shape); h = 1e-6
        fd = (np.sum(ct * g.cells(beta + h * d)) - np.sum(ct * g.cells(beta - h * d))) / (2 * h)
        np.testing.assert_allclose(grad @ d, fd, rtol=1e-6, atol=1e-9)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('PASS', name)
