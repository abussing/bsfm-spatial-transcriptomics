"""Flow modes of the velocity warp: exact per-cell flow and the tabulated (cubic B-spline) wind."""
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.ndimage import map_coordinates
from bsfm.velocity.geometry import ThinPlateBasis, VelocityGeometry, WindGrid
from bsfm.velocity.target import VelocityFactorTarget, RHO_MEAN, QUAD_SD

FIX = Path(__file__).parent / 'fixtures' / 'velocity_basis'


def load():
    return ThinPlateBasis(FIX / 'k16_m3'), np.loadtxt(FIX / 'cells.csv', delimiter=',', skiprows=1)


def draw_beta(basis, seed=0, amp=1., quad=QUAD_SD):
    """A prior-typical wind (rho at the prior centre, bending sd `quad`), scaled by amp."""
    rng = np.random.default_rng(seed)
    scale = np.r_[1 / np.sqrt(np.exp(RHO_MEAN) * basis.penalty), np.full(basis.n_quadratic, quad)]
    return amp * (rng.normal(size=(2, basis.q)) * scale).ravel()


def finite_warp(geometry, beta):
    w = geometry.cells(beta)
    assert np.isfinite(w).all() and np.max(np.abs(w)) < 5, 'test wind must give a defined warp'
    return w


def exact_wind(basis, beta, x):
    B = np.asarray(basis(jnp.asarray(x))); G = beta.reshape(2, basis.q)
    return np.c_[B @ G[0], B @ G[1]]


def test_tabulated_wind_interpolates_the_exact_wind_at_grid_nodes():
    basis, s = load(); beta = draw_beta(basis)
    grid = WindGrid(basis, s.min(0), s.max(0), 1 / 30, .5)
    coef = grid.M @ beta.reshape(2, basis.q).T
    n0, n1 = grid.shape
    I, J = np.meshgrid(np.arange(2, n0 - 3), np.arange(2, n1 - 3), indexing='ij')
    pts = grid.origin + grid.h * np.c_[I.ravel(), J.ravel()]
    v, inside = grid.wind(coef, jnp.asarray(pts))
    assert bool(inside.all())
    np.testing.assert_allclose(np.asarray(v), exact_wind(basis, beta, pts), atol=1e-10, rtol=0)


def test_lookup_matches_scipy_cubic_spline_evaluation():
    basis, s = load(); beta = draw_beta(basis, 1)
    grid = WindGrid(basis, s.min(0), s.max(0), 1 / 30, .5)
    coef = np.asarray(grid.M @ beta.reshape(2, basis.q).T).reshape(*grid.shape, 2)
    pts = np.random.default_rng(2).uniform(s.min(0), s.max(0), (200, 2))
    v, _ = grid.wind(jnp.asarray(coef.reshape(-1, 2)), jnp.asarray(pts))
    u = ((pts - grid.origin) / grid.h).T
    for c in range(2):
        ref = map_coordinates(coef[..., c], u, order=3, mode='mirror', prefilter=False)
        np.testing.assert_allclose(np.asarray(v)[:, c], ref, atol=1e-12, rtol=0)


def test_interpolation_error_falls_like_h4():
    basis, s = load(); beta = draw_beta(basis, 3)
    pts = np.random.default_rng(4).uniform(s.min(0), s.max(0), (2000, 2)); exact = exact_wind(basis, beta, pts)
    err = []
    for spacing in (1 / 15, 1 / 30, 1 / 60):
        grid = WindGrid(basis, s.min(0), s.max(0), spacing, .5)
        v, _ = grid.wind(grid.M @ beta.reshape(2, basis.q).T, jnp.asarray(pts))
        err.append(np.max(np.abs(np.asarray(v) - exact)))
    assert err[0] / err[1] > 8 and err[1] / err[2] > 8          # ~16 for h^4, allowing r^4 log r at knots
    assert err[2] < 1e-6 * np.max(np.abs(exact))


def test_tabulated_wind_is_twice_continuously_differentiable_across_grid_lines():
    basis, s = load(); beta = draw_beta(basis, 5)
    grid = WindGrid(basis, s.min(0), s.max(0), 1 / 30, .5)
    coef = grid.M @ beta.reshape(2, basis.q).T
    f = lambda x: grid.wind(coef, x[None])[0][0]
    J, H = jax.jacfwd(f), jax.jacfwd(jax.jacfwd(f))
    line = grid.origin[0] + grid.h * 20; y = .1234
    left, right = jnp.array([line - 1e-9, y]), jnp.array([line + 1e-9, y])
    np.testing.assert_allclose(np.asarray(J(left)), np.asarray(J(right)), atol=1e-6)
    np.testing.assert_allclose(np.asarray(H(left)), np.asarray(H(right)), atol=1e-4)


def test_grid_and_cells_flow_agree_with_exact_flow():
    basis, s = load(); beta = draw_beta(basis, 6)
    exact = finite_warp(VelocityGeometry(s, basis, flow='cells'), beta)
    np.testing.assert_allclose(exact, VelocityGeometry(s, basis, steps=4).flow(beta, s), atol=1e-14)
    grid = VelocityGeometry(s, basis, flow='grid', grid_spacing=1 / 60, grid_margin=.5)
    gap = np.linalg.norm(grid.cells(beta) - exact, axis=1)
    # Error is largest for cells carried far outside the tissue, where the wind is strongest.
    assert gap.max() < 1e-4 and np.median(gap) < 1e-8                      # tissue units (x13 = corr. lengths)
    d = grid.geom(beta)
    assert d['flips'] == 0 and d['out_of_grid'] == 0 and d['approx_error'] < 1e-4


def test_flow_gradients_match_finite_differences():
    basis, s = load(); beta = draw_beta(basis, 7); rng = np.random.default_rng(8)
    for mode in ('cells', 'grid'):
        g = VelocityGeometry(s[::4], basis, flow=mode, grid_spacing=1 / 40, grid_margin=.5)
        ct = rng.normal(size=(len(s[::4]), 2)); d = rng.normal(size=beta.size)
        analytic = g.cells_vjp(beta, ct) @ d
        eps = 1e-6
        fd = np.sum(ct * (g.cells(beta + eps * d) - g.cells(beta - eps * d))) / (2 * eps)
        np.testing.assert_allclose(analytic, fd, rtol=1e-6, atol=1e-9)


def test_jacobian_determinant_diagnostic_matches_finite_differences():
    basis, s = load(); beta = draw_beta(basis, 9, amp=3., quad=0.)
    g = VelocityGeometry(s, basis, flow='cells'); w = finite_warp(g, beta)
    assert np.max(np.linalg.norm(w - s, axis=1)) > .15                      # a substantial warp
    i = 123; eps = 1e-6
    J = np.c_[(g.flow(beta, s[[i]] + [eps, 0]) - g.flow(beta, s[[i]] - [eps, 0]))[0],
              (g.flow(beta, s[[i]] + [0, eps]) - g.flow(beta, s[[i]] - [0, eps]))[0]] / (2 * eps)
    dets = np.linalg.det(np.asarray(g._jacobians(jnp.asarray(beta), g._s)))
    np.testing.assert_allclose(dets[i], np.linalg.det(J), rtol=1e-6)
    d = g.geom(beta)
    assert d['flips'] == 0 and np.isclose(d['min_area_ratio'], dets.min())


def test_coarse_mesh_can_fold_where_the_flow_cannot():
    basis, s = load(); beta = draw_beta(basis, 10, amp=6., quad=0.)
    w = finite_warp(VelocityGeometry(s, basis, flow='cells'), beta)
    assert np.max(np.linalg.norm(w - s, axis=1)) > .3
    coarse = VelocityGeometry(s, basis, flow='mesh', mesh_n=4).geom(beta)
    exact = VelocityGeometry(s, basis, flow='cells').geom(beta)
    grid = VelocityGeometry(s, basis, flow='grid', grid_spacing=1 / 60, grid_margin=1.).geom(beta)
    assert coarse['approx_error'] > 100 * grid['approx_error']
    assert exact['flips'] == 0 and grid['flips'] == 0 and exact['min_area_ratio'] > 0


def test_leaving_the_grid_is_rejected_by_the_target():
    basis, s = load(); beta = np.zeros(2 * basis.q); beta[basis.n_penalized:basis.q] = 4.   # strong x-quadratic wind
    g = VelocityGeometry(s, basis, flow='grid', grid_spacing=1 / 30, grid_margin=.25)
    d = g.geom(beta)
    assert d['out_of_grid'] > 0 and d['nonfinite'] == d['out_of_grid'] and d['flips'] == 0
    assert np.isfinite(d['approx_error'])                         # taken over cells that stayed on the grid
    t = VelocityFactorTarget(g, genes=10, types=2, quad_sd=1.)
    n = len(s); t.set_context(np.ones(n), np.random.default_rng(0).normal(size=n), 0., np.log(.1))
    q = np.r_[-.4, RHO_MEAN, 0., 0., 0., np.zeros(t.dimension - 5)]
    q[5 + basis.n_penalized:5 + basis.q] = 4.
    v, grad = t.value_gradient(q)
    assert v == -np.inf and np.all(grad == 0) and t.invalid == 1



def test_rk_error_estimate_tracks_the_true_step_error():
    basis, s = load(); beta = draw_beta(basis, 9, amp=3., quad=0.)
    g = VelocityGeometry(s, basis, flow='cells', steps=4)
    d = g.geom(beta)
    truth = np.max(np.linalg.norm(g.flow(beta, s[g.check], 4) - g.flow(beta, s[g.check], 64), axis=1))
    assert truth > 0 and .5 < d['rk_error'] / truth < 2


def test_undefined_states_are_rejected_by_both_engines_with_and_without_gradient():
    basis, s = load()
    g = VelocityGeometry(s, basis, flow='grid', grid_spacing=1 / 30, grid_margin=.25)
    n = len(s); rng = np.random.default_rng(0)
    for engine in ('dense', 'torus'):
        t = VelocityFactorTarget(g, genes=10, types=2, quad_sd=1., engine=engine)
        t.set_context(np.ones(n), rng.normal(size=n), 0., np.log(.1))
        q = np.r_[-.4, RHO_MEAN, np.arctanh(np.array([np.log(.6), 0., np.log(.6)]) / np.array([1.5, 2.5, 1.5])),
                  np.zeros(t.dimension - 5)]
        if engine == 'torus':
            t.use_radius(6)                                         # a small active index set
            assert t.torus_active
        assert np.isfinite(t.value_gradient(q, gradient=False))
        q[5 + basis.n_penalized:5 + basis.q] = 4.                    # leaves the grid
        assert t.value_gradient(q, gradient=False) == -np.inf
        v, grad = t.value_gradient(q)
        assert v == -np.inf and np.all(grad == 0)
