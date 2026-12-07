"""Feature-space velocity Gibbs pieces: exact conditionals, padding, no dense matrices, exact resume."""
import json
import pickle
import shutil
import warnings
from pathlib import Path
import numpy as np
import pytest
import jax
import jax.numpy as jnp
from bsfm.sampler import gaussian_device as gd
from bsfm.velocity import torus
from bsfm.velocity.geometry import ThinPlateBasis, VelocityGeometry, SCALE
from bsfm.velocity.target import VelocityFactorTarget, WIDTHS, QUAD_SD
from bsfm.velocity.feature import (VelocityFeatureTarget, VelocityFeatureRunner, NoFeatureAdvantage,
                                   stack_features, backend_settings)

ROOT = Path(__file__).resolve().parents[1]
RULE = ROOT / 'docs/holdouts/s10-grid-20261103/L14_ell14.json'
FEATURES = 151                 # fewer than the 256 cells, so the low-rank path is active
STATE = ['loading', 'eta', 'alpha', 'zeta', 'sigma2', 'phi', 'delta', 'tau', 'q', 'logn', 'velocity_invalid']


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    if shutil.which('Rscript') is None:
        pytest.skip('Rscript with mgcv is required to build the velocity basis')
    from bsfm.harmonic.prepare import prepare
    from bsfm.velocity.prepare_basis import build
    base = tmp_path_factory.mktemp('velocity_feature')
    prepare(base / 'root', RULE, nside=16)
    build(np.load(base / 'root' / 'data.npz')['slocs'], base / 'basis', k=16)
    return base / 'root', base / 'basis'


def state(basis, ell=.25, seed=0):
    rng = np.random.default_rng(seed)
    aff = np.clip(np.array([np.log(1 / (SCALE * ell)), 0, np.log(1 / (SCALE * ell))]), -.95 * WIDTHS, .95 * WIDTHS)
    return np.r_[np.log(.6), .8, np.arctanh(aff / WIDTHS), .5 * rng.standard_normal(2 * basis.q)]


def targets(prepared):
    root, directory = prepared
    s = np.load(root / 'data.npz')['slocs']
    basis = ThinPlateBasis(directory)
    g = VelocityGeometry(s, basis, flow='grid', grid_spacing=1 / 30, grid_margin=1.5)
    return basis, VelocityFeatureTarget(g, 40, 2, platform='cpu'), VelocityFactorTarget(g, 40, 2, engine='torus')


def test_features_and_single_paint_are_the_exact_torus_conditional(prepared):
    basis, t, ref = targets(prepared)
    q = state(basis); n = np.log(.3)
    t.use_features(FEATURES); ref.use_features(FEATURES)
    assert t.torus_active and np.array_equal(t.idx, ref.idx)
    rng = np.random.default_rng(3); N = len(t.g.s)
    u = rng.uniform(.5, 3., N); ct = rng.standard_normal(N)
    t.set_context(u, ct, 1., n); ref.set_context(u, ct, 1., n)
    z, phi, (beta, w, A) = t.feature_geometry(q)
    z0, _, R0, _ = ref.geometry(q)                                   # the CPU torus engine's correlation
    phi = np.asarray(phi)
    np.testing.assert_allclose(z, z0, atol=1e-12)
    np.testing.assert_allclose(phi @ phi.T, R0, atol=1e-12)
    # every diagonal entry is the captured share of the kernel's unit variance
    np.testing.assert_allclose(np.diag(R0), t.torus_certificates(q)['captured_variance'], rtol=1e-12)
    # likelihood, gradient on the device path = CPU torus engine
    v1, g1 = t.value_gradient(q); v0, g0 = ref.value_gradient(q)
    np.testing.assert_allclose(v1, v0, rtol=1e-12); np.testing.assert_allclose(g1, g0, rtol=1e-10, atol=1e-10)
    # saved kernel = bank-cell block of Phi Phi^T
    cells = np.array([0, 7, 30, 101, 255])
    np.testing.assert_allclose(t.kernel_subset(q, cells)[1], R0[np.ix_(cells, cells)], atol=1e-12)
    # paint conditional: eta ~ N(0, C), C = vs R + vn I; likelihood exp(ct.eta - u eta^2 / 2)
    C = np.exp(q[0]) * R0 + np.exp(n) * np.eye(N)
    P = np.linalg.inv(C) + np.diag(u); cov = np.linalg.inv(P); mean = cov @ ct
    M = phi.shape[1]

    def draw(white):
        return gd.single_paint(jnp.asarray(phi), q[0], n, jnp.asarray(u), jnp.asarray(ct), white[:M], white[M:])
    zero = jnp.zeros(M + N)
    np.testing.assert_allclose(np.asarray(draw(zero)), mean, rtol=1e-8, atol=1e-9)
    J = np.asarray(jax.jacfwd(draw)(zero))                            # draw = mean + J white, white ~ N(0, I)
    np.testing.assert_allclose(J @ J.T, cov, atol=1e-9)
    # draw_paint consumes the rng for exactly those whites
    a = t.draw_paint(np.random.default_rng(5), q, n)
    r = np.random.default_rng(5); white = np.r_[r.standard_normal(M), r.standard_normal(N)]
    np.testing.assert_allclose(a, mean + J @ white, atol=1e-9)


def test_zero_feature_columns_leave_the_joint_paint_unchanged():
    rng = np.random.default_rng(1)
    K, N, G, C = 3, 40, 6, 2
    widths = [9, 15, 12]
    raw = [rng.standard_normal((N, m)) / np.sqrt(m) for m in widths]
    loading = rng.standard_normal((C, G, K)); sigma2 = rng.uniform(.3, 1., G); ids = np.repeat(np.arange(C), N // C)
    y = rng.standard_normal((G, N)); nsd = rng.uniform(.3, .9, K)

    def paint(F, fw, cw, nw):
        eta, it, bound, _ = gd.joint_paint(jnp.asarray(y), jnp.asarray(loading), jnp.asarray(sigma2), jnp.asarray(ids),
                                           F, jnp.asarray(nsd), jnp.asarray(fw), jnp.asarray(cw), jnp.asarray(nw),
                                           1e-13, maximum_iterations=2000)
        assert float(bound) < 1e-12
        return np.asarray(eta)
    tight = stack_features([jnp.asarray(f) for f in raw])                         # padded to 15 columns
    loose = jnp.pad(tight, ((0, 0), (0, 0), (0, 10)))                            # 10 more zero columns
    assert tight.shape == (K, N, 15) and loose.shape == (K, N, 25)
    fw = rng.standard_normal((K, 15)); cw = rng.standard_normal((N, K)); nw = rng.standard_normal((N, K))
    a = paint(tight, fw, cw, nw)
    b = paint(loose, np.c_[fw, 7 * rng.standard_normal((K, 10))], cw, nw)         # padded whites are arbitrary
    np.testing.assert_allclose(a, b, atol=1e-10)
    # whites zero: the exact joint posterior mean of eta, from the dense model
    m = paint(tight, 0 * fw, 0 * cw, 0 * nw)
    prior = np.zeros((K * N, K * N))
    for k, f in enumerate(raw):
        prior[k * N:(k + 1) * N, k * N:(k + 1) * N] = f @ f.T + nsd[k] ** 2 * np.eye(N)
    H = np.zeros((G * N, K * N))
    for nn in range(N):
        for g in range(G):
            H[g * N + nn, np.arange(K) * N + nn] = loading[ids[nn], g, :]
    D = np.repeat(1 / sigma2, N)
    mean = np.linalg.solve(np.linalg.inv(prior) + H.T @ (D[:, None] * H), H.T @ (D * y.ravel()))
    np.testing.assert_allclose(m, mean.reshape(K, N), atol=1e-9)


def test_no_dense_fallback_and_recipe_contract(prepared, tmp_path):
    basis, t, _ = targets(prepared)
    with pytest.raises(NoFeatureAdvantage):
        t.use_features(256)
    with pytest.raises(ValueError):
        VelocityFeatureTarget(t.g, 40, 2, platform='cpu', engine='dense')
    r = recipe(prepared[1])
    assert backend_settings(r) == {'platform': 'cpu'}
    for bad in (dict(r, numerical_backend={'platform': 'tpu'}), dict(r, numerical_backend={'platform': 'cpu', 'x': 1}),
                {k: v for k, v in r.items() if k != 'numerical_backend'}, dict(r, velocity=dict(r['velocity'], engine='dense'))):
        with pytest.raises(ValueError):
            backend_settings(bad)
    missing = json.loads(json.dumps(r)); missing['method_selection']['experimental_components'].remove('feature_device_backend')
    with pytest.raises(ValueError, match='feature_device_backend'):
        VelocityFeatureRunner(prepared[0], tmp_path / 'x', RULE, 171, missing)


def recipe(basis, **extra):
    v = dict(basis=str(basis), engine='torus', rho_prior=dict(type='pc', floor=-3., floor_probability=.01),
             quad_sd=QUAD_SD, steps=4, interweave=True, flow='grid', grid_spacing=1 / 30, grid_margin=1.5,
             features=FEATURES, torus_algebra='structured')
    comps = ['feature_device_backend', 'harmonic_runner_schedule', 'loading_paint_orbits', 'torus_features',
             'variance_nugget_split', 'velocity_warp']
    r = dict(provisional=4, settle=2, adaptation=4, draws=4, depth=3, window=25, cooldown=2, maximum_sweeps=30,
             loading_prior='original', orbit_updates=True, velocity=v, numerical_backend=dict(platform='cpu'),
             method_selection=dict(schema_version=1, intent='experiment', baseline_reference='VelocityRunner torus',
                                   purpose='unit test', experimental_components=comps))
    r.update(extra)
    return r


def run(root, out, r, steps):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        VelocityFeatureRunner(root, out, RULE, 171, r).run(stop_after=steps)
    return pickle.loads((out / 'checkpoint.pkl').read_bytes())


@pytest.mark.parametrize('loading_prior', ['original', 'nugget_anchored'])
def test_runner_reaches_production_and_resumes_exactly_without_dense_matrices(prepared, tmp_path, monkeypatch, loading_prior):
    root, basis = prepared

    def refuse(*args, **kwargs):
        raise AssertionError('a dense n x n path was used')
    import bsfm.harmonic.run as hr
    for name in ('geometry', 'covariance'):
        monkeypatch.setattr(VelocityFactorTarget, name, refuse)
    monkeypatch.setattr(hr, 'draw_single_eta', refuse); monkeypatch.setattr(hr, 'draw_joint_eta', refuse)
    r = recipe(basis, loading_prior=loading_prior)
    if loading_prior == 'nugget_anchored':
        r['method_selection']['experimental_components'].append('nugget_anchored_prior')
    a = run(root, tmp_path / 'a', r, 36)
    run(root, tmp_path / 'b', r, 17); b = run(root, tmp_path / 'b', r, 19)
    for key in STATE:
        np.testing.assert_array_equal(np.asarray(a['state'][key]), np.asarray(b['state'][key]), err_msg=key)
    assert a['rng'] == b['rng'] and a['gauge_rng'] == b['gauge_rng']
    assert a['state']['stage'] == 'production' and a['state']['retained'] >= 1
    events = [json.loads(line) for line in (tmp_path / 'a' / 'events.jsonl').open()]
    names = {e['event'] for e in events}
    assert {'numerical_backend', 'joint_eta_solve', 'orbit_update', 'torus_features', 'velocity_geometry'} <= names
    assert next(e for e in events if e['event'] == 'velocity_prior')['loading_prior'] == loading_prior
    backend = next(e for e in events if e['event'] == 'numerical_backend')
    assert backend['platform'] == 'cpu' and backend['dense_cell_matrix_constructed'] is False
    solves = [e for e in events if e['event'] == 'joint_eta_solve']
    assert all(e['posterior_mahalanobis_RMS_bound'] <= 1e-10 and e['features'] == [FEATURES] * 4 for e in solves)
    # a saved draw's kernels are the bank-cell blocks of Phi Phi^T at the saved state
    draw = np.load(sorted((tmp_path / 'a' / 'draws').glob('*.npz'))[-1])
    assert np.isfinite(draw['kernels']).all()
    # its diagonal is each factor's captured variance; the run alerts (only) where that is below torus.CAPTURED_ALERT
    sweep = int(draw['sweep'])
    geometry = {e['factor']: e['torus'] for e in events if e['event'] == 'velocity_geometry' and e['sweep'] == sweep}
    for j in range(4):
        np.testing.assert_allclose(np.diagonal(draw['kernels'][j]), geometry[j]['captured_variance'], rtol=1e-10)
    low = sorted((e['factor'], e['sweep']) for e in events if e['event'] == 'velocity_geometry'
                 and e['torus']['captured_variance'] < torus.CAPTURED_ALERT)
    assert low == sorted((e['factor'], e['sweep']) for e in events if e['event'] == 'torus_accuracy_alert')
