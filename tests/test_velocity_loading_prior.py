"""Prior A must agree with the existing harmonic model in every loading block."""
import copy
import numpy as np
import pytest
from scipy.special import expit
from bsfm.harmonic.alternative_geometry import AlternativeTarget
from bsfm.harmonic.full_prior import FullPriorRunner, C0, prior_delta
from bsfm.velocity.run import VelocityRunner
from test_velocity_target import make


@pytest.mark.parametrize('s,n', [(-12., 2.), (-.4, -1.3), (2., -12.), (40., -2.)])
def test_loading_density_and_both_derivatives_match_existing_alternative(s, n):
    t, q = make(ncell=12)
    q[0] = s
    t.loading_prior = 'nugget_anchored'
    h = AlternativeTarget.__new__(AlternativeTarget)
    h.loading_dimension, h.penalty, h.model = t.loading_dimension, t.penalty, 'harmonic'
    qh = np.zeros(7); qh[0] = s
    v, g, gn = t.prior(q, n)
    vh, gh, gnh = h.prior(qh, n)
    warp = -.5 * q[5:] @ q[5:] + t.rho_prior.logpdf(q[1])
    affine = np.sum(2 * (np.log(2) - abs(q[2:5]) - np.log1p(np.exp(-2 * abs(q[2:5])))))
    np.testing.assert_allclose(v - warp - affine, vh, atol=1e-10, rtol=1e-12)
    np.testing.assert_allclose([g[0], gn], [gh[0], gnh], atol=1e-12, rtol=1e-12)
    for index in [0, 1, 2, 5]:
        e = np.eye(len(q))[index] * 1e-5
        fd = (t.prior(q+e, n)[0] - t.prior(q-e, n)[0]) / 2e-5
        np.testing.assert_allclose(g[index], fd, atol=2e-7, rtol=2e-6)
    fdn = (t.prior(q, n+1e-5)[0] - t.prior(q, n-1e-5)[0]) / 2e-5
    np.testing.assert_allclose(gn, fdn, atol=2e-7, rtol=2e-6)


def test_collapsed_anchored_likelihood_gradient_dense_and_structured():
    # The new prior combines with both actual likelihood paths, including the
    # derivative used by the slice's target (n is outside the NUTS position).
    for engine in ('dense', 'torus'):
        t, q = make(ncell=24)
        t.loading_prior = 'nugget_anchored'
        t.engine = engine
        if engine == 'torus':
            t.torus_algebra = 'structured'; t.use_features(9)
            assert t.torus_active
        _, g = t.value_gradient(q); gn = t.last_nugget_gradient
        for index in (0, 1, 2, 5):
            e = np.eye(len(q))[index] * 1e-5
            fd = (t.value_gradient(q+e, gradient=False) - t.value_gradient(q-e, gradient=False)) / 2e-5
            np.testing.assert_allclose(g[index], fd, atol=2e-6, rtol=2e-5)
        n = t.nugget
        fd = (t.value_gradient(q, nugget=n+1e-5, gradient=False)
              - t.value_gradient(q, nugget=n-1e-5, gradient=False)) / 2e-5
        np.testing.assert_allclose(gn, fd, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('alternative', [False, True])
def test_runner_scales_and_orbit_precision_match_full_prior_runner(alternative):
    rng = np.random.default_rng(5)
    q = rng.normal(size=(4, 15)); n = rng.normal(size=4)
    state = dict(q=q, logn=n, alpha=np.sqrt(np.exp(q[:, 0])+np.exp(n)), tau=np.exp(rng.normal(size=4)))
    v = VelocityRunner.__new__(VelocityRunner); h = FullPriorRunner.__new__(FullPriorRunner)
    v.state = h.state = state; v.alternative = h.alternative = alternative
    np.testing.assert_array_equal(v.loading_prior_scale(), h.loading_prior_scale())
    np.testing.assert_array_equal(v.orbit_prior_tau(), h.orbit_prior_tau())
    # Independent physical loading density, including its zeta normalization.
    from bsfm.sampler.shrinkage import compute_qgk
    B = rng.normal(size=(2, 7, 4)); phi = np.exp(rng.normal(size=(7, 4))); sharing = np.full(4, .2)
    zeta = expit(q[:, 0]-n)
    Q = np.sum(phi * compute_qgk(B, sharing, 2), axis=0)
    if alternative:
        delta = np.sum(.5*14*np.log((1-zeta)/C0) - .5*(v.orbit_prior_tau()-state['tau'])*Q)
        np.testing.assert_allclose(delta, prior_delta(B, zeta, phi, state['tau'], sharing), atol=1e-12)
        # Native-Lambda and physical-B quadratics are exactly the same energy.
        L = B/state['alpha'][None, None, :]
        native_energy = v.loading_prior_scale()**2 * state['tau'] * np.sum(phi*compute_qgk(L, sharing, 2), axis=0)
        np.testing.assert_allclose(native_energy, v.orbit_prior_tau()*Q, rtol=1e-12)


def test_loading_prior_change_cannot_resume_an_old_chain(prepared, tmp_path):
    from test_velocity_feature import recipe, run, RULE
    from bsfm.velocity.feature import VelocityFeatureRunner
    root, basis = prepared
    r = recipe(basis)
    run(root, tmp_path/'run', r, 1)
    anchored = copy.deepcopy(r); anchored['loading_prior'] = 'nugget_anchored'
    anchored['method_selection']['experimental_components'].append('nugget_anchored_prior')
    with pytest.raises(ValueError, match='Resume source/input/recipe drift'):
        VelocityFeatureRunner(root, tmp_path/'run', RULE, 171, anchored)


# Use the same admitted, generated basis as the feature integration tests.
from test_velocity_feature import prepared
