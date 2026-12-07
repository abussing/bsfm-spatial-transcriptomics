"""Previous-metric initialization, adaptation lifecycle, and exact resume."""
import copy
import json
import numpy as np
import pytest
from bsfm.harmonic.backend import Kernel
from bsfm.velocity.run import VelocityRunner
from bsfm.method_status import validate_harmonic_recipe
from test_velocity_feature import prepared, recipe, run, STATE


class Gaussian:
    calls = 0
    def value_gradient(self, q):
        self.calls += 1
        return -.5 * np.dot(q, q), -np.asarray(q)


def test_inherits_covariance_and_actual_step_and_resumes():
    initial = dict(covariance=np.array([[4., .4], [.4, .25]]), step_size=.17)
    q = np.array([.1, -.1])
    a = Kernel(Gaussian(), q, 17, 30, initial_tuning=initial)
    np.testing.assert_array_equal(a.step.potential._cov, initial['covariance'])
    assert a.step.step_adapt.current(True) == pytest.approx(.17)
    assert a.step.potential._foreground_cov.n_samples == 10
    assert a.step.potential._n_samples == 0
    assert a.step.integrator._potential is a.step.potential
    for _ in range(7): q, _ = a.transition(q)
    saved = copy.deepcopy(a.save())
    b = Kernel(Gaussian(), saved['initial_q'], 17, 30, initial_tuning=initial)
    b.restore(saved)
    qa, sa = a.transition(q); qb, sb = b.transition(q)
    np.testing.assert_array_equal(qa, qb)
    for key in ('leapfrogs', 'acceptance', 'step_size', 'divergence'):
        assert sa[key] == sb[key]
    assert not np.array_equal(a.step.potential._cov, initial['covariance'])


def test_invalid_inherited_metric_is_rejected():
    for cov, step in ((np.eye(3), .1), (np.array([[1., 2.], [2., 1.]]), .1), (np.eye(2), 0.)):
        with pytest.raises((ValueError, np.linalg.LinAlgError)):
            Kernel(Gaussian(), np.zeros(2), 1, 30, initial_tuning=dict(covariance=cov, step_size=step))


def test_retiring_a_factor_keeps_current_tuning_only_for_that_factor():
    r = object.__new__(VelocityRunner)
    r.k = 2; r.recipe = {'adaptation_start': 'previous'}
    r.state = dict(stage='rewarm', sweeps=12)
    r.emit = lambda *a, **k: None
    r.kernels = [Kernel(Gaussian(), np.zeros(2), j, 10) for j in range(2)]
    saved = r.kernels[1].tuning_parameters()
    first = r.kernels[0]
    r.retire_kernel(1)
    assert r.kernels[0] is first and r.kernels[1] is None
    assert r.state['adaptation_initial'][0] is None
    np.testing.assert_array_equal(r.state['adaptation_initial'][1]['covariance'], saved['covariance'])


def test_admission_is_explicit(prepared):
    r = recipe(prepared[1], adaptation_start='previous')
    with pytest.raises(ValueError, match='warm_started_adaptation'):
        validate_harmonic_recipe(r, 'velocity', extra=('torus_features', 'feature_device_backend'))
    r['adaptation_start'] = 'misspelled'
    with pytest.raises(ValueError, match='adaptation_start'):
        validate_harmonic_recipe(r, 'velocity')


def test_previous_start_runner_resumes_during_final_adaptation(prepared, tmp_path):
    root, basis = prepared
    r = recipe(basis, adaptation_start='previous', orbit_updates=False)
    comp = r['method_selection']['experimental_components']
    comp.remove('loading_paint_orbits'); comp.append('warm_started_adaptation')
    a = run(root, tmp_path / 'a', r, 36)
    run(root, tmp_path / 'b', r, 21)
    b = run(root, tmp_path / 'b', r, 15)
    for key in STATE:
        np.testing.assert_array_equal(np.asarray(a['state'][key]), np.asarray(b['state'][key]), err_msg=key)
    assert a['rng'] == b['rng'] and a['gauge_rng'] == b['gauge_rng']
    e = [json.loads(line) for line in (tmp_path / 'a/events.jsonl').read_text().splitlines()]
    inherited = [x for x in e if x['event'] == 'adaptation_inherited']
    provisional = [x for x in e if x['event'] == 'adaptation_complete' and x['stage'] == 'provisional']
    assert len(inherited) == len(provisional) == 4
    for x, y in zip(inherited, provisional):
        np.testing.assert_array_equal(x['covariance'], y['metric'])
        assert x['step_size'] == y['step']


def test_omitted_and_explicit_identity_have_identical_trajectories(prepared, tmp_path):
    root, basis = prepared
    r = recipe(basis, orbit_updates=False)
    r['method_selection']['experimental_components'].remove('loading_paint_orbits')
    a = run(root, tmp_path / 'default', r, 36)
    b = run(root, tmp_path / 'identity', dict(r, adaptation_start='identity'), 36)
    for key in STATE:
        np.testing.assert_array_equal(np.asarray(a['state'][key]), np.asarray(b['state'][key]), err_msg=key)
