"""Check the real sweep passes each prior's scale to canonical conjugate draws.

Warp transitions and paint updates are held fixed here to isolate this contract;
test_velocity_feature covers the complete sampler and its resume path.
"""
import inspect
import numpy as np
import pytest

import bsfm.harmonic.run as hr
from bsfm.harmonic.alternative_geometry import AlternativeTarget
from bsfm.harmonic.full_prior import C0
from bsfm.velocity.run import VelocityRunner
from bsfm.velocity.feature import VelocityFeatureRunner


def test_prior_a_calibration_agrees_between_target_and_runner():
    assert AlternativeTarget.c0 == C0 == .5


@pytest.mark.parametrize('runner_type', [VelocityRunner, VelocityFeatureRunner])
@pytest.mark.parametrize('alternative', [False, True])
def test_sweep_passes_current_prior_scale_to_each_conjugate_draw(monkeypatch, runner_type, alternative):
    rng = np.random.default_rng(38)
    r = runner_type.__new__(runner_type)
    r.alternative = alternative
    r.c, r.g, r.k, r.n = 2, 3, 2, 8
    r.Y = rng.normal(size=(r.g, r.n))
    r.ones = np.ones_like(r.Y)
    r.b = .25 * np.var(r.Y, axis=1)
    r.slices = [slice(0, 4), slice(4, 8)]
    r.sharing = np.full(r.k, .2)
    r.rng = np.random.default_rng(39)
    r.gauge = np.random.default_rng(40)
    r.recipe = dict(orbit_updates=False, settle=100)
    alpha = np.array([1.3, .7]); zeta = np.array([.1, .95])
    q = np.zeros((r.k, 7)); q[:, 0] = np.log(alpha**2*zeta)
    r.state = dict(loading=rng.normal(size=(r.c,r.g,r.k)), eta=rng.normal(size=(r.k,r.n)),
                   sigma2=np.full(r.g,.7), alpha=alpha, zeta=zeta, q=q,
                   logn=np.log(alpha**2*(1-zeta)), phi=np.ones((r.g,r.k)),
                   delta=np.ones(r.k), tau=np.ones(r.k), stage='settle', sweeps=0,
                   stage_sweeps=0, epoch=0)
    r.joint_paint = lambda: r.state['eta'].copy()
    r.context = lambda j: None
    r.transition = lambda j: dict(acceptance=1., divergence=False)
    r.refresh_eta = lambda j: None
    r.emit = lambda *args, **kwargs: None

    calls = []
    for name in ('sample_Lambda_twostage', 'sample_phi', 'sample_delta_tau'):
        original = getattr(hr, name)
        signature = inspect.signature(original)

        def spy(*args, _name=name, _original=original, _signature=signature, **kwargs):
            supplied = _signature.bind(*args, **kwargs).arguments['alpha']
            expected = (np.sqrt(np.exp(r.state['logn'])/.5) if alternative
                        else r.state['alpha'])
            # These states distinguish the alternative from accidentally using alpha.
            if alternative:
                assert not np.allclose(expected, r.state['alpha'])
            np.testing.assert_allclose(supplied, expected, rtol=1e-13, atol=0,
                                       err_msg=_name)
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(hr, name, spy)

    # The second sweep verifies that the actual PX refresh changed alpha/logn,
    # and the next conjugate updates use that current scale, not a cached one.
    initial_alpha = r.state['alpha'].copy()
    r.sweep()
    assert not np.array_equal(initial_alpha, r.state['alpha'])
    r.sweep()
    assert calls == ['sample_Lambda_twostage', 'sample_phi', 'sample_delta_tau'] * 2
