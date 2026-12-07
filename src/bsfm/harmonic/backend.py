"""Installed PyMC NUTS, using the validated harmonic engine's callback lifecycle.

No custom integrator or tree building. Clear the callback cache whenever the
Gibbs context or sliced nugget changes. Persist PyMC's public sampling_state.
"""
import time
import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pytensor.graph.op import Op


class Evaluator:
    def __init__(self, target):
        self.target = target
        self.clear()
    def clear(self):
        self.q = self.result = None
    def __call__(self, q):
        if self.q is None or not np.array_equal(q, self.q):
            self.result = self.target.value_gradient(q)
            self.q = q.copy()
        return self.result


class Gradient(Op):
    itypes, otypes = [pt.dvector], [pt.dvector]
    def __init__(self, ev): self.ev = ev
    def perform(self, node, inputs, outputs): outputs[0][0] = self.ev(inputs[0])[1]


class Logp(Op):
    itypes, otypes = [pt.dvector], [pt.dscalar]
    def __init__(self, ev): self.ev, self.g = ev, Gradient(ev)
    def perform(self, node, inputs, outputs): outputs[0][0] = np.asarray(self.ev(inputs[0])[0])
    def pullback(self, inputs, outputs, cotangents): return [cotangents[0]*self.g(inputs[0])]


class Kernel:
    def __init__(self, target, q, seed, tune, depth=8, initial_tuning=None):
        self.initial_q, self.seed, self.tune = np.asarray(q).copy(), int(seed), int(tune)
        self.ev = Evaluator(target)
        with pm.Model() as model:
            variable = pm.Flat('q', shape=len(q), initval=q, transform=None, default_transform=None)
            pm.Potential('full_conditional', Logp(self.ev)(variable))
            if initial_tuning is None:
                # Preserve the historical constructor and random-number path.
                _, self.step = pm.init_nuts(init='adapt_full', chains=1, random_seed=int(seed),
                    initvals={'q': q}, model=model, tune=int(tune), progressbar=False, quiet=True,
                    target_accept=.9, max_treedepth=depth, early_max_treedepth=depth,
                    step_scale=.15, Emax=1000.)
            else:
                from pymc.step_methods.hmc.quadpotential import QuadPotentialFullAdapt
                cov = np.array(initial_tuning['covariance'], dtype=float, copy=True)
                step = float(initial_tuning['step_size'])
                if cov.shape != (len(q), len(q)) or not np.isfinite(cov).all():
                    raise ValueError('Inherited covariance must be finite and match the NUTS block')
                if not np.allclose(cov, cov.T, rtol=0, atol=1e-12) or not np.isfinite(step) or step <= 0:
                    raise ValueError('Inherited covariance must be symmetric; step size must be positive')
                np.linalg.cholesky(cov)
                # Same weight/window settings as init_nuts(adapt_full). Fresh
                # accumulators are centred at the current q, not the old mean.
                potential = QuadPotentialFullAdapt(len(q), np.asarray(q).copy(), cov, 10)
                self.step = pm.NUTS(model=model, potential=potential, rng=int(seed),
                    initial_point={'q': np.asarray(q).copy()}, target_accept=.9,
                    max_treedepth=depth, early_max_treedepth=depth,
                    step_scale=step * len(q)**.25, Emax=1000.)
        self.step.setup_chain(np.random.default_rng(int(seed)+1), int(tune), 100000)
        self.step.tune = bool(tune)
        self.step.reset_tuning()
        self.step.iter_count = 0

    def freeze(self):
        self.step.stop_tuning()

    def tuning_parameters(self):
        """Frozen covariance convention used by PyMC, and its averaged step size."""
        return dict(covariance=self.step.potential._cov.copy(),
                    step_size=float(self.step.step_adapt.current(False)))

    def transition(self, q):
        # A repeated q with a new u/ct/penalty/nugget is a DIFFERENT target.
        self.ev.clear()
        start = time.perf_counter()
        calls = self.ev.target.calls
        point, stats = self.step.step({'q': np.asarray(q).copy()})
        raw = stats[0]
        s = self.step
        if s.potential._chol_error is not None:
            raise FloatingPointError(str(s.potential._chol_error))
        return point['q'].copy(), dict(acceptance=float(raw['mean_tree_accept']),
            divergence=bool(raw['diverging']), leapfrogs=int(raw['tree_size']),
            depth=int(raw['depth']), depth_cap=bool(raw['reached_max_treedepth']),
            energy_error=float(raw['energy_error']), max_energy_error=float(raw['max_energy_error']),
            step_size=float(s.step_size), step_size_bar=float(raw['step_size_bar']),
            evaluations=self.ev.target.calls-calls, seconds=time.perf_counter()-start,
            movement=float(np.linalg.norm(point['q']-q)))

    def save(self):
        return dict(initial_q=self.initial_q,seed=self.seed,tune=self.tune,state=self.step.sampling_state)
    def restore(self, state): self.step.sampling_state = state['state']; self.ev.clear()
