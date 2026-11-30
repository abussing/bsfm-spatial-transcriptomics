"""Authenticated matched continuations with fresh random streams, saved tuning."""
import argparse
import copy
import hashlib
import json
import pickle
import signal
from pathlib import Path
import numpy as np
from .run import Runner
from . import run as runner_module
from .backend import Kernel
from .prepare import json_write

PHYSICAL = ('loading','eta','alpha','zeta','sigma2','phi','delta','tau','q','logn')


class Continuation(Runner):
    def __init__(self, root, out, rule, seed, recipe, parent):
        record = json.loads(parent.read_text())
        raw = Path(record['checkpoint']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != record['sha256']:
            raise ValueError('Parent checkpoint hash mismatch')
        # Trusted, locally created checkpoint pinned by the external run manifest.
        old = pickle.loads(raw)
        if old['identity']['model'] != 'harmonic' or old['state']['stage'] != 'production':
            raise ValueError('Parent must be a full harmonic state after a complete production sweep')
        recipe = dict(recipe, continuation_parent=record, audit_stages=False)
        resume = (out/'checkpoint.pkl').exists()
        super().__init__(root,out,rule,'harmonic',seed,recipe)
        if old['identity']['inputs'] != self.identity['inputs']:
            raise ValueError('Parent observations/indices/feature rule differ')
        # These modules determine the unchanged scientific target and ordinary kernels.
        for name in record['unchanged_modules']:
            if old['identity']['code'][name] != self.identity['code'][name]:
                raise ValueError('Scientific target/ordinary kernel changed: '+name)
        for name in ('adaptation','window','cooldown','depth'):
            if recipe[name] != old['identity']['recipe'][name]:
                raise ValueError('Inherited tuning/recovery policy changed: '+name)
        if resume:
            return
        self.state = copy.deepcopy(old['state'])
        for key in ('sweeps','retained','stage_sweeps','epoch','rewarms','checkpoints','factor','adapt_done'):
            self.state[key] = 0
        self.state['seconds'] = 0.
        self.state['windows'] = [[] for _ in range(self.k)]
        self.state['bad_windows'] = [0]*self.k
        self.rng = np.random.default_rng(seed+1)
        self.gauge = np.random.default_rng(seed+2)
        np.random.seed(seed)
        self.kernels = []
        for j,saved in enumerate(old['kernels']):
            if saved is None or saved['state'].tune:
                raise ValueError('Parent factor tuning is missing or not frozen')
            self.context(j)
            ker = Kernel(self.targets[j],saved['initial_q'],saved['seed'],saved['tune'],depth=recipe['depth'])
            ker.restore(saved)
            cov = ker.step.potential._cov.copy()
            epsilon = ker.step.step_adapt.current(False)
            # PyMC setup_chain replaces sampling and momentum RNGs, not learned tuning.
            ker.step.setup_chain(np.random.default_rng(seed+10000+j),0,recipe['draws'])
            np.testing.assert_array_equal(cov,ker.step.potential._cov)
            assert epsilon == ker.step.step_adapt.current(False) and not ker.step.tune
            self.kernels.append(ker)
        np.random.seed(seed)
        for key in PHYSICAL:
            np.testing.assert_array_equal(self.state[key],old['state'][key])
        self.emit('continuation_import',parent=record,physical_state_exact=True,
                  inherited_tuning=True,new_random_streams=True,truth_read=False,
                  interpretation='Earlier generic constructor initialization was discarded before any transition')
        self.save_audit('continuation_initial')
        self.checkpoint()


def main():
    p=argparse.ArgumentParser()
    for key in ('root','out','rule','recipe','parent'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--until-sweep',type=int,default=200)
    a=p.parse_args()
    signal.signal(signal.SIGUSR1,runner_module.stop_handler)
    signal.signal(signal.SIGTERM,runner_module.stop_handler)
    r=Continuation(a.root,a.out,a.rule,a.seed,json.loads(a.recipe.read_text()),a.parent)
    r.run(stop_at_sweep=a.until_sweep)
    st=json.loads((a.out/'status.json').read_text())
    if st['sweeps'] < a.until_sweep:
        raise RuntimeError('Continuation stopped before requested milestone; checkpoint preserved')


if __name__=='__main__':main()
