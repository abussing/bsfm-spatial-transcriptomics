"""Experimental, model-wide nugget-anchored hierarchy; explicit O/A runner.

No production default changes. The alternative is applied to all factors and
all loading-prior conditionals, with the same Gaussian/Gamma draw algorithms.
"""
import argparse, hashlib, json, signal
from pathlib import Path
import numpy as np
from . import run as base
from .run import Runner
from .target import FactorTarget
from .alternative_geometry import AlternativeTarget
from .frozen_geometry import authenticated_pde

C0 = .5


def physical_precision_multiplier(q, logn, alternative):
    if not alternative:
        return np.ones(len(logn))
    return np.exp(np.asarray(logn)-np.logaddexp(np.asarray(q)[:, 0], logn)-np.log(C0))


def native_prior_scale(alpha, logn, alternative):
    """Square is the native loading precision, not the physical factor scale."""
    return np.exp(.5*(np.asarray(logn)-np.log(C0))) if alternative else alpha


def prior_delta(B, zeta, phi, tau, sharing):
    from ..sampler.shrinkage import compute_qgk
    a=(1-np.asarray(zeta))/C0
    Q=tau*np.sum(phi*compute_qgk(B,sharing,len(B)),axis=0)
    return float(np.sum(.5*B.shape[0]*B.shape[1]*np.log(a)-.5*(a-1)*Q))


class FullPriorRunner(Runner):
    def method_components(self):
        return super().method_components()

    def __init__(self, *args, arm, basis, basis_sha256, **kwargs):
        if arm not in ('O','A'):
            raise ValueError('Explicit original O or alternative A required')
        self.alternative=arm=='A'
        self.target_type=AlternativeTarget if self.alternative else FactorTarget
        self.basis=Path(basis)
        if hashlib.sha256(self.basis.read_bytes()).hexdigest()!=basis_sha256:
            raise ValueError('Frozen numerical basis changed')
        super().__init__(*args,**kwargs)
        self.emit('full_prior_arm',arm=arm,c0=C0 if self.alternative else None,
                  scope='all factors, all affected updates',sharing_fixed=self.sharing)

    def make_pde(self):
        return authenticated_pde(self.data['slocs'],self.basis)

    def loading_prior_scale(self):
        s=self.state
        return native_prior_scale(s['alpha'],s['logn'],self.alternative)

    def orbit_prior_tau(self):
        s=self.state
        return s['tau']*physical_precision_multiplier(s['q'],s['logn'],self.alternative)


def verified_spec(root):
    spec=json.loads((root/'run-spec.json').read_text())
    for name,h in {**spec['input_hashes'],**spec['code_hashes']}.items():
        if name=='inputs/truth.npz':
            # Deployment authenticates the archive; fitting never opens truth.
            continue
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=h:
            raise ValueError('Source/input drift: '+name)
    return spec


def make_runner(root, task, out=None, recipe=None):
    spec=verified_spec(root)
    rc=dict(spec['recipe'] if recipe is None else recipe)
    # Include arm and exact basis in the ordinary resume identity.
    rc.update(prior_arm=task['arm'],c0=C0,
              basis_sha256=spec['input_hashes']['inputs/basis.npz'])
    return FullPriorRunner(root/'inputs',out or root/task['output'],root/spec['rule'],
        'harmonic',task['seed'],rc,root/task['initial'],arm=task['arm'],
        basis=root/'inputs/basis.npz',basis_sha256=rc['basis_sha256'])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('task',type=int)
    args=ap.parse_args();spec=verified_spec(args.root);task=spec['tasks'][args.task]
    signal.signal(signal.SIGTERM,base.stop_handler);signal.signal(signal.SIGUSR1,base.stop_handler)
    runner=make_runner(args.root,task);runner.run()
    status=json.loads((args.root/task['output']/'status.json').read_text())
    print('BOUNDED_CHAIN_FINISHED',task,status,flush=True)


if __name__=='__main__':main()
