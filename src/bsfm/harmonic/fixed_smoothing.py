"""Experimental full-model diagnostic with smoothing excluded from NUTS.

The native saved state keeps log precision at q[1]. The actual NUTS position,
gradient and mass matrix omit that coordinate. Gaussian coefficient penalties
remain at the declared precision. No truth file is opened by this runner.
"""
import argparse, json, signal
from pathlib import Path
import numpy as np
from . import run as base
from .backend import Kernel
from .full_prior import FullPriorRunner, verified_spec, C0


class RestrictedTarget:
    def __init__(self, target, log_precision):
        self.target=target
        self.log_precision=float(log_precision)
        self.keep=np.delete(np.arange(target.dimension),1)
        self.dimension=len(self.keep)

    @property
    def calls(self):return self.target.calls

    def expand(self, x):
        x=np.asarray(x,float)
        if x.shape!=(self.dimension,):raise ValueError('Reduced position dimension')
        q=np.empty(self.dimension+1)
        q[self.keep]=x;q[1]=self.log_precision
        return q

    def reduce(self, q):
        q=np.asarray(q,float)
        if q.shape!=(self.dimension+1,) or q[1]!=self.log_precision:
            raise ValueError('Fixed smoothing coordinate drift')
        return q[self.keep].copy()

    def value_gradient(self,x):
        value,gradient=self.target.value_gradient(self.expand(x))
        return value,gradient[self.keep]


class FixedSmoothingKernel:
    def __init__(self,target,q,seed,tune,depth=8):
        self.restricted=RestrictedTarget(target,q[1])
        self.initial_q=np.asarray(q).copy()
        self.seed,self.tune=int(seed),int(tune)
        self.inner=Kernel(self.restricted,self.restricted.reduce(q),seed,tune,depth)
        self.step,self.ev=self.inner.step,self.inner.ev

    def transition(self,q):
        x,stats=self.inner.transition(self.restricted.reduce(q))
        stats.update(nuts_dimension=len(x),fixed_log_smoothing=self.restricted.log_precision)
        return self.restricted.expand(x),stats

    def freeze(self):self.inner.freeze()

    def save(self):
        return dict(initial_q=self.initial_q,seed=self.seed,tune=self.tune,
                    fixed_log_precision=self.restricted.log_precision,
                    coordinate_indices=self.restricted.keep,inner=self.inner.save())

    def restore(self,state):
        if state['fixed_log_precision']!=self.restricted.log_precision:
            raise ValueError('Resume fixed smoothing drift')
        np.testing.assert_array_equal(state['coordinate_indices'],self.restricted.keep)
        self.inner.restore(state['inner'])


class FixedSmoothingRunner(FullPriorRunner):
    def method_components(self):
        return super().method_components() + ("fixed_smoothing_diagnostic",)

    def __init__(self,*args,fixed_log_precision,**kwargs):
        self.fixed_log_precision=np.asarray(fixed_log_precision,float)
        if not np.isfinite(self.fixed_log_precision).all():raise ValueError('Nonfinite fixed precision')
        super().__init__(*args,**kwargs)
        self.emit('fixed_smoothing',log_precision=self.fixed_log_precision,
                  precision=np.exp(self.fixed_log_precision),sampled=False,
                  policy='Generating precision and frozen initial factor assignment supplied externally')

    def prepare_state(self,resuming):
        if self.fixed_log_precision.shape!=(self.k,):raise ValueError('One precision per factor required')
        if resuming:self.assert_fixed()
        else:
            self.state['q']=np.asarray(self.state['q']).copy()
            self.state['q'][:,1]=self.fixed_log_precision

    def assert_fixed(self):
        np.testing.assert_array_equal(np.asarray(self.state['q'])[:,1],self.fixed_log_precision)

    def make_kernel(self,j,q,seed,tune):
        self.assert_fixed()
        if q[1]!=self.fixed_log_precision[j]:raise ValueError('Kernel precision mismatch')
        return FixedSmoothingKernel(self.targets[j],q,seed,tune,depth=self.recipe['depth'])

    def save_state(self,name):
        self.assert_fixed();super().save_state(name)

    def checkpoint(self,status='running'):
        self.assert_fixed();super().checkpoint(status)


def make_runner(root,task,out=None,recipe=None):
    spec=verified_spec(root)
    rc=dict(spec['recipe'] if recipe is None else recipe)
    rc.update(prior_arm=task['arm'],c0=C0,basis_sha256=spec['input_hashes']['inputs/basis.npz'],
              fixed_log_precision=task['fixed_log_precision'],
              smoothing_assignment=task['raw_to_truth'],
              smoothing_provenance_sha256=spec['input_hashes']['provenance/fixed-smoothing.json'])
    return FixedSmoothingRunner(root/'inputs',out or root/task['output'],root/spec['rule'],
        'harmonic',task['seed'],rc,root/task['initial'],arm=task['arm'],
        basis=root/'inputs/basis.npz',basis_sha256=rc['basis_sha256'],
        fixed_log_precision=rc['fixed_log_precision'])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('task',type=int)
    a=ap.parse_args();spec=verified_spec(a.root);task=spec['tasks'][a.task]
    signal.signal(signal.SIGTERM,base.stop_handler);signal.signal(signal.SIGUSR1,base.stop_handler)
    r=make_runner(a.root,task);r.run()
    print('FIXED_SMOOTHING_FINISHED',task,json.loads((r.out/'status.json').read_text()),flush=True)


if __name__=='__main__':main()
