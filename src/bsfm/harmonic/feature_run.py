"""Opt-in device-backed harmonic full-prior runner; unchanged Gibbs schedule."""
import argparse, json, signal, time
from pathlib import Path
import numpy as np
import jax
from . import run as base
from .full_prior import FullPriorRunner, verified_spec, C0
from .feature_target import FeatureTarget, AlternativeFeatureTarget, FeatureOrbits
from . import feature_backend as fb


class FeatureRunner(FullPriorRunner):
    def method_components(self):
        return super().method_components() + ("feature_device_backend",)

    def __init__(self,*args,platform,representation='auto',**kwargs):
        self.platform=platform;self.representation=representation
        self.device=fb.device_for(platform)
        super().__init__(*args,**kwargs)
        self.emit('numerical_backend',platform=platform,device=str(self.device),
            device_kind=self.device.device_kind,representation=representation,
            joint_paint='canonical feature PCG, actual residual verified',
            precision='float64',harmonic_FEM='unchanged CPU sparse solve')

    def make_target(self):
        cls=AlternativeFeatureTarget if self.alternative else FeatureTarget
        return cls(self.p,self.rule_arrays,self.g,self.c,self.model,
            platform=self.platform,representation=self.representation)

    def refresh_eta(self,j):
        s=self.state
        s['eta'][j]=self.targets[j].draw_paint(self.rng,s['q'][j],s['logn'][j])

    def joint_paint(self):
        s=self.state
        F=jax.numpy.stack([t.feature_geometry(q)[1] for t,q in zip(self.targets,s['q'])])
        result,diag=fb.draw_joint(self.rng,y=self.Y,loading=s['loading'],sigma2=s['sigma2'],
            ids=self.ids,features_=F,logvs=np.asarray(s['q'])[:,0],logvn=s['logn'],device=self.device,
            tolerance=self.recipe.get('joint_eta_tolerance',1e-10),
            maximum_iterations=self.recipe.get('joint_eta_maximum_iterations',500))
        self.emit('joint_eta_solve',sweep=s['sweeps'],epoch=s['epoch'],**diag)
        return result

    def make_orbit(self):
        s=self.state
        return FeatureOrbits(self.targets,s['q'],s['logn'],s['alpha'],s['phi'],self.orbit_prior_tau(),self.sharing)

    def saved_geometry(self,target,q,cells):
        return target.kernel_subset(q,cells)


def make_runner(root,task,out=None,recipe=None):
    spec=verified_spec(root);rc=dict(spec['recipe'] if recipe is None else recipe)
    backend=spec['numerical_backend']
    basis=spec.get('basis','inputs/basis.npz')
    rc.update(prior_arm=task['arm'],c0=C0,basis_sha256=spec['input_hashes'][basis],
              numerical_backend=backend)
    model=task.get('model','harmonic')
    if model not in ('flat','harmonic'):raise ValueError('Unknown spatial model')
    return FeatureRunner(root/task.get('inputs','inputs'),out or root/task['output'],
        root/task.get('rule',spec['rule']),model,
        task['seed'],rc,root/task['initial'] if task.get('initial') else None,arm=task['arm'],
        basis=root/basis,basis_sha256=rc['basis_sha256'],**backend)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('task',type=int)
    args=ap.parse_args();spec=verified_spec(args.root)
    signal.signal(signal.SIGTERM,base.stop_handler);signal.signal(signal.SIGUSR1,base.stop_handler)
    runner=make_runner(args.root,spec['tasks'][args.task]);runner.run()
    print('FEATURE_RUN_FINISHED',json.loads((runner.out/'status.json').read_text()),flush=True)


if __name__=='__main__':main()
