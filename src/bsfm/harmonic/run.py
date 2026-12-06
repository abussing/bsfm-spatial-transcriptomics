"""Checkpointed experimental harmonic BSFM Gibbs runner.

Canonical Lambda -> joint eta -> sigma -> MGP -> exact PX -> randomized
collapsed factor blocks -> one eta refresh per factor. One conjugate cycle.
"""
import argparse
import hashlib
import json
import os
import pickle
import signal
import time
from pathlib import Path
import numpy as np
from .geometry import PDE
from .target import FactorTarget, load_rule, scales, draw_single_eta, draw_joint_eta, WIDTHS, SCALE
from .backend import Kernel
from .prepare import json_write
from ..sampler.conjugate import compute_Yhat, sample_Lambda_twostage, sample_sigma2_twostage
from ..sampler.shrinkage import compute_qgk, sample_phi, sample_delta_tau
from ..sampler.px import refresh_alpha_gauge
from ..sampler.factor_statistics import sufficient_statistics
from ..sampler.flat_method_audit import slice_one
from ..method_status import validate_harmonic_recipe

STOP=False
def stop_handler(*args):
    global STOP
    STOP=True


def atomic_pickle(path, value):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as stream: pickle.dump(value,stream,protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp,path)


class Runner:
    def method_components(self):
        """Subclasses declare implemented interventions, independently of the recipe."""
        return ()

    target_type = FactorTarget

    def prepare_state(self, resuming):
        """Optional fixed-coordinate contract, before kernels or audit saves."""
        pass

    def make_kernel(self, j, q, seed, tune):
        return Kernel(self.targets[j], q, seed, tune, depth=self.recipe['depth'])

    def make_pde(self):
        return PDE(self.data['slocs'],k=11)

    def make_target(self):
        return self.target_type(self.p,self.rule_arrays,self.g,self.c,self.model)

    def joint_paint(self):
        s=self.state
        Cs=[t.covariance(q,n) for t,q,n in zip(self.targets,s['q'],s['logn'])]
        return draw_joint_eta(self.rng,self.Y,s['loading'],s['alpha'],s['sigma2'],self.ids,Cs)

    def make_orbit(self):
        from .orbits import GaussianOrbits
        s=self.state
        omega=[t.covariance(q,n)/a**2 for t,q,n,a in zip(self.targets,s['q'],s['logn'],s['alpha'])]
        return GaussianOrbits(omega,s['phi'],self.orbit_prior_tau(),self.sharing)

    def saved_geometry(self,target,q,cells):
        z,_,R,aux=target.geometry(q)
        return z,R[np.ix_(cells,cells)],aux

    def loading_prior_scale(self):
        return self.state['alpha']

    def orbit_prior_tau(self):
        return self.state['tau']

    def __init__(self, root, out, rule, model, seed, recipe, initial=None):
        method_receipt=validate_harmonic_recipe(recipe,model,
            alternative=getattr(self,"alternative",False),extra=self.method_components(),
            implementation=type(self).__module__+"."+type(self).__name__)
        self.root,self.out,self.model,self.seed,self.recipe=root,out,model,int(seed),recipe
        out.mkdir(parents=True,exist_ok=True);(out/'draws').mkdir(exist_ok=True)
        self.log=(out/'events.jsonl').open('a',buffering=1)
        self.data=dict(np.load(root/'data.npz',allow_pickle=False))
        self.Y=self.data['Y'];self.ids=self.data['cell_id'];self.g,self.n=self.Y.shape
        init=dict(np.load(root/'gpinit.npz',allow_pickle=False))
        self.c,_,self.k=init['Lam_seed'].shape
        self.slices=[slice(np.flatnonzero(self.ids==c)[0],np.flatnonzero(self.ids==c)[-1]+1) for c in range(self.c)]
        self.sharing=np.full(self.k,.2);self.ones=np.ones_like(self.Y);self.b=.25*np.var(self.Y,axis=1)
        self.build_targets(rule,model)
        self.bank=dict(np.load(root/'bank.npz',allow_pickle=False))
        source=Path(__file__).parents[1]
        code={str(f.relative_to(source)):hashlib.sha256(f.read_bytes()).hexdigest()
              for f in source.rglob('*.py')}
        hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                for f in (root/'data.npz',root/'gpinit.npz',root/'bank.npz',rule)}
        hashes.update(self.identity_inputs())
        self.identity=dict(code=code,inputs=hashes,model=model,seed=seed,recipe=recipe,
                           method_selection=method_receipt)
        if initial is not None:
            from .initialize import read_initial
            initial_arrays, initial_record = read_initial(initial, hashes, model)
            self.identity['initial_state']=dict(
                sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
                manifest_sha256=hashlib.sha256(initial.with_suffix('.json').read_bytes()).hexdigest())
        checkpoint=out/'checkpoint.pkl'
        if checkpoint.exists():
            # Only self-created trusted checkpoint, never arbitrary downloaded pickle.
            old=pickle.loads(checkpoint.read_bytes())
            if old['identity']!=self.identity: raise ValueError('Resume source/input/recipe drift')
            self.state=old['state'];self.rng=np.random.default_rng();self.rng.bit_generator.state=old['rng']
            self.prepare_state(resuming=True)
            self.gauge=np.random.default_rng();self.gauge.bit_generator.state=old['gauge_rng']
            np.random.set_state(old['numpy_rng'])
            self.after_state_ready()
            self.kernels=[]
            for j,kstate in enumerate(old['kernels']):
                if kstate is None:self.kernels.append(None);continue
                self.context(j)
                ker=self.make_kernel(j,kstate['initial_q'],kstate['seed'],kstate['tune'])
                ker.restore(kstate);self.kernels.append(ker)
            np.random.set_state(old['numpy_rng'])
            self.emit('resume',stage=self.state['stage'],sweeps=self.state['sweeps'])
        else:
            np.random.seed(seed);self.rng=np.random.default_rng(seed+1);self.gauge=np.random.default_rng(seed+2)
            loading,eta=init['Lam_seed'].copy(),init['eta_seed'].copy()
            alpha=np.maximum(eta.std(axis=1),1e-3);zeta=np.full(self.k,.5)
            sigma=sample_sigma2_twostage(self.Y,compute_Yhat(loading,eta,self.slices),self.ones,2.,self.b)
            loading,eta,alpha,px=refresh_alpha_gauge(loading,eta,alpha,self.gauge,self.sharing,'harmonic_start')
            q=[self.initial_position(j,alpha[j],float(np.clip(init['field_ls'][j],.04,.5))) for j in range(self.k)]
            self.state=dict(loading=loading,eta=eta,alpha=alpha,zeta=zeta,sigma2=sigma,
                phi=np.ones((self.g,self.k)),delta=np.ones(self.k),tau=np.ones(self.k),q=q,
                logn=np.log(alpha**2*.5),stage='provisional',factor=0,adapt_done=0,
                stage_sweeps=0,sweeps=0,retained=0,epoch=0,rewarms=0,
                windows=[[] for _ in range(self.k)],bad_windows=[0]*self.k,
                kernel_tune=[recipe['provisional']]*self.k,seconds=0.,checkpoints=0)
            self.kernels=[None]*self.k
            if initial is not None:
                for key, value in initial_arrays.items():
                    self.state[key]=value.copy()
                self.emit('imported_initial_state',source=initial_record,
                          tuning_reused=False,truth_access=False)
            self.prepare_state(resuming=False)
            self.after_state_ready()
            self.emit('initialized',init=('coherent flat state plus optimized harmonic warps' if initial is not None
                      else 'canonical GP-smooth/SVD; identity harmonic coefficients; observed-data range start'),
                      truth_access=False,px=px if initial is None else None)
        json_write(out/"method-selection.json",method_receipt)
        self.emit("method_selection",**method_receipt)
        self.start=time.perf_counter()
        if not checkpoint.exists() and self.recipe.get('audit_stages',False):
            self.save_audit('initial')

    # ---- model hooks (defaults reproduce the harmonic/flat construction exactly) ----
    def build_targets(self,rule,model):
        self.p=self.make_pde()
        self.rule_arrays=load_rule(rule)
        self.targets=[self.make_target() for _ in range(self.k)]

    def initial_position(self,j,alpha,ell):
        if self.model=='flat': return np.array([np.log(alpha**2*.5),np.log(ell)])
        aff=np.array([np.log(1/(SCALE*ell)),0,np.log(1/(SCALE*ell))])
        aff=np.clip(aff,-.95*WIDTHS,.95*WIDTHS)
        return np.r_[np.log(alpha**2*.5),0.,np.arctanh(aff/WIDTHS),np.zeros(2*self.p.q)]

    def identity_inputs(self):
        """Extra input files (name -> sha256) that pin the scientific target; checked on resume."""
        return {}

    def after_state_ready(self):
        """Called once the chain state exists (fresh or resumed), before any kernel is built."""
        return None

    def fold_report(self,j,target,q,aux):
        if aux is not None: return target.pde.geom(aux[0])
        return dict(flips=0,min_det=1.)

    def emit(self,event,**values):
        def default(v):
            if isinstance(v,np.ndarray):return v.tolist()
            if isinstance(v,np.generic):return v.item()
            return str(v)
        self.log.write(json.dumps(dict(event=event,time=time.time(),**values),default=default)+'\n')

    def context(self,j):
        s=self.state
        u,ct=sufficient_statistics(self.Y,compute_Yhat(s['loading'],s['eta'],self.slices),
            s['loading'],s['eta'],s['sigma2'],j,self.ids)
        qgk=compute_qgk(s['loading'],self.sharing,self.c)
        penalty=s['tau'][j]*np.sum(s['phi'][:,j]*qgk[:,j])
        self.targets[j].set_context(u,ct,penalty,s['logn'][j])
        return u,ct

    def ensure_kernel(self,j,tune):
        if self.kernels[j] is None:
            self.state['kernel_tune'][j]=tune
            self.kernels[j]=self.make_kernel(j,self.state['q'][j],
                self.seed+1000*(1+self.state['rewarms'])+100*self.state['epoch']+j,tune)

    def transition(self,j):
        s=self.state;t=self.targets[j];q=s['q'][j]
        logn,cost=slice_one(lambda v:t.value_gradient(q,nugget=v,gradient=False),s['logn'][j],
            self.rng,width=1.,max_steps=16,max_shrink=256)
        s['logn'][j]=logn;t.nugget=logn
        q,stats=self.kernels[j].transition(q)
        s['q'][j]=q
        s['alpha'][j],s['zeta'][j]=scales(q[0],logn)
        a=np.exp(logn)*t.u
        stats.update(factor=j,stage=s['stage'],sweep=s['sweeps'],epoch=s['epoch'],
                     slice=cost,zeta=s['zeta'][j],alpha=s['alpha'][j],
                     nugget_information_median=float(np.median(a)),
                     spatial_information_median=float(np.median(np.exp(q[0])*t.u/(1+a))))
        self.emit('transition',**stats)
        return stats

    def refresh_eta(self,j):
        s=self.state;t=self.targets[j]
        s['eta'][j]=draw_single_eta(self.rng,t.covariance(s['q'][j],s['logn'][j]),t.u,t.ct)

    def warm_step(self):
        s=self.state;j=s['factor'];tune=self.recipe['provisional'] if s['stage']=='provisional' else self.recipe['adaptation']
        self.context(j);self.ensure_kernel(j,tune);self.transition(j);s['adapt_done']+=1
        if s['adapt_done']==tune:
            self.kernels[j].freeze();self.refresh_eta(j)
            self.emit('adaptation_complete',stage=s['stage'],factor=j,steps=tune,
                metric=self.kernels[j].step.potential._cov,step=self.kernels[j].step.step_adapt.current(False))
            print('ADAPTED',s['stage'],'factor',j,'seconds',round(self.elapsed(),1),flush=True)
            s['adapt_done']=0
            if s['stage']=='rewarm':
                s['stage']='cooldown';s['stage_sweeps']=0;s['retained']=0
                s['windows']=[[] for _ in range(self.k)];s['bad_windows']=[0]*self.k
            else:
                s['factor']+=1
                if s['factor']==self.k:
                    s['factor']=0;s['stage_sweeps']=0
                    s['stage']='settle' if s['stage']=='provisional' else 'production'
                    if self.recipe.get('audit_stages',False):
                        self.save_audit('after_provisional' if s['stage']=='settle' else 'after_final_adaptation')

    def sweep(self):
        s=self.state;started=time.perf_counter()
        s['loading']=sample_Lambda_twostage(self.Y,s['eta'],s['sigma2'],self.ones,self.loading_prior_scale(),
            s['phi'],s['tau'],self.sharing,self.slices)
        t0=time.perf_counter()
        s['eta']=self.joint_paint()
        eta_seconds=time.perf_counter()-t0
        s['sigma2']=sample_sigma2_twostage(self.Y,compute_Yhat(s['loading'],s['eta'],self.slices),self.ones,2.,self.b)
        qgk=compute_qgk(s['loading'],self.sharing,self.c)
        s['phi']=sample_phi(qgk,self.loading_prior_scale(),s['tau'],self.c,self.g,self.k)
        s['delta'],s['tau']=sample_delta_tau(qgk,self.loading_prior_scale(),s['phi'],s['delta'],self.k,self.c,self.g)
        s['loading'],s['eta'],s['alpha'],px_audit=refresh_alpha_gauge(s['loading'],s['eta'],s['alpha'],
            self.gauge,self.sharing,'harmonic_gibbs')
        for j in range(self.k):
            s['q'][j][0]=2*np.log(s['alpha'][j])+np.log(s['zeta'][j])
            s['logn'][j]=2*np.log(s['alpha'][j])+np.log1p(-s['zeta'][j])
        stats=[]
        for j in self.rng.permutation(self.k):
            self.context(j);st=self.transition(j);self.refresh_eta(j);stats.append(st)
            if s['stage']=='production':s['windows'][j].append((st['acceptance'],st['divergence']))
        # A fully uncollapsed boundary: every factor's required eta refresh is complete.
        if self.recipe.get('orbit_updates', False):
            began=time.perf_counter()
            orbit=self.make_orbit()
            s['loading'],s['eta'],audit=orbit.update(s['loading'],s['eta'],s['alpha'],self.rng)
            for j in range(self.k):
                self.context(j)
                self.kernels[j].ev.clear()
            audit['total_seconds']=time.perf_counter()-began
            self.emit('orbit_update',sweep=s['sweeps']+1,epoch=s['epoch'],**audit)
        s['sweeps']+=1;s['stage_sweeps']+=1
        self.emit('sweep',stage=s['stage'],sweep=s['sweeps'],epoch=s['epoch'],
            seconds=time.perf_counter()-started,joint_eta_seconds=eta_seconds,px=px_audit,
            signal_rmse=float(np.sqrt(np.mean((self.Y-compute_Yhat(s['loading'],s['eta'],self.slices))**2))))
        if s['stage']=='production':
            s['retained']+=1;self.save_draw()
            candidates=[]
            for j,window in enumerate(s['windows']):
                if len(window)==self.recipe['window']:
                    acc=np.mean([v[0] for v in window]);div=np.mean([v[1] for v in window])
                    bad=acc<.6 or div>.05;s['bad_windows'][j]=s['bad_windows'][j]+1 if bad else 0
                    self.emit('health_window',factor=j,acceptance=acc,divergences=div,bad=bad,sweep=s['sweeps'])
                    s['windows'][j]=[]
                    if s['bad_windows'][j]>=2:candidates.append(j)
            if candidates:
                j=candidates[0];s['rewarms']+=1;s['epoch']+=1;s['retained']=0
                s['stage']='rewarm';s['factor']=j;s['adapt_done']=0;self.kernels[j]=None
                self.emit('rewarm_trigger',factor=j,candidates=candidates,sweep=s['sweeps'],epoch=s['epoch'])
        elif s['stage']=='settle' and s['stage_sweeps']==self.recipe['settle']:
            if self.recipe.get('audit_stages',False):self.save_audit('after_settling')
            s['stage']='final_adapt';s['factor']=0;s['adapt_done']=0;self.kernels=[None]*self.k
        elif s['stage']=='cooldown' and s['stage_sweeps']==self.recipe['cooldown']:
            s['stage']='production';s['stage_sweeps']=0
        if s['sweeps']%10==0:
            if self.recipe.get('audit_stages',False):self.save_audit('sweep')
            print('GIBBS',s['stage'],'sweep',s['sweeps'],'retained',s['retained'],'epoch',s['epoch'],
                  'rewarm',s['rewarms'],'seconds',round(self.elapsed(),1),flush=True)

    def save_draw(self):
        self.save_state(self.out/'draws'/f"sweep-{self.state['sweeps']:06d}.npz")

    def save_audit(self,label):
        folder=self.out/'audit';folder.mkdir(exist_ok=True)
        self.save_state(folder/f"{self.state['sweeps']:06d}-{label}-epoch{self.state['epoch']}.npz")

    def save_state(self,name):
        s=self.state;cells=self.bank['cells'];kernels=[];det=[];geometry=[]
        for j,t in enumerate(self.targets):
            z,part,aux=self.saved_geometry(t,s['q'][j],cells);kernels.append(part)
            geometry.append(z);det.append(self.fold_report(j,t,s['q'][j],aux))
        temporary=name.with_suffix('.tmp.npz')
        np.savez_compressed(temporary,**{k:s[k] for k in ('loading','eta','alpha','zeta','sigma2','phi','delta','tau','q','logn')},
            kernels=kernels,warped=geometry,epoch=s['epoch'],sweep=s['sweeps'],
            triangle_flips=[d['flips'] for d in det],minimum_det=[d['min_det'] for d in det])
        os.replace(temporary,name)

    def elapsed(self):return self.state['seconds']+time.perf_counter()-self.start

    def checkpoint(self,status='running'):
        self.state['seconds']=self.elapsed();self.start=time.perf_counter();self.state['checkpoints']+=1
        atomic_pickle(self.out/'checkpoint.pkl',dict(identity=self.identity,state=self.state,
            rng=self.rng.bit_generator.state,gauge_rng=self.gauge.bit_generator.state,
            numpy_rng=np.random.get_state(),kernels=[None if k is None else k.save() for k in self.kernels]))
        if self.recipe.get('archive_checkpoint_every') and self.state['sweeps']>0 and self.state['sweeps']%self.recipe['archive_checkpoint_every']==0:
            archive=self.out/'checkpoints';archive.mkdir(exist_ok=True)
            dest=archive/f"sweep-{self.state['sweeps']:06d}-epoch{self.state['epoch']}.pkl"
            if not dest.exists():
                import shutil
                shutil.copy2(self.out/'checkpoint.pkl',dest)
        json_write(self.out/'status.tmp.json',dict(status=status,model=self.model,seed=self.seed,
            **{k:self.state[k] for k in ('stage','factor','adapt_done','sweeps','retained','epoch','rewarms','seconds','checkpoints')}))
        os.replace(self.out/'status.tmp.json',self.out/'status.json')

    def run(self,stop_after=None,stop_at_sweep=None):
        steps=0
        try:
            while not STOP:
                s=self.state
                if stop_at_sweep is not None and s['sweeps']>=stop_at_sweep:
                    self.checkpoint('milestone_complete');return
                if s['stage']=='production' and s['retained']>=self.recipe['draws']:
                    self.checkpoint('complete');return
                if s['sweeps']>=self.recipe['maximum_sweeps']:
                    self.checkpoint('budget_exhausted');return
                if s['stage'] in ('provisional','final_adapt','rewarm'):self.warm_step()
                else:self.sweep()
                steps+=1
                if s['adapt_done']%10==0 or s['stage'] not in ('provisional','final_adapt','rewarm'):
                    self.checkpoint()
                if stop_after is not None and steps>=stop_after:break
            self.checkpoint('paused')
        except BaseException as exc:
            # Last committed checkpoint stays intact; do not overwrite it with
            # a half-completed Gibbs sweep or half-advanced random streams.
            self.emit('failure',error=repr(exc));json_write(self.out/'failure.json',dict(error=repr(exc)))
            raise
        finally:self.log.close()


def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a.add_argument('--rule',type=Path,required=True);a.add_argument('--model',choices=['harmonic','flat'],required=True)
    a.add_argument('--seed',type=int,required=True);a.add_argument('--recipe',type=Path,required=True);a.add_argument('--stop-after',type=int)
    a.add_argument('--initial-state',type=Path,help='Authenticated, data-only harmonic initializer; never old NUTS tuning')
    args=a.parse_args();signal.signal(signal.SIGTERM,stop_handler);signal.signal(signal.SIGUSR1,stop_handler)
    Runner(args.root,args.out,args.rule,args.model,args.seed,json.loads(args.recipe.read_text()),args.initial_state).run(args.stop_after)


if __name__=='__main__':main()
