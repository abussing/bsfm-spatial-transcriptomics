"""Data-only flat-state to harmonic initialization; no truth file is read.

The flat field is NOT supplied as a noise-free observation. Each warp is fitted
to the ordinary collapsed factor conditional at one coherent saved Gibbs state.
Spatial/nugget variances and rho=0 are fixed only during this starting-value fit.
All parameters become free again in the unchanged harmonic Gibbs runner.
"""
import argparse
import copy
import hashlib
import json
import os
import pickle
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .geometry import PDE
from .target import FactorTarget, load_rule, WIDTHS, SCALE, scales
from .prepare import json_write
from ..sampler.conjugate import compute_Yhat
from ..sampler.factor_statistics import sufficient_statistics
from ..sampler.shrinkage import compute_qgk

STATE_KEYS=('loading','eta','alpha','zeta','sigma2','phi','delta','tau','q','logn')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lift_flat(q, pde):
    """Match the ACTUAL flat kernel (z=2*s/ell), not its nominal range label."""
    ell=np.exp(q[1])
    affine=np.array([np.log(2/(SCALE*ell)),0.,np.log(2/(SCALE*ell))])
    if np.any(abs(affine)>=WIDTHS):
        raise ValueError('Flat endpoint is outside harmonic affine support; no silent clipping')
    return np.r_[q[0],0.,np.arctanh(affine/WIDTHS),np.zeros(2*pde.q)]


def read_initial(path, expected_inputs, model):
    record=json.loads(path.with_suffix('.json').read_text())
    if model!='harmonic' or record['schema']!='harmonic-flat-initialization.v1':
        raise ValueError('Unsupported initialization target')
    if record['state_sha256']!=sha(path) or record['inputs']!=expected_inputs:
        raise ValueError('Initializer/input hashes differ')
    with np.load(path,allow_pickle=False) as f:
        state={k:f[k].copy() for k in STATE_KEYS}
    if not all(np.isfinite(v).all() for v in state.values()):
        raise ValueError('Nonfinite initial state')
    alpha,zeta=scales(state['q'][:,0],state['logn'])
    np.testing.assert_allclose(state['alpha'],alpha,rtol=2e-12,atol=0)
    np.testing.assert_allclose(state['zeta'],zeta,rtol=2e-12,atol=0)
    return state,record


def save_snapshot(path, state, targets, cells):
    kernels=[];warped=[];flips=[];mindet=[]
    for t,q in zip(targets,state['q']):
        z,_,R,aux=t.geometry(q)
        geom=t.pde.geom(aux[0])
        kernels.append(R[np.ix_(cells,cells)]);warped.append(z)
        flips.append(geom['flips']);mindet.append(geom['min_det'])
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**state,kernels=kernels,warped=warped,
                        triangle_flips=flips,minimum_det=mindet,epoch=0,sweep=0)
    os.replace(tmp,path)


def prepare(root,rule,checkpoint,out,maxiter=220):
    out.mkdir(parents=True,exist_ok=True)
    started=time.perf_counter()
    # Explicit trusted local checkpoint from this sampler. Never unpickle an
    # arbitrary user-supplied internet artifact. Kernels/tuning are discarded.
    old=pickle.loads(checkpoint.read_bytes())
    inputs={f.name:sha(f) for f in (root/'data.npz',root/'gpinit.npz',root/'bank.npz',rule)}
    if old['identity']['model']!='flat' or old['identity']['inputs']!=inputs:
        raise ValueError('The source is not a matching flat chain')
    source=old['state']
    if source['stage']!='production' or source['retained']<old['identity']['recipe']['draws']:
        raise ValueError('Use the predetermined completed flat endpoint')
    if (out/'initial.npz').exists():
        _,record=read_initial(out/'initial.npz',inputs,'harmonic')
        if record['flat_checkpoint_sha256']!=sha(checkpoint) or record['maxiter']!=maxiter:
            raise ValueError('Completed initializer provenance differs')
        return record
    data=dict(np.load(root/'data.npz',allow_pickle=False))
    bank=dict(np.load(root/'bank.npz',allow_pickle=False))
    p=PDE(data['slocs'],k=11);g,n=data['Y'].shape;c,_,k=source['loading'].shape
    slices=[slice(np.flatnonzero(data['cell_id']==t)[0],np.flatnonzero(data['cell_id']==t)[-1]+1) for t in range(c)]
    state={key:np.asarray(source[key]).copy() for key in STATE_KEYS}
    state['q']=np.array([lift_flat(q,p) for q in source['q']])
    targets=[FactorTarget(p,load_rule(rule),g,c,'harmonic') for _ in range(k)]
    flat=FactorTarget(p,load_rule(rule),g,c,'flat')
    lift_errors=[]
    for j,t in enumerate(targets):
        expected=flat.covariance(source['q'][j],source['logn'][j])
        actual=t.covariance(state['q'][j],state['logn'][j])
        error=float(np.max(abs(actual-expected)))
        np.testing.assert_allclose(actual,expected,atol=2e-10,rtol=2e-10)
        lift_errors.append(error)
    save_snapshot(out/'flat-lift.npz',state,targets,bank['cells'])
    yhat=compute_Yhat(state['loading'],state['eta'],slices)
    qgk=compute_qgk(state['loading'],np.full(k,.2),c)
    records=[]
    for j,t in enumerate(targets):
        path=out/f'factor-{j}.npz';record_path=out/f'factor-{j}.json'
        u,ct=sufficient_statistics(data['Y'],yhat,state['loading'],state['eta'],state['sigma2'],j,data['cell_id'])
        penalty=state['tau'][j]*np.sum(state['phi'][:,j]*qgk[:,j])
        t.set_context(u,ct,penalty,state['logn'][j])
        base=state['q'][j].copy();start_value=t.value_gradient(base,gradient=False)
        if path.exists() and record_path.exists():
            rec=json.loads(record_path.read_text())
            if rec['flat_checkpoint_sha256']!=sha(checkpoint) or rec['maxiter']!=maxiter:
                raise ValueError('Partial initializer provenance differs')
            with np.load(path) as f:best=f['q'].copy()
            np.testing.assert_allclose(t.value_gradient(best,gradient=False),rec['final_log_target'],rtol=1e-12)
        else:
            best=base.copy();best_value=start_value;history=[];tick=time.perf_counter()
            def objective(v):
                nonlocal best,best_value
                q=base.copy();q[2:]=v
                value,gradient=t.value_gradient(q)
                if value>best_value:best,best_value=q.copy(),value
                return -value,-gradient[2:]
            def callback(v):
                q=base.copy();q[2:]=v
                value,gradient=t.value_gradient(q)
                history.append(dict(log_target=value,gradient_norm=float(np.linalg.norm(gradient[2:])),
                                    seconds=time.perf_counter()-tick))
            opt=minimize(objective,base[2:],jac=True,method='L-BFGS-B',callback=callback,
                         options=dict(maxiter=maxiter,maxls=40,ftol=1e-11,gtol=1e-5))
            value,gradient=t.value_gradient(best)
            geom=p.geom(t.geometry(best)[3][0])
            if value<start_value-1e-8 or geom['flips']:
                raise RuntimeError('Initializer failed objective/nonfolding admission; original files preserved')
            # Check the *restricted* objective direction independently. This is
            # correctness of optimization plumbing, not an exact-kernel gate.
            direction=np.random.default_rng(909+j).normal(size=len(best)-2);direction/=np.linalg.norm(direction)
            plus=best.copy();minus=best.copy();h=2e-5
            plus[2:]+=h*direction;minus[2:]-=h*direction
            fd=(t.value_gradient(plus,gradient=False)-t.value_gradient(minus,gradient=False))/(2*h)
            analytic=float(gradient[2:]@direction)
            if abs(fd-analytic)>2e-4*max(1.,abs(fd),abs(analytic)):
                raise RuntimeError('Initializer directional derivative mismatch')
            rec=dict(factor=j,start_log_target=start_value,final_log_target=value,
                     improvement=value-start_value,gradient_norm=float(np.linalg.norm(gradient[2:])),
                     optimizer_success=bool(opt.success),optimizer_message=str(opt.message),iterations=int(opt.nit),
                     evaluations=int(opt.nfev),seconds=time.perf_counter()-tick,history=history,geometry=geom,
                     directional_derivative_absolute_error=abs(fd-analytic),maxiter=maxiter,
                     flat_checkpoint_sha256=sha(checkpoint))
            np.savez_compressed(path,q=best,u=u,ct=ct,nugget=t.nugget,penalty=penalty)
            json_write(record_path,rec)
        state['q'][j]=best;records.append(rec)
        print('INITIAL_WARP',j,'objective_gain',rec['improvement'],'gradient',rec['gradient_norm'],flush=True)
    # Preserve all non-warp components byte-for-byte. The prior precision reset
    # is solely for initialization; it is estimated again in deep warmup.
    for key in STATE_KEYS:
        if key!='q':np.testing.assert_array_equal(state[key],np.asarray(source[key]))
    np.testing.assert_array_equal(state['q'][:,0],np.asarray(source['q'])[:,0])
    save_snapshot(out/'optimized.npz',state,targets,bank['cells'])
    np.savez_compressed(out/'initial.npz',**state)
    record=dict(schema='harmonic-flat-initialization.v1',inputs=inputs,state_sha256=sha(out/'initial.npz'),
                flat_checkpoint=str(checkpoint),flat_checkpoint_sha256=sha(checkpoint),
                flat_identity=old['identity'],maxiter=maxiter,truth_access=False,
                fixed_during_optimization=['spatial variance','nugget variance','rho=0','other Gibbs variables'],
                optimized=['affine including range','20 conductivity spline coefficients'],
                tuning_reused=False,all_parameters_free_in_deep_sampling=True,
                flat_to_harmonic_covariance_max_errors=lift_errors,factors=records,
                seconds=time.perf_counter()-started)
    json_write(out/'initial.json',record)
    read_initial(out/'initial.npz',inputs,'harmonic')
    return record


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--rule',type=Path,required=True)
    a.add_argument('--flat-checkpoint',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a.add_argument('--maxiter',type=int,default=220)
    args=a.parse_args();prepare(args.root,args.rule,args.flat_checkpoint,args.out,args.maxiter)
