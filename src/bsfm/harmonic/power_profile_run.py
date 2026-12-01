"""Deterministic physical-power profiles of authenticated complete expression data."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,nnls
from .power_likelihood import JointPowerLikelihood,dense_check,induced_log_prior
from .scale_audit import load,dump,components
from .score import recovery
from .target import features,load_rule


def prepare(root,s,j,label):
    for name,sha in {**s['input_hashes'],**s['code_hashes']}.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name
    data=load(root/'inputs/data.npz');truth=load(root/'inputs/truth.npz');bank=load(root/'inputs/bank.npz')
    a=load(root/f'inputs/chain-{j}.npz');e=load(root/f'inputs/reduced-{j}.npz')
    endpoint=json.loads((root/f'inputs/endpoint-{j}.json').read_text())
    B=a['loading']*a['alpha'];norm=np.sum(B*B,axis=(0,1));D=B/np.sqrt(norm)
    K=B.shape[-1];G,N=data['Y'].shape;C=B.shape[0];assert (G,N,C,K)==(40,400,2,4)
    np.testing.assert_array_equal(B,e['B']);np.testing.assert_array_equal(a['eta']/a['alpha'][:,None],e['F'])
    order=e['order'];inverse=np.argsort(order);k=int(order[s['aligned_factor']-1]);rule=load_rule(root/'inputs/rule.json')
    R=np.array([features(z,*rule)@features(z,*rule).T for z in a['warped']])
    np.testing.assert_allclose(R[:,bank['cells']][:,:,bank['cells']],a['kernels'],atol=1e-12)
    S0=norm*a['zeta'];N0=norm*(1-a['zeta']);current=np.r_[S0,N0]
    trueB=truth['loading']*truth['alpha'];trueNorm=np.sum(trueB*trueB,axis=(0,1))[inverse]
    tz=truth['zeta'][inverse];benchmark=np.r_[trueNorm*tz,trueNorm*(1-tz)]
    SR=components(D,np.ones(K),R[:,bank['cells']][:,:,bank['cells']],data['cell_id'],bank['cells'],bank['genes'])[0]
    SI=components(D,np.zeros(K),R[:,bank['cells']][:,:,bank['cells']],data['cell_id'],bank['cells'],bank['genes'])[0]
    np.testing.assert_allclose(S0[:,None,None]*SR+N0[:,None,None]*SI,e['S'],rtol=1e-11,atol=1e-12)
    w=nnls(e['S'].reshape(K,-1).T,(e['truth']-e['noise']).ravel())[0]
    np.testing.assert_allclose(w,endpoint['oracle']['weights'],rtol=1e-10,atol=1e-10)
    oracle=current*np.tile(w,2)
    if label=='generating_R':
        R[k]=truth['kernels'][s['aligned_factor']-1]+s['generating_smooth_addition']*np.eye(N)
        SR=components(D,np.ones(K),R[:,bank['cells']][:,:,bank['cells']],data['cell_id'],bank['cells'],bank['genes'])[0]
    conditional=json.loads((root/f'inputs/geometry-generating-{j}.json').read_text())
    meanS=conditional['joint']['factors'][k]['spatial_power']['mean']
    H=(1-s['prior']['sharing'])*np.eye(C)+s['prior']['sharing']*np.ones((C,C))
    qdir=np.einsum('cgk,cd,dgk->gk',D,np.linalg.inv(H),D)
    target=JointPowerLikelihood(data['Y'],data['cell_id'],a['sigma2'],D,R)
    return target,dict(data=data,endpoint=a,bank=bank,reduced=e,D=D,R=R,SR=SR,SI=SI,
        current=current,benchmark=benchmark,oracle=oracle,qdir=qdir,k=k,order=order,
        markers={'generating_amplitude':float(benchmark[k]),'saved_endpoint':float(current[k]),
                 'previous_generating_R_conditional_mean':float(meanS)},oracle_weights=w)


def optimize(target,start,center,span,config,fixed=None):
    size=len(start);free=np.arange(size) if fixed is None else np.delete(np.arange(size),fixed[0])
    x0=np.clip(np.asarray(start),center-span,center+span)
    if fixed is not None:x0[fixed[0]]=fixed[1]
    calls=target.calls;beg=time.perf_counter()
    offset=target.evaluate(x0,False)['value']
    def objective(z):
        x=x0.copy();x[free]=z;r=target.evaluate(x)
        return offset-r['value'],-r['gradient'][free]
    r=minimize(objective,x0[free],jac=True,method='L-BFGS-B',
               bounds=list(zip((center-span)[free],(center+span)[free])),
               options={'ftol':config['ftol'],'gtol':config['gtol'],'maxiter':config['maxiter'],'maxls':30,'maxcor':15})
    x=x0.copy();x[free]=r.x;val=target.evaluate(x);g=val['gradient'][free]
    lo=(center-span)[free];hi=(center+span)[free];pg=g.copy()
    pg[(x[free]<=lo+1e-7)&(g<0)]=0;pg[(x[free]>=hi-1e-7)&(g>0)]=0
    return dict(x=x,powers=np.exp(x),value=val['value'],gradient=val['gradient'],
        projected_gradient_max=float(np.max(abs(pg))),success=bool(r.success),message=str(r.message),
        iterations=int(r.nit),evaluations=target.calls-calls,seconds=time.perf_counter()-beg,
        computational_span=span,near_domain_indices=free[(x[free]<lo+.05)|(x[free]>hi-.05)].tolist())


def information_summary(I,k):
    I=(I+I.T)/2;v,E=np.linalg.eigh(I);use=np.delete(np.arange(len(I)),k);J=I[np.ix_(use,use)]
    w,V=np.linalg.eigh(J);tol=max(w[-1],1.)*1e-10;identified=w>tol
    if not np.all(identified):
        return dict(matrix=I,eigenvalues=v,eigenvectors=E,rank=int(np.sum(v>max(v[-1],1.)*1e-10)),
            fixed_nuisance=float(I[k,k]),nuisance_eigenvalues=w,profile_information=None,
            status='Nuisance matrix numerically rank deficient; no regularized identification claim')
    adjusted=float(I[k,k]-I[k,use]@np.linalg.solve(J,I[use,k]))
    return dict(matrix=I,eigenvalues=v,eigenvectors=E,rank=len(I),nuisance_eigenvalues=w,
                fixed_nuisance=float(I[k,k]),profile_information=adjusted,
                nuisance_information_fraction=float(adjusted/I[k,k]),status='full rank at 1e-10 relative threshold')


def run(root,s,task):
    j,label=task//2,['learned_R','generating_R'][task%2];out=root/'profiles'/f'chain-{j}'/label;out.mkdir(parents=True,exist_ok=True)
    beg=time.perf_counter();target,p=prepare(root,s,j,label);k=p['k'];base=np.log(p['current']);truthS=p['benchmark'][k]
    starts=[('saved',base),('generating_amplitude',np.log(p['benchmark'])),('previous_oracle',np.log(p['oracle']))]
    cfg=s['optimization'];span=cfg['span'];full=[]
    for name,x in starts:
        r=optimize(target,x,base,span,cfg);r['start']=name;full.append(r)
    best=max(full,key=lambda r:r['value'])
    expanded=optimize(target,best['x'],base,cfg['expanded_span'],cfg);expanded['start']='domain_expansion';full.append(expanded)
    best=max(full,key=lambda r:r['value']);points={}
    def point(ratio):
        key=f'{ratio:.12g}'
        if key in points:return points[key]
        fixed=(k,float(np.log(ratio*truthS)));ss=list(starts)
        if points:ss.append(('neighbor',min(points.values(),key=lambda p:abs(np.log(p['ratio']/ratio)))['best']['x']))
        else:ss.append(('free_maximum',best['x']))
        tries=[]
        for name,x in ss:
            r=optimize(target,x,base,span,cfg,fixed);r['start']=name;tries.append(r)
        winner=max(tries,key=lambda r:r['value'])
        # Expand numerical search domain at every point, never treat it as support.
        ex=optimize(target,winner['x'],base,cfg['expanded_span'],cfg,fixed);ex['start']='expanded';tries.append(ex)
        winner=max(tries,key=lambda r:r['value']);powers=winner['powers'];K=target.k
        C=np.einsum('k,kij->ij',powers[:K],p['SR'])+np.einsum('k,kij->ij',powers[K:],p['SI'])+p['reduced']['noise']
        a=dict(ratio=float(ratio),best=winner,starts=tries,covariance_recovery=recovery(C,p['reduced']['truth']),
               start_value_spread=float(max(t['value'] for t in tries)-min(t['value'] for t in tries)),
               domain_improvement=float(ex['value']-max(t['value'] for t in tries[:-1])))
        points[key]=a;dump(out/'progress.json',dict(chain=j,label=label,completed_points=len(points),ratio=ratio,seconds=time.perf_counter()-beg,
            value=winner['value'],calls=target.calls));dump(out/'partial.json',dict(free_maximum=full,points=list(points.values())))
        print('PROFILE_POINT',j,label,ratio,winner['value'],winner['projected_gradient_max'],flush=True)
        return a
    marks={name:power/truthS for name,power in p['markers'].items()}
    maxratio=float(best['powers'][k]/truthS)
    grid=sorted(set(s['ratios']+list(marks.values())+[maxratio]),key=lambda r:abs(np.log(r/maxratio)))
    for r in grid:point(r)
    for r in maxratio*np.exp(np.array([-.15,-.075,.075,.15])):point(float(r))
    # Refit free maximum from any competing profile solution.
    top=max(points.values(),key=lambda p:p['best']['value'])
    if top['best']['value']>best['value']+1e-5:
        r=optimize(target,top['best']['x'],base,cfg['expanded_span'],cfg);r['start']='profile_competitor';full.append(r);best=max(full,key=lambda r:r['value']);point(float(best['powers'][k]/truthS))
    maxima_ratio=float(best['powers'][k]/truthS);maxpoint=point(maxima_ratio)
    records=sorted(points.values(),key=lambda r:r['ratio'])
    # Original physical-scale prior, evaluated on the likelihood path. This is
    # NOT a profile posterior: nuisance powers have not been reoptimized for it.
    for a in records:
        prior=[]
        for level in s['prior_grids']:
            prior.append(induced_log_prior(a['best']['x'],p['qdir'],target.c,s['prior'],**level))
        a['induced_prior']=prior
        a['prior_refinement_error']=abs(prior[-1]['value']-prior[-2]['value'])
        a['prior_domain_error']=abs(prior[-2]['value']-prior[-3]['value'])
        a['loss_from_profile_maximum']=maxpoint['best']['value']-a['best']['value']
        a['information']=information_summary(target.evaluate(a['best']['x'],information=True)['information'],k) if any(abs(a['ratio']-v)<1e-9 for v in list(marks.values())+[maxima_ratio]) else None
    checks=target.full_checks(best['x']);assert checks['value_absolute']<1e-6 and checks['logdet_absolute']<1e-6 and checks['full_observation_solve_relative']<1e-8
    initial=target.evaluate(base)['value'];bn=target.evaluate(np.log(p['benchmark']))['value']
    result=dict(chain=j,label=label,raw_target_factor=k,alignment=p['order'],markers=marks,current_powers=p['current'],
        generating_amplitude_powers=p['benchmark'],oracle_powers=p['oracle'],oracle_weights=p['oracle_weights'],
        free_optimizations=full,maximum_ratio=maxima_ratio,maximum_value=maxpoint['best']['value'],
        initial_value=initial,all_generating_amplitudes_value=bn,profiles=records,checks=checks,
        source_commit=s['source_commit'],calls=target.calls,likelihood_seconds=target.seconds,seconds=time.perf_counter()-beg,
        normalization='S=||B||^2*zeta=||Lambda||^2*v_s; N=||B||^2*(1-zeta)=||Lambda||^2*v_n; norm across both types and all genes',
        mean='Known zero mean; full uncentered simulation Y, no sample-mean projection',
        status='complete; inspect optimizer convergence, competing starts and bounds in records')
    dump(out/'results.json',result)
    pp=maxpoint['best']['powers'];K=target.k
    np.savez_compressed(out/'covariance.npz',maximum=np.einsum('k,kij->ij',pp[:K],p['SR'])+np.einsum('k,kij->ij',pp[K:],p['SI'])+p['reduced']['noise'],truth=p['reduced']['truth'])
    print('PROFILE_COMPLETE',j,label,maxima_ratio,result['seconds'],flush=True)


def validate(root,s):
    from scipy.integrate import quad
    from scipy.special import gammaln
    checks=[]
    for label in ['learned_R','generating_R']:
        t,p=prepare(root,s,0,label);x=np.log(p['current']);ix=np.r_[np.arange(5),np.arange(200,206)]
        # All 40 genes and both types on 11 documented cells: dense 440 square.
        small=JointPowerLikelihood(t.Y[:,ix],t.ids[ix],t.noise,t.directions,t.R[:,ix][:,:,ix])
        dense=dense_check(small.Y,small.ids,small.noise,small.directions,small.R,x)
        v=small.evaluate(x);err=abs(dense-v['value']);assert err<1e-7
        gradients=[]
        for h in [1e-4,2e-5]:
            fd=[]
            for k in range(len(x)):
                a=x.copy();b=x.copy();a[k]+=h;b[k]-=h
                fd.append((small.evaluate(a,False)['value']-small.evaluate(b,False)['value'])/(2*h))
            gradients.append(float(np.max(abs(v['gradient']-fd))))
        assert min(gradients)<1e-6
        full=t.full_checks(x);assert full['value_absolute']<1e-6 and full['logdet_absolute']<1e-6 and full['full_observation_solve_relative']<1e-8
        fd=[];vg=t.evaluate(x)
        for k in range(len(x)):
            a=x.copy();b=x.copy();a[k]+=2e-5;b[k]-=2e-5
            fd.append((t.evaluate(a,False)['value']-t.evaluate(b,False)['value'])/4e-5)
        gerr=float(np.max(abs(vg['gradient']-fd)));assert gerr<1e-5
        checks.append(dict(label=label,cells=ix,dense_absolute=err,small_gradient_absolute=gradients,
                           full_gradient_absolute=gerr,full=full))
    # Independent scalar Gamma integral of the induced radius/power prior.
    q=np.array([[.3],[.8],[.15]]);x=np.log([2.3,.7]);prior=dict(s['prior'],shapes=[2.1],rates=[1.])
    r=induced_log_prior(x,q,2,prior,(-14,18),.01);Tpow=np.exp(x).sum();z=np.exp(x[0])/Tpow
    def integrand(T):
        v=(2.1+3)*T-np.exp(T)-gammaln(2.1)-2.5*np.log(1.5+.5*q[:,0]*Tpow*np.exp(T)).sum()
        return np.exp(v)
    integral=quad(integrand,-30,12,epsabs=1e-12,epsrel=1e-12)[0]
    direct=np.log(integral)+3*np.log(Tpow)+2*np.log(z)+2*np.log1p(-z)-np.log(2)
    assert abs(direct-r['value'])<1e-8
    result=dict(status='passed',cases=checks,induced_prior_direct_integral_error=abs(direct-r['value']))
    dump(root/'validation.json',result);print('POWER_VALIDATION_PASSED',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--task',type=int);p.add_argument('--validate',action='store_true');a=p.parse_args()
    s=json.loads(a.spec.read_text());root=Path(s['output_root'])
    if a.validate:validate(root,s)
    else:run(root,s,a.task)

if __name__=='__main__':main()
