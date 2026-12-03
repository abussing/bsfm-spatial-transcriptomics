"""Independent dense-reference gates and bounded scaling of harmonic GPU code."""
import argparse, json, time, pickle, os, resource
from pathlib import Path
import numpy as np
import jax
from scipy.linalg import cho_solve, block_diag
from .target import FactorTarget, load_rule, joint_eta_system
from .alternative_geometry import AlternativeTarget
from .feature_target import FeatureTarget, AlternativeFeatureTarget, FeatureOrbits
from .orbits import GaussianOrbits
from .frozen_geometry import authenticated_pde
from .geometry import PDE
from . import feature_backend as fb


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.json');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)


def numerical(root,platform,out):
    device=fb.device_for(platform);put=lambda x:jax.device_put(x,device)
    data=dict(np.load(root/'inputs/data.npz',allow_pickle=False))
    initial=dict(np.load(root/'initializers/chain-0/initial.npz',allow_pickle=False))
    rule=load_rule(root/'inputs/L14_ell14.json')
    p=authenticated_pde(data['slocs'],root/'inputs/basis.npz')
    from ..sampler.factor_statistics import sufficient_statistics
    from ..sampler.conjugate import compute_Yhat
    from ..sampler.shrinkage import compute_qgk
    ids=data['cell_id'];loading=initial['loading'];C,G,K=loading.shape
    slices=[slice(np.flatnonzero(ids==c)[0],np.flatnonzero(ids==c)[-1]+1) for c in range(C)]
    yhat=compute_Yhat(loading,initial['eta'],slices)
    qgk=compute_qgk(loading,np.full(K,.2),C)
    records=[]
    for arm,oldcls,newcls in [('O',FactorTarget,FeatureTarget),('A',AlternativeTarget,AlternativeFeatureTarget)]:
        old=oldcls(p,rule,G,C,'harmonic');new=newcls(p,rule,G,C,'harmonic',platform=platform,representation='feature')
        for j in (0,K-1):
            u,ct=sufficient_statistics(data['Y'],yhat,loading,initial['eta'],initial['sigma2'],j,ids)
            penalty=initial['tau'][j]*np.sum(initial['phi'][:,j]*qgk[:,j])
            for shift in (-6.,0.,3.):
                q=initial['q'][j].copy();n=initial['logn'][j]+shift
                old.set_context(u,ct,penalty,n);new.set_context(u,ct,penalty,n)
                a,ag=old.value_gradient(q);b,bg=new.value_gradient(q)
                err=float(abs(a-b));ge=float(np.max(abs(ag-bg)));gne=abs(old.last_nugget_gradient-new.last_nugget_gradient)
                np.testing.assert_allclose(b,a,rtol=2e-10,atol=2e-7)
                np.testing.assert_allclose(bg,ag,rtol=2e-7,atol=2e-6)
                np.testing.assert_allclose(new.last_nugget_gradient,old.last_nugget_gradient,rtol=2e-7,atol=2e-6)
                fd=[]
                if shift==0:
                    for ix in (0,1,2,4,5,len(q)-1):
                        dq=np.eye(len(q))[ix]*2e-5
                        numeric=(new.value_gradient(q+dq,gradient=False)-new.value_gradient(q-dq,gradient=False))/4e-5
                        fd.append(abs(numeric-bg[ix])/max(1,abs(numeric),abs(bg[ix])))
                    assert max(fd)<3e-5,(arm,j,fd)
                new.set_context(u*.7,ct*1.1,penalty*1.2,n+.2)
                old.set_context(u*.7,ct*1.1,penalty*1.2,n+.2)
                av,ag=old.value_gradient(q);bv,bg=new.value_gradient(q)
                np.testing.assert_allclose(bv,av,rtol=2e-10,atol=2e-7)
                np.testing.assert_allclose(bg,ag,rtol=2e-7,atol=2e-6)
                assert abs(bv-b)>1e-5
                record=dict(arm=arm,factor=j,nugget_log_shift=shift,value_error=err,
                    gradient_max_error=ge,nugget_gradient_error=float(gne),finite_difference_scaled_errors=fd)
                records.append(record);print('TARGET_CHECK',record,flush=True)
    # Independent conditional moments: construct the noise-to-draw linear map,
    # not a noisy Monte Carlo pass/fail test.
    rng=np.random.default_rng(582);n,k,m,g,c=6,2,4,3,2
    phi=rng.normal(size=(k,n,m))*.4;y=rng.normal(size=(g,n));lam=rng.normal(size=(c,g,k))
    sigma=np.array([.2,.5,.8]);ids=np.array([0,0,0,1,1,1]);vs=np.array([.7,1.4]);vn=np.array([.05,.3])
    cov=[v*(f@f.T)+d*np.eye(n) for v,d,f in zip(vs,vn,phi)]
    Q,rhs=joint_eta_system(y,lam,np.ones(k),sigma,ids,cov)
    expected_cov=np.linalg.inv(Q);expected_mean=np.linalg.solve(Q,rhs)
    d=k*m+2*n*k
    def joint(white):
        fwhite=white[:k*m].reshape(k,m);cwhite=white[k*m:k*m+n*k].reshape(n,k);nwhite=white[-n*k:].reshape(n,k)
        eta,it,bound,mineig=fb.joint_paint(*map(put,(y,lam,sigma,ids,np.sqrt(vs)[:,None,None]*phi,np.sqrt(vn),fwhite,cwhite,nwhite,1e-11)),maximum_iterations=200)
        assert float(bound)<1e-11 and float(mineig)>-2e-10
        return np.asarray(eta).ravel()
    mean=joint(np.zeros(d));mapping=np.column_stack([joint(e)-mean for e in np.eye(d)])
    je=float(np.max(abs(mean-expected_mean)));jc=float(np.max(abs(mapping@mapping.T-expected_cov)))
    assert max(je,jc)<2e-9,(je,jc)
    u=rng.uniform(1,5,n);ct=rng.normal(size=n);C_single=cov[0]
    pc=np.linalg.inv(np.linalg.inv(C_single)+np.diag(u));pm=pc@ct
    def single(w):return np.asarray(fb.single_paint(*map(put,(phi[0],np.log(vs[0]),np.log(vn[0]),u,ct,w[:m],w[m:]))))
    sm=single(np.zeros(m+n));lin=np.column_stack([single(e)-sm for e in np.eye(m+n)])
    se=float(np.max(abs(sm-pm)));sc=float(np.max(abs(lin@lin.T-pc)))
    assert max(se,sc)<2e-10
    # Existing orbit formulas, tested under both prior precision multipliers.
    orbits=[]
    for alternative in (False,True):
        targets=[FeatureTarget(p,rule,G,C,'harmonic',platform=platform) for _ in range(K)]
        q=initial['q'];ns=initial['logn'];alpha=initial['alpha'];Omega=[]
        for t,x,n0,a in zip(targets,q,ns,alpha):
            _,F,_=t.feature_geometry(x);F=np.asarray(F)
            Omega.append((np.exp(x[0])*(F@F.T)+np.exp(n0)*np.eye(len(F)))/a**2)
        tau=initial['tau']*(np.exp(ns-np.logaddexp(q[:,0],ns))/.5 if alternative else 1.)
        dense=GaussianOrbits(Omega,initial['phi'],tau,np.full(K,.2))
        feature=FeatureOrbits(targets,q,ns,alpha,initial['phi'],tau,np.full(K,.2))
        B=initial['loading']*alpha;F=initial['eta']/alpha[:,None]
        values=[]
        for j in range(K):
            a=dense.scale_parameters(B,F,j);b=feature.scale_parameters(B,F,j)
            np.testing.assert_allclose(a,b,rtol=2e-8,atol=2e-7);values.append(float(max(abs(np.asarray(a)-b))))
        for j in range(K-1):
            np.testing.assert_allclose(dense.coefficients(B,F,j,j+1),feature.coefficients(B,F,j,j+1),rtol=2e-8,atol=2e-7)
        orbits.append(dict(alternative=alternative,scale_parameter_max_error=max(values)))
    result=dict(status='passed',platform=platform,device=str(device),device_kind=device.device_kind,
        target_checks=records,joint_mean_error=je,joint_covariance_error=jc,
        single_mean_error=se,single_covariance_error=sc,orbits=orbits,
        scope='Actual L14 saved initial states, both priors; independent dense Gaussian moments; no truth used')
    write(out/'numerical.json',result);return result


def restart(root,out):
    from .feature_run import make_runner
    spec=json.loads((root/'run-spec.json').read_text());task=spec['tasks'][0]
    recipe=dict(spec['recipe'],provisional=4,settle=2,adaptation=4,draws=10,depth=3)
    locations=[out/'uninterrupted',out/'resumed']
    if any(p.exists() for p in locations):raise ValueError('Restart test requires new output directories')
    r=make_runner(root,task,locations[0],recipe);r.run(stop_after=36)
    r=make_runner(root,task,locations[1],recipe);r.run(stop_after=19)
    r=make_runner(root,task,locations[1],recipe);r.run(stop_after=17)
    a,b=[pickle.loads((p/'checkpoint.pkl').read_bytes()) for p in locations]
    keys=('loading','eta','alpha','zeta','sigma2','phi','delta','tau','q','logn')
    for key in keys:np.testing.assert_array_equal(a['state'][key],b['state'][key],err_msg=key)
    assert a['rng']==b['rng'] and a['gauge_rng']==b['gauge_rng']
    assert a['state']['retained']>0
    result=dict(status='passed',exact_arrays=list(keys),stage=a['state']['stage'],retained=a['state']['retained'],
        scope='GPU path through both adaptations, full Gibbs including orbits, retained output and restart')
    write(out/'restart.json',result);return result


def benchmark(root,platform,out):
    device=fb.device_for(platform);rng=np.random.default_rng(241)
    data=dict(np.load(root/'inputs/data.npz',allow_pickle=False));saved=dict(np.load(root/'initializers/chain-0/initial.npz',allow_pickle=False))
    rule=load_rule(root/'inputs/L14_ell14.json');p0=authenticated_pde(data['slocs'],root/'inputs/basis.npz')
    records=[]
    for n in (400,1600,3200,10000):
        p=PDE(rng.uniform(-.49,.49,(n,2)),bs=p0.bs)
        q=saved['q'][0];vn=saved['logn'][0];u=np.full(n,15.);ct=rng.normal(size=n)*u
        for mode in ('feature','dense') if n<=1600 else ('feature',):
            t=FeatureTarget(p,rule,40,2,'harmonic',platform=platform,representation=mode)
            t.set_context(u,ct,2.,vn);began=time.perf_counter();t.value_gradient(q);first=time.perf_counter()-began
            times=[]
            for repeat in range(4):
                t.feature_key=None;began=time.perf_counter();t.value_gradient(q);times.append(time.perf_counter()-began)
            record=dict(cells=n,kind='value_gradient',representation=mode,platform=platform,
                first_seconds=first,median_seconds=float(np.median(times)),seconds=times,
                includes_FEM_adjoint_and_transfers=True,mesh_vertices=len(p.p))
            records.append(record);print('BENCHMARK',record,flush=True);write(out/'benchmark.json',records)
        if n<=1600:
            t=FactorTarget(p,rule,40,2,'harmonic');t.set_context(u,ct,2.,vn);times=[]
            for repeat in range(3):
                t.geometry_key=None;began=time.perf_counter();t.value_gradient(q);times.append(time.perf_counter()-began)
            records.append(dict(cells=n,kind='value_gradient',representation='legacy_dense',platform='cpu',median_seconds=float(np.median(times))))
        targets=[FeatureTarget(p,rule,40,2,'harmonic',platform=platform) for _ in range(4)]
        F=jax.numpy.stack([t.feature_geometry(x)[1] for t,x in zip(targets,saved['q'])])
        args=dict(y=rng.normal(size=(40,n)),loading=saved['loading'],sigma2=saved['sigma2'],
            ids=np.repeat(np.arange(2),[n//2,n-n//2]),features_=F,logvs=saved['q'][:,0],logvn=saved['logn'],device=device)
        times=[];diagnostics=[]
        for repeat in range(3):
            began=time.perf_counter();_,diag=fb.draw_joint(rng,**args);times.append(time.perf_counter()-began);diagnostics.append(diag)
        record=dict(cells=n,kind='joint_paint',platform=platform,factors=4,features=F.shape[-1],first_seconds=times[0],
                    median_seconds=float(np.median(times[1:])),seconds=times,diagnostics=diagnostics)
        records.append(record);print('BENCHMARK',record,flush=True);write(out/'benchmark.json',records)
    write(out/'resources.json',dict(device_memory_stats=device.memory_stats(),max_host_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return records


def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--platform',choices=['cpu','gpu'],required=True)
    ap.add_argument('--stage',choices=['numerical','restart','benchmark','all'],default='all');ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    from .full_prior import verified_spec
    verified_spec(a.root)
    if a.stage in ('numerical','all'):numerical(a.root,a.platform,a.out)
    if a.stage in ('restart','all'):restart(a.root,a.out)
    if a.stage in ('benchmark','all'):benchmark(a.root,a.platform,a.out)
    print('GPU_VALIDATION_FINISHED',a.stage,a.out,flush=True)


if __name__=='__main__':main()
