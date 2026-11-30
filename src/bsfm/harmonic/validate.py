"""Independent numerical admission tests, including context-cache and resume checks."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve
from .geometry import PDE
from .target import FactorTarget, load_rule, joint_eta_system, draw_single_eta
from .prepare import json_write


def numerical(rule, out, reference):
    rng=np.random.default_rng(411)
    omega,weight=load_rule(rule)
    np.testing.assert_allclose(np.sum(weight[:,None]**2*omega**2,axis=0),1.,atol=3e-6,rtol=0)
    s=rng.uniform(-.48,.48,(24,2));p=PDE(s,k=11)
    # Compare the conservative port against the supplied implementation.
    sys.path.insert(0,str(reference));import pilot, study
    study.CAP=2.;study.COEFCAP=12.
    original=pilot.PDE(s,R=1.5,N=20,k=11)
    beta=rng.normal(0,.7,20)
    W=p.map(beta);Wr=original.map(beta)
    warp_error=float(np.max(abs(W-Wr)))
    basis_error=float(np.max(abs(p.B-original.B)))
    assert max(warp_error,basis_error)<1e-11
    assert np.max(abs(p.map(np.zeros(20))-p.p))<1e-11
    assert np.array_equal(W[p.ni:],p.p[p.ni:])
    result=dict(warp_reference_max_error=warp_error,basis_reference_max_error=basis_error)
    for model in ('flat','harmonic'):
        t=FactorTarget(p,load_rule(rule),4,2,model)
        q=np.array([-.2,np.log(.14)]) if model=='flat' else np.r_[-.2,.3,.05,-.08,.1,beta]
        u=rng.uniform(3,12,len(s));ct=rng.normal(size=len(s))*u
        t.set_context(u,ct,2.3,-2.1)
        value,g=t.value_gradient(q);gn=t.last_nugget_gradient
        h=2e-6;eye=np.eye(len(q))
        fd=np.array([(t.value_gradient(q+h*e,gradient=False)-t.value_gradient(q-h*e,gradient=False))/(2*h) for e in eye])
        nfd=(t.value_gradient(q,nugget=t.nugget+h,gradient=False)-t.value_gradient(q,nugget=t.nugget-h,gradient=False))/(2*h)
        err=float(max(np.max(abs(g-fd)),abs(gn-nfd)))
        rel=float(np.linalg.norm(g-fd)/max(1.,np.linalg.norm(fd)))
        assert err<2e-5 and rel<2e-6,(model,err,rel)
        z,phi,R,_=t.geometry(q);vs,vn=np.exp(q[0]),np.exp(t.nugget)
        D=1+vn*u;H=np.eye(phi.shape[1])+vs*(phi.T@((u/D)[:,None]*phi))
        cf=cho_factor(H,lower=True);rhs=np.sqrt(vs)*phi.T@(ct/D)
        feature_ll=-.5*np.log(D).sum()+.5*np.sum(vn*ct**2/D)-np.log(np.diag(cf[0])).sum()+.5*rhs@cho_solve(cf,rhs)
        constant=.5*np.log(u).sum()-.5*np.sum(ct**2/u)
        error=abs(value-t.prior(q,t.nugget)[0]-constant-feature_ll)
        assert error<1e-8,error
        # The value changes at identical q after changing Gibbs context.
        t.set_context(u*1.2,ct*.7,2.3,-2.1)
        assert abs(t.value_gradient(q)[0]-value)>1e-3
        result[model]=dict(gradient_max_absolute_error=err,gradient_relative_error=rel,
                           dense_feature_likelihood_error=error)
    # Joint eta: independent observation-space Gaussian conditioning.
    n,k,g,c=5,2,3,2;ids=np.array([0,0,1,1,1]);y=rng.normal(size=(g,n))
    alpha=np.array([.8,1.2]);lam=rng.normal(size=(c,g,k));sigma=np.array([.2,.4,.3])
    Cs=[]
    for j in range(k):
        X=rng.normal(size=(n,n));Cs.append(alpha[j]**2*(X@X.T+.5*np.eye(n)))
    Q,rhs=joint_eta_system(y,lam,alpha,sigma,ids,Cs)
    prior=block_diag(*[C/a**2 for C,a in zip(Cs,alpha)])
    A=np.zeros((g*n,k*n))
    for i in range(n):
        for gene in range(g):
            for j in range(k):A[gene*n+i,j*n+i]=lam[ids[i],gene,j]*alpha[j]
    noise=np.diag(np.repeat(sigma,n));S=A@prior@A.T+noise
    post=prior-prior@A.T@np.linalg.solve(S,A@prior)
    mean=prior@A.T@np.linalg.solve(S,y.ravel())
    je=max(np.max(abs(np.linalg.inv(Q)-post)),np.max(abs(np.linalg.solve(Q,rhs)-mean)))
    assert je<1e-10
    # Single-factor draw has correct independent mean/covariance empirically.
    C=Cs[0];u=rng.uniform(1,4,n);ct=rng.normal(size=n)
    expected_cov=np.linalg.inv(np.linalg.inv(C)+np.diag(u));expected_mean=expected_cov@ct
    draws=np.array([draw_single_eta(rng,C,u,ct) for _ in range(6000)])
    se=np.sqrt(np.diag(expected_cov)/len(draws))
    assert np.max(abs(draws.mean(0)-expected_mean)/se)<5
    assert np.max(abs(np.cov(draws.T)-expected_cov))<.035
    result['joint_eta_max_error']=float(je);result['status']='passed'
    json_write(out,result);print(json.dumps(result),flush=True)


def restart(root,rule,out,recipe):
    from .run import Runner
    a=out/'uninterrupted';b=out/'resumed'
    r=Runner(root,a,rule,'harmonic',171,recipe);r.run(stop_after=36)
    r=Runner(root,b,rule,'harmonic',171,recipe);r.run(stop_after=17)
    r=Runner(root,b,rule,'harmonic',171,recipe);r.run(stop_after=19)
    import pickle
    x=pickle.loads((a/'checkpoint.pkl').read_bytes());y=pickle.loads((b/'checkpoint.pkl').read_bytes())
    keys=['loading','eta','alpha','zeta','sigma2','phi','delta','tau','q','logn']
    for key in keys:np.testing.assert_array_equal(x['state'][key],y['state'][key],err_msg=key)
    assert x['rng']==y['rng'] and x['gauge_rng']==y['gauge_rng']
    json_write(out/'restart.json',dict(status='passed',exact_state_arrays=keys,matched_transitions=36,
        scope='provisional warmup, full Gibbs sweep, process restart, settling, final warmup, retained Gibbs'))


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--rule',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a.add_argument('--reference',type=Path,required=True);a.add_argument('--root',type=Path)
    args=a.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    numerical(args.rule,args.out/'numerical.json',args.reference)
    if args.root:
        restart(args.root,args.rule,args.out,dict(provisional=4,settle=2,adaptation=4,draws=2,depth=3,
                                                window=25,cooldown=25,maximum_sweeps=30))
