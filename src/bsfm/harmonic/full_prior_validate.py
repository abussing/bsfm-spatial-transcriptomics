"""Independent normalized densities, conjugate conditionals and restart gate."""
import argparse, copy, json, pickle
from pathlib import Path
import numpy as np
from scipy.stats import multivariate_normal, gamma
from .full_prior import (C0, prior_delta, native_prior_scale,
                         physical_precision_multiplier, make_runner, verified_spec)
from .target import FactorTarget, load_rule
from .alternative_geometry import AlternativeTarget
from .frozen_geometry import authenticated_pde
from .validate_orbits import density_checks, fixture
from ..sampler.conjugate import sample_Lambda_twostage
from ..sampler.shrinkage import compute_qgk, sample_phi, sample_delta_tau
from ..sampler.px import refresh_alpha_gauge


def independent_loading(B,phi,tau,sharing,a):
    C,G,K=B.shape;value=0.
    for k in range(K):
        H=(1-sharing[k])*np.eye(C)+sharing[k]*np.ones((C,C))
        for g in range(G):
            value+=multivariate_normal.logpdf(B[:,g,k],cov=H/(a[k]*phi[g,k]*tau[k]))
    return float(value)


def conjugate_checks():
    rng=np.random.default_rng(192281);C,G,K,N=2,4,3,10
    Y=rng.normal(size=(G,N));eta=rng.normal(size=(K,N));sigma=np.exp(rng.normal(size=G))
    alpha=np.array([.4,1.8,.9]);zeta=np.array([.001,.57,.999]);logn=np.log(alpha**2*(1-zeta))
    phi=np.exp(rng.normal(size=(G,K)));delta=np.array([1.1,.7,2.]);tau=np.cumprod(delta)
    sharing=np.array([.2,.1,.3]);sl=[slice(0,5),slice(5,10)];records=[]
    for alt in (False,True):
        a=(1-zeta)/C0 if alt else np.ones(K);sc=native_prior_scale(alpha,logn,alt)
        np.testing.assert_allclose(sc**2,alpha**2*a,rtol=2e-14)
        # Replay Gaussian RNG against an independently assembled Kronecker precision.
        np.random.seed(481);actual=sample_Lambda_twostage(Y,eta,sigma,np.ones_like(Y),sc,phi,tau,sharing,sl)
        np.random.seed(481);errors=[]
        for g in range(G):
            Q=np.zeros((C*K,C*K));b=np.zeros(C*K)
            for c in range(C):
                ix=np.arange(c*K,(c+1)*K);e=eta[:,sl[c]]
                Q[np.ix_(ix,ix)]+=e@e.T/sigma[g];b[ix]=e@Y[g,sl[c]]/sigma[g]
            for k in range(K):
                ix=np.arange(C)*K+k;H=(1-sharing[k])*np.eye(C)+sharing[k]*np.ones((C,C))
                Q[np.ix_(ix,ix)]+=alpha[k]**2*a[k]*phi[g,k]*tau[k]*np.linalg.inv(H)
            L=np.linalg.cholesky(Q);expected=np.linalg.solve(Q,b)+np.linalg.solve(L.T,np.random.standard_normal(C*K))
            errors.append(float(np.max(abs(actual[:,g,:].ravel()-expected))))
        assert max(errors)<2e-12
        B=actual*alpha;q=compute_qgk(actual,sharing,C)
        # Intercept Gamma calls; verify exact sequential shapes/rates against
        # normalized physical loading density plus the original Gamma priors.
        calls=[];original=np.random.gamma
        def capture(shape,scale,size=None):
            calls.append((np.asarray(shape).copy(),np.asarray(1/scale).copy()))
            return np.broadcast_to(np.asarray(shape)*scale,(size,) if size else np.shape(scale)).copy()
        try:
            np.random.gamma=capture
            ph=sample_phi(q,sc,tau,C,G,K)
        finally:np.random.gamma=original
        phi_errors=[]
        for k,(shape,rate) in enumerate(calls):
            assert shape==1.5+C/2
            H=(1-sharing[k])*np.eye(C)+sharing[k]*np.ones((C,C))
            quad=np.einsum('cg,cd,dg->g',B[:,:,k],np.linalg.inv(H),B[:,:,k])
            np.testing.assert_allclose(rate,1.5+.5*a[k]*tau[k]*quad,rtol=2e-13)
            for g in range(G):
                pp=phi.copy();pp[g,k]*=1.31
                joint=(independent_loading(B,pp,tau,sharing,a)-independent_loading(B,phi,tau,sharing,a)
                       +gamma.logpdf(pp[g,k],1.5,scale=1/1.5)-gamma.logpdf(phi[g,k],1.5,scale=1/1.5))
                cond=gamma.logpdf(pp[g,k],float(shape),scale=1/rate[g])-gamma.logpdf(phi[g,k],float(shape),scale=1/rate[g])
                phi_errors.append(abs(joint-cond))
        calls=[]
        try:
            np.random.gamma=capture
            dd,tt=sample_delta_tau(q,sc,phi,delta,K,C,G)
        finally:np.random.gamma=original
        d=delta.copy();delta_errors=[]
        for k,(shape,rate) in enumerate(calls):
            assert shape==(2.1 if k==0 else 1.5)+.5*G*C*(K-k)
            d1=d.copy();d1[k]*=1.23
            joint=(independent_loading(B,phi,np.cumprod(d1),sharing,a)-independent_loading(B,phi,np.cumprod(d),sharing,a)
                   +gamma.logpdf(d1[k],2.1 if k==0 else 1.5)-gamma.logpdf(d[k],2.1 if k==0 else 1.5))
            cond=gamma.logpdf(d1[k],float(shape),scale=1/rate)-gamma.logpdf(d[k],float(shape),scale=1/rate)
            delta_errors.append(float(abs(joint-cond)));d[k]=dd[k]
        assert max(phi_errors+delta_errors)<1e-9
        # PX preserves physical B,F,zeta and both loading hierarchies.
        la,ee,al,px=refresh_alpha_gauge(actual,eta,alpha,rng,sharing,'full-prior-test')
        np.testing.assert_allclose(la*al,B,rtol=2e-14,atol=2e-14)
        np.testing.assert_allclose(ee/al[:,None],eta/alpha[:,None],rtol=2e-14,atol=2e-14)
        np.testing.assert_allclose(compute_qgk(la,sharing,C)*al**2*a,q*alpha**2*a,rtol=2e-14,atol=2e-14)
        records.append(dict(arm='A' if alt else 'O',loading_draw_max_error=max(errors),
            phi_conditional_max_error=max(phi_errors),mgp_conditional_max_error=max(delta_errors),px=px))
    # The original exact orbit checks apply with a*tau at fixed zeta.
    fx=list(fixture());fx[5]=fx[5]*np.array([.08,.7,1.9])
    orbit=density_checks(tuple(fx),'nugget-anchored-orbits')
    return dict(conjugate=records,orbit=orbit)


def gate(root):
    spec=verified_spec(root);out=root/'validation';out.mkdir(exist_ok=True)
    result=conjugate_checks();data=dict(np.load(root/'inputs/data.npz'))
    p=authenticated_pde(data['slocs'],root/'inputs/basis.npz');rule=load_rule(root/spec['rule'])
    rows=[]
    for j in range(4):
        r=make_runner(root,spec['tasks'][j],out/f'initial-{j}')
        snap=dict(np.load(root/f'initializers/chain-{j}/optimized.npz'))
        B=r.state['loading']*r.state['alpha'];a=(1-r.state['zeta'])/C0
        ratio=independent_loading(B,r.state['phi'],r.state['tau'],r.sharing,a)-independent_loading(B,r.state['phi'],r.state['tau'],r.sharing,np.ones(r.k))
        delta=prior_delta(B,r.state['zeta'],r.state['phi'],r.state['tau'],r.sharing)
        assert abs(ratio-delta)<1e-8
        aggregate=0.;gradient_errors=[];warp_error=0.
        for k in range(r.k):
            r.context(k);o=r.targets[k];q=r.state['q'][k];n=r.state['logn'][k]
            t=AlternativeTarget(p,rule,r.g,r.c,'harmonic');t.set_context(o.u,o.ct,o.penalty,n)
            v,g=t.value_gradient(q);ov,og=o.value_gradient(q);aggregate+=v-ov
            warp_error=max(warp_error,float(np.max(abs(o.geometry(q)[0]-snap['warped'][k]))))
            for index in (0,1,2,5,24):
                h=np.eye(len(q))[index]*1e-5
                fd=(t.value_gradient(q+h,gradient=False)-t.value_gradient(q-h,gradient=False))/2e-5
                gradient_errors.append(abs(fd-g[index])/max(1,abs(fd),abs(g[index])))
            t.value_gradient(q);gn=t.last_nugget_gradient
            fd=(t.value_gradient(q,nugget=n+1e-5,gradient=False)-t.value_gradient(q,nugget=n-1e-5,gradient=False))/2e-5
            gradient_errors.append(abs(fd-gn)/max(1,abs(fd),abs(gn)))
        assert abs(aggregate-delta)<1e-8
        assert warp_error<1e-8
        assert max(gradient_errors)<3e-5
        rows.append(dict(start=j,full_density_ratio_error=abs(ratio-delta),all_factor_target_ratio_error=abs(aggregate-delta),
                         max_scaled_gradient_error=max(gradient_errors),saved_warp_error=warp_error))
        r.log.close()
    result['actual_states']=rows
    # Deterministic multi-sweep restart for both arms, including orbit and PX.
    # Short mechanics check only; these draws never enter scientific scoring.
    short=dict(spec['recipe'],provisional=4,settle=2,adaptation=4,draws=2,maximum_sweeps=30,depth=3,
               audit_stages=False,archive_checkpoint_every=0)
    restarts=[]
    for index in (0,4):
        task=spec['tasks'][index];name=task['arm']
        r=make_runner(root,task,out/f'{name}-direct',short);r.run(stop_after=36)
        s=make_runner(root,task,out/f'{name}-restart',short);s.run(stop_after=17)
        s=make_runner(root,task,out/f'{name}-restart',short);s.run(stop_after=19)
        keys=('loading','eta','alpha','zeta','sigma2','phi','delta','tau','q','logn')
        for key in keys:np.testing.assert_array_equal(np.asarray(r.state[key]),np.asarray(s.state[key]))
        assert r.state['sweeps']==s.state['sweeps'] and r.state['stage']==s.state['stage']
        direct=pickle.loads((out/f'{name}-direct/checkpoint.pkl').read_bytes())
        resumed=pickle.loads((out/f'{name}-restart/checkpoint.pkl').read_bytes())
        assert direct['rng']==resumed['rng'] and direct['gauge_rng']==resumed['gauge_rng']
        for x,y in zip(direct['numpy_rng'],resumed['numpy_rng']):np.testing.assert_array_equal(x,y)
        restarts.append(dict(arm=name,exact=True,sweeps=r.state['sweeps'],stage=r.state['stage']))
        if name=='O':
            # Plain runner, unmodified default conditional hooks, same numerical
            # basis and streams: the experimental O path must be bit-identical.
            from .run import Runner
            class Baseline(Runner):
                def make_pde(self):return authenticated_pde(self.data['slocs'],root/'inputs/basis.npz')
            b=Baseline(root/'inputs',out/'baseline',root/spec['rule'],'harmonic',
                       task['seed'],r.recipe,root/task['initial'])
            b.run(stop_after=36)
            for key in keys:np.testing.assert_array_equal(np.asarray(r.state[key]),np.asarray(b.state[key]))
            restarts[-1]['original_runner_bit_identical']=True
    result.update(restarts=restarts,status='passed',truth_read=False,
                  scope='Full-model prior and transition implementation correctness, not recovery or convergence')
    (out/'validation.json').write_text(json.dumps(result,indent=2))
    # Exercise the actual analysis before long runs; validation draws stay in
    # a separately named folder and never enter the scientific comparison.
    import shutil
    for arm in ('O','A'):
        dest=out/'scoring-runs'/arm/'harmonic-0';dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copytree(out/f'{arm}-direct',dest)
    from .full_prior_score import analyze
    preflight=analyze(root,out/'scoring-runs',out/'scoring-preflight')
    assert not preflight['failures']
    print('FULL_PRIOR_GATE_PASSED',json.dumps(result),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);args=ap.parse_args();gate(args.root)
