"""Bounded native harmonic-geometry audit; no sampler or model changes.

All-paint likelihood reductions retain every observation and every latent mode.
Candidate selection and scalar profiles do not use truth. Truth is used only in
the clearly marked recovery columns and generating-correlation control.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar, brentq
from scipy.integrate import quad
from scipy.special import expit
from .target import FactorTarget, load_rule, features, WIDTHS, joint_eta_system
from .geometry import PDE
from .native_auth import restore_basis
from .scale_audit import load, dump, components
from .score import recovery
from .mixing_audit import prediction, MarginalPaints
from ..sampler.factor_statistics import factor_context
from ..sampler.contracts import MU_LOG_ALPHA, VAR_LOG_ALPHA


def gauss(y,V, moments=False,K=None):
    cf=cho_factor(V,lower=True,check_finite=False);b=cho_solve(cf,y,check_finite=False)
    value=float(-.5*y@b-np.log(np.diag(cf[0])).sum())
    if not moments:return value
    inv=cho_solve(cf,np.eye(len(y)),check_finite=False)
    return value,K@b,K-K@inv@K,inv,b


class JointGeometry:
    """Schur-complement observation for one field, integrating all other fields.

    A full-rank gene-loading reduction followed by an exact Schur complement
    gives y_eff ~ N(0,K_target+T). T is dense, not a diagonal approximation.
    """
    def __init__(self,Y,ids,noise,loading,Cs,k):
        G,n=Y.shape;K=loading.shape[-1];Ui=[];pseudo=np.empty((K,n));const=n*np.log(noise).sum()+np.sum(Y*Y/noise[:,None])
        for c in range(len(loading)):
            L=loading[c];u=L.T@(L/noise[:,None]);cf=cho_factor(u,lower=True)
            ui=cho_solve(cf,np.eye(K));ix=np.flatnonzero(ids==c);b=L.T@(Y[:,ix]/noise[:,None]);tt=ui@b
            pseudo[:,ix]=tt;Ui.append(ui);const+=len(ix)*2*np.log(np.diag(cf[0])).sum()-np.sum(b*tt)
        Ui=np.array(Ui);V=np.zeros((K*n,K*n));ii=np.arange(n)
        for a in range(K):
            for b in range(K):V[a*n+ii,b*n+ii]=Ui[ids,a,b]
            V[a*n:(a+1)*n,a*n:(a+1)*n]+=Cs[a]
        sel=np.arange(k*n,(k+1)*n);other=np.setdiff1d(np.arange(K*n),sel)
        cross=V[np.ix_(sel,other)];cf=cho_factor(V[np.ix_(other,other)],lower=True)
        yother=pseudo.ravel()[other];b=cho_solve(cf,yother)
        self.T=np.diag(Ui[ids,k,k])-cross@cho_solve(cf,cross.T)
        self.T=(self.T+self.T.T)/2
        self.y=pseudo[k]-cross@b
        self.constant=float(-.5*const-np.log(np.diag(cf[0])).sum()-.5*yother@b)
    def evaluate(self,K):return self.constant+gauss(self.y,K+self.T)


def prior_parts(t,q,n):
    s=q[0];loga=.5*np.logaddexp(s,n);rho=q[1];beta=q[5:];v=q[2:5]
    parts=dict(loading_normalization=float(t.loading_dimension*loga),
        loading_quadratic=float(-.5*np.exp(2*loga)*t.penalty),
        logalpha_prior=float(-.5*(loga-MU_LOG_ALPHA)**2/VAR_LOG_ALPHA),
        zeta_prior_and_scale_jacobian=float(-2*np.logaddexp(0,n-s)-2*np.logaddexp(0,s-n)-np.log(2)),
        coefficient_normalization=float(.5*len(beta)*rho),
        coefficient_penalty=float(-.5*np.exp(rho)*(beta@beta)),
        smoothing_hyperprior=float(-rho*rho/8),
        affine_jacobian=float(np.sum(2*(np.log(2)-abs(v)-np.log1p(np.exp(-2*abs(v)))))))
    np.testing.assert_allclose(sum(parts.values()),t.prior(q,n)[0],rtol=0,atol=1e-10)
    return parts


def smoothing_integral(beta):
    """Normalized density w.r.t. the fixed beta basis; log lambda ~ N(0,4)."""
    d=len(beta);Q=float(beta@beta)
    def logf(rho):
        if rho>700:return -np.inf
        return .5*d*rho-.5*Q*np.exp(rho)-rho*rho/8-.5*d*np.log(2*np.pi)-np.log(2*np.sqrt(2*np.pi))
    mode=brentq(lambda x:.5*d-.5*Q*np.exp(x)-x/4,-100,100) if Q else 2*d
    peak=logf(mode)
    f=lambda x:np.exp(logf(x)-peak)
    a,ea=quad(f,mode-40,mode+40,epsabs=1e-11,epsrel=1e-11,limit=150)
    b,eb=quad(f,mode-60,mode+60,epsabs=1e-12,epsrel=1e-12,limit=200)
    return dict(log_density=float(peak+np.log(b)),rho_integrand_mode=mode,coefficient_norm2=Q,
        log_density_refinement=float(abs(np.log(a/b))),relative_quad_error=float(eb/b),dimension=d,
        measure='d beta; integrated over d rho with normalized lognormal smoothing hierarchy')


def run(root,j):
    tick=time.perf_counter();spec=json.loads((root/'run-spec.json').read_text())
    for n,h in {**spec['input_hashes'],**spec['code_hashes']}.items():
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    auth=json.loads((root/'auth/authentication.json').read_text());assert auth['native_passed']
    p=restore_basis(PDE(load(root/'inputs/data.npz')['slocs'],k=11),root/'auth/basis.npz')
    data=load(root/'inputs/data.npz');truth=load(root/'inputs/truth.npz');bank=load(root/'inputs/bank.npz')
    states=[load(root/f'inputs/chain-{i}.npz') for i in range(4)];a=states[j];e=load(root/f'inputs/reduced-{j}.npz')
    k=int(e['order'][1]);assert k==0
    t=FactorTarget(p,load_rule(root/'inputs/rule.json'),data['Y'].shape[0],len(a['loading']),'harmonic')
    u,ct,penalty=factor_context(data['Y'],prediction(a['loading'],a['eta'],data['cell_id']),a['loading'],a['eta'],a['sigma2'],a['phi'],a['tau'],np.full(4,.2),k,data['cell_id'])
    n=float(a['logn'][k]);q0=a['q'][k].copy();t.set_context(u,ct,penalty,n)
    Rs=np.array([features(z,*load_rule(root/'inputs/rule.json'))@features(z,*load_rule(root/'inputs/rule.json')).T for z in a['warped']])
    eye=np.eye(len(u));Cs=np.exp(a['q'][:,0,None,None])*Rs+np.exp(a['logn'][:,None,None])*eye
    joint=JointGeometry(data['Y'],data['cell_id'],a['sigma2'],a['loading'],Cs,k)
    direct=MarginalPaints(data['Y'],data['cell_id'],a['sigma2'],Cs).value(a['loading'])
    checks=dict(joint_likelihood_absolute=abs(direct-joint.evaluate(Cs[k])))
    assert checks['joint_likelihood_absolute']<1e-6
    norm=float(np.sum(a['loading'][:,:,k]**2));vn=np.exp(n)
    other=e['S'].sum(0)-e['S'][k]+e['noise'];bc=bank['cells'];bg=bank['genes']
    candidates=[]
    for d,state in enumerate(states):
        q=q0.copy();q[2:]=state['q'][k,2:]
        z,_,R,aux=t.geometry(q)
        np.testing.assert_allclose(z,state['warped'][k],rtol=0,atol=1e-8)
        np.testing.assert_allclose(R[np.ix_(bc,bc)],state['kernels'][k],rtol=0,atol=1e-10)
        S=float(np.sum(state['loading'][:,:,k]**2)*np.exp(state['q'][k,0]))
        candidates.append(dict(label=f'saved_{d}',native=True,q=q,R=R,z=z,geometry=p.geom(aux[0]),donor_S=S))
    fit=load(root/'inputs/laml-fit.npz')
    if auth['laml_passed']:
        q=q0.copy();q[2:]=np.r_[np.arctanh(fit['x'][:3]/WIDTHS),fit['x'][3:]]
        z,_,R,aux=t.geometry(q);np.testing.assert_allclose(z,fit['z'],rtol=0,atol=1e-8)
        candidates.append(dict(label='laml_native',native=True,q=q,R=R,z=z,geometry=p.geom(aux[0]),donor_S=None))
    # These are explicitly likelihood-only controls, with no native prior.
    candidates += [dict(label='laml_dense_control',native=False,q=q0.copy(),R=fit['R'],z=fit['z'],donor_S=None),
                   dict(label='generating_control',native=False,q=q0.copy(),R=truth['kernels'][1]+1e-12*eye,z=truth['warped'][1],donor_S=None)]
    native=[c for c in candidates if c['native']]
    smoothed={c['label']:smoothing_integral(c['q'][5:]) for c in native}
    for v in smoothed.values():assert v['log_density_refinement']<1e-8 and v['relative_quad_error']<1e-8

    def evaluate(c,s,details=True):
        q=c['q'].copy();q[0]=s;K=np.exp(s)*c['R']+vn*eye
        cond=gauss(ct/u,K+np.diag(1/u));jointll=joint.evaluate(K)
        pri=prior_parts(t,q,n)
        if not c['native']:
            pri={key:val for key,val in pri.items() if key in ('loading_normalization','loading_quadratic','logalpha_prior','zeta_prior_and_scale_jacobian')}
        rec=dict(label=c['label'],native=c['native'],logvs=float(s),S=float(norm*np.exp(s)),N=float(norm*vn),
                 conditional_ll=cond,joint_ll=jointll,prior=pri,objective=float(cond+sum(pri.values())),
                 actual_target=float(cond+sum(pri.values())) if c['native'] else None)
        if details:
            C=np.exp(s)*c['R'][np.ix_(bc,bc)]+vn*np.eye(len(bc))
            mat=components(a['loading'],np.ones(4),np.array([C]*4),data['cell_id'],bc,bg)[0][k]
            rec['full_recovery']=recovery(other+mat,e['truth'])
            rec['factor2_recovery']=recovery(mat,e['true_components'][1])
            rec['correlation_recovery']=recovery(c['R'],truth['kernels'][1])
            if c['native']:
                val=t.value_gradient(q,gradient=False)
                assert abs(val-rec['actual_target'])<1e-7
                rec['geometry']=c['geometry']
        return rec

    def profile(c):
        center=float(q0[0]);bounds=(center-spec['profile_span'],center+spec['profile_span'])
        grid=np.linspace(*bounds,spec['profile_points']);records={}
        def obj(s):
            key=float(s)
            if key not in records:records[key]=evaluate(c,key,False)
            return -records[key]['objective']
        vals=np.array([obj(s) for s in grid]);indices=[i for i in range(1,len(grid)-1) if vals[i]<=vals[i-1] and vals[i]<=vals[i+1]]
        for i in sorted(indices,key=lambda i:vals[i])[:3]:
            minimize_scalar(obj,bounds=(grid[i-1],grid[i+1]),method='bounded',options={'xatol':1e-6,'maxiter':55})
        best=max(records.values(),key=lambda x:x['objective']);r=evaluate(c,best['logvs'])
        r.update(profile_bounds=bounds,profile_calls=len(records),profile_near_boundary=min(abs(best['logvs']-np.array(bounds)))<.03)
        return r,sorted(records.values(),key=lambda x:x['logvs'])

    fixed=[evaluate(c,q0[0]) for c in candidates];profiles=[];profile_points={};donor=[]
    for c in candidates:
        pp,points=profile(c);profiles.append(pp);profile_points[c['label']]=points
        if c['donor_S'] is not None:donor.append(evaluate(c,np.log(c['donor_S']/norm)))
    baseline=fixed[j];baseline_profile=profiles[j]
    # Check the exact Schur reduction independently after every geometry change.
    checks['joint_candidate_absolute']=[]
    for c,r in zip(candidates,fixed):
        alt=Cs.copy();alt[k]=np.exp(q0[0])*c['R']+vn*eye
        err=abs(MarginalPaints(data['Y'],data['cell_id'],a['sigma2'],alt).value(a['loading'])-r['joint_ll'])
        checks['joint_candidate_absolute'].append(float(err));assert err<1e-6
    for group in (fixed,profiles,donor):
        for r in group:
            ref=baseline_profile if group is profiles else baseline
            for key in ('conditional_ll','joint_ll','objective'):
                r['delta_'+key]=r[key]-ref[key]
            r['delta_actual_target']=r['actual_target']-ref['actual_target'] if r['native'] else None
            r['delta_prior']={key:value-ref['prior'][key] for key,value in r['prior'].items()}
            if r['native']:
                b=smoothed[f'saved_{j}'];s=smoothed[r['label']]
                r['smoothing_marginal_delta']=s['log_density']-b['log_density']
                r['hierarchy_geometry_delta']=r['smoothing_marginal_delta']+r['delta_prior']['affine_jacobian']
    # Select ONE useful attained alternative by all-paint evidence, never by truth.
    choices=[]
    for c,f,pr in zip(candidates,fixed,profiles):
        if c['native'] and c['label']!=f'saved_{j}' and (f['delta_joint_ll']>1 or f['delta_actual_target']>1 or pr['delta_joint_ll']>1 or pr['delta_actual_target']>1):
            choices.append((max(f['delta_joint_ll'],pr['delta_joint_ll']),c))
    chosen=max(choices,key=lambda x:x[0])[1] if choices else None
    score=None;paths=[];path_profiles=[]
    if chosen:
        direction=chosen['q']-q0;direction[:2]=0
        h=1e-4
        def native(tau):
            q=q0+tau*direction;z,_,R,aux=t.geometry(q)
            return dict(label=chosen['label'],native=True,q=q,R=R.copy(),z=z.copy(),geometry=p.geom(aux[0]),donor_S=None)
        plus=native(h);minus=native(-h);dotK=np.exp(q0[0])*(plus['R']-minus['R'])/(2*h)
        plus2=native(h/2);minus2=native(-h/2);dot2=np.exp(q0[0])*(plus2['R']-minus2['R'])/h
        K=Cs[k];_,mc,Vc,_,_=gauss(ct/u,K+np.diag(1/u),True,K)
        _,mj,Vj,_,_=gauss(joint.y,K+joint.T,True,K)
        inv=cho_solve(cho_factor(K,lower=True),eye);A=inv@dot2@inv;U=(Vj-Vc);U=(U+U.T)/2
        sc=lambda m,V:.5*np.sum(A*(V+np.outer(m,m)-K))
        conditional=sc(mc,Vc);jointscore=sc(mj,Vj)
        variance=float(.5*np.trace((A@U)@(A@U))+mj@A@U@A@mj)
        assert variance>=-1e-9
        sd=float(np.sqrt(max(variance,0)))
        prior_score=float(t.prior(q0,n)[1]@direction)
        analytic=float(t.value_gradient(q0)[1]@direction-prior_score)
        ep=evaluate(plus2,q0[0],False);em=evaluate(minus2,q0[0],False)
        fdcond=(ep['conditional_ll']-em['conditional_ll'])/h;fdjoint=(ep['joint_ll']-em['joint_ll'])/h
        checks.update(conditional_score_fd=abs(conditional-fdcond),joint_score_fd=abs(jointscore-fdjoint),
            conditional_score_analytic=abs(conditional-analytic),derivative_refinement=float(np.linalg.norm(dotK-dot2)/max(1,np.linalg.norm(dot2))),
            U_min_eigenvalue=float(np.linalg.eigvalsh(U)[0]),score_mean_identity=float(abs(sc(mj,Vc+U)-jointscore)))
        assert max(checks['conditional_score_fd'],checks['joint_score_fd'],checks['conditional_score_analytic'])<1e-3
        assert checks['derivative_refinement']<1e-5 and checks['U_min_eigenvalue']>-1e-8
        # Independent full joint latent-precision posterior verifies Schur moments.
        Q,rhs=joint_eta_system(data['Y'],a['loading'],np.ones(4),a['sigma2'],data['cell_id'],Cs)
        qc=cho_factor(Q,lower=True);mean=cho_solve(qc,rhs);sel=np.arange(k*len(u),(k+1)*len(u))
        cov=cho_solve(qc,np.eye(len(Q))[:,sel])[sel]
        checks['joint_mean_independent']=float(np.max(abs(mean[sel]-mj)));checks['joint_variance_independent']=float(np.max(abs(cov-Vj)))
        assert max(checks['joint_mean_independent'],checks['joint_variance_independent'])<1e-8
        score=dict(candidate=chosen['label'],direction=direction,conditional=conditional,joint=jointscore,
                   difference=conditional-jointscore,conditional_score_sd=sd,sd_units=(conditional-jointscore)/sd if sd else None,
                   original_prior=prior_score,conditional_total=conditional+prior_score,joint_plus_same_prior=jointscore+prior_score,
                   interpretation='Exact moments; SD units are descriptive, not p values or a mixing diagnosis')
        for tau in np.linspace(0,1,spec['path_points']):
            c=native(tau);r=evaluate(c,q0[0]);r['path_t']=float(tau)
            for key in ('conditional_ll','joint_ll','actual_target'):r['delta_'+key]=r[key]-baseline[key]
            r['delta_prior']={key:v-baseline['prior'][key] for key,v in r['prior'].items()};paths.append(r)
            pr,_=profile(c);pr['path_t']=float(tau)
            for key in ('conditional_ll','joint_ll','actual_target'):pr['delta_'+key]=pr[key]-baseline_profile[key]
            path_profiles.append(pr)
    result=dict(endpoint=j,raw_factor=k,checkpoint_sweep=int(a['sweep']),checkpoint_epoch=int(a['epoch']),
        state_kind='End-of-sweep saved state; constructed valid conditional, not replay of a recorded transition',
        source_commit=spec['source_commit'],fixed=fixed,profiles=profiles,donor_power=donor,
        scalar_evaluations=profile_points,smoothing=smoothed,score=score,paths=paths,path_profiles=path_profiles,
        selection='At most one non-baseline native candidate with >1 log unit improvement in joint likelihood or actual target, at fixed or profiled power; maximize joint-likelihood improvement; no truth score used',
        checks=checks,seconds=time.perf_counter()-tick)
    dump(root/f'results/endpoint-{j}.json',result)
    print('NATIVE_AUDIT_COMPLETE',j,result['seconds'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('endpoint',type=int);a=ap.parse_args();run(a.root,a.endpoint)
