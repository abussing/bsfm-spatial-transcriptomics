"""Saved-geometry prior sensitivity after exact one-dimensional integration.

This module never samples a chain. It preserves the native conditional and uses
the single externally specified nugget-anchored loading prior as a counterfactual.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from scipy.linalg import svd, cho_factor, cho_solve
from scipy.special import logsumexp, expit
from scipy.integrate import quad_vec
from numpy.polynomial.legendre import leggauss
from .frozen_geometry import prepare
from .native_audit import prior_parts
from .scale_audit import load, dump
from .score import recovery
from ..sampler.contracts import MU_LOG_ALPHA, VAR_LOG_ALPHA


class ScalarConditional:
    """All modes retained: D^-1/2 Phi = U diag(sigma) V^T, no rank cutoff."""
    def __init__(self, target, phi, c0):
        tick=time.perf_counter()
        self.n=float(target.nugget); self.vn=np.exp(self.n)
        self.m=target.loading_dimension; self.Q=target.penalty; self.c0=c0
        D=self.vn+1/target.u; y=target.ct/target.u
        U,s,_=svd(phi/np.sqrt(D[:,None]),full_matrices=False,check_finite=True)
        assert len(s)==len(D), 'This diagnostic requires at least as many features as cells'
        self.loglam=2*np.log(s); self.b2=(U.T@(y/np.sqrt(D)))**2
        self.constant=-.5*np.log(D).sum()
        self.seconds=time.perf_counter()-tick; self.calls=0
        self.singular_min=float(s.min()); self.singular_max=float(s.max())

    def likelihood(self, u):
        u=np.atleast_1d(u); self.calls+=len(u)
        d=np.logaddexp(0.,u[:,None]+self.loglam)
        return self.constant-.5*np.sum(d+self.b2*np.exp(-d),axis=1)

    def scale_prior(self,u):
        u=np.atleast_1d(u); total=np.logaddexp(u,self.n); loga=.5*total
        common=-.5*(loga-MU_LOG_ALPHA)**2/VAR_LOG_ALPHA
        common+=-2*np.logaddexp(0.,self.n-u)-2*np.logaddexp(0.,u-self.n)-np.log(2.)
        # Overflow gives -inf in the ORIGINAL exponential loading penalty only.
        with np.errstate(over='ignore'):
            original=common+self.m*loga-.5*np.exp(total)*self.Q
        alternative=common+self.m/2*(self.n-np.log(self.c0))-.5*self.vn/self.c0*self.Q
        return np.column_stack([original,alternative])

    def logs(self,u):return self.likelihood(u)[:,None]+self.scale_prior(u)


def independent_loading_check(t,c,u,c0):
    """Explicit normalized MVN densities and loading-transform Jacobians."""
    a=c['endpoint']; k=c['spec']['raw_factor']; L=a['loading'][:,:,k]
    C,G=L.shape; sharing=c['spec']['sharing']
    H=(1-sharing)*np.eye(C)+sharing*np.ones((C,C)); Hi=np.linalg.inv(H)
    rates=a['tau'][k]*a['phi'][:,k]
    Q=float(np.sum(rates*np.einsum('cg,cd,dg->g',L,Hi,L)))
    np.testing.assert_allclose(Q,t.penalty,rtol=2e-14,atol=1e-12)
    total=np.exp(u)+np.exp(t.nugget); alpha=np.sqrt(total)
    aa=np.exp(t.nugget)/(c0*total)
    norm=-C*G/2*np.log(2*np.pi)+C/2*np.log(rates).sum()-G/2*np.linalg.slogdet(H)[1]
    def density(X):return norm-.5*np.sum(rates*np.einsum('cg,cd,dg->g',X,Hi,X))
    B=alpha*L; A=np.sqrt(aa)*B
    original=density(B)+C*G*np.log(alpha)
    alternative=density(A)+C*G*np.log(alpha*np.sqrt(aa))
    formula=C*G/2*np.log(aa)-.5*(aa-1)*total*Q
    return dict(Q=Q,direct=alternative-original,formula=formula,error=abs(alternative-original-formula),
                original_loading=original,alternative_loading=alternative,log_loading_jacobian_ratio=C*G/2*np.log(aa))


def log_observables(u,n,score):
    """Positive integrands: 1, vs, vs^2, zeta, RFrob(C(vs)), 1/(1+vs)."""
    u=np.atleast_1d(u)
    A,B,C,T2=score
    # Scale the covariance norm before squaring, including in infinite-tail probes.
    high=u>0; x=np.exp(-abs(u))
    sq=np.where(high,A+2*B*x+C*x*x,C+2*B*x+A*x*x)
    if np.any(sq < -1e-10*max(A,C,1)):raise FloatingPointError('Negative covariance squared norm')
    lrf=.5*np.log(np.maximum(sq,np.finfo(float).tiny)/T2)+np.maximum(u,0)
    return np.column_stack([np.zeros(len(u)),u,2*u,-np.logaddexp(0,n-u),lrf,-np.logaddexp(0,u)])


def integrate(sc,score,*,order=12,tol=2e-9,initial=(-12.,12.),max_expansions=10):
    """Composite positive quadrature with refinement and infinite-tail checks.

    Windows are numerical only: both tails are integrated on open support and
    must be negligible for EVERY reported moment. Failure raises, never clips.
    """
    tick=time.perf_counter(); nodes0,weights0=leggauss(order)
    def grid(lo,hi,nodes,weights):
        edges=np.linspace(lo,hi,int(np.ceil((hi-lo)/.5))+1)
        h=np.diff(edges)/2; mid=(edges[:-1]+edges[1:])/2
        x=(mid[:,None]+h[:,None]*nodes).ravel(); w=(h[:,None]*weights).ravel()
        ll=sc.logs(x); ob=log_observables(x,sc.n,score)
        vals=ll[:,:,None]+ob[:,None,:]+np.log(w)[:,None,None]
        return logsumexp(vals,axis=0),x,ll
    lo,hi=initial
    for expansion in range(max_expansions+1):
        I,x,ll=grid(lo,hi,nodes0,weights0)
        def tail(v):
            z=sc.logs([v])[:,:,None]+log_observables([v],sc.n,score)[:,None,:]-I
            return np.exp(np.minimum(z[0],700))
        left,le=quad_vec(tail,-np.inf,lo,epsabs=tol/10,epsrel=tol/10,limit=100)
        right,re=quad_vec(tail,hi,np.inf,epsabs=tol/10,epsrel=tol/10,limit=100)
        tailmax=float(np.max(left+right)); tailerr=float(le+re)
        if max(tailmax,tailerr)<tol/5:break
        if max(np.max(left),le)>=tol/10:lo-=4
        if max(np.max(right),re)>=tol/10:hi+=4
    else:raise FloatingPointError('Unresolved open-support tails within finite numerical budget')
    nd,wt=leggauss(order*2); J,_,_=grid(lo,hi,nd,wt)
    error=float(np.max(abs(np.expm1(J-I))))
    if error>tol:raise FloatingPointError(f'Quadrature refinement failed: {error}')
    means=np.exp(J[:,1:]-J[:,[0]])
    return dict(logZ=J[:,0],mean_vs=means[:,0],second_vs=means[:,1],mean_zeta=means[:,2],
                mean_draw_rfrob=means[:,3],mean_inverse_oneplus_vs=means[:,4],
                log_weight=float(J[1,0]-J[0,0]),refinement=error,tail_relative=tailmax,
                tail_error_estimate=tailerr,bounds=[lo,hi],expansions=expansion,
                likelihood_evaluations=sc.calls,seconds=time.perf_counter()-tick,
                spectral_seconds=sc.seconds,smallest_singular=sc.singular_min)


def setup(root):
    spec=json.loads((root/'run-spec.json').read_text()); parent=Path(spec['parent_root'])
    # A local review bundle can use this portable sibling path instead.
    if not parent.exists():parent=root/'parent'
    for name,h in spec['input_hashes'].items():
        assert hashlib.sha256((parent/name).read_bytes()).hexdigest()==h,name
    for name,h in spec['code_hashes'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
    t,c=prepare(parent); assert c['spec']['source_commit']==spec['parent_source']
    assert t.loading_dimension==80 and spec['anchor']==.5
    a=c['endpoint']; bank=c['bank']; cells,genes=bank['cells'],bank['genes']; ng=len(genes)
    ci=np.repeat(np.arange(len(cells)),ng); gg=np.tile(genes,len(cells))
    raw=a['loading'][c['data']['cell_id'][cells[ci]],gg,spec['raw_factor']]; outer=np.outer(raw,raw)
    reduced=load(parent/'inputs/reduced.npz'); truth=load(parent/'inputs/truth.npz')
    fixed=reduced['S'].sum(0)-reduced['S'][spec['raw_factor']]+reduced['noise']
    fixed+=outer*np.exp(t.nugget)*(ci[:,None]==ci[None,:]); T=reduced['truth']
    c.update(root=root,parent=parent,new_spec=spec,ci=ci,outer=outer,fixed=fixed,truth_cov=T,
             trueR=truth['kernels'][spec['aligned_factor']-1],cells=cells)
    return t,c


def score_coefficients(c,Rb):
    G=c['outer']*Rb[c['ci'][:,None],c['ci'][None,:]]; D=c['fixed']-c['truth_cov']
    return [float(np.sum(G*G)),float(np.sum(G*D)),float(np.sum(D*D)),float(np.sum(c['truth_cov']**2))]


def evaluate(t,c,q,saved_R,refined=False):
    tick=time.perf_counter(); z,phi,R,aux=t.geometry(q); Rb=R[np.ix_(c['cells'],c['cells'])]
    np.testing.assert_allclose(Rb,saved_R,rtol=0,atol=2e-10)
    sc=ScalarConditional(t,phi,c['new_spec']['anchor']); coeff=score_coefficients(c,Rb)
    result=integrate(sc,coeff,order=24 if refined else 12,tol=2e-10 if refined else 2e-9,
                     initial=(-16.,16.) if refined else (-12.,12.))
    result.update(correlation_rfrob=recovery(R,c['trueR'])['relative_frobenius'],
                  correlation_bank_rfrob=recovery(Rb,c['trueR'][np.ix_(c['cells'],c['cells'])])['relative_frobenius'],
                  bounded_beta_norm=float(np.linalg.norm(q[5:])/np.sqrt(1+np.sum(q[5:]**2)/144)),
                  coefficient_penalty=float(.5*np.exp(q[1])*np.sum(q[5:]**2)),
                  geometry_seconds=time.perf_counter()-tick-result['seconds']-sc.seconds,
                  total_seconds=time.perf_counter()-tick)
    return result,R,sc


def pilot(root):
    t,c=setup(root); spec=c['new_spec']; rows=[]; checks=[]; began=time.perf_counter()
    for chain,index in spec['pilot_draws']:
        d=load(c['parent']/f'chains/chain-{chain}/draws.npz'); it=int(d['bank_iterations'][index]); q=d['q'][it]
        result,R,sc=evaluate(t,c,q,d['correlation_bank'][index]); fine,_,_=evaluate(t,c,q,d['correlation_bank'][index],True)
        error=max(abs(result['log_weight']-fine['log_weight']),float(np.max(abs(result['mean_vs']/fine['mean_vs']-1))))
        assert error<1e-7
        diffs=[]; terms=[]
        # Validate at the saved scale and well on either side of BOTH targets.
        probes=sorted(set([float(q[0]),float(q[0]-4),float(q[0]+4),float(np.log(result['mean_vs'][0])),float(np.log(result['mean_vs'][1]))]))
        for u in probes:
            qq=q.copy();qq[0]=u
            parts=prior_parts(t,qq,t.nugget)
            common=sum(parts[k] for k in ['coefficient_normalization','coefficient_penalty','smoothing_hyperprior','affine_jacobian'])
            native=t.value_gradient(qq,gradient=False)
            spectral=float(sc.logs([u])[0,0]+common)
            diffs.append(abs(native-spectral));terms.append(independent_loading_check(t,c,u,spec['anchor']))
            np.testing.assert_allclose(sc.scale_prior([u])[0,0]+common,t.prior(qq,t.nugget)[0],rtol=0,atol=1e-10)
            np.testing.assert_allclose(sc.logs([u])[0,1]-sc.logs([u])[0,0],terms[-1]['formula'],rtol=0,atol=1e-9)
        assert max(diffs)<1e-6 and max(x['error'] for x in terms)<1e-9
        # Smoothing changes only the factored-out prior at fixed physical beta.
        moved=q.copy();moved[1]+=1.3; RR=t.geometry(moved)[2]
        np.testing.assert_allclose(RR,R,rtol=0,atol=1e-12)
        base=t.value_gradient(q,gradient=False);new=t.value_gradient(moved,gradient=False)
        prior_difference=t.prior(moved,t.nugget)[0]-t.prior(q,t.nugget)[0]
        assert abs((new-base)-prior_difference)<1e-8
        checks.append(dict(chain=chain,index=index,probe_u=probes,native_target_errors=diffs,loading_checks=terms,
                           separate_refinement=error,smoothing_cancellation_error=abs((new-base)-prior_difference)))
        rows.append(dict(chain=chain,index=index,**result))
        print('PILOT',chain,index,'seconds',round(result['total_seconds'],3),flush=True)
    sec=np.array([r['total_seconds'] for r in rows]); estimated=float(sec.max()*500*2+90)
    passed=estimated<spec['worker_wall_seconds']-120
    dump(root/'pilot.json',dict(passed=bool(passed),records=rows,validation=checks,seconds=time.perf_counter()-began,
         estimated_worker_seconds_with_2x_margin=estimated,median_seconds_per_geometry=float(np.median(sec)),
         computational_budget=spec['budget'],integration_dimensions=1,no_transitions=True))
    assert passed,'Pilot exceeds frozen finite budget; no workers should start'
    print('REWEIGHT_PILOT_PASSED',flush=True)


def run(root,chain):
    assert json.loads((root/'pilot.json').read_text())['passed']
    t,c=setup(root); spec=c['new_spec']; out=root/'results';out.mkdir(exist_ok=True)
    path=out/f'chain-{chain}.json'; assert not path.exists(),'No automatic replacement'
    d=load(c['parent']/f'chains/chain-{chain}/draws.npz'); rows=[];begin=time.perf_counter()
    Rsum=np.zeros((len(t.u),len(t.u)));Rweighted=Rsum.copy();maxlog=-np.inf;sw=0.
    for index,it in enumerate(d['bank_iterations'].astype(int)):
        if time.perf_counter()-begin>spec['worker_wall_seconds']-120:raise RuntimeError('Finite CPU budget exhausted')
        q=d['q'][it]; result,R,sc=evaluate(t,c,q,d['correlation_bank'][index]);rows.append(dict(index=index,iteration=int(it),**result))
        Rsum+=R;lw=result['log_weight'];newmax=max(lw,maxlog)
        Rweighted*=np.exp(maxlog-newmax);sw*=np.exp(maxlog-newmax)
        w=np.exp(lw-newmax);Rweighted+=w*R;sw+=w;maxlog=newmax
        if (index+1)%50==0:
            dump(out/f'chain-{chain}-progress.json',dict(completed=index+1,seconds=time.perf_counter()-begin))
            dump(out/f'chain-{chain}-partial.json',dict(chain=chain,records=rows))
            print('INTEGRATED',chain,index+1,'of',len(d['bank_iterations']),'seconds',round(time.perf_counter()-begin,1),flush=True)
    np.savez_compressed(out/f'chain-{chain}-correlations.npz',original_sum=Rsum,weighted_sum=Rweighted,
                        scaled_weight_sum=sw,log_weight_scale=maxlog)
    dump(path,dict(chain=chain,completed=len(rows),records=rows,seconds=time.perf_counter()-begin))
    print('INTEGRATION_COMPLETE',chain,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('mode');args=ap.parse_args()
    if args.mode=='pilot':pilot(args.root)
    else:run(args.root,int(args.mode))
