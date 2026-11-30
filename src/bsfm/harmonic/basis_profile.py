"""Bounded conditional optimization diagnosing loading-basis/scale restrictions.

All paints are integrated out. Spatial kernels, noise and global shrinkage stay
at a saved state. A shared 4x4 loading map is optimized, with optional nugget
fraction changes. This is a density diagnostic, not MCMC or posterior recovery.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize,linear_sum_assignment
from scipy.special import expit,logit
from .mixing_audit import MarginalPaints,loading_logp,loading_quadratic,bank_covariance,recovery,write_json


class BasisTarget:
    def __init__(self,Y,ids,sigma,R,B,phi,tau,zeta,free_zeta,collapse_phi):
        self.Y,self.ids,self.sigma,self.R,self.B,self.phi,self.tau,self.zeta=Y,ids,sigma,R,B,phi,tau,zeta
        self.free_zeta,self.collapse_phi=free_zeta,collapse_phi
        self.k=B.shape[-1];self.n=Y.shape[1];self.calls=0
        self.loading_prior_weight=1.;self.zeta_prior_weight=1.

    def decode(self,x):
        A=x[:self.k**2].reshape(self.k,self.k)
        z=expit(x[self.k**2:]) if self.free_zeta else self.zeta
        return A,self.B@A,z

    def value_gradient(self,x):
        self.calls+=1
        A,B,z=self.decode(x);k,n=self.k,self.n
        Q=[z[j]*self.R[j]+(1-z[j])*np.eye(n) for j in range(k)]
        ctx=MarginalPaints(self.Y,self.ids,self.sigma,Q)
        P=ctx.base.copy();rhs=np.zeros((k,n))
        for c in range(len(B)):
            ix=np.flatnonzero(self.ids==c);U=B[c].T@(B[c]/self.sigma[:,None])
            rhs[:,ix]=B[c].T@(self.Y[:,ix]/self.sigma[:,None])
            for j in range(k):
                for l in range(k):P[j*n+ix,l*n+ix]+=U[j,l]
        cf=cho_factor(P,lower=True,check_finite=False)
        S=cho_solve(cf,np.eye(k*n),check_finite=False)
        mean=cho_solve(cf,rhs.ravel(),check_finite=False).reshape(k,n)
        val=-.5*(ctx.constant+2*np.log(np.diag(cf[0])).sum()-rhs.ravel()@mean.ravel())
        gradB=np.zeros_like(B)
        for c in range(len(B)):
            ix=np.flatnonzero(self.ids==c);second=mean[:,ix]@mean[:,ix].T
            for j in range(k):
                for l in range(k):second[j,l]+=np.sum(S[j*n+ix,l*n+ix])
            gradB[c]=(self.Y[:,ix]@mean[:,ix].T-B[c]@second)/self.sigma[:,None]
        qb=loading_quadratic(B);ph=self.phi
        if self.collapse_phi:ph=(1.5+len(B)/2)/(1.5+.5*self.tau*qb)
        oi=(B-.2/(.8+len(B)*.2)*B.sum(axis=0)[None,:,:])/.8
        gradB-=self.loading_prior_weight*oi*(self.tau*ph)[None,:,:]
        val+=self.loading_prior_weight*loading_logp(B,self.phi,self.tau,self.collapse_phi)
        ga=np.einsum('cgk,cgl->kl',self.B,gradB).ravel()
        # Beta(2,2) density including the logit Jacobian, same x=logit(zeta) chart.
        val+=self.zeta_prior_weight*2*np.sum(np.log(z)+np.log1p(-z))
        if self.free_zeta:
            gz=[]
            for j in range(k):
                second=S[j*n:(j+1)*n,j*n:(j+1)*n]+np.outer(mean[j],mean[j])
                v=ctx.inverse[j];G=.5*(v@second@v-v)
                gz.append(z[j]*(1-z[j])*np.sum(G*(self.R[j]-np.eye(n)))+self.zeta_prior_weight*(2-4*z[j]))
            ga=np.r_[ga,gz]
        if not np.isfinite(val) or not np.isfinite(ga).all():raise FloatingPointError('nonfinite profile')
        return -float(val),-ga


def self_test():
    rng=np.random.default_rng(719);n=7;k=2;c=2;g=3
    Y=rng.normal(size=(g,n));ids=np.arange(n)%c;sig=np.exp(rng.normal(size=g))
    B=rng.normal(size=(c,g,k));phi=np.exp(rng.normal(size=(g,k)));tau=np.array([.8,1.2]);z=np.array([.7,.6])
    pos=rng.normal(size=(k,n,2));R=np.array([np.exp(-.5*np.sum((p[:,None]-p[None,:])**2,axis=-1)) for p in pos])
    errors=[]
    for cp,pw in [(False,1.),(True,1.),(True,0.)]:
        t=BasisTarget(Y,ids,sig,R,B,phi,tau,z,True,cp)
        t.loading_prior_weight=t.zeta_prior_weight=pw
        x=np.r_[np.eye(k).ravel(),logit(z)];v,gr=t.value_gradient(x);fd=[]
        for j in range(len(x)):
            dx=np.zeros_like(x);dx[j]=1e-5
            fd.append((t.value_gradient(x+dx)[0]-t.value_gradient(x-dx)[0])/2e-5)
        err=float(np.max(abs(gr-fd)));assert err<1e-6,err;errors.append(err)
    print('BASIS_GRADIENT_PASSED',errors,flush=True)


def main(spec_path,chain):
    from .target import features,load_rule
    spec=json.loads(spec_path.read_text());root=Path(spec['inputs']);out=Path(spec['basis_out'])/f'chain-{chain}'
    for path,h in spec['input_hashes'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h
    ix=Path(spec['snapshot_index']);assert hashlib.sha256(ix.read_bytes()).hexdigest()==spec['snapshot_index_sha256']
    index=json.loads(ix.read_text())
    data=dict(np.load(root/'data.npz'));truth=dict(np.load(root/'truth.npz'));bank=dict(np.load(root/'bank.npz'))
    path=Path(spec['runs'])/f'harmonic-{chain}'/'draws'/'sweep-000550.npz'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==index[str(path)]
    d=dict(np.load(path));B=d['loading']*d['alpha'];Y=data['Y'];ids=data['cell_id'];cells=bank['cells'];genes=bank['genes']
    rule=load_rule(Path(spec['rule']));R=np.array([features(z,*rule)@features(z,*rule).T for z in d['warped']])
    Qt=truth['zeta'][:,None,None]*truth['kernels']+(1-truth['zeta'])[:,None,None]*np.eye(Y.shape[1])
    trueB=truth['loading']*truth['alpha'];T=bank_covariance(trueB,Qt[:,cells][:,:,cells],truth['sigma2'],ids,cells,genes)
    k=B.shape[-1];b=B.reshape(-1,k);tb=trueB.reshape(-1,k)
    cos=tb.T@b/(np.linalg.norm(tb,axis=0)[:,None]*np.linalg.norm(b,axis=0)[None,:]);_,order=linear_sum_assignment(-abs(cos))
    Roracle=np.empty_like(R);zoracle=np.empty_like(d['zeta'])
    for t,f in enumerate(order):Roracle[f]=truth['kernels'][t];zoracle[f]=truth['zeta'][t]
    arms=[('fixed_phi',False,False,False,False),('integrated_phi',False,True,False,False),
          ('integrated_phi_free_zeta',True,True,False,False),('oracle_kernel_integrated_phi',False,True,True,True),
          ('oracle_shape_only',False,True,True,False),('oracle_zeta_only',False,True,False,True),
          ('likelihood_only_free_zeta',True,True,False,False)]
    if 'basis_arms' in spec:arms=[a for a in arms if a[0] in spec['basis_arms']]
    records=[];started=time.perf_counter()
    for name,free,collapse,oracle_shape,oracle_zeta in arms:
        r=Roracle if oracle_shape else R;z=zoracle if oracle_zeta else d['zeta']
        target=BasisTarget(Y,ids,d['sigma2'],r,B,d['phi'],d['tau'],z,free,collapse)
        if name=='likelihood_only_free_zeta':target.loading_prior_weight=target.zeta_prior_weight=0.
        x=np.r_[np.eye(k).ravel(),logit(z)] if free else np.eye(k).ravel()
        startvalue=target.value_gradient(x)[0]
        bounds=[(-3.,3.)]*(k*k)+([(-7.,7.)]*k if free else [])
        opt=minimize(target.value_gradient,x,jac=True,method='L-BFGS-B',bounds=bounds,
            options=dict(maxiter=spec['basis_maxiter'],gtol=1e-4,ftol=1e-10,maxls=30))
        A,bb,zz=target.decode(opt.x);qq=zz[:,None,None]*r+(1-zz)[:,None,None]*np.eye(Y.shape[1])
        q0=z[:,None,None]*r+(1-z)[:,None,None]*np.eye(Y.shape[1])
        basecov=bank_covariance(B,q0[:,cells][:,:,cells],d['sigma2'],ids,cells,genes)
        C=bank_covariance(bb,qq[:,cells][:,:,cells],d['sigma2'],ids,cells,genes)
        ml_start=MarginalPaints(Y,ids,d['sigma2'],q0).value(B)
        ml_end=MarginalPaints(Y,ids,d['sigma2'],qq).value(bb)
        ml_truth=MarginalPaints(Y,ids,d['sigma2'],Qt).value(trueB)
        records.append(dict(arm=name,chain=chain,calls=target.calls,iterations=opt.nit,success=bool(opt.success),message=str(opt.message),
            observed_log_likelihood_start=ml_start,observed_log_likelihood_candidate=ml_end,truth_log_likelihood=ml_truth,
            loading_prior_delta=float(loading_logp(bb,d['phi'],d['tau'],collapse)-loading_logp(B,d['phi'],d['tau'],collapse)),
            zeta_prior_delta=float(2*np.sum(np.log(zz)+np.log1p(-zz)-np.log(z)-np.log1p(-z))),
            density_gain=float(startvalue-opt.fun),gradient_max=float(np.max(abs(opt.jac))),
            base_recovery=recovery(basecov,T),candidate_recovery=recovery(C,T),A=A,zeta_start=z,zeta_end=zz,
            norm_ratio_start=np.linalg.norm(B.reshape(-1,k),axis=0)/np.linalg.norm(tb[:,np.argsort(order)],axis=0),
            norm_ratio_end=np.linalg.norm(bb.reshape(-1,k),axis=0)/np.linalg.norm(tb[:,np.argsort(order)],axis=0)))
        write_json(out/'partial.json',dict(records=records))
        print('BASIS_COMPLETE',chain,name,round(time.perf_counter()-started,1),opt.success,flush=True)
    write_json(out/'results.json',dict(status='complete',records=records,seconds=time.perf_counter()-started,
        scope='Conditional density optimization inside the fitted loading span, not posterior sampling. Kernels/noise/tau fixed. Truth only scores candidates and supplies explicitly labeled oracle-kernel arm. No running fit changes.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--spec',type=Path);p.add_argument('--chain',type=int)
    a=p.parse_args()
    if a.self_test:self_test()
    else:main(a.spec,a.chain)
