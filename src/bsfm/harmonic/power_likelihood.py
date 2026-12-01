"""Exact all-paint Gaussian likelihood for fixed loading directions/correlations.

The K*n sufficient-observation reduction retains every gene, cell, mode and
cross-factor term. Nothing in this module requires simulation truth.
"""
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve, block_diag, eigh
from scipy.linalg.lapack import dpotri
from scipy.special import logsumexp
from .scale_reference import messages, trapezoid_weights


class JointPowerLikelihood:
    def __init__(self, Y, ids, noise, directions, correlations):
        self.Y=np.asarray(Y); self.ids=np.asarray(ids); self.noise=np.asarray(noise)
        self.directions=np.asarray(directions); self.R=np.asarray(correlations)
        self.g,self.n=self.Y.shape; self.c,gg,self.k=self.directions.shape
        assert gg==self.g and self.R.shape==(self.k,self.n,self.n)
        assert self.noise.shape==(self.g,) and np.all(self.noise>0)
        np.testing.assert_allclose(np.sum(self.directions**2,axis=(0,1)),1,atol=1e-12)
        self.U=[]; self.Ui=[]; pseudo=np.empty((self.k,self.n)); logU=0.; projection=0.
        for c in range(self.c):
            A=self.directions[c]; u=A.T@(A/self.noise[:,None]); cf=cho_factor(u,lower=True)
            ui=cho_solve(cf,np.eye(self.k)); ix=np.flatnonzero(self.ids==c)
            b=A.T@(self.Y[:,ix]/self.noise[:,None]); t=ui@b
            self.U.append(u); self.Ui.append(ui); pseudo[:,ix]=t
            logU+=len(ix)*2*np.log(np.diag(cf[0])).sum(); projection+=np.sum(b*t)
        self.U=np.array(self.U); self.Ui=np.array(self.Ui); self.pseudo=pseudo
        self.constant=float(self.n*np.log(self.noise).sum()+logU+
                            np.sum(self.Y**2/self.noise[:,None])-projection)
        self.log_noise=float(self.n*np.log(self.noise).sum()); self.log_U=float(logU)
        # A fixed orthogonal diagonalization, without clipping/truncating modes.
        self.eigen=[]; self.E=[]
        for R in self.R:
            np.testing.assert_allclose(R,R.T,atol=1e-12)
            vals,E=eigh(R,check_finite=False); self.eigen.append(vals); self.E.append(E)
        self.eigen=np.array(self.eigen); self.E=np.array(self.E)
        self.base=np.empty((self.k*self.n,self.k*self.n))
        for j in range(self.k):
            for l in range(self.k):
                self.base[j*self.n:(j+1)*self.n,l*self.n:(l+1)*self.n]=self.E[j].T@(self.Ui[self.ids,j,l,None]*self.E[l])
        self.base=(self.base+self.base.T)/2
        self.t=np.array([self.E[k].T@pseudo[k] for k in range(self.k)]).ravel()
        self.calls=0; self.seconds=0.

    def system(self,x):
        powers=np.exp(x).reshape(2,self.k); d=(powers[0,:,None]*self.eigen+powers[1,:,None]).ravel()
        V=self.base.copy(); V.flat[::len(V)+1]+=d
        return powers,V

    def evaluate(self,x,gradient=True,information=False):
        start=time.perf_counter(); powers,V=self.system(x)
        cf=cho_factor(V,lower=True,check_finite=False); q=cho_solve(cf,self.t,check_finite=False)
        value=float(-.5*(self.constant+2*np.log(np.diag(cf[0])).sum()+self.t@q))
        result={'value':value}
        if gradient or information:
            inv,flag=dpotri(cf[0],lower=1,overwrite_c=False)
            if flag: raise np.linalg.LinAlgError('dpotri failed: '+str(flag))
            M=(q*q-np.diag(inv)).reshape(self.k,self.n)/2
            grad=np.r_[powers[0]*np.sum(M*self.eigen,axis=1),powers[1]*np.sum(M,axis=1)]
            result['gradient']=grad
            if information:
                inv=np.tril(inv)+np.tril(inv,-1).T
                deriv=np.zeros((2*self.k,self.k*self.n))
                for k in range(self.k):
                    deriv[k,k*self.n:(k+1)*self.n]=powers[0,k]*self.eigen[k]
                    deriv[self.k+k,k*self.n:(k+1)*self.n]=powers[1,k]
                result['information']=.5*deriv@(inv*inv)@deriv.T
        self.calls+=1; self.seconds+=time.perf_counter()-start
        return result

    def full_checks(self,x):
        from .mixing_audit import MarginalPaints
        powers,V=self.system(x); S,N=powers
        Q=S[:,None,None]*self.R+N[:,None,None]*np.eye(self.n)
        old=MarginalPaints(self.Y,self.ids,self.noise,Q)
        current=self.evaluate(x)['value']; reference=old.value(self.directions)
        cf=cho_factor(V,lower=True); qa=cho_solve(cf,self.t)
        q=np.array([self.E[k]@qa[k*self.n:(k+1)*self.n] for k in range(self.k)])
        fmean=self.pseudo-np.einsum('ikl,li->ki',self.Ui[self.ids],q)
        residual=self.Y-np.einsum('igk,ki->gi',self.directions[self.ids],fmean)
        cinvy=residual/self.noise[:,None]
        zt=np.einsum('igk,gi->ki',self.directions[self.ids],cinvy)
        cyv=self.noise[:,None]*cinvy+np.einsum('igk,ki->gi',self.directions[self.ids],np.einsum('kij,kj->ki',Q,zt))
        # Independent latent-precision determinant (including cross factors).
        P=old.base.copy()
        for j in range(self.k):
            for l in range(self.k):
                ix=np.arange(self.n); P[j*self.n+ix,l*self.n+ix]+=self.U[self.ids,j,l]
        pc=cho_factor(P,lower=True)
        ld_old=self.log_noise+old.logdet+2*np.log(np.diag(pc[0])).sum()
        ld_new=self.log_noise+self.log_U+2*np.log(np.diag(cf[0])).sum()
        return dict(value_absolute=abs(reference-current),logdet_absolute=abs(ld_old-ld_new),
                    full_observation_solve_relative=float(np.linalg.norm(cyv-self.Y)/np.linalg.norm(self.Y)),
                    likelihood_value=current,observations=self.Y.size,reduced_dimension=len(V),
                    cross_factor_gram_max=float(max(np.max(abs(u-np.diag(np.diag(u)))) for u in self.U)),
                    min_correlation_eigenvalues=self.eigen.min(axis=1))


def induced_log_prior(x,qdir,C,prior,bounds=(-14,18),step=.04):
    """Density wrt product dlog S_k dlog N_k, fixed sphere directions.

    Phi integrated analytically; cumulative global precisions by the existing
    exact-chain quadrature. All powers are FIXED here; no frozen paints or
    incoming messages from the previous product-conditioned reference.
    Additive constants independent of powers and directions are omitted.
    """
    G,K=qdir.shape; m=C*G; x=np.asarray(x).reshape(2,K)
    logt=np.logaddexp(x[0],x[1]); logz=x[0]-logt; log1mz=x[1]-logt
    T=np.linspace(*bounds,int(round((bounds[1]-bounds[0])/step))+1)
    E=[]; ap,bp=prior['a_phi'],prior['b_phi']
    for k in range(K):
        e=m*T/2
        for q in qdir[:,k]:
            e=e-(ap+C/2)*np.logaddexp(np.log(bp),np.log(q/2)+logt[k]+T)
        E.append(e)
    lp,ln,errors=messages(np.array(E),T,prior['shapes'],prior['rates'])
    value=ln+np.sum(m*logt/2+prior['zeta_a']*logz+prior['zeta_b']*log1mz-np.log(2))
    edge=np.exp(lp)*trapezoid_weights(T)
    return dict(value=float(value),normalization_errors=errors,
                edge_probability=float(edge[:,:2].sum()+edge[:,-2:].sum()),bounds=bounds,step=step)


def dense_check(Y,ids,noise,D,R,x):
    """Independent observation-space covariance, gene-major vectorization."""
    G,N=Y.shape; K=len(R); Z=np.zeros((G*N,K*N))
    for i in range(N):
        for g in range(G):
            for k in range(K): Z[g*N+i,k*N+i]=D[ids[i],g,k]
    S,Nu=np.exp(x).reshape(2,K)
    Q=block_diag(*[S[k]*R[k]+Nu[k]*np.eye(N) for k in range(K)])
    CY=Z@Q@Z.T+np.diag(np.repeat(noise,N)); cf=cho_factor(CY,lower=True); y=Y.ravel()
    value=-np.log(np.diag(cf[0])).sum()-.5*y@cho_solve(cf,y)
    return float(value)
