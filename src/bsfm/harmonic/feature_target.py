"""Harmonic target with device-resident Fourier Gaussian calculations."""
import time
import numpy as np
import jax
from .target import FactorTarget, WIDTHS, SCALE
from .alternative_geometry import AlternativeTarget
from . import feature_backend as fb
from .orbits import GaussianOrbits
from ..sampler.canonical_fourier import canonical_fourier


class FeatureTarget(FactorTarget):
    def __init__(self,*args,platform='gpu',representation='auto',**kwargs):
        super().__init__(*args,**kwargs)
        if representation not in ('auto','feature','dense'):
            raise ValueError('Unknown Gaussian representation')
        self.device=fb.device_for(platform)
        self.representation=representation
        self.domega=self.put(self.omega);self.dweights=self.put(self.weights)
        self.canonical_features,self.canonical_value,self.canonical_gradient = canonical_fourier(
            self.omega,self.weights,self.device)
        self.feature_key=None;self.feature_cache=None
        self.timings=dict(geometry_seconds=0.,gaussian_seconds=0.,adjoint_seconds=0.)

    def put(self,x):return jax.device_put(x,self.device)

    def set_context(self,*args):
        super().set_context(*args)
        self.du,self.dct=self.put(self.u),self.put(self.ct)

    def feature_geometry(self,q):
        key=np.asarray(q[1:] if self.model=='flat' else q[2:])
        if self.feature_key is not None and np.array_equal(key,self.feature_key):
            return self.feature_cache
        began=time.perf_counter()
        if self.model=='flat':z=2*self.pde.s/np.exp(q[1]);aux=None
        else:
            a,c,d=WIDTHS*np.tanh(q[2:5])
            A=np.array([[np.exp(a),0.],[c,np.exp(d)]])
            H,taux=self.pde.tensors(q[5:],True)
            W,lu,_=self.pde.solveH(H);w=self.pde.P@W
            z=w@A.T*SCALE;aux=(W,w,A,lu,taux)
        phi=self.canonical_features(self.put(z))
        # No full N x N correlation is cached or transferred here.
        self.feature_key=key.copy();self.feature_cache=(z,phi,aux)
        self.timings['geometry_seconds']+=time.perf_counter()-began
        return self.feature_cache

    def geometry(self,q):
        """Explicit dense reference only; scalable runner never calls this."""
        z,phi,aux=self.feature_geometry(q)
        return z,np.asarray(phi),np.asarray(phi@phi.T),aux

    def kernel_subset(self,q,cells):
        z,phi,aux=self.feature_geometry(q)
        part=phi[self.put(np.asarray(cells))]
        return z,np.asarray(part@part.T),aux

    def value_gradient(self,q,*,nugget=None,gradient=True):
        started=time.perf_counter();self.calls+=1;q=np.asarray(q,float)
        n=self.nugget if nugget is None else float(nugget)
        z,phi,aux=self.feature_geometry(q)
        kind=self.representation
        if kind=='auto':kind='dense' if phi.shape[0]<phi.shape[1] else 'feature'
        began=time.perf_counter()
        prior,gp,gn=self.prior(q,n)
        args=(phi,self.put(q[0]),self.put(n),self.du,self.dct)
        if not gradient:
            val=(fb.dense_value(*args) if kind=='dense' else
                 self.canonical_value(self.put(z),*args[1:]))
            value=float(val)+prior
            if not np.isfinite(value):raise FloatingPointError('Nonfinite Gaussian value')
            self.timings['gaussian_seconds']+=time.perf_counter()-began
            self.seconds+=time.perf_counter()-started
            return value
        if kind=='dense':
            val,gphi,gs,gnl=fb.dense_gradient(*args)
            gz=np.asarray(fb.coordinate_gradient(phi,gphi,self.domega))
        else:
            val,gz,gs,gnl=self.canonical_gradient(self.put(z),*args[1:])
            gz=np.asarray(gz)
        value=float(val)+prior;gp[0]+=float(gs);gn+=float(gnl)
        self.timings['gaussian_seconds']+=time.perf_counter()-began;began=time.perf_counter()
        if self.model=='flat':gp[1]-=np.sum(gz*z)
        else:
            W,w,A,lu,taux=aux
            gaff=SCALE*np.array([np.sum(gz[:,0]*w[:,0])*A[0,0],np.sum(gz[:,1]*w[:,0]),np.sum(gz[:,1]*w[:,1])*A[1,1]])
            gp[2:5]+=gaff*WIDTHS*(1-np.tanh(q[2:5])**2)
            gp[5:]+=self.pde.pullback(W,lu,self.pde.P.T@(gz@A)*SCALE,taux)
        self.timings['adjoint_seconds']+=time.perf_counter()-began
        if not np.isfinite(value) or not np.isfinite(gp).all() or not np.isfinite(gn):
            raise FloatingPointError('Nonfinite harmonic value/gradient; no fallback')
        self.last_nugget_gradient=float(gn);self.seconds+=time.perf_counter()-started
        return value,gp

    def draw_paint(self,rng,q,n):
        _,phi,_=self.feature_geometry(q)
        result=np.asarray(fb.single_paint(phi,self.put(q[0]),self.put(n),self.du,self.dct,
            self.put(rng.standard_normal(phi.shape[1])),self.put(rng.standard_normal(phi.shape[0]))))
        if not np.isfinite(result).all():raise FloatingPointError('Nonfinite single paint draw')
        return result


class AlternativeFeatureTarget(FeatureTarget):
    c0=AlternativeTarget.c0
    prior=AlternativeTarget.prior
    parts=AlternativeTarget.parts


class FeatureOrbits(GaussianOrbits):
    """Same orbit distributions, same RNG calls; implicit precision solves."""
    def __init__(self,targets,q,logn,alpha,phi,tau,sharing):
        self.phi,self.tau=np.asarray(phi),np.asarray(tau)
        self.k=len(targets);self.n=int(targets[0].feature_geometry(q[0])[1].shape[0])
        self.sharing=np.broadcast_to(sharing,(self.k,)).copy()
        if self.phi.shape[1]!=self.k or self.tau.shape!=(self.k,) or np.any(self.phi<=0) or np.any(self.tau<=0):
            raise ValueError('Invalid orbit loading precisions')
        self.operators=[]
        for t,x,n,a in zip(targets,q,logn,alpha):
            _,F,_=t.feature_geometry(x);s0=x[0]-2*np.log(a);n0=n-2*np.log(a)
            s0,n0=t.put(s0),t.put(n0);L=fb.covariance_factor(F,s0,n0)
            self.operators.append((t,F,s0,n0,L))

    def paint_inner(self,x,y,k):
        t,F,s,n,L=self.operators[k]
        value=float(t.put(x)@fb.covariance_solve(F,s,n,L,t.put(y)))
        if not np.isfinite(value):raise FloatingPointError('Nonfinite orbit paint quadratic')
        return value
