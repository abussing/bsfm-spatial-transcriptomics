"""Deterministic physical-scale/zeta orbit reference; no sampler or truth input.

Local loading precisions are integrated analytically. Each fixed correlation
matrix is represented by its feature SVD, then zeta is integrated on a logit
grid. The existing cumulative-global-prior recursion integrates all factors.
"""
import time
import numpy as np
from scipy.integrate import cumulative_trapezoid, quad
from scipy.optimize import brentq
from scipy.special import expit, logsumexp, betaln
from .scale_reference import node, messages, trapezoid_weights, PROBS, logg


def grid(bounds, step):
    return np.linspace(*bounds, int(round((bounds[1]-bounds[0])/step))+1)


def gp_logit(v, eigenvalues, coefficients_squared, a=2., b=2.):
    """D, log determinant and normalized Beta prior INCLUDING dz/dv.

    Compute 1-zeta by expit(-v), never subtraction. No clipping or jitter.
    SVD eigenvalues are nonnegative by construction, not repaired eigenvalues.
    """
    v=np.atleast_1d(v)
    den=expit(-v)[:,None]+expit(v)[:,None]*eigenvalues[None,:]
    if np.any(den<=0): raise FloatingPointError('Covariance outside supported positive domain')
    D=np.sum(coefficients_squared[None,:]/den,axis=1)
    ld=np.log(den).sum(axis=1)
    prior=-a*np.logaddexp(0.,-v)-b*np.logaddexp(0.,v)-betaln(a,b)
    return D,ld,prior


def summary(mean, quantiles):
    q=np.asarray(quantiles)
    return dict(mean=float(mean),median=float(q[2]),interval50=q[[1,3]],interval95=q[[0,4]],quantiles=q)


def cdf_grid(x,p):
    c=cumulative_trapezoid(p,x,initial=0)
    return c/c[-1]


def row_interp(x, xp, rows):
    """One value per row, with linear interpolation on an evenly spaced grid."""
    f=(np.asarray(x)-xp[0])/(xp[1]-xp[0]);i=np.floor(f).astype(int)
    j=np.clip(i,0,len(xp)-2);a=np.clip(f-j,0,1)
    return rows[np.arange(len(rows)),j]*(1-a)+rows[np.arange(len(rows)),j+1]*a


def power_quantiles(u,v,pu,conditional,kind,a2):
    """Continuous conditional CDF integration, not a sorted grid-atom quantile."""
    wu=trapezoid_weights(u);mass=pu*wu
    # For nugget, use the reversed logit axis so CDF is direct, not 1-CDF.
    x=v if kind=='spatial' else -v[::-1]
    pv=conditional if kind=='spatial' else conditional[:,::-1]
    c=cumulative_trapezoid(pv,x,axis=1,initial=0);c/=c[:,-1,None]
    logmax=np.log(a2)+2*u
    def cdf(lvalue):
        ratio=np.exp(np.minimum(lvalue-logmax,0))
        threshold=np.zeros_like(ratio)
        inside=ratio<1
        threshold[inside]=np.log(ratio[inside])-np.log1p(-ratio[inside])
        threshold[~inside]=x[-1]+1
        return float(mass@row_interp(threshold,x,c))
    lo=float(logmax[0]-max(abs(x[0]),abs(x[-1]))-5);hi=float(logmax[-1]+1)
    return np.exp([brentq(lambda y:cdf(y)-p,lo,hi,xtol=2e-11) for p in PROBS])


def logit_prior(v, specification):
    """Prior density in logit measure; normal needs no additional Jacobian."""
    if specification['kind']=='normal':
        sd=specification['sd']
        return -.5*(v/sd)**2-np.log(sd)-.5*np.log(2*np.pi)
    a,b=specification['a'],specification['b']
    return -a*np.logaddexp(0.,-v)-b*np.logaddexp(0.,v)-betaln(a,b)


def reference(q, spectra, C, N, prior, numeric, norms_squared,
              *, logit_priors=None, diagnostic_factor=None, spectral_cache=None):
    started=time.perf_counter();G,K=q.shape
    u=grid(numeric['u_bounds'],numeric['du']);v=grid(numeric['v_bounds'],numeric['dv'])
    T=grid(numeric['T_bounds'],numeric['dT'])
    wu,wv,wt=map(trapezoid_weights,(u,v,T));lu,lv,lt=map(np.log,(wu,wv,wt))
    z=expit(v);onez=expit(-v);logz=-np.logaddexp(0.,-v);logonez=-np.logaddexp(0.,v)
    t=np.exp(2*u);L=[];H=[];E=[];hinfo=[];hzeros=[]
    for k in range(K):
        # A cache contains only exact D/logdet arrays, never posterior weights.
        import hashlib
        key=hashlib.sha256(v.tobytes()+spectra[k][0].tobytes()+spectra[k][1].tobytes()).hexdigest()
        if spectral_cache is not None and key in spectral_cache:
            D,ld=spectral_cache[key]
        else:
            D,ld,_=gp_logit(v,*spectra[k],prior['zeta_a'],prior['zeta_b'])
            if spectral_cache is not None:spectral_cache[key]=(D,ld)
        lp=logit_prior(v,logit_priors[k] if logit_priors else
                       dict(kind='beta',a=prior['zeta_a'],b=prior['zeta_b']))
        h=-.5*np.exp(-2*u[:,None])*D[None,:]-.5*ld[None,:]+lp[None,:]
        # Normalize each row BEFORE forming ratios. Far-tail log densities can
        # be millions in magnitude, so subtracting two raw log integrals loses
        # the small moment ratio even though those rows have negligible mass.
        shift=h.max(axis=1);h=h-shift[:,None]
        hnorm=logsumexp(h+lv,axis=1);h0=shift+hnorm
        ls=logsumexp(h+lv+logz,axis=1)-hnorm
        lnug=logsumexp(h+lv+logonez,axis=1)-hnorm
        np.testing.assert_allclose(np.exp(ls)+np.exp(lnug),1,rtol=1e-11)
        A=node(u,T,q[:,k],0.,C,N,prior['a_phi'],prior['b_phi'])
        ell=A+h0[None,:];em=logsumexp(ell+lu,axis=1)
        L.append(ell);H.append(h);E.append(em);hinfo.append((hnorm,ls,lnug));hzeros.append(h0)
    E=np.array(E)
    lpT,ln,normerrors=messages(E,T,prior['shapes'],prior['rates'])
    stats=[];densities=[]
    for k in range(K):
        pu=np.exp(logsumexp(lpT[k,:,None]+lt[:,None]+L[k]-E[k,:,None],axis=0))
        hnorm,ls,lnug=hinfo[k];cv=np.exp(H[k]-hnorm[:,None]);joint=pu[:,None]*cv
        pv=wu@joint;pt=np.exp(lpT[k])
        for val in [pu@wu,pv@wv,pt@wt]:np.testing.assert_allclose(val,1,rtol=2e-10)
        zs=np.exp(ls);ns=np.exp(lnug)
        mu_s=float(wu@(pu*t*zs));mu_n=float(wu@(pu*t*ns));Et=float(wu@(pu*t));Ez=float(wv@(pv*z))
        np.testing.assert_allclose(mu_s+mu_n,Et,rtol=1e-11)
        c_u=cdf_grid(u,pu);c_v=cdf_grid(v,pv);c_T=cdf_grid(T,pt)
        tq=np.exp(2*np.interp(PROBS,c_u,u));zq=expit(np.interp(PROBS,c_v,v))
        tauq=np.exp(np.interp(PROBS,c_T,T));a2=norms_squared[k]
        gammaq=power_quantiles(u,v,pu,cv,'spatial',a2);nuq=power_quantiles(u,v,pu,cv,'nugget',a2)
        # Tail contributions use a full unit strip, not just endpoint ordinates.
        strips={}
        for axis,x,p,w in [('u',u,pu,wu),('v',v,pv,wv),('T',T,pt,wt)]:
            strips[axis]=[float(np.sum((p*w)[x<x[0]+1])),float(np.sum((p*w)[x>x[-1]-1]))]
        upper_u=u>u[-1]-1;lower_u=u<u[0]+1;upper_v=v>v[-1]-1;lower_v=v<v[0]+1
        sprob=joint*wu[:,None]*wv[None,:]*t[:,None]*z[None,:]
        nprob=joint*wu[:,None]*wv[None,:]*t[:,None]*onez[None,:]
        moment_edges={name:dict(u=[float(x[lower_u].sum()/den),float(x[upper_u].sum()/den)],
                                  v=[float(x[:,lower_v].sum()/den),float(x[:,upper_v].sum()/den)])
                      for name,x,den in [('spatial',sprob,mu_s),('nugget',nprob,mu_n)]}
        Et2=float(wu@(pu*t*t));Ez2=float(wv@(pv*z*z))
        corr=(mu_s-Et*Ez)/np.sqrt(max(0,Et2-Et*Et)*max(0,Ez2-Ez*Ez))
        stats.append(dict(scale=summary(Et,tq),zeta=summary(Ez,zq),
            nugget_power=summary(a2*mu_n,nuq),spatial_power=summary(a2*mu_s,gammaq),
            tau=summary(wt@(pt*np.exp(T)),tauq),mu_spatial=mu_s,mu_nugget=mu_n,
            scale_zeta_correlation=float(corr),product_of_means_spatial=Et*Ez,
            edge_probability=strips,edge_fraction_of_moment=moment_edges))
        densities.append(dict(u=u,v=v,T=T,pu=pu,pv=pv,pT=pt,joint_density_du_dv=joint))
    out=dict(factors=stats,log_normalizer=ln,normalization_log_errors=normerrors,
             grid=numeric,seconds=time.perf_counter()-started,densities=densities)
    if diagnostic_factor is not None:
        out['decomposition_inputs']=dict(emissions=E,log_h0=hzeros[diagnostic_factor])
    return out


def validate_new():
    """New integration checks only. Existing MGP recursion has its own receipt."""
    from scipy.linalg import cho_factor,cho_solve
    rng=np.random.default_rng(82301);P=rng.normal(size=(8,5));P/=np.linalg.norm(P,axis=1)[:,None]
    # Full left SVD retains null-space paint components in this small check.
    U,s,_=np.linalg.svd(P,full_matrices=True);r=np.r_[s*s,np.zeros(8-len(s))]
    F=rng.normal(size=8);c2=(U.T@F)**2;R=P@P.T
    errors=[]
    for z in [.02,.5,.97,.9999]:
        D,ld,_=gp_logit([np.log(z)-np.log1p(-z)],r,c2)
        O=(1-z)*np.eye(8)+z*R;cf=cho_factor(O,lower=True)
        errors.append([abs(D[0]/(F@cho_solve(cf,F))-1),abs(ld[0]-2*np.log(np.diag(cf[0])).sum())])
    assert np.max(errors)<1e-8
    # Direct z-coordinate integration versus transformed logit quadrature.
    integrals=[]
    for u in [-.2,.3]:
        v=grid([-24,24],.005);D,ld,lp=gp_logit(v,r,c2)
        h=-.5*np.exp(-2*u)*D-.5*ld+lp;shift=float(h.max());wv=trapezoid_weights(v)
        vals=[]
        for power in [0,1,2]:
            def f(z):
                d=(1-z)+z*r
                base=-.5*np.exp(-2*u)*np.sum(c2/d)-.5*np.log(d).sum()+np.log(6*z*(1-z))-shift
                return np.exp(base)*([1,z,1-z][power])
            direct=quad(f,0,1,epsabs=1e-11,epsrel=1e-11,limit=200)[0]
            via=wv@(np.exp(h-shift)*[np.ones(len(v)),expit(v),expit(-v)][power])
            vals.append(abs(via/direct-1))
        integrals.extend(vals)
    assert max(integrals)<1e-8
    # Frozen z reduces exactly to old scale node, plus its constant GP/prior terms.
    u=np.linspace(-.6,.6,33);T=np.linspace(-2,2,29);q=np.array([.3,1.2]);z=.77
    D,ld,lp=gp_logit([np.log(z/(1-z))],r,c2)
    A=node(u,T,q,0.,2,8,1.5,1.5)
    new=A-.5*np.exp(-2*u)[None,:]*D[0]-.5*ld[0]+lp[0]
    old=node(u,T,q,D[0],2,8,1.5,1.5)-.5*ld[0]+lp[0]
    fixed_error=float(np.max(abs(new-old)));assert fixed_error<1e-12
    # Independent low-dimensional adaptive integration over u and z at fixed T.
    # This checks the composed emission, not just its individual h integrals.
    T0=.2;ub=(-.7,.8);u=grid(ub,.001);v=grid([-24,24],.01)
    D,ld,lp=gp_logit(v,r,c2);H=-.5*np.exp(-2*u[:,None])*D-.5*ld+lp
    A=node(u,np.array([T0]),q,0.,2,8,1.5,1.5)[0]
    logs=A+logsumexp(H+np.log(trapezoid_weights(v)),axis=1);shift=float(logs.max())
    numeric=trapezoid_weights(u)@np.exp(logs-shift)
    def outer(x):
        A0=float(node(np.array([x]),np.array([T0]),q,0.,2,8,1.5,1.5)[0,0])
        def inner(z):
            den=1-z+z*r
            return np.exp(A0-.5*np.exp(-2*x)*np.sum(c2/den)-.5*np.log(den).sum()+np.log(6*z*(1-z))-shift)
        return quad(inner,0,1,epsabs=1e-10,epsrel=1e-10,limit=200)[0]
    direct=quad(outer,*ub,epsabs=1e-9,epsrel=1e-9,limit=100)[0]
    emission_error=abs(numeric/direct-1);assert emission_error<2e-6
    return dict(status='passed',spectral_solve_max_error=float(np.max(errors)),
        zeta_direct_quad_max_relative_error=max(integrals),frozen_zeta_node_max_error=fixed_error,
        direct_2d_emission_relative_error=emission_error,
        scope='New zeta/spectral/emission integration only; prior recursion validation reused unchanged')
