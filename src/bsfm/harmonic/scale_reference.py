"""Continuous frozen-orbit scale references with local shrinkage integrated out.

Numerical quadrature is for diagnostics only, never a production Gibbs kernel.
Inputs contain no simulation truth, gene observations or recovery objective.
"""
import itertools,time
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp,gammaln,expit,gammainc,gammaincc
from scipy.optimize import brentq
from scipy.integrate import cumulative_trapezoid
from scipy.stats import invgamma

PROBS=np.array([.025,.25,.5,.75,.975])


def trapezoid_weights(x):
    w=np.empty(len(x));w[0]=(x[1]-x[0])/2;w[-1]=(x[-1]-x[-2])/2
    w[1:-1]=(x[2:]-x[:-2])/2
    return w


def logg(v,a,b):
    return a*v-b*np.exp(v)+a*np.log(b)-gammaln(a)


def node(u,T,q,D,C,N,a_phi,b_phi):
    """Array indexed T then u; all loading coordinates and cells enter."""
    m=C*len(q);v=T[:,None]+2*u[None,:]
    out=(m-N)*u[None,:]-.5*D*np.exp(-2*u[None,:])+(m/2)*T[:,None]
    for x in q:
        if x>0:out=out-(a_phi+C/2)*np.logaddexp(np.log(b_phi),np.log(x/2)+v)
        else:out=out-(a_phi+C/2)*np.log(b_phi)
    return out


def u_envelope(D,G,C,N,a_phi,p=1e-13):
    low=(N-C*G)/2;high=low+(a_phi+C/2)*G
    if low<=1:raise ValueError('The requested uniform finite-mean tail bound needs N>GC+2')
    tlo=invgamma.ppf(p,high,scale=D/2);thi=invgamma.isf(p,low,scale=D/2)
    tail_mean=(D/2)/(low-1)*gammainc(low-1,(D/2)/thi)+p*tlo
    return .5*np.log([tlo,thi]),dict(lower_shape=high,upper_shape=low,
        omitted_mass_upper=2*p,omitted_first_moment_upper=float(tail_mean),
        mean_lower=D/(2*(high-1)),mean_upper=D/(2*(low-1)))


def moments_grid(x,p,weights):
    cdf=cumulative_trapezoid(p,x,initial=0);cdf/=cdf[-1]
    quantiles=np.exp(np.interp(PROBS,cdf,x))
    return dict(mean=float(np.sum(weights*p*np.exp(x))),median=float(quantiles[2]),
        interval50=quantiles[[1,3]],interval95=quantiles[[0,4]],quantiles=quantiles)


def messages(E,T,shapes,rates):
    """No truncated-kernel row normalization and no periodic convolution."""
    K,M=E.shape;w=trapezoid_weights(T);lw=np.log(w)
    A=np.empty_like(E);Z=np.empty_like(E)
    A[0]=logg(T,shapes[0],rates[0])+E[0]
    for k in range(1,K):
        transition=logg(T[None,:]-T[:,None],shapes[k],rates[k])
        A[k]=E[k]+logsumexp(A[k-1,:,None]+lw[:,None]+transition,axis=0)
    Z[-1]=0
    for k in range(K-2,-1,-1):
        transition=logg(T[None,:]-T[:,None],shapes[k+1],rates[k+1])
        Z[k]=logsumexp(transition+E[k+1,None,:]+Z[k+1,None,:]+lw[None,:],axis=1)
    lognorm=float(logsumexp(A[-1]+lw));lp=A+Z-lognorm
    errors=logsumexp(lp+lw,axis=1)
    return lp,lognorm,errors


def mgp_reference(q,D,C,N,a_phi,b_phi,shapes,rates,bounds=(-10,14),step=.02,nu=401):
    started=time.perf_counter();G,K=q.shape
    T=np.linspace(bounds[0],bounds[1],int(round((bounds[1]-bounds[0])/step))+1)
    wt=trapezoid_weights(T);U=[];WU=[];L=[];E=[];tails=[]
    for k in range(K):
        boundsu,tail=u_envelope(D[k],G,C,N,a_phi)
        u=np.linspace(*boundsu,nu);wu=trapezoid_weights(u)
        v=node(u,T,q[:,k],D[k],C,N,a_phi,b_phi)
        E.append(logsumexp(v+np.log(wu)[None,:],axis=1))
        U.append(u);WU.append(wu);L.append(v);tails.append(tail)
    E=np.array(E);lp,ln,err=messages(E,T,shapes,rates);stats=[];pdf=[]
    for k in range(K):
        pt=np.exp(lp[k]);pu=np.exp(logsumexp(lp[k,:,None]+np.log(wt)[:,None]+L[k]-E[k,:,None],axis=0))
        np.testing.assert_allclose(pu@WU[k],1,rtol=2e-10)
        st=moments_grid(2*U[k],pu/2,2*WU[k]);ts=moments_grid(T,pt,wt)
        # Near-boundary mass is descriptive; expanded-domain comparisons are required.
        stats.append(dict(scale=st,tau=ts,uniform_tail_bound=tails[k],T_edge_mass=float((pt*wt)[[0,1,-2,-1]].sum())))
        pdf.append(dict(scale=np.exp(2*U[k]),scale_density=pu/(2*np.exp(2*U[k])),tau=np.exp(T),tau_density=pt/np.exp(T)))
    return dict(factors=stats,log_normalizer=ln,normalization_log_errors=err,seconds=time.perf_counter()-started,
        grid=dict(T_bounds=bounds,T_points=len(T),T_step=float(T[1]-T[0]),u_points=nu),densities=pdf)


def independent_factor(q,D,C,N,a_phi,b_phi,a,b,order=256):
    started=time.perf_counter();G=len(q);m=C*G;A=m/2+a;P=N/2+a;c=a_phi+C/2
    logq=np.array([np.log(x/2) if x>0 else -np.inf for x in q])
    def ell(v):
        v=np.asarray(v);val=A*v-P*np.logaddexp(np.log(D/2),np.log(b)+v)
        for lq in logq:val-=c*np.logaddexp(np.log(b_phi),lq+v)
        return val
    def deriv(v):return A-c*np.sum(expit(logq+v-np.log(b_phi)))-P*expit(np.log(b)+v-np.log(D/2))
    mode=brentq(deriv,-100,100);peak=float(ell(mode));lo=mode-1;hi=mode+1
    while float(ell(lo))>peak-55:lo-=1
    while float(ell(hi))>peak-55:hi+=1
    x,w=leggauss(order);V=lo+(x+1)*(hi-lo)/2;w=w*(hi-lo)/2
    lv=ell(V);ln=logsumexp(lv+np.log(w));prob=np.exp(lv+np.log(w)-ln)
    R=D/2+b*np.exp(V);tau_rate=R*np.exp(-V)
    def quantiles(cdf):
        ans=[]
        for pr in PROBS:ans.append(np.exp(brentq(lambda t:float(np.sum(prob*cdf(np.exp(t))))-pr,-50,50,xtol=1e-12)))
        return np.array(ans)
    sq=quantiles(lambda t:gammaincc(P,R/t));tq=quantiles(lambda t:gammainc(P,tau_rate*t))
    def summar(mean,quant):return dict(mean=float(mean),median=float(quant[2]),interval50=quant[[1,3]],interval95=quant[[0,4]],quantiles=quant)
    scale=summar(np.sum(prob*R/(P-1)),sq);tau=summar(np.sum(prob*P/tau_rate),tq)
    lohi,tail=u_envelope(D,G,C,N,a_phi)
    sx=np.exp(np.linspace(* (2*lohi),401));tx=np.exp(np.linspace(np.log(tq[0])-1,np.log(tq[-1])+1,401))
    sd=np.exp(P*np.log(R)[None,:]-gammaln(P)-(P+1)*np.log(sx[:,None])-R[None,:]/sx[:,None])@prob
    td=np.exp(P*np.log(tau_rate)[None,:]-gammaln(P)+(P-1)*np.log(tx[:,None])-tau_rate[None,:]*tx[:,None])@prob
    omitted=(np.exp(ell(lo)-ln)/deriv(lo)+np.exp(ell(hi)-ln)/(-deriv(hi)))
    # Restore all constants shared with the direct (u,T) integral.
    lognorm=float(ln+gammaln(P)-np.log(2)+a*np.log(b)-gammaln(a))
    return dict(scale=scale,tau=tau,uniform_tail_bound=tail,log_normalizer=lognorm,
        V_mode=mode,V_bounds=[lo,hi],V_tail_mass_bound=float(omitted),order=order,seconds=time.perf_counter()-started,
        density=dict(scale=sx,scale_density=sd,tau=tx,tau_density=td))


def independent_reference(q,D,C,N,a_phi,b_phi,a,b,order=256):
    r=[independent_factor(q[:,k],D[k],C,N,a_phi,b_phi,a,b,order) for k in range(q.shape[1])]
    return dict(factors=[{k:v for k,v in x.items() if k!='density'} for x in r],densities=[x['density'] for x in r],
        log_normalizer=sum(x['log_normalizer'] for x in r),seconds=sum(x['seconds'] for x in r),grid=dict(order=order))


def validate():
    started=time.perf_counter();rng=np.random.default_rng(751)
    # Exact enumeration of a tiny nonuniform quadrature-weighted chain.
    T=np.linspace(-2,2,7);w=trapezoid_weights(T);E=rng.normal(0,.2,(3,7));a=np.array([2.1,1.5,1.5]);b=np.ones(3)
    lp,ln,_=messages(E,T,a,b);brute=np.zeros_like(E);total=0
    for i in itertools.product(range(7),repeat=3):
        t=T[list(i)];v=np.diff(np.r_[0,t]);mass=np.exp(sum(logg(v,a,b))+sum(E[k,j] for k,j in enumerate(i)))*np.prod(w[list(i)])
        total+=mass
        for k,j in enumerate(i):brute[k,j]+=mass
    brute/=total;message_err=float(np.max(abs(brute-np.exp(lp)*w)))
    assert message_err<1e-12 and abs(np.log(total)-ln)<1e-12
    # Independently integrate the original two-dimensional node plus Gamma prior.
    q=np.array([.3,1.4,.08,2.7]);D=43.;C=2;N=40;ap=bp=1.5;an=2.1;bn=3.75
    ref=independent_factor(q,D,C,N,ap,bp,an,bn,256)
    ur,_=u_envelope(D,len(q),C,N,ap);u=np.linspace(*ur,1601);T=np.linspace(-14,18,3201)
    wu=trapezoid_weights(u);wt=trapezoid_weights(T);L=node(u,T,q,D,C,N,ap,bp)+logg(T,an,bn)[:,None]
    z=logsumexp(L+np.log(wu)[None,:]+np.log(wt)[:,None])
    mean=np.exp(logsumexp(L+2*u[None,:]+np.log(wu)[None,:]+np.log(wt)[:,None])-z)
    norm_error=abs(z-ref['log_normalizer']);mean_error=abs(mean/ref['scale']['mean']-1)
    assert norm_error<1e-7 and mean_error<1e-7,(norm_error,mean_error)
    # Matching Gamma density measures, including the positive-coordinate Jacobian.
    tau=np.exp(rng.normal(size=(20,4)));T=np.log(tau);V=np.diff(np.c_[np.zeros(20),T],axis=1)
    a=np.array([2.1,1.5,1.5,1.5]);b=np.ones(4)
    logform=np.sum(logg(T,an,bn)-logg(V,a,b),axis=1)
    posform=np.sum(logg(T,an,bn)-T-logg(V,a,b)+V,axis=1)+T[:,:-1].sum(1)
    weight_error=float(np.max(abs(logform-posform)));assert weight_error<1e-12
    return dict(status='passed',message_marginal_max_error=message_err,new_reduction_log_normalizer_error=norm_error,
        new_reduction_mean_relative_error=mean_error,prior_ratio_measure_error=weight_error,seconds=time.perf_counter()-started,
        scope='New conditional integrations only; no rerun of certified orbit mechanics; no truth input')
