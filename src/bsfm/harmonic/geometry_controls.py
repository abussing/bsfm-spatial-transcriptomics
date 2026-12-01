"""Incoming loading density and signed fixed-nugget scores for orbit references.

Read-only deterministic diagnostics. No transition, fitted prior, or truth input.
"""
import numpy as np
from scipy.special import logsumexp,expit
from scipy.integrate import cumulative_trapezoid
from .scale_reference import node,logg,trapezoid_weights,PROBS
from .scale_zeta_reference import gp_logit,logit_prior


def incoming(E,T,shapes,rates,k):
    """Log incoming message excluding the selected column's own emission."""
    lw=np.log(trapezoid_weights(T));K=len(E)
    left=logg(T,shapes[0],rates[0])
    for j in range(1,k+1):
        tr=logg(T[None,:]-T[:,None],shapes[j],rates[j])
        left=logsumexp(left[:,None]+E[j-1,:,None]+lw[:,None]+tr,axis=0)
    right=np.zeros(len(T))
    for j in range(K-2,k-1,-1):
        tr=logg(T[None,:]-T[:,None],shapes[j+1],rates[j+1])
        right=logsumexp(tr+E[j+1,None,:]+right[None,:]+lw[None,:],axis=1)
    ans=left+right
    return ans-ans.max()  # Common harmless constant, never a row normalization.


def loading(u,T,logC,q,C,prior):
    """log W and d log W /du, with each u's OWN conditional tau weights."""
    u=np.atleast_1d(u);m=C*len(q);p=prior['a_phi']+C/2;b=prior['b_phi']
    lw=np.log(trapezoid_weights(T));W=[];derivative=[];expected=[]
    for chunk in np.array_split(u,max(1,int(np.ceil(len(u)/96)))):
        A=node(chunk,T,q,0.,C,0,prior['a_phi'],b)
        ell=A+logC[:,None]+lw[:,None];norm=logsumexp(ell,axis=0)
        sums=np.zeros_like(A)
        for value in q:
            if value>0:sums+=expit(np.log(value/(2*b))+T[:,None]+2*chunk[None,:])
        avg=np.sum(np.exp(ell-norm)*sums,axis=0)
        W.extend(norm);derivative.extend(m-2*p*avg);expected.extend(avg)
    return np.array(W),np.array(derivative),np.array(expected)


def signed(u,x,derivative,spectrum,prior):
    """Scores in d(log nu) d(log gamma/nu); rows u, columns x."""
    r,c2=spectrum;z=expit(x);den=expit(-x)[:,None]+z[:,None]*r
    w=z[:,None]*r/den
    gp=.5*(np.exp(-2*u[:,None])*np.sum(w*c2/den,axis=1)[None,:]-w.sum(1)[None,:])
    sl=.5*derivative[:,None]*z[None,:]
    sp=(-x/prior['sd']**2 if prior['kind']=='normal' else prior['a']-(prior['a']+prior['b'])*z)
    sp=np.broadcast_to(sp,gp.shape)
    return dict(loading=sl,gaussian=gp,prior=sp,total=sl+gp+sp)


def log_density(v,x,a2,T,logC,q,C,N,prior,spectrum,zprior):
    u=.5*(v+np.logaddexp(0.,x)-np.log(a2))
    W=loading([u],T,logC,q,C,prior)[0][0]
    D,ld,_=gp_logit([x],*spectrum)
    return float(W-N*u-.5*np.exp(-2*u)*D[0]-.5*ld[0]+logit_prior(np.array([x]),zprior)[0])


def decompose(result,q,spectrum,C,N,prior,zprior,norm2,k):
    d=result['densities'][k];u,x,T=d['u'],d['v'],d['T'];pu=d['pu'];joint=d['joint_density_du_dv']
    E=result['decomposition_inputs']['emissions'];logC=incoming(E,T,prior['shapes'],prior['rates'],k)
    W,derivative,avg=loading(u,T,logC,q,C,prior)
    logM=-N*u+result['decomposition_inputs']['log_h0'];wu=trapezoid_weights(u);wx=trapezoid_weights(x)
    lp=W+logM;reconstructed=np.exp(lp-logsumexp(lp+np.log(wu)))
    error=float(np.max(abs(reconstructed-pu)));np.testing.assert_allclose(reconstructed,pu,atol=2e-10,rtol=2e-9)
    # Full-domain weighted moments. Quantiles use a display subset with an explicit
    # omitted probability bound; this NEVER changes integration of the target.
    cu=cumulative_trapezoid(pu,u,initial=0);cx=cumulative_trapezoid(d['pv'],x,initial=0)
    ui=np.flatnonzero((cu>1e-11)&(cu<1-1e-11));xi=np.flatnonzero((cx>1e-11)&(cx<1-1e-11))
    ui=np.arange(max(0,ui[0]-1),min(len(u),ui[-1]+2));xi=np.arange(max(0,xi[0]-1),min(len(x),xi[-1]+2))
    bulk=joint[np.ix_(ui,xi)]*wu[ui,None]*wx[None,xi];omitted=float(1-bulk.sum())
    assert omitted<1e-8
    totals={name:dict(mean=0.,second=0.,probability_positive=0.) for name in ['loading','gaussian','prior','total']}
    for start in range(0,len(u),64):
        sl=slice(start,start+64);mass=joint[sl]*wu[sl,None]*wx
        scores=signed(u[sl],x,derivative[sl],spectrum,zprior)
        for name,s in scores.items():
            totals[name]['mean']+=float(np.sum(mass*s));totals[name]['second']+=float(np.sum(mass*s*s))
            totals[name]['probability_positive']+=float(np.sum(mass*(s>0)))
    bulk_scores=signed(u[ui],x[xi],derivative[ui],spectrum,zprior)
    for name,s in bulk_scores.items():
        ix=np.argsort(s.ravel());w=bulk.ravel()[ix];cdf=np.cumsum(w);cdf/=cdf[-1]
        totals[name]['quantiles']=np.interp(PROBS,cdf,s.ravel()[ix]);totals[name]['sd']=np.sqrt(max(0,totals[name].pop('second')-totals[name]['mean']**2))
    # Independent finite differences evaluate log W afresh, not an interpolant.
    check=[]
    for prob in [.1,.5,.9]:
        uu=float(np.interp(prob,cu,u));xx=float(np.interp(prob,cx,x));vv=np.log(norm2)+2*uu-np.logaddexp(0.,xx)
        h=2e-5;ww,dd,_=loading([uu],T,logC,q,C,prior)
        wfd=(loading([uu+h],T,logC,q,C,prior)[0][0]-loading([uu-h],T,logC,q,C,prior)[0][0])/(2*h)
        analytic=float(signed(np.array([uu]),np.array([xx]),dd,spectrum,zprior)['total'][0,0])
        fd=(log_density(vv,xx+h,norm2,T,logC,q,C,N,prior,spectrum,zprior)-log_density(vv,xx-h,norm2,T,logC,q,C,N,prior,spectrum,zprior))/(2*h)
        check.append(dict(u=uu,x=xx,log_nugget=vv,loading_analytic=float(dd[0]),loading_fd=wfd,total_analytic=analytic,total_fd=fd,
                          loading_error=abs(wfd-dd[0]),total_error=abs(fd-analytic)))
    assert max(max(c['loading_error'],c['total_error']) for c in check)<2e-5
    # Curves on the SAME fixed-nugget powers, chosen later from baseline summaries.
    arrays=dict(u=u,x=x,T=T,pu=pu,px=d['pv'],logC=logC,logW=W,radial=C*len(q)*u,logJ=W-C*len(q)*u,
                logM=logM,loading_derivative=derivative,expected_loading_ratio=avg,
                display_u=u[ui],display_x=x[xi],display_joint=joint[np.ix_(ui,xi)],**{'score_'+key:value for key,value in bulk_scores.items()})
    return arrays,dict(marginal_reconstruction_max_error=error,finite_differences=check,score_distributions=totals,
                       score_quantiles_omitted_probability=omitted,measure='Scores: d(log nugget power) d(log spatial/nugget). Joint plot: du dlogit(zeta).',
                       loading_sign_threshold=C*len(q)/(2*(prior['a_phi']+C/2)))


def fixed_nugget_curves(nuggets,x,a2,T,logC,q,C,N,prior,spectrum,zprior):
    curves=[]
    for nu in nuggets:
        u=.5*(np.log(nu)+np.logaddexp(0.,x)-np.log(a2))
        W,du,_=loading(u,T,logC,q,C,prior);r,c2=spectrum;z=expit(x)
        den=expit(-x)[:,None]+z[:,None]*r;w=z[:,None]*r/den
        gp=.5*(np.exp(-2*u)*np.sum(w*c2/den,axis=1)-w.sum(1))
        load=.5*z*du;pp=-x/zprior['sd']**2 if zprior['kind']=='normal' else zprior['a']-(zprior['a']+zprior['b'])*z
        curves.append(dict(nugget=nu,x=x,u=u,loading=load,gaussian=gp,prior=pp,total=load+gp+pp))
    return curves
