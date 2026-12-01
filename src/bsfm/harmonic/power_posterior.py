"""Bounded importance integration of joint physical powers; diagnostic only.

Original hierarchy or one explicitly supplied nugget-anchored loading prior.
No sampler hooks, recovery-dependent fitting, support clipping or new MCMC.
"""
import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.special import expit,gammaln,logsumexp
from scipy.stats import qmc,norm,chi2
from .scale_reference import logg,trapezoid_weights,messages


class PowerPrior:
    """Positive, scaled forward/backward form of the verified MGP quadrature."""
    def __init__(self,qdir,C,prior,factor,c=.5,step=.12,bounds=(-16.,20.)):
        self.q=np.asarray(qdir);self.C=C;self.G,self.K=self.q.shape;self.m=C*self.G
        self.prior=prior;self.factor=factor;self.c=c;self.step=step;self.bounds=bounds
        self.grids={};self.max_edge=0.;self.expansions=0

    def grid(self,level):
        if level not in self.grids:
            lo,hi=self.bounds;lo-=8*level;hi+=8*level
            T=np.linspace(lo,hi,int(round((hi-lo)/self.step))+1);w=trapezoid_weights(T)
            p=self.prior;first=logg(T,p['shapes'][0],p['rates'][0])
            trans=[np.exp(logg(T[None,:]-T[:,None],a,b)) for a,b in zip(p['shapes'][1:],p['rates'][1:])]
            self.grids[level]=(T,w,first,trans)
        return self.grids[level]

    def evaluate(self,x,alternative=False,gradient=False):
        x=np.asarray(x).reshape(2,self.K);total=np.logaddexp(x[0],x[1]);z=expit(x[0]-x[1]);radial=total.copy()
        if alternative:radial[self.factor]=x[1,self.factor]-np.log(self.c)
        p=self.prior;coef=p['a_phi']+self.C/2;beta=p['zeta_a']*(x[0]-total)+p['zeta_b']*(x[1]-total)-np.log(2.)
        for level in range(5):
            T,w,first,trans=self.grid(level);E=[];d=[]
            for k in range(self.K):
                logA=np.log(self.q[:,k,None]/2)+radial[k]+T[None,:]
                E.append(self.m*T/2-coef*np.logaddexp(np.log(p['b_phi']),logA).sum(axis=0))
                if gradient:d.append(self.m/2-coef*expit(logA-np.log(p['b_phi'])).sum(axis=0))
            E=np.array(E);peaks=E.max(axis=1);emit=np.exp(E-peaks[:,None]);alpha=[]
            firstpeak=first.max();a=np.exp(first-firstpeak)*w*emit[0];scale=a.sum()
            if scale==0 or not np.isfinite(scale):continue
            logZ=firstpeak+peaks[0]+np.log(scale);a/=scale;alpha.append(a.copy())
            for k in range(1,self.K):
                a=(a@trans[k-1])*w*emit[k];scale=a.sum()
                if scale==0 or not np.isfinite(scale):break
                logZ+=peaks[k]+np.log(scale);a/=scale;alpha.append(a.copy())
            if len(alpha)!=self.K:continue
            back=np.ones_like(T);pm=[None]*self.K
            for k in range(self.K-1,-1,-1):
                mass=alpha[k]*back;pm[k]=mass/mass.sum()
                if k:
                    back=trans[k-1]@(w*emit[k]*back);back/=back.max()
            pm=np.array(pm);edge=float(pm[:,:2].sum()+pm[:,-2:].sum())
            if edge>1e-12:continue
            self.max_edge=max(self.max_edge,edge);self.expansions=max(self.expansions,level)
            value=float(logZ+self.m*radial.sum()/2+beta.sum())
            result=dict(value=value,edge=edge,expansion_level=level)
            if gradient:
                slope=(pm*np.array(d)).sum(axis=1);bs=p['zeta_a']-(p['zeta_a']+p['zeta_b'])*z
                gs=z*slope+bs;gn=(1-z)*slope-bs
                if alternative:gs[self.factor]=bs[self.factor];gn[self.factor]=slope[self.factor]-bs[self.factor]
                result['gradient']=np.r_[gs,gn]
            return result
        raise FloatingPointError('MGP quadrature unresolved after adaptive domain expansions; no target truncation accepted')


def slow_prior(x,qdir,C,prior,factor,c=.5,alternative=False,step=.04,bounds=(-16,20)):
    """Independent log-domain message path for checking the fast calculation."""
    G,K=qdir.shape;m=G*C;x=np.asarray(x).reshape(2,K);total=np.logaddexp(x[0],x[1]);radial=total.copy()
    if alternative:radial[factor]=x[1,factor]-np.log(c)
    T=np.linspace(*bounds,int(round((bounds[1]-bounds[0])/step))+1);E=[]
    for k in range(K):
        e=m*T/2
        for q in qdir[:,k]:e=e-(prior['a_phi']+C/2)*np.logaddexp(np.log(prior['b_phi']),np.log(q/2)+radial[k]+T)
        E.append(e)
    lp,ln,_=messages(np.array(E),T,prior['shapes'],prior['rates'])
    return float(ln+np.sum(m*radial/2+prior['zeta_a']*(x[0]-total)+prior['zeta_b']*(x[1]-total)-np.log(2)))


class TMixture:
    def __init__(self,means,covariances,df=8.):
        self.means=np.asarray(means);self.covs=np.asarray(covariances);self.df=df
        self.components,self.dim=self.means.shape
        self.L=np.array([cholesky(v*(df-2)/df,lower=True) for v in self.covs])
        self.constants=np.array([gammaln((df+self.dim)/2)-gammaln(df/2)-self.dim/2*np.log(df*np.pi)-np.log(np.diag(L)).sum() for L in self.L])

    def logpdf(self,X):
        X=np.atleast_2d(X);values=[]
        for mu,L,c in zip(self.means,self.L,self.constants):
            d=solve_triangular(L,(X-mu).T,lower=True)
            values.append(c-(self.df+self.dim)/2*np.log1p(np.sum(d*d,axis=0)/self.df))
        return logsumexp(values,axis=0)-np.log(self.components)

    def draw(self,n,seed):
        assert n%self.components==0;size=n//self.components;assert size&(size-1)==0
        points=[];components=[];indices=[]
        for k,(mu,L) in enumerate(zip(self.means,self.L)):
            U=qmc.Sobol(self.dim+1,scramble=True,seed=seed+104729*k).random_base2(int(np.log2(size)))
            if np.any((U<=0)|(U>=1)):raise FloatingPointError('Sobol inverse-CDF endpoint; do not clip proposal support')
            X=mu+(norm.ppf(U[:,:self.dim])@L.T)/np.sqrt(chi2.ppf(U[:,-1],self.df)/self.df)[:,None]
            points.append(X);components.extend([k]*size);indices.extend(range(size))
        return np.concatenate(points),np.array(components),np.array(indices)

    def record(self):return dict(means=self.means,covariances=self.covs,df=self.df,weights=[1/self.components]*self.components)


def normalized_weights(logw):
    ln=logsumexp(logw);w=np.exp(logw-ln)
    return w,dict(ess=float(1/(w@w)),max_weight=float(w.max()),
                  top_one_percent_weight=float(np.sort(w)[-max(1,int(np.ceil(len(w)*.01))):].sum()),
                  log_normalizer=float(ln-np.log(len(w))))


def weighted_quantile(v,w,probs=(.025,.5,.975)):
    ix=np.argsort(v);v=v[ix];w=w[ix];cdf=np.cumsum(w)-w/2
    return np.interp(probs,cdf,v)


def adapt_proposal(X,ll,priors,logq,laplace_covs,df=8.):
    means=[];covs=[];receipts=[]
    for k in range(2):
        w,diag=normalized_weights(ll+priors[:,k]-logq);mu=w@X;delta=X-mu;cov=(delta*w[:,None]).T@delta
        # Proposal-only regularization, fixed before looking at recovery.
        cov=.9*cov+.1*laplace_covs[k]
        means.append(mu);covs.append(cov);receipts.append(diag)
    return TMixture([means[0],means[1],means[0],means[1]],
                    [covs[0],covs[1],2.25*covs[0],2.25*covs[1]],df),receipts


def summarize(X,logw,context):
    w,diag=normalized_weights(logw);K=context['K'];k=context['k'];powers=np.exp(X);means=w@powers
    values={'S2':powers[:,k],'N2':powers[:,K+k],'zeta2':expit(X[:,k]-X[:,K+k])}
    targets={'S2':context['benchmark'][k],'N2':context['benchmark'][K+k],
             'zeta2':context['benchmark'][k]/(context['benchmark'][k]+context['benchmark'][K+k])}
    results={}
    for name,v in values.items():
        q=weighted_quantile(v,w);results[name]=dict(mean=float(w@v),median=float(q[1]),interval95=q[[0,2]],
            probability_below_generating=float(w@(v<=targets[name])),generating=float(targets[name]))
    cov=np.einsum('k,kij->ij',means[:K],context['SR'])+np.einsum('k,kij->ij',means[K:],context['SI'])+context['noise']
    c2=means[k]*context['SR'][k]+means[K+k]*context['SI'][k]
    def score(C,T):return dict(relative_frobenius=float(np.linalg.norm(C-T)/np.linalg.norm(T)),
                              covariance_cosine=float(np.sum(C*T)/(np.linalg.norm(C)*np.linalg.norm(T))))
    return dict(factor2=results,mean_powers=means,log_power_mean=w@X,
                covariance_of_posterior_mean=score(cov,context['truth_cov']),factor2_covariance_of_posterior_mean=score(c2,context['truth_factor2']),
                weight_diagnostics=diag),cov,c2


def flatten_summary(r):
    d={}
    for name,v in r['factor2'].items():
        for key in ['mean','median','probability_below_generating']:d[name+'_'+key]=v[key]
        d[name+'_q025']=v['interval95'][0];d[name+'_q975']=v['interval95'][1]
    for k,v in enumerate(r['mean_powers']):d['power_'+str(k)]=v
    d['rfrob']=r['covariance_of_posterior_mean']['relative_frobenius'];d['factor2_rfrob']=r['factor2_covariance_of_posterior_mean']['relative_frobenius']
    return d
