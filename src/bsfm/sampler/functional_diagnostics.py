"""Multi-chain diagnostics for predeclared frozen-tuning functional traces."""
import numpy as np
from scipy.stats import rankdata,norm
from blackjax.diagnostics import effective_sample_size,potential_scale_reduction


def diagnose(values, *, frozen, epochs):
    x=np.asarray(values,dtype=float);ep=np.asarray(epochs)
    if (x.ndim!=3 or not np.isfinite(x).all() or ep.shape!=x.shape[:2]
            or ep.dtype.kind not in 'iu'):
        raise ValueError('Finite chain x draw x functional traces and matching integer epochs required')
    if not frozen or np.any(ep!=ep[:, :1]):
        return dict(status='not_stationary_assessment',reason='Do not pool adaptive epochs into posterior ESS/R-hat/MCSE')
    c,n,f=x.shape
    if c<2 or n<20:return dict(status='insufficient_draws',chains=c,draws_per_chain=n)
    h=n//2;s=np.concatenate((x[:,:h],x[:,-h:]),axis=0)
    def normal_scores(a):
        ranks=rankdata(a.reshape(-1,f),axis=0,method='average')
        return norm.ppf((ranks-.375)/(ranks.shape[0]+.25)).reshape(a.shape)
    z=normal_scores(s);fold=normal_scores(np.abs(s-np.median(s,axis=(0,1))))
    varied=np.mean(np.var(s,axis=1,ddof=1),axis=0)>0
    result={k:np.full(f,np.nan) for k in ('rhat','bulk_ess','tail_ess','mean_mcse')}
    ids=np.flatnonzero(varied)
    if len(ids):
        # BlackJAX supplies the Geyer initial-positive/monotone autocorrelation estimator.
        r=lambda a:np.atleast_1d(np.asarray(potential_scale_reduction(a)))
        e=lambda a:np.atleast_1d(np.asarray(effective_sample_size(a)))
        result['rhat'][ids]=np.maximum(r(z[:,:,ids]),r(fold[:,:,ids]))
        result['bulk_ess'][ids]=e(z[:,:,ids])
        low,high=np.quantile(s,[.05,.95],axis=(0,1))
        result['tail_ess'][ids]=np.minimum(e((s[:,:,ids]<=low[ids]).astype(float)),e((s[:,:,ids]>=high[ids]).astype(float)))
        result['mean_mcse'][ids]=np.sqrt(np.var(s[:,:,ids].reshape(-1,len(ids)),axis=0,ddof=1)/e(s[:,:,ids]))
    return dict(status='computed_not_convergence_certificate',chains=c,draws_per_chain=n,
                used_draws_per_chain=2*h,unresolved_constant_functionals=np.flatnonzero(~varied),**result)
