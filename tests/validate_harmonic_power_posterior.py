"""Standalone full-support importance and prior identities; no scientific fit."""
import numpy as np
from scipy.stats import multivariate_normal, multivariate_t
from bsfm.harmonic.power_posterior import TMixture, normalized_weights, PowerPrior
from bsfm.harmonic.power_posterior_run import prior_validation

def main():
    rng=np.random.default_rng(48191)
    q=rng.gamma(2.,1.,(40,4));q/=q.sum(axis=0)
    spec={'shapes':[2.1,1.5,1.5,1.5],'rates':[1.]*4,'a_phi':1.5,'b_phi':1.5,'zeta_a':2.,'zeta_b':2.}
    p=PowerPrior(q,2,spec,0)
    result=prior_validation(p,np.log([10,15,20,25,2,3,4,5]),{})
    mix=TMixture(np.array([np.zeros(8),np.ones(8)*.2,np.zeros(8),np.ones(8)*.2]),np.array([np.eye(8),np.eye(8),2*np.eye(8),2*np.eye(8)]))
    moments=[]
    for seed in [1729,1739,1747,1753]:
        X,_,_=mix.draw(4096,seed)
        reference=np.mean([multivariate_t.pdf(X,loc=mu,shape=cov*6/8,df=8) for mu,cov in zip(mix.means,mix.covs)],axis=0)
        np.testing.assert_allclose(np.exp(mix.logpdf(X)),reference,rtol=1e-12)
        w,d=normalized_weights(multivariate_normal.logpdf(X,mean=np.zeros(8),cov=np.eye(8))-mix.logpdf(X))
        moments.append((w@X,w@(X*X),np.exp(d['log_normalizer'])))
    mean=np.mean([m[0] for m in moments],axis=0)
    second=np.mean([m[1] for m in moments],axis=0)
    z=np.mean([m[2] for m in moments])
    assert np.max(abs(mean))<.015 and np.max(abs(second-1))<.025 and abs(z-1)<.015
    print('PASSED prior identities, prior gradients, independent mixture density, known 8D normal integrals', flush=True)
    print(dict(mean_error=float(np.max(abs(mean))),second_error=float(np.max(abs(second-1))),normalizer_error=float(abs(z-1))))

if __name__=='__main__':main()
