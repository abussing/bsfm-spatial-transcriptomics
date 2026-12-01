"""Independent numerical checks for the generalized all-factor diagnostic."""
import numpy as np
from scipy.stats import multivariate_normal
from bsfm.harmonic.power_likelihood import JointPowerLikelihood
from bsfm.harmonic.power_posterior import PowerPrior, TMixture, normalized_weights
from bsfm.harmonic.saved_power_diagnosis import validation, summary

rng=np.random.default_rng(82491); C,G,K,N=2,7,4,12
D=rng.normal(size=(C,G,K));D/=np.sqrt(np.sum(D*D,axis=(0,1)))
ids=np.arange(N)%C;R=[]
for k in range(K):
    Z=rng.normal(size=(N,2));R.append(np.exp(-np.sum((Z[:,None]-Z[None,:])**2,axis=2)/2))
R=np.array(R);Y=rng.normal(size=(G,N));noise=np.exp(rng.normal(size=G))
target=JointPowerLikelihood(Y,ids,noise,D,R)
H=.8*np.eye(C)+.2*np.ones((C,C));q=np.einsum('cgk,cd,dgk->gk',D,np.linalg.inv(H),D)
p=dict(sharing=.2,shapes=[2.1,1.5,1.5,1.5],rates=[1.]*K,a_phi=1.5,b_phi=1.5,zeta_a=2.,zeta_b=2.)
prior=PowerPrior(q,C,p,np.arange(K),.5,.12)
ctx=dict(current=np.r_[np.arange(K)+2.,np.arange(K)*.1+.5])
checks=validation(target,prior,ctx);print('INDEPENDENT_TARGET_AND_ALL_FACTOR_PRIOR',checks)
mix=TMixture([np.zeros(8),np.ones(8)*.2,np.zeros(8),np.ones(8)*.2],[np.eye(8),np.eye(8),2*np.eye(8),2*np.eye(8)])
means=[];seconds=[];norms=[]
for seed in [1729,1739,1747,1753]:
    X,_,_=mix.draw(4096,seed);w,wd=normalized_weights(multivariate_normal.logpdf(X,mean=np.zeros(8),cov=np.eye(8))-mix.logpdf(X))
    means.append(w@X);seconds.append(w@(X*X));norms.append(np.exp(wd['log_normalizer']))
assert np.max(abs(np.mean(means,0)))<.015 and np.max(abs(np.mean(seconds,0)-1))<.025 and abs(np.mean(norms)-1)<.015
print('KNOWN_NORMAL_NORMALIZATION_PASSED',np.max(abs(np.mean(means,0))),np.max(abs(np.mean(seconds,0)-1)),np.mean(norms))
