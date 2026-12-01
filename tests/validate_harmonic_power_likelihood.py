import sys,json
from pathlib import Path
import numpy as np
from bsfm.harmonic.power_likelihood import JointPowerLikelihood,dense_check,induced_log_prior
rng=np.random.default_rng(937);G,N,C,K=6,9,2,3
D=rng.normal(size=(C,G,K));D/=np.sqrt(np.sum(D*D,axis=(0,1)))
Y=rng.normal(size=(G,N));ids=np.arange(N)%2;noise=np.exp(rng.normal(size=G));R=[]
for _ in range(K):
    Z=rng.normal(size=(N,4));RR=Z@Z.T;RR/=np.sqrt(np.diag(RR)[:,None]*np.diag(RR)[None,:]);R.append(RR)
R=np.array(R);t=JointPowerLikelihood(Y,ids,noise,D,R);x=rng.normal(size=2*K)
r=t.evaluate(x,information=True);e=abs(r['value']-dense_check(Y,ids,noise,D,R,x));assert e<1e-10
fd=[]
for k in range(2*K):
    d=np.eye(2*K)[k]*1e-5;fd.append((t.evaluate(x+d,False)['value']-t.evaluate(x-d,False)['value'])/2e-5)
ge=float(np.max(abs(r['gradient']-fd)));assert ge<1e-8
ch=t.full_checks(x);assert max(ch[key] for key in ['value_absolute','logdet_absolute','full_observation_solve_relative'])<1e-10
assert np.linalg.eigvalsh(r['information'])[0]>0
print(json.dumps({'dense_error':e,'gradient_error':ge,'full_checks':ch},default=lambda a:a.tolist()))
