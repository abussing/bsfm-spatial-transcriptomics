"""Independent density, distribution, actual-state and restart gates."""
import argparse
import hashlib
import itertools
import json
import pickle
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.linalg import cho_factor,cho_solve
from scipy.special import i0e,i1e
from scipy.stats import multivariate_normal
from .orbits import GaussianOrbits,rotate,scale,draw_angle,draw_log_scale


def loading_density(B,phi,tau,sharing):
    C,G,K=B.shape;value=0.
    for k in range(K):
        O=(1-sharing[k])*np.eye(C)+sharing[k]*np.ones((C,C))
        for g in range(G):
            value+=multivariate_normal.logpdf(B[:,g,k],mean=np.zeros(C),cov=O/(phi[g,k]*tau[k]))
    return float(value)


def independent_density(B,F,omega,phi,tau,sharing,Y,ids,sigma):
    # All remaining full-target terms are constant during the move.
    fitted=np.einsum('ngk,kn->gn',B[ids],F)
    ll=-.5*np.sum((Y-fitted)**2/sigma[:,None]+np.log(2*np.pi*sigma[:,None]))
    return float(ll+loading_density(B,phi,tau,sharing)+sum(
        multivariate_normal.logpdf(F[k],mean=np.zeros(len(F[k])),cov=omega[k]) for k in range(len(F))))


def scale_integrals(A,D,m,n):
    d=m-n;h=np.hypot(d,2*np.sqrt(A*D))
    t=(d+h)/(2*A) if d>=0 else 2*D/(h-d)
    mode=.5*np.log(t)
    def lp(s):return -.5*(A*np.exp(2*s)+D*np.exp(-2*s))+d*s
    peak=lp(mode)
    z=quad(lambda s:np.exp(lp(s)-peak),mode-12,mode+12,epsabs=1e-11)[0]
    mean=quad(lambda s:s*np.exp(lp(s)-peak),mode-12,mode+12,epsabs=1e-11)[0]/z
    var=quad(lambda s:(s-mean)**2*np.exp(lp(s)-peak),mode-12,mode+12,epsabs=1e-11)[0]/z
    return peak+np.log(z),mean,var


def distribution_checks(parameters=()):
    rng=np.random.default_rng(202611301);records=[];size=30000
    for a,b in [(0.,0.),(2.,-3.),(-100.,80.)]:
        t=draw_angle(rng,a,b,size=size);kap=np.hypot(a,b)
        ratio=i1e(kap)/i0e(kap) if kap else 0.
        expected=np.array([0.,0.,ratio*np.cos(np.arctan2(b,a)),ratio*np.sin(np.arctan2(b,a))])
        vals=np.array([np.cos(t),np.sin(t),np.cos(2*t),np.sin(2*t)])
        err=abs(vals.mean(axis=1)-expected);limits=7*vals.std(axis=1)/np.sqrt(size)+2e-4
        assert np.all(err<limits),(a,b,err,limits)
        grid=np.linspace(0,2*np.pi,16384,endpoint=False)
        integral=np.mean(np.exp(a*np.cos(2*grid)+b*np.sin(2*grid)-kap))/i0e(kap)
        assert abs(integral-1)<1e-11
        records.append(dict(kind='vonmises',a=a,b=b,moment_error=err.tolist(),normalization=integral))
    for A,D,m,n in [(3.,7.,6,9),(40.,400.,80,400),(2.,3.,12,5),*parameters]:
        logz,mu,var=scale_integrals(A,D,m,n)
        s=draw_log_scale(rng,A,D,m,n,size=size)
        assert abs(s.mean()-mu)<7*np.sqrt(var/size)+2e-5,(A,D,mu,s.mean())
        assert abs(s.var()-var)<.08*max(var,1e-12)
        r=.13;az,dz=A*np.exp(2*r),D*np.exp(-2*r)
        other=scale_integrals(az,dz,m,n)[0]
        balance=abs(other-logz+(m-n)*r)
        assert balance<1e-8,balance
        ell=lambda v:-.5*(A*np.exp(2*v)+D*np.exp(-2*v))
        q_forward=ell(r)+(m-n)*r-logz
        q_reverse=ell(0)-(m-n)*r-other
        detailed=abs(ell(0)+q_forward-(ell(r)+q_reverse+(m-n)*r))
        assert detailed<1e-8
        records.append(dict(kind='gig',A=A,D=D,m=m,n=n,mean=mu,empirical_mean=float(s.mean()),
            variance=var,empirical_variance=float(s.var()),normalizer_error=balance,detailed_balance_error=detailed))
    return records


def fixture():
    rng=np.random.default_rng(941);C,G,K,N=2,3,3,7
    B=rng.normal(size=(C,G,K));F=rng.normal(size=(K,N));alpha=np.array([.3,2.1,.8])
    omega=[]
    for k in range(K):
        M=rng.normal(size=(N,N));omega.append(M@M.T+np.eye(N))
    phi=np.exp(rng.normal(size=(G,K)));tau=np.array([.5,1.3,2.]);sharing=np.array([.2,.4,.1])
    ids=np.arange(N)%C;sig=np.exp(rng.normal(size=G));Y=np.einsum('ngk,kn->gn',B[ids],F)+rng.normal(size=(G,N))
    return B,F,alpha,omega,phi,tau,sharing,Y,ids,sig


def density_checks(args,label):
    B,F,alpha,omega,phi,tau,sharing,Y,ids,sig=args
    ctx=GaussianOrbits(omega,phi,tau,sharing)
    base=independent_density(B,F,omega,phi,tau,sharing,Y,ids,sig)
    errors=[];roundtrip=[];rotation_balance=[]
    for j,k in itertools.combinations(range(len(F)),2):
        a,b=ctx.coefficients(B,F,j,k)
        logz=base-a+np.log(2*np.pi)+np.log(i0e(np.hypot(a,b)))+np.hypot(a,b)
        for t in [-2.3,-.2,.33,1.4,3.5]:
            bb,ff=rotate(B,F,j,k,t)
            value=independent_density(bb,ff,omega,phi,tau,sharing,Y,ids,sig)
            errors.append(abs(value-base-a*(np.cos(2*t)-1)-b*np.sin(2*t)))
            aa,bbb=ctx.coefficients(bb,ff,j,k)
            z1=value-aa+np.log(2*np.pi)+np.log(i0e(np.hypot(aa,bbb)))+np.hypot(aa,bbb)
            rotation_balance.append(abs(z1-logz))
            b0,f0=rotate(bb,ff,j,k,-t)
            roundtrip.extend([float(np.max(abs(b0-B))),float(np.max(abs(f0-F)))])
    parameters=[]
    for k in range(len(F)):
        A,D,m,n=ctx.scale_parameters(B,F,k);parameters.append((A,D,m,n))
        for s in [-.2,.1,.4]:
            bb,ff=scale(B,F,k,s)
            value=independent_density(bb,ff,omega,phi,tau,sharing,Y,ids,sig)
            expected=-.5*(A*np.expm1(2*s)+D*np.expm1(-2*s))+(m-n)*s
            errors.append(abs(value-base+(m-n)*s-expected))
            # Generative covariance changes, although realized expression does not.
            old=np.outer(B[:,:,k].ravel(),B[:,:,k].ravel())
            new=np.outer(bb[:,:,k].ravel(),bb[:,:,k].ravel())
            np.testing.assert_allclose(new,old*np.exp(2*s),rtol=2e-13,atol=2e-13)
    lam,eta,record=ctx.update(B/alpha,F*alpha[:,None],alpha,np.random.default_rng(882))
    np.testing.assert_allclose(np.einsum('cgk,kn->cgn',lam,eta),np.einsum('cgk,kn->cgn',B,F),rtol=1e-11,atol=1e-11)
    assert max(errors)<2e-7,(label,max(errors))
    assert max(rotation_balance)<2e-7
    return dict(label=label,full_target_max_error=max(errors),rotation_normalizer_error=max(rotation_balance),
        roundtrip_max_error=max(roundtrip),physical_roundtrip_error=record['expression_relative_error'],scale_parameters=parameters,
        loading_dimension=B.shape[0]*B.shape[1],paint_dimension=F.shape[1])


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    records=[density_checks(fixture(),'independent_fixture')];actual_params=[]
    if a.spec:
        from .target import load_rule,features
        spec=json.loads(a.spec.read_text());data=dict(np.load(Path(spec['inputs'])/'data.npz'))
        rule=load_rule(Path(spec['rule']))
        for j,parent in enumerate(spec['parents']):
            info=json.loads(Path(parent).read_text());raw=Path(info['checkpoint']).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==info['sha256']
            d=pickle.loads(raw)['state'];B=d['loading']*d['alpha'];F=d['eta']/d['alpha'][:,None]
            # Rebuild actual registered finite-feature covariance from the saved warp.
            snap=dict(np.load(info['endpoint_npz']))
            assert hashlib.sha256(Path(info['endpoint_npz']).read_bytes()).hexdigest()==info['endpoint_sha256']
            for key in ('loading','eta','alpha','zeta','sigma2','phi','delta','tau','q','logn'):
                np.testing.assert_array_equal(d[key],snap[key])
            R=[features(z,*rule)@features(z,*rule).T for z in snap['warped']]
            omega=[d['zeta'][k]*R[k]+(1-d['zeta'][k])*np.eye(F.shape[1]) for k in range(len(F))]
            rec=density_checks((B,F,d['alpha'],omega,d['phi'],d['tau'],np.full(len(F),.2),data['Y'],data['cell_id'],d['sigma2']),f'actual-{j}')
            records.append(rec);actual_params.extend(rec['scale_parameters'])
            print('ACTUAL_ORBIT_PASSED',j,rec['full_target_max_error'],flush=True)
    distributions=distribution_checks(actual_params)
    result=dict(status='passed',density_checks=records,distribution_checks=distributions,truth_read=False,
        scope='Analytic prerequisites, actual full-target differences, independent normalization/detailed balance, numerical distribution draws; not scientific recovery')
    (a.out/'analytic-validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('ANALYTIC_ORBITS_PASSED',flush=True)


if __name__=='__main__':main()
