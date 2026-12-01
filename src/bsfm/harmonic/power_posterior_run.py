"""Frozen, budgeted RQMC comparison of two specified physical-power priors."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from .scale_audit import load,dump,components
from .power_profile_run import prepare
from .power_likelihood import induced_log_prior
from .power_posterior import PowerPrior,slow_prior,TMixture,adapt_proposal,summarize,flatten_summary


class EvaluationBudget:
    def __init__(self,target,maximum):self.target=target;self.maximum=maximum;self.cache={};self.fresh=0
    def evaluate(self,x,gradient=False):
        key=np.asarray(x).tobytes();old=self.cache.get(key)
        if old is not None and (not gradient or 'gradient' in old):return old
        if self.fresh>=self.maximum:raise RuntimeError('Frozen fresh-likelihood evaluation budget exhausted')
        self.fresh+=1;r=self.target.evaluate(x,gradient);self.cache[key]=r
        return r


def mode_and_covariance(budget,prior,start,alternative):
    n0=budget.fresh;offset=budget.evaluate(start)['value']+prior.evaluate(start,alternative)['value']
    def fn(x):
        l=budget.evaluate(x,True);p=prior.evaluate(x,alternative,True)
        return offset-l['value']-p['value'],-l['gradient']-p['gradient']
    r=minimize(fn,start,jac=True,method='L-BFGS-B',bounds=list(zip(start-8,start+8)),
               options={'maxfun':100,'maxiter':80,'gtol':1e-5,'ftol':1e-12,'maxls':25})
    mu=r.x;H=[];h=1e-3
    for j in range(len(mu)):
        v=np.eye(len(mu))[j]*h;H.append((fn(mu+v)[1]-fn(mu-v)[1])/(2*h))
    H=np.array(H).T;H=(H+H.T)/2;e,V=np.linalg.eigh(H);ee=np.maximum(e,.25);cov=(V/ee)@V.T
    rec=dict(mode=mu,success=bool(r.success),message=str(r.message),gradient_max=float(np.max(abs(r.jac))),
             hessian_eigenvalues=e,proposal_eigenvalue_floor=.25,proposal_floor_used=bool(np.any(e<.25)),
             numerical_mode_bounds_hit=bool(np.any(abs(mu-start)>7.99)),fresh_evaluations=budget.fresh-n0,
             note='Mode/Hessian used only for a full-support proposal, not a posterior summary or support bound')
    return mu,cov,rec


def prior_validation(prior,x,s):
    K=prior.K;k=prior.factor;tests=[]
    for shift in [np.zeros(2*K),np.linspace(-.7,.9,2*K),np.linspace(1.,-.6,2*K)]:
        xx=x+shift
        for alternative in [False,True]:
            fast=prior.evaluate(xx,alternative,True);slow=slow_prior(xx,prior.q,prior.C,prior.prior,k,prior.c,alternative)
            g=[]
            for j in range(2*K):
                d=np.eye(2*K)[j]*2e-5
                g.append((prior.evaluate(xx+d,alternative)['value']-prior.evaluate(xx-d,alternative)['value'])/4e-5)
            error=float(np.max(abs(fast['gradient']-g)));assert error<2e-7 and abs(fast['value']-slow)<1e-7
            tests.append(dict(alternative=alternative,fast_slow_absolute=abs(fast['value']-slow),gradient_fd_absolute=error))
    equal=x.copy();equal[k]=equal[K+k];equality=abs(prior.evaluate(equal)['value']-prior.evaluate(equal,True)['value']);assert equality<1e-10
    loading=[];scores=[]
    for d in [-1.,0.,1.]:
        xx=x.copy();xx[k]+=d;z=1/(1+np.exp(xx[K+k]-xx[k]));p=prior.evaluate(xx,True,True)
        totals=np.logaddexp(xx[:K],xx[K:]);b=np.sum(2*(xx[:K]-totals)+2*(xx[K:]-totals)-np.log(2))
        loading.append(p['value']-b);scores.append(abs(p['gradient'][k]-(2-4*z)))
    independence=float(np.ptp(loading));assert independence<1e-10 and max(scores)<1e-12
    original=induced_log_prior(x,prior.q,prior.C,prior.prior,bounds=(-16,20),step=.04)['value']
    err=abs(original-prior.evaluate(x)['value']);assert err<1e-7
    return dict(status='passed',tests=tests,equality_at_half=equality,loading_independence=independence,
                alternative_logS_score_error=max(scores),original_implementation_agreement=err,
                calibration=dict(c=.5,original_nugget_multiplier=.5,alternative_nugget_multiplier=.5,
                                 original_spatial_multiplier=.5,alternative_spatial_multiplier=1.,spatial_prior_mean_ratio=2.))


def sample_batch(budget,prior,proposal,n,seed,out,name):
    path=out/(name+'.npz');X,comp,ix=proposal.draw(n,seed);logq=proposal.logpdf(X);ll=np.empty(n);pp=np.empty((n,2));beg=time.perf_counter()
    for i,x in enumerate(X):
        ll[i]=budget.evaluate(x)['value']
        for alt in range(2):pp[i,alt]=prior.evaluate(x,bool(alt))['value']
        if (i+1)%256==0:
            dump(out/'progress.json',dict(stage=name,done=i+1,batch_size=n,total_fresh=budget.fresh,seconds=time.perf_counter()-beg))
            print('POSTERIOR_PROGRESS',name,i+1,n,budget.fresh,flush=True)
    np.savez_compressed(path,X=X,component=comp,index=ix,logq=logq,ll=ll,priors=pp)
    return dict(X=X,component=comp,index=ix,logq=logq,ll=ll,priors=pp)


def batch_summary(a,context,mask=None):
    if mask is None:mask=np.ones(len(a['X']),bool)
    return [summarize(a['X'][mask],a['ll'][mask]+a['priors'][mask,k]-a['logq'][mask],context)[0] for k in range(2)]


def aggregate(arrays,context):
    X=np.concatenate([a['X'] for a in arrays]);ll=np.concatenate([a['ll'] for a in arrays]);pp=np.concatenate([a['priors'] for a in arrays]);q=np.concatenate([a['logq'] for a in arrays])
    return [summarize(X,ll+pp[:,k]-q,context) for k in range(2)]


def uncertainty(full,reps):
    keys=list(flatten_summary(full[0]));vals=np.array([[list(flatten_summary(v[k]).values()) for k in range(2)] for v in reps])
    # Independent scrambled batches, shared points for paired prior contrasts.
    se=vals.std(axis=0,ddof=1)/np.sqrt(len(reps));paired=(vals[:,1]-vals[:,0]).std(axis=0,ddof=1)/np.sqrt(len(reps))
    return dict(per_target=[dict(zip(keys,a)) for a in se],paired_difference=dict(zip(keys,paired)),
                replicate_values=vals,keys=keys,replicates=len(reps))


def stability(full,half,broad,reps,unc,context,s):
    receipt=[];tol=s['accuracy']
    for k in range(2):
        f,h,b=map(flatten_summary,[full[k],half[k],broad[k]])
        for key in f:
            if key.endswith('probability_below_generating'):threshold=tol['probability_absolute']
            elif key.endswith('rfrob'):threshold=tol['rfrob_absolute']
            else:threshold=tol['relative']*max(abs(f[key]),1e-12)
            d1=abs(f[key]-h[key]);d2=abs(f[key]-b[key]);se=unc['per_target'][k][key]
            receipt.append(dict(target=k,quantity=key,half_difference=d1,broad_difference=d2,replicate_se=se,tolerance=threshold,
                                passed=bool(d1<threshold and d2<threshold and 2*se<threshold)))
        wd=full[k]['weight_diagnostics'];receipt.append(dict(target=k,quantity='weight_concentration',passed=bool(wd['ess']>=tol['ess_min'] and wd['max_weight']<tol['max_weight']),**wd))
    return receipt


def run(root,s,task):
    beg=time.perf_counter();j,label=task//2,['learned_R','generating_R'][task%2];out=root/'posteriors'/f'chain-{j}'/label;out.mkdir(parents=True,exist_ok=True)
    target,p=prepare(root,s,j,label);K=target.k;k=p['k'];budget=EvaluationBudget(target,s['maximum_fresh_likelihood_evaluations'])
    prior=PowerPrior(p['qdir'],target.c,s['prior'],k,s['alternative_c'],s['prior_step'])
    old=json.loads((root/f'inputs/profile-{j}-{label}.json').read_text());start=np.array(max(old['free_optimizations'],key=lambda a:a['value'])['x'])
    validation=prior_validation(prior,start,s);dump(out/'prior-validation.json',validation)
    means=[];covs=[];modes=[]
    for alt in range(2):
        mu,cov,record=mode_and_covariance(budget,prior,start,bool(alt));means.append(mu);covs.append(cov);modes.append(record)
    proposal0=TMixture([means[0],means[1],means[0],means[1]],[covs[0],covs[1],2.25*covs[0],2.25*covs[1]],s['proposal_df'])
    pilot=sample_batch(budget,prior,proposal0,s['pilot_size'],s['seed']+task*100000,out,'pilot')
    proposal,pilot_diag=adapt_proposal(pilot['X'],pilot['ll'],pilot['priors'],pilot['logq'],covs,s['proposal_df'])
    # Accuracy checks at actual proposal locations, not just at a mode.
    spot=[]
    for i in np.linspace(0,len(pilot['X'])-1,8,dtype=int):
        for alt in range(2):
            slow=slow_prior(pilot['X'][i],p['qdir'],target.c,s['prior'],k,s['alternative_c'],bool(alt))
            err=abs(slow-pilot['priors'][i,alt]);assert err<1e-7;spot.append(err)
    truth=load(root/'inputs/truth.npz');trueB=truth['loading']*truth['alpha'];bc=p['bank']['cells'];bg=p['bank']['genes']
    trueR=truth['kernels'][:,bc][:,:,bc]
    truecomponents=components(trueB,truth['zeta'],trueR,p['data']['cell_id'],bc,bg)[0]
    context=dict(K=K,k=k,benchmark=p['benchmark'],SR=p['SR'],SI=p['SI'],noise=p['reduced']['noise'],truth_cov=p['reduced']['truth'],truth_factor2=truecomponents[s['aligned_factor']-1])
    dump(out/'proposals.json',dict(initial=proposal0.record(),adapted=proposal.record(),modes=modes,pilot_weights=pilot_diag))
    batches=[];reps=[];half_arrays=[]
    for replicate in range(s['final_replicates']):
        a=sample_batch(budget,prior,proposal,s['final_batch_size'],s['seed']+task*100000+1000+replicate*997,out,f'final-{replicate}')
        batches.append(a);reps.append(batch_summary(a,context));mask=a['index']<s['final_batch_size']//8
        half_arrays.append({key:v[mask] for key,v in a.items()})
        result=aggregate(batches,context)
        dump(out/'interim.json',dict(completed_replicates=len(reps),summaries=[v[0] for v in result],fresh_evaluations=budget.fresh))
    full=aggregate(batches,context);half=aggregate(half_arrays,context)
    broadproposal=TMixture(proposal.means,proposal.covs*s['broadening'],s['proposal_df']);broad=[];breps=[]
    for replicate in range(s['broad_replicates']):
        a=sample_batch(budget,prior,broadproposal,s['final_batch_size'],s['seed']+task*100000+50000+replicate*997,out,f'broad-{replicate}')
        broad.append(a);breps.append(batch_summary(a,context))
    br=aggregate(broad,context);f=[a[0] for a in full];h=[a[0] for a in half];b=[a[0] for a in br]
    unc=uncertainty(f,reps);checks=stability(f,h,b,reps,unc,context,s)
    # The fixed cap includes all pilot/mode/Hessian/final/broad evaluations.
    assert budget.fresh<=s['maximum_fresh_likelihood_evaluations']
    passed=all(q['passed'] for q in checks)
    result=dict(chain=j,label=label,source_commit=s['source_commit'],status='resolved' if passed else 'unresolved within frozen budget',
        original=f[0],alternative=f[1],half_effort=h,broad_proposal=b,independent_batches=reps,broad_batches=breps,
        numerical_uncertainty=unc,broad_uncertainty=uncertainty(b,breps),stability=checks,
        prior_validation=validation,max_prior_spot_error=max(spot),max_prior_edge=prior.max_edge,prior_domain_expansions=prior.expansions,
        markers={name:value/p['benchmark'][k] for name,value in p['markers'].items()},alignment=p['order'],
        generating_amplitude_powers=p['benchmark'],modes=modes,proposals=dict(initial=proposal0.record(),final=proposal.record(),broad=broadproposal.record()),
        fresh_likelihood_evaluations=budget.fresh,likelihood_seconds=target.seconds,total_seconds=time.perf_counter()-beg,
        maximum_evaluations=s['maximum_fresh_likelihood_evaluations'],posterior_draws='Weighted independent randomized quadrature points; no MCMC',
        conditioning='All eight powers integrated. Directions, noise, other correlations fixed. Same single expression dataset in four endpoints.',
        covariance_definition='RFrob of posterior-mean covariance, not posterior mean RFrob. Uses means of physical S and N directly.')
    dump(out/'results.json',result)
    np.savez_compressed(out/'covariance.npz',original=full[0][1],alternative=full[1][1],truth=context['truth_cov'],
        original_factor2=full[0][2],alternative_factor2=full[1][2],truth_factor2=context['truth_factor2'])
    print('POWER_POSTERIOR_COMPLETE',j,label,result['status'],budget.fresh,result['total_seconds'],flush=True)


def validate(root,s):
    target,p=prepare(root,s,0,'learned_R');prior=PowerPrior(p['qdir'],target.c,s['prior'],p['k'],s['alternative_c'],s['prior_step'])
    result=prior_validation(prior,np.log(p['current']),s)
    # Check exact mixture density and full-support randomized importance scheme
    # against a known 8D standard normal target, with independent scrambles.
    from scipy.stats import multivariate_normal
    from .power_posterior import normalized_weights
    mix=TMixture(np.array([np.zeros(8),np.ones(8)*.2,np.zeros(8),np.ones(8)*.2]),np.array([np.eye(8),np.eye(8),2*np.eye(8),2*np.eye(8)]))
    known=[]
    for seed in [1729,1739,1747,1753]:
        X,_,_=mix.draw(4096,seed);q=mix.logpdf(X);w,d=normalized_weights(multivariate_normal.logpdf(X,mean=np.zeros(8),cov=np.eye(8))-q)
        known.append(dict(mean=w@X,second=w@(X*X),normalizer=float(np.exp(d['log_normalizer']))))
    mean=np.mean([a['mean'] for a in known],axis=0);second=np.mean([a['second'] for a in known],axis=0);normalizer=np.mean([a['normalizer'] for a in known])
    assert np.max(abs(mean))<.015 and np.max(abs(second-1))<.025 and abs(normalizer-1)<.015
    result['known_target']=dict(replicates=known,mean_max_error=float(np.max(abs(mean))),second_moment_max_error=float(np.max(abs(second-1))),normalizer_error=float(abs(normalizer-1)))
    result['no_new_full_likelihood_validation']='Uses unchanged e09d7be implementation and its preserved full/dense checks.'
    dump(root/'validation.json',result);print('POSTERIOR_VALIDATION_PASSED',flush=True)


def main():
    a=argparse.ArgumentParser();a.add_argument('--spec',type=Path,required=True);a.add_argument('--task',type=int);a.add_argument('--validate',action='store_true');args=a.parse_args();s=json.loads(args.spec.read_text());root=Path(s['output_root'])
    if args.validate:validate(root,s)
    else:run(root,s,args.task)

if __name__=='__main__':main()
