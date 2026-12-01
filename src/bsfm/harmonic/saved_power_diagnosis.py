"""Read-only conditional power diagnosis with explicit geometry/direction controls.

External manifests define states, factor labels, budgets and reference controls.
No sampler hooks. All latent paints and shrinkage precisions are integrated out;
directions, correlations and gene noise remain conditional. Truth-assisted
substitutions are diagnostic controls, never fitted posterior estimates.
"""
import argparse, hashlib, html, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit
from .scale_audit import load, dump, components
from .score import recovery
from .target import features, load_rule
from .power_likelihood import JointPowerLikelihood, dense_check
from .power_profile_run import optimize
from .power_posterior import (PowerPrior, slow_prior, TMixture, adapt_proposal,
    normalized_weights, weighted_quantile)
from .power_posterior_run import EvaluationBudget, mode_and_covariance, sample_batch


def authenticate(root, spec):
    for name, digest in {**spec['input_hashes'], **spec['code_hashes']}.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name


def prepare(root, spec, case):
    data=load(root/'inputs/data.npz'); truth=load(root/'inputs/truth.npz')
    bank=load(root/'inputs/bank.npz'); d=load(root/case['snapshot'])
    B=d['loading']*d['alpha']; TB=truth['loading']*truth['alpha']
    K=B.shape[-1]; C,G,_=B.shape; N=data['Y'].shape[1]
    norm=np.sum(B*B,axis=(0,1)); tn=np.sum(TB*TB,axis=(0,1))
    D=B/np.sqrt(norm); TD=TB/np.sqrt(tn)
    corr=TD.reshape(-1,K).T@D.reshape(-1,K)
    rr,order=linear_sum_assignment(-abs(corr)); assert np.array_equal(rr,np.arange(K))
    inverse=np.argsort(order)
    omega,weights=load_rule(root/'inputs/rule.json')
    R=np.array([features(z,omega,weights)@features(z,omega,weights).T for z in d['warped']])
    bc,bg=bank['cells'],bank['genes']; ids=data['cell_id']
    np.testing.assert_allclose(R[:,bc][:,:,bc],d['kernels'],atol=2e-12,rtol=1e-12)
    current=np.r_[norm*d['zeta'],norm*(1-d['zeta'])]
    generating=np.r_[tn*truth['zeta'],tn*(1-truth['zeta'])]
    generating=generating[np.r_[inverse,K+inverse]]
    # Keep RAW factor ordering: cumulative MGP is not permutation invariant.
    changes=[]
    for aligned in case['geometry_factors']:
        k=int(order[aligned-1]); R[k]=truth['kernels'][aligned-1]
        changes.append(dict(kind='generating_correlation',aligned=aligned,raw=k))
    for aligned in case['direction_factors']:
        k=int(order[aligned-1]); sign=1 if corr[aligned-1,k]>=0 else -1
        D[:,:,k]=TD[:,:,aligned-1]*sign
        changes.append(dict(kind='generating_loading_direction',aligned=aligned,raw=k))
    H=(1-spec['prior']['sharing'])*np.eye(C)+spec['prior']['sharing']*np.ones((C,C))
    qdir=np.einsum('cgk,cd,dgk->gk',D,np.linalg.inv(H),D)
    prior=PowerPrior(qdir,C,spec['prior'],np.arange(K),spec['c0'],spec['prior_step'])
    target=JointPowerLikelihood(data['Y'],ids,d['sigma2'],D,R)
    SR=components(D,np.ones(K),R[:,bc][:,:,bc],ids,bc,bg)[0]
    SI=components(D,np.zeros(K),R[:,bc][:,:,bc],ids,bc,bg)[0]
    gg=np.tile(bg,len(bc)); noise=np.diag(d['sigma2'][gg])
    TC=components(TB,truth['zeta'],truth['kernels'][:,bc][:,:,bc],ids,bc,bg)[0]
    truth_cov=TC.sum(0)+np.diag(truth['sigma2'][gg])
    ctx=dict(K=K,order=order,current=current,generating=generating,SR=SR,SI=SI,
        noise=noise,truth_cov=truth_cov,truth_parts=TC,changes=changes,
        sweep=int(d['sweep']),epoch=int(d['epoch']),correlations=corr,
        conditioning='All paints and phi/delta integrated. Fixed loading directions, correlations and gene noise; raw MGP order preserved.')
    return target,prior,ctx


def prior_parts(prior,x,alt):
    K=prior.K; totals=np.logaddexp(x[:K],x[K:]); p=prior.prior
    beta=float(np.sum(p['zeta_a']*(x[:K]-totals)+p['zeta_b']*(x[K:]-totals)-np.log(2)))
    full=prior.evaluate(x,alt)['value']
    return dict(total=full,zeta_with_coordinate_jacobian=beta,
                integrated_loading_shrinkage_with_radial_jacobian=full-beta)


def summary(a,ctx,alt):
    w,wd=normalized_weights(a['ll']+a['priors'][:,int(alt)]-a['logq'])
    X=a['X']; P=np.exp(X); K=ctx['K']; means=w@P
    M=np.einsum('k,kij->ij',means[:K],ctx['SR'])+np.einsum('k,kij->ij',means[K:],ctx['SI'])+ctx['noise']
    factors=[]
    for aligned,k in enumerate(ctx['order']):
        row=dict(factor=aligned+1,raw_factor=int(k))
        for name,v,t in [('spatial',P[:,k],ctx['generating'][k]),('nugget',P[:,K+k],ctx['generating'][K+k]),
            ('zeta',expit(X[:,k]-X[:,K+k]),ctx['generating'][k]/(ctx['generating'][k]+ctx['generating'][K+k]))]:
            q=weighted_quantile(v,w); row[name]=dict(mean=float(w@v),median=float(q[1]),
                interval95=q[[0,2]],generating=float(t),probability_below_generating=float(w@(v<=t)))
        F=means[k]*ctx['SR'][k]+means[K+k]*ctx['SI'][k]
        row['covariance_recovery']=recovery(F,ctx['truth_parts'][aligned]); factors.append(row)
    return dict(mean_powers=means,factors=factors,recovery=recovery(M,ctx['truth_cov']),weight_diagnostics=wd),M


def merge(arrays):
    return {k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}


def quantities(s):
    out={'rfrob':s['recovery']['relative_frobenius']}
    for f in s['factors']:
        for n in ('spatial','nugget','zeta'):
            for q in ('mean','probability_below_generating'):
                out[f"F{f['factor']}_{n}_{q}"]=f[n][q]
    return out


def validation(target,prior,ctx):
    x=np.log(ctx['current']); K=prior.K; checks=[]
    # Both cell types, all genes, independent dense observation covariance.
    ix=np.concatenate([np.flatnonzero(target.ids==c)[:5] for c in range(target.c)])
    small=JointPowerLikelihood(target.Y[:,ix],target.ids[ix],target.noise,target.directions,target.R[:,ix][:,:,ix])
    val=small.evaluate(x); dense=dense_check(small.Y,small.ids,small.noise,small.directions,small.R,x)
    assert abs(val['value']-dense)<1e-7
    fd=[]
    for j in range(2*K):
        h=np.eye(2*K)[j]*2e-5
        fd.append((small.evaluate(x+h,False)['value']-small.evaluate(x-h,False)['value'])/4e-5)
    ge=float(np.max(abs(val['gradient']-fd))); assert ge<2e-6
    for alt in (False,True):
        for shift in (np.zeros(2*K),np.linspace(-.7,.9,2*K)):
            xx=x+shift; p=prior.evaluate(xx,alt,True)
            slow=slow_prior(xx,prior.q,prior.C,prior.prior,np.arange(K),prior.c,alt)
            fd=[]
            for j in range(2*K):
                h=np.eye(2*K)[j]*2e-5
                fd.append((prior.evaluate(xx+h,alt)['value']-prior.evaluate(xx-h,alt)['value'])/4e-5)
            err=float(np.max(abs(p['gradient']-fd))); assert err<3e-7 and abs(p['value']-slow)<1e-7
            checks.append(dict(alternative=alt,gradient_error=err,independent_prior_error=abs(p['value']-slow)))
    # With every zeta=1/2 the normalized Gaussian hierarchies coincide.
    half=np.r_[x[:K],x[:K]]; equality=abs(prior.evaluate(half)['value']-prior.evaluate(half,True)['value'])
    assert equality<1e-10
    # At fixed nugget powers, alternative loading/shrinkage part is independent of ALL spatial powers.
    shifted=x.copy(); shifted[:K]+=np.linspace(-.8,.9,K)
    part=lambda a:prior_parts(prior,a,True)['integrated_loading_shrinkage_with_radial_jacobian']
    independence=abs(part(shifted)-part(x)); assert independence<1e-9
    full=target.full_checks(x)
    assert full['value_absolute']<1e-6 and full['logdet_absolute']<1e-6 and full['full_observation_solve_relative']<1e-8
    return dict(status='passed',dense_error=abs(val['value']-dense),gradient_error=ge,prior_checks=checks,
        half_equality=equality,all_spatial_independence=independence,full=full)


def profiles(target,prior,ctx,spec,out):
    base=np.log(ctx['current']); cfg=spec['optimization']; opts=[]
    for sign in (0,1,-1):
        opts.append(optimize(target,base+sign*np.linspace(-.5,.5,len(base)),base,cfg['span'],cfg))
    best=max(opts,key=lambda a:a['value'])
    opts.append(optimize(target,best['x'],base,cfg['expanded_span'],cfg)); best=max(opts,key=lambda a:a['value'])
    rows=[]
    for factor in spec['focus_factors']:
        k=int(ctx['order'][factor-1]); trueS=ctx['generating'][k]
        ratios=sorted(set(spec['profile_ratios']+[float(ctx['current'][k]/trueS),float(best['powers'][k]/trueS)]))
        previous=best['x']
        for ratio in ratios:
            fixed=(k,float(np.log(ratio*trueS)))
            tries=[optimize(target,start,base,cfg['span'],cfg,fixed) for start in (best['x'],previous)]
            win=max(tries,key=lambda a:a['value'])
            tries.append(optimize(target,win['x'],base,cfg['expanded_span'],cfg,fixed))
            win=max(tries,key=lambda a:a['value']);previous=win['x']
            rows.append(dict(factor=factor,ratio=ratio,best=win,starts=tries,
                priors=[prior_parts(prior,win['x'],alt) for alt in (False,True)]))
    result=dict(free_maximum=best,free_starts=opts,rows=rows,
        interpretation='Likelihood profiled over other seven powers. Prior components evaluated on that likelihood path, not a profile posterior or integrated probability.')
    dump(out/'profiles.json',result);return result


def run(root,spec,index):
    start=time.perf_counter();case=spec['cases'][index];out=root/'cases'/case['id'];out.mkdir(parents=True,exist_ok=False)
    authenticate(root,spec);target,prior,ctx=prepare(root,spec,case)
    dump(out/'context.json',dict(case=case,**{k:v for k,v in ctx.items() if k not in ('SR','SI','truth_cov','truth_parts','noise')}))
    checks=validation(target,prior,ctx);dump(out/'validation.json',checks)
    prof=profiles(target,prior,ctx,spec,out)
    budget=EvaluationBudget(target,spec['maximum_posterior_evaluations']);means=[];covs=[];modes=[]
    for alt in (False,True):
        mu,cov,record=mode_and_covariance(budget,prior,prof['free_maximum']['x'],alt)
        means.append(mu);covs.append(cov);modes.append(record)
    q0=TMixture([means[0],means[1],means[0],means[1]],[covs[0],covs[1],2.25*covs[0],2.25*covs[1]],spec['proposal_df'])
    seed=spec['seed']+index*100000
    pilot=sample_batch(budget,prior,q0,spec['pilot_size'],seed,out,'pilot')
    q,pilotchecks=adapt_proposal(pilot['X'],pilot['ll'],pilot['priors'],pilot['logq'],covs,spec['proposal_df'])
    # Accuracy at weighted, actually used locations, not just at one mode.
    spots=[]
    for i in np.linspace(0,len(pilot['X'])-1,4,dtype=int):
        for alt in (False,True):
            slow=slow_prior(pilot['X'][i],prior.q,prior.C,prior.prior,np.arange(prior.K),prior.c,alt)
            err=abs(slow-pilot['priors'][i,int(alt)]);assert err<1e-7;spots.append(err)
    batches=[];broad=[]
    for j in range(spec['replicates']):
        a=sample_batch(budget,prior,q,spec['batch_size'],seed+1000+j*997,out,f'final-{j}');batches.append(a)
        dump(out/'interim.json',dict(completed_replicates=len(batches),summaries=[summary(merge(batches),ctx,alt)[0] for alt in (False,True)]))
    qb=TMixture(q.means,q.covs*spec['broadening'],spec['proposal_df'])
    for j in range(spec['broad_replicates']):
        broad.append(sample_batch(budget,prior,qb,spec['batch_size'],seed+50000+j*997,out,f'broad-{j}'))
    final=merge(batches); half={k:v[final['index']<spec['batch_size']//8] for k,v in final.items()}
    sums=[];receipts=[];matrices={};rep_summaries=[]
    for alt in (False,True):
        s,M=summary(final,ctx,alt);ss=quantities(s)
        hh=quantities(summary(half,ctx,alt)[0]);bb=quantities(summary(merge(broad),ctx,alt)[0])
        reps=[summary(a,ctx,alt)[0] for a in batches];breps=[summary(a,ctx,alt)[0] for a in broad]
        qq=np.array([list(quantities(a).values()) for a in reps]);bqq=np.array([list(quantities(a).values()) for a in breps])
        se=qq.std(0,ddof=1)/np.sqrt(len(qq));bse=bqq.std(0,ddof=1)/np.sqrt(len(bqq))
        for j,(key,v) in enumerate(ss.items()):
            tol=.02 if key.endswith('generating') else .005 if key=='rfrob' else .03*max(abs(v),1e-12)
            hdiff=abs(v-hh[key]);bdiff=abs(v-bb[key]);combined=np.hypot(se[j],bse[j])
            receipts.append(dict(alternative=alt,quantity=key,value=v,half_difference=hdiff,broad_difference=bdiff,
                replicate_se=se[j],broad_se=bse[j],tolerance=tol,
                passed=bool(hdiff<tol and bdiff<tol and 2*combined<tol)))
        wd=s['weight_diagnostics'];receipts.append(dict(alternative=alt,quantity='weights',
            passed=bool(wd['ess']>=spec['minimum_ess'] and wd['max_weight']<spec['maximum_weight']),**wd))
        sums.append(s);rep_summaries.append(reps);matrices['alternative' if alt else 'original']=M
    paired=np.array([list(quantities(a).values()) for a in rep_summaries[1]])-np.array([list(quantities(a).values()) for a in rep_summaries[0]])
    status='resolved' if all(a['passed'] for a in receipts) else 'some quantities unresolved within frozen budget'
    np.savez_compressed(out/'covariances.npz',**matrices,truth=ctx['truth_cov'])
    result=dict(case=case,status=status,source_commit=spec['source_commit'],original=sums[0],alternative=sums[1],
        accuracy=receipts,replicates=rep_summaries,paired_prior_contrast_se=dict(zip(quantities(sums[0]),paired.std(0,ddof=1)/np.sqrt(len(paired)))),
        modes=modes,initial_proposal=q0.record(),proposal=q.record(),pilot_diagnostics=pilotchecks,
        prior_spot_max=max(spots),prior_max_edge=prior.max_edge,prior_expansions=prior.expansions,
        likelihood_calls=target.calls,posterior_likelihood_evaluations=budget.fresh,likelihood_seconds=target.seconds,
        seconds=time.perf_counter()-start,conditioning=ctx['conditioning'],interpretation='Normalized conditional integration, not a new full-model fit. No comparison with changing-conditional chain draws as if they sampled this fixed distribution.')
    dump(out/'results.json',result);print('SAVED_POWER_COMPLETE',case['id'],status,result['seconds'],flush=True)


def report(root,spec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import csv
    out=root/'analysis';out.mkdir(exist_ok=True);records=[];rows=[];missing=[]
    for case in spec['cases']:
        p=root/'cases'/case['id']/'results.json'
        if not p.exists():missing.append(case['id']);continue
        r=json.loads(p.read_text());records.append(r)
        for alt,name in ((False,'O'),(True,'A')):
            s=r['alternative' if alt else 'original']
            for f in spec['focus_factors']:
                a=s['factors'][f-1];rec=dict(case=case['id'],snapshot_arm=case['arm'],chain=case['chain'],control=case['control'],prior=name,factor=f,
                    spatial_ratio=a['spatial']['mean']/a['spatial']['generating'],nugget_ratio=a['nugget']['mean']/a['nugget']['generating'],
                    zeta=a['zeta']['mean'],probability_spatial_below_truth=a['spatial']['probability_below_generating'],
                    rfrob=s['recovery']['relative_frobenius'],ess=s['weight_diagnostics']['ess'],status=r['status'])
                required=[a for a in r['accuracy'] if a['alternative']==alt and (a['quantity'] in ('rfrob','weights') or a['quantity'].startswith(f'F{f}_'))]
                rec['focus_numerically_resolved']=all(a['passed'] for a in required);rows.append(rec)
    if rows:
        with (out/'decision-table.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    figures=[]
    for factor in spec['focus_factors']:
        fig,ax=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
        controls=['baseline',f'R{factor}',f'D{factor}',f'RD{factor}']
        for i,prior in enumerate(('O','A')):
            for chain in range(4):
                rr=[next((r for r in rows if r['snapshot_arm']=='A' and r['chain']==chain and r['control']==c and r['prior']==prior and r['factor']==factor),None) for c in controls]
                ax[i].plot(range(4),[r['spatial_ratio'] if r else np.nan for r in rr],'-o',label=f'chain {chain+1}')
                for j,r in enumerate(rr):
                    if r and not r['focus_numerically_resolved']:ax[i].plot(j,r['spatial_ratio'],'x',c='red',ms=10)
            ax[i].axhline(1,c='k',ls=':');ax[i].set_xticks(range(4));ax[i].set_xticklabels(['Saved','True R','True direction','Both']);ax[i].set_title(f'Factor {factor}: {prior} prior');ax[i].set_ylabel('Conditional mean spatial power / generating power');ax[i].legend()
        fig.tight_layout();name=f'factor-{factor}-controls';fig.savefig(out/(name+'.png'),dpi=150);fig.savefig(out/(name+'.pdf'));plt.close(fig);figures.append(name)
    # Each profile shows likelihood and signed prior changes separately.
    for case in spec['cases']:
        if case['control']!='baseline':continue
        p=root/'cases'/case['id']/'profiles.json'
        if not p.exists():continue
        prof=json.loads(p.read_text());fig,ax=plt.subplots(1,len(spec['focus_factors']),figsize=(12,4))
        for axis,factor in zip(np.atleast_1d(ax),spec['focus_factors']):
            rr=[a for a in prof['rows'] if a['factor']==factor];anchor=min(rr,key=lambda a:abs(a['ratio']-1))
            xx=[a['ratio'] for a in rr];axis.plot(xx,[a['best']['value']-anchor['best']['value'] for a in rr],label='Expression likelihood')
            for k,lab in enumerate(('O loading/shrinkage','A loading/shrinkage')):
                key='integrated_loading_shrinkage_with_radial_jacobian'
                axis.plot(xx,[a['priors'][k][key]-anchor['priors'][k][key] for a in rr],label=lab)
            key='zeta_with_coordinate_jacobian';axis.plot(xx,[a['priors'][0][key]-anchor['priors'][0][key] for a in rr],label='Zeta + Jacobian')
            axis.axvline(1,c='k',ls=':');axis.axhline(0,c='grey',lw=.5);axis.set_title(f'Factor {factor}');axis.set_xlabel('Spatial power / generating');axis.set_ylabel('Log-density change along likelihood profile');axis.legend(fontsize=8)
        fig.tight_layout();name=case['id']+'-density';fig.savefig(out/(name+'.png'),dpi=130);fig.savefig(out/(name+'.pdf'));plt.close(fig);figures.append(name)
    dump(out/'results.json',dict(completed=len(records),expected=len(spec['cases']),missing=missing,records=records))
    note='All eight powers integrated jointly; all paints and shrinkage precisions marginalized. Geometry, directions and observation noise are fixed in each case. True R/direction substitutions are retrospective controls. Endpoint choice is fixed before analysis. These are not full posterior estimates, and disagreement with original full-chain averages is not a mixing test. Red crosses flag unresolved numerical checks; inspect per-quantity accuracy records.'
    table='<table><tr>'+''.join('<th>'+k+'</th>' for k in ['case','prior','factor','spatial ratio','nugget ratio','RFrob','resolved'])+'</tr>'
    for r in rows:table+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in [r['case'],r['prior'],r['factor'],round(r['spatial_ratio'],3),round(r['nugget_ratio'],3),round(r['rfrob'],3),r['focus_numerically_resolved']])+'</tr>'
    table+='</table>'
    text='<html><meta charset="utf-8"><style>body{font:16px system-ui;max-width:1250px;margin:auto}td,th{padding:5px;border-bottom:1px solid #ddd}img{max-width:100%}</style><h1>Saved-state power diagnosis</h1><p>'+html.escape(note)+'</p><p>Completed '+str(len(records))+'/'+str(len(spec['cases']))+'. Missing: '+html.escape(', '.join(missing))+'</p><p><a href="decision-table.csv">Calculation table</a> · <a href="results.json">Complete results and accuracy checks</a></p>'
    for name in figures:text+='<p><a href="'+name+'.pdf">PDF</a><img src="'+name+'.png"></p>'
    (out/'report.html').write_text(text+table+'</html>',encoding='utf-8')
    print('SAVED_POWER_REPORT',len(records),len(spec['cases']),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--task',type=int);p.add_argument('--validate',action='store_true');p.add_argument('--report',action='store_true');a=p.parse_args()
    spec=json.loads((a.root/'run-spec.json').read_text())
    if a.report:report(a.root,spec)
    elif a.validate:
        authenticate(a.root,spec);checks=[]
        for name in spec['validation_cases']:
            case=next(c for c in spec['cases'] if c['id']==name);t,pr,ctx=prepare(a.root,spec,case)
            checks.append(dict(case=name,**validation(t,pr,ctx)))
        dump(a.root/'validation.json',dict(status='passed',checks=checks));print('SAVED_POWER_VALIDATION_PASSED',flush=True)
    else:run(a.root,spec,a.task)


if __name__=='__main__':main()
