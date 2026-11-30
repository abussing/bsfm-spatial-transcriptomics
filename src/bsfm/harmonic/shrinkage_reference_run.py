"""Run bounded quadrature diagnostics and report matched endpoint comparisons."""
import argparse,csv,hashlib,html,json,time
from pathlib import Path
import numpy as np
from scipy.stats import invgamma
from scipy.optimize import lsq_linear
from .scale_reference import mgp_reference,independent_reference,validate,PROBS
from .scale_audit import load,dump
from .score import recovery


def compare(a,b,S,noise,truth):
    delta={}
    for variable in ('scale','tau'):
        for stat in ('mean','quantiles'):
            x=np.array([v[variable][stat] for v in a['factors']]);y=np.array([v[variable][stat] for v in b['factors']])
            delta[variable+'_'+stat+'_max_relative']=float(np.max(abs(x-y)/abs(y)))
    delta['log_normalizer_absolute']=float(abs(a['log_normalizer']-b['log_normalizer']))
    def score(v):return recovery(np.einsum('k,kij->ij',[f['scale']['mean'] for f in v['factors']],S)+noise,truth)['relative_frobenius']
    delta['score_absolute']=abs(score(a)-score(b));return delta


def adequate(d,t):
    return all(d[x+'_mean_max_relative']<t['mean_relative_tolerance'] and d[x+'_quantiles_max_relative']<t['quantile_relative_tolerance'] for x in ('scale','tau')) and d['log_normalizer_absolute']<t['log_normalizer_tolerance'] and d['score_absolute']<t['score_absolute_tolerance']


def chain(spec,j):
    root=Path(spec['output_root']);out=root/'references'/f'chain-{j}';out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    data_path=root/f'endpoint-{j}.npz';e=load(data_path);cfg=spec['prior'];pr=spec['numeric_protocol']
    q,D=e['q'],e['D'];C,N=int(e['C']),int(e['N']);common=(q,D,C,N,cfg['a_phi'],cfg['b_phi'])
    levels=[];old=None;deltas=[]
    grids=list(zip(pr['mgp_steps'],pr['u_points'],[pr['T_bounds']]*3))
    grids.append((pr['mgp_steps'][-1],pr['u_points'][-1],pr['expanded_T_bounds']))
    for dt,nu,bounds in grids:
        new=mgp_reference(*common,cfg['old_shapes'],cfg['old_rates'],bounds,dt,nu)
        levels.append({k:v for k,v in new.items() if k!='densities'})
        if old is not None:deltas.append(compare(old,new,e['S'],e['noise'],e['truth']))
        old=new;dump(out/'progress.json',dict(completed_levels=len(levels),last_grid=new['grid'],elapsed=time.perf_counter()-start))
    old_good=adequate(deltas[-1],pr) and adequate(deltas[-2],pr)
    if not old_good:
        new=mgp_reference(*common,cfg['old_shapes'],cfg['old_rates'],pr['expanded_T_bounds'],.005,1601)
        deltas.append(compare(old,new,e['S'],e['noise'],e['truth']));old=new
        levels.append({k:v for k,v in new.items() if k!='densities'});old_good=adequate(deltas[-1],pr)
    independent=[]
    for order in pr['independent_orders']:independent.append(independent_reference(*common,cfg['new_shape'],cfg['new_rate'],order))
    nd=compare(independent[0],independent[1],e['S'],e['noise'],e['truth']);new=independent[-1]
    if not adequate(nd,pr):
        higher=independent_reference(*common,cfg['new_shape'],cfg['new_rate'],512)
        nd=compare(new,higher,e['S'],e['noise'],e['truth']);new=higher
    result=dict(chain=j,input_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),true_to_raw=e['order'],
        original_endpoint=recovery(e['S'].sum(0)+e['noise'],e['truth']),
        accuracy=dict(status='passed' if old_good and adequate(nd,pr) else 'unresolved',old_refinements=deltas,
            new_refinement=nd,tolerances=pr,old_grids=[v['grid'] for v in levels]),priors={})
    mats={}
    for name,r in [('old',old),('independent',new)]:
        means=np.array([f['scale']['mean'] for f in r['factors']]);cov=np.einsum('k,kij->ij',means,e['S'])+e['noise'];mats[name]=cov
        for k,f in enumerate(r['factors']):
            bounds=f['uniform_tail_bound'];assert bounds['mean_lower']<=means[k]<=bounds['mean_upper']
        result['priors'][name]={k:v for k,v in r.items() if k!='densities'}
        result['priors'][name]['covariance_recovery']=recovery(cov,e['truth'])
        densities={f'{key}_{k}':val for k,d in enumerate(r['densities']) for key,val in d.items()}
        np.savez_compressed(out/(name+'-densities.npz'),**densities)
    # Truth-assisted lower bound over all mean scales allowed by the uniform envelope.
    low=np.array([f['uniform_tail_bound']['mean_lower'] for f in old['factors']]);high=np.array([f['uniform_tail_bound']['mean_upper'] for f in old['factors']])
    X=e['S'].reshape(4,-1).T;y=(e['truth']-e['noise']).ravel();fit=lsq_linear(X,y,bounds=(low,high),tol=1e-12)
    if not fit.success:raise RuntimeError('Bounded oracle minimization failed')
    result['uniform_mean_box_oracle']=dict(weights=fit.x,recovery=recovery(np.einsum('k,kij->ij',fit.x,e['S'])+e['noise'],e['truth']),
        interpretation='Truth-assisted minimum error over the uniform conditional-mean envelope. Applies only with these frozen orbit quantities and unchanged local prior; not a full-model lower bound.')
    result['seconds']=time.perf_counter()-start;dump(out/'results.json',result);dump(out/'refinement-levels.json',levels)
    np.savez_compressed(out/'covariance-means.npz',**mats,original=e['S'].sum(0)+e['noise'],truth=e['truth'])
    print('SHRINKAGE_REFERENCE_COMPLETE',j,result['accuracy']['status'],flush=True)


def prior_summary(spec):
    cfg=spec['prior'];rng=np.random.default_rng(20261130);n=1000000
    delta=rng.gamma(np.array(cfg['old_shapes']),1/np.array(cfg['old_rates']),size=(n,4));old=1/np.cumprod(delta,axis=1)
    v=np.cumprod(np.array(cfg['old_rates'])/(np.array(cfg['old_shapes'])-1))
    newmean=cfg['new_rate']/(cfg['new_shape']-1);newquant=invgamma.ppf(PROBS,cfg['new_shape'],scale=cfg['new_rate'])
    quant=np.quantile(old,PROBS,axis=0).T
    half=np.array([np.quantile(x,PROBS,axis=0).T for x in np.array_split(old,2)])
    return dict(seed=20261130,old_prior_draws=n,raw_columns=np.arange(4),probabilities=PROBS,
        old_inverse_tau_means=v,old_inverse_tau_quantiles=quant,new_inverse_tau_mean=newmean,new_inverse_tau_quantiles=newquant,
        old_quantiles_half_sample_relative_difference=np.abs(half[0]-half[1])/quant,
        mean_matching_relative_error=abs(v.sum()-4*newmean)/v.sum(),
        total_expected_physical_coefficient_variance=float(v.sum()*cfg['b_phi']/(cfg['a_phi']-1)),
        interpretation='Means analytic; old prior quantiles from prior-only simulation; new quantiles analytic. No truth used. Matching means does not match typical scale or tails.')


def summarize(spec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(spec['output_root']);out=root/'report';out.mkdir(exist_ok=True)
    refs=[json.loads((root/'references'/f'chain-{j}'/'results.json').read_text()) for j in range(4)]
    endpoints=[json.loads((root/f'endpoint-{j}.json').read_text()) for j in range(4)]
    archive=json.loads((root/'archive.json').read_text());prior=prior_summary(spec);dump(out/'prior-calibration.json',prior)
    rows=[];scales=[]
    for j,r in enumerate(refs):
        rows.append([j,'Original endpoint',r['original_endpoint']['relative_frobenius'],r['original_endpoint']['covariance_cosine']])
        for name,v in r['priors'].items():
            s=v['covariance_recovery'];rows.append([j,name,s['relative_frobenius'],s['covariance_cosine']])
            inverse=np.argsort(r['true_to_raw'])
            for k,f in enumerate(v['factors']):
                for variable in ['scale','tau']:
                    x=f[variable];scales.append([j,name,k+1,int(inverse[k])+1,variable,x['mean'],x['median'],*x['interval50'],*x['interval95']])
    for filename,data,heads in [('comparison.csv',rows,['chain','calculation','relative_frobenius','cosine']),
        ('scale-and-tau.csv',scales,['chain','prior','raw_column','aligned_factor','variable','mean','median','q25','q75','q025','q975'])]:
        with (out/filename).open('w',newline='') as f:w=csv.writer(f);w.writerow(heads);w.writerows(data)
    fig,axes=plt.subplots(4,4,figsize=(15,12))
    for j,r in enumerate(refs):
        for k,raw in enumerate(r['true_to_raw']):
            ax=axes[j,k]
            for name,color in [('old','#426b9e'),('independent','#d96333')]:
                a=load(root/'references'/f'chain-{j}'/(name+'-densities.npz'))
                ax.plot(a[f'scale_{raw}'],a[f'scale_density_{raw}'],color=color,label=name)
            ax.axvline(1,color='black',ls=':',lw=1,label='Current scale')
            ax.axvline(endpoints[j]['oracle']['weights'][raw],color='#718e32',ls='--',lw=1,label='Endpoint oracle')
            if j==0:ax.set_title(f'Aligned factor {k+1}, raw {raw+1}')
            if k==0:ax.set_ylabel(f'Chain {j}: density')
            if j==3:ax.set_xlabel('Covariance multiplier t')
    axes[0,0].legend(fontsize=7);fig.suptitle('Frozen-state scale references; green oracle lines use truth only for evaluation');fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'scale-densities.{ext}',dpi=150)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(4)
    for offset,name,color in [(-.25,'Original endpoint','#666'),(0,'old','#426b9e'),(.25,'independent','#d96333')]:
        ax.bar(x+offset,[v[2] for v in rows if v[1]==name],.24,label=name,color=color)
    ax.set_xticks(x,[f'Endpoint {j}' for j in range(4)]);ax.set_ylabel('Relative Frobenius error');ax.legend();fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'covariance-comparison.{ext}',dpi=160)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5));pq=np.asarray(prior['old_inverse_tau_quantiles']);nq=prior['new_inverse_tau_quantiles']
    ax.errorbar(x-.05,pq[:,2],yerr=[pq[:,2]-pq[:,0],pq[:,4]-pq[:,2]],fmt='o',color='#426b9e',capsize=4,label='Old median, 95% interval')
    ax.errorbar(x+.05,np.full(4,nq[2]),yerr=np.array([[nq[2]-nq[0]]*4,[nq[4]-nq[2]]*4]),fmt='s',color='#d96333',capsize=4,label='Independent median, 95% interval')
    ax.scatter(x-.05,prior['old_inverse_tau_means'],marker='x',color='#426b9e',label='Old mean')
    ax.scatter(x+.05,[prior['new_inverse_tau_mean']]*4,marker='x',color='#d96333',label='Independent mean')
    ax.set_yscale('log');ax.set_xticks(x,np.arange(1,5));ax.set_xlabel('Raw sampler column');ax.set_ylabel('Inverse global precision');ax.legend(fontsize=8);fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'prior-calibration.{ext}',dpi=150)
    plt.close(fig)
    allgood=all(v['accuracy']['status']=='passed' for v in refs)
    delta=[v['priors']['independent']['covariance_recovery']['relative_frobenius']-v['priors']['old']['covariance_recovery']['relative_frobenius'] for v in refs]
    result=dict(prior=spec['prior'],comparison=rows,endpoints=refs,archive_groups=archive['groups'],new_minus_old_error=delta,numerical_accuracy_passed=allgood,
        recommendation='Do not launch a full-model pilot as an amplitude remedy: the independent prior did not consistently improve these frozen endpoint covariances.' if not all(x<0 for x in delta) else 'The independent prior improves all matched frozen endpoints; consider a bounded matched full-model pilot, without claiming a production fix.',
        scope='Four conditional problems from one dataset; all local/global shrinkage integrated. No full-model posterior or coverage claim. Archive reweighting cannot repair nonstationarity.')
    if not allgood:result['recommendation']='Numerical accuracy unresolved: do not draw a prior-comparison conclusion until the listed discrepancies are resolved.'
    dump(out/'results.json',result)
    def table(rows,heads):return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in heads)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
    doc='<!doctype html><meta charset="utf-8"><title>Post hoc shrinkage comparison</title><style>body{font:16px/1.5 system-ui;max-width:1300px;margin:30px auto;padding:0 20px;color:#203445}img{width:100%}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ccd}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>Post hoc global shrinkage comparison</h1>'
    doc+='<p>'+result['recommendation']+'</p><p>'+result['scope']+'</p><p>Actual old increment shapes: 2.1, 1.5, 1.5, 1.5; unit rates. New independent Gamma: shape 2.1, rate 3.75. Local Gamma(1.5, 1.5), fixed sharing 0.2, all other components unchanged.</p>'
    doc+='<h2>Matched endpoint results</h2>'+table([[x[0],x[1],f'{x[2]:.6f}',f'{x[3]:.6f}'] for x in rows],['Chain','Calculation','Relative Frobenius','Cosine'])+'<img src="covariance-comparison.png">'
    doc+='<h2>Scale densities</h2><p>Both references integrate all four scales and the complete local/global shrinkage hierarchy. Old-prior cross-factor dependence is retained by forward/backward integration. The likelihood is constant along each frozen orbit.</p><img src="scale-densities.png">'
    doc+='<h2>Prior calibration</h2><p>Analytic means are matched in total, not medians or tail behavior. Old quantiles use one million prior-only draws; new quantiles are analytic. These are raw columns, not truth-aligned factors.</p><img src="prior-calibration.png">'
    doc+='<h2>Archive overlap</h2><p>All 625 retained draws were weighted before covariance averaging. Weight ESS is distinct from MCMC ESS. These unconverged source chains cannot establish a new-prior posterior.</p>'+table([[k,v['diagnostics']['count'],v['diagnostics']['max_weight'],v['diagnostics']['weight_ess'],v['weighted_recovery']['relative_frobenius']] for k,v in archive['groups'].items()],['Group','Draws','Largest weight','Importance ESS','Exploratory weighted error'])
    doc+='<h2>Energy and uniform mean bounds</h2><p>For this fixed problem, D/518 &le; E[t] &le; D/318 under either global prior. These are conditional mean bounds, not draw bounds or full-model limits.</p>'
    erows=[]
    for e in endpoints:
        for raw in range(4):erows.append([e['chain'],raw+1,int(np.argsort(e['true_to_raw'])[raw])+1,*[round(e[key][raw],5) for key in ['A_loading','D','D_over_N','scale_log_derivative','mean_scale_lower','mean_scale_upper']],round(e['oracle']['weights'][raw],5)])
    doc+=table(erows,['Chain','Raw','Aligned','Loading energy','Paint energy','D/N','Scale derivative','Mean lower','Mean upper','Oracle t'])
    doc+='<h2>Accuracy and all summaries</h2><p><a href="scale-and-tau.csv">All scale/tau means, medians and intervals</a> | <a href="comparison.csv">Score table</a> | <a href="prior-calibration.json">Prior quantiles and Monte Carlo sensitivity</a> | <a href="../numerical-validation.json">New integration checks</a></p><details><summary>Complete numerical results and refinement errors</summary><pre>'+html.escape(json.dumps(result,indent=2))+'</pre></details>'
    (out/'report.html').write_text(doc,encoding='utf-8');print('SHRINKAGE_COMPARISON_COMPLETE',allgood,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--chain',type=int);p.add_argument('--validate',action='store_true');p.add_argument('--summarize',action='store_true')
    a=p.parse_args();spec=json.loads(a.spec.read_text())
    if a.validate:dump(Path(spec['output_root'])/'numerical-validation.json',validate())
    elif a.summarize:summarize(spec)
    else:chain(spec,a.chain)


if __name__=='__main__':main()
