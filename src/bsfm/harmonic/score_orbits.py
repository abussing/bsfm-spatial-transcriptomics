"""Automatic paired-continuation scoring; truth is used only in this module."""
import argparse,json,time
from pathlib import Path
import numpy as np
import arviz as az
import xarray as xr
from scipy.optimize import linear_sum_assignment
from .score import score,covariance,recovery
from .prepare import json_write


def finite_summary(a):
    x=np.asarray(a);x=x[np.isfinite(x)]
    return dict(min=float(x.min()),median=float(np.median(x)),max=float(x.max())) if len(x) else {'status':'no finite values'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--milestone',type=int,default=200)
    a=p.parse_args();spec=json.loads(a.spec.read_text());root=Path(spec['remote_root']);inputs=Path(spec['inputs'])
    out=root/'reports'/f'sweep-{a.milestone:04d}';out.mkdir(parents=True,exist_ok=True)
    data=dict(np.load(inputs/'data.npz'));truth=dict(np.load(inputs/'truth.npz'));bank=dict(np.load(inputs/'bank.npz'))
    cells,genes=bank['cells'],bank['genes'];ids=data['cell_id'];types=np.repeat(ids[cells],len(genes))
    trueB=truth['loading']*truth['alpha'];tb=trueB.reshape(-1,len(truth['alpha']))
    results={};failures={}
    for arm in ('control','orbits'):
        runs=root/'runs'/arm;armout=out/arm
        try:
            score(inputs,runs,armout)
            base=[r for r in json.loads((armout/'metrics.json').read_text()) if r['model']=='harmonic'][0]
            if not base.get('draws'):raise ValueError('No continuation draws')
            saved=dict(np.load(armout/'harmonic-covariance.npz'));mean=saved['mean']
            sb=dict(np.load(armout/'scoring-bank.npz'));T=sb['truth_covariance'];ii,jj=sb['rows'],sb['cols']
            normT=np.linalg.norm(T);normM=np.linalg.norm(mean);dif=mean-T
            gf=dif/(normT*np.linalg.norm(dif));cos=np.sum(mean*T)/(normM*normT)
            gc=T/(normM*normT)-cos*mean/normM**2
            chaintraces=[];mechanism=[];telemetry=[];statuses=[]
            factor_sum=np.zeros((len(truth['alpha']),*T.shape));factor_count=0
            for folder in sorted(runs.glob('harmonic-*')):
                if not (folder/'status.json').exists():continue
                status=json.loads((folder/'status.json').read_text());statuses.append(status);rows=[];mech=[]
                for f in sorted((folder/'draws').glob('sweep-*.npz')):
                    with np.load(f) as d:
                        if int(d['epoch'])!=status['epoch'] or int(d['sweep'])>a.milestone:continue
                        C,_=covariance(d['loading'],d['alpha'],d['zeta'],d['sigma2'],d['kernels'],ids,cells,genes)
                        cross=C[np.ix_(types==0,types==1)]
                        rows.append(np.r_[C[ii,jj],np.trace(C),np.linalg.norm(C),np.sqrt(np.mean(cross**2)),np.sum(gf*C),np.sum(gc*C)])
                        B=(d['loading']*d['alpha']).reshape(tb.shape)
                        corr=tb.T@B/(np.linalg.norm(tb,axis=0)[:,None]*np.linalg.norm(B,axis=0)[None,:])
                        rr,order=linear_sum_assignment(-abs(corr));sg=np.sign(corr[rr,order])
                        aligned=B[:,order]*sg
                        mixing=np.linalg.lstsq(tb,aligned,rcond=None)[0]
                        norms=np.linalg.norm(aligned,axis=0);z=d['zeta'][order]
                        mech.append(np.r_[int(d['sweep']),norms,z,d['tau'][order],norms**2*z,norms**2*(1-z),mixing.ravel()])
                        components=[]
                        for k in order:
                            ck,_=covariance(d['loading'][:,:,k:k+1],d['alpha'][k:k+1],d['zeta'][k:k+1],np.zeros_like(d['sigma2']),d['kernels'][k:k+1],ids,cells,genes)
                            components.append(ck)
                        factor_sum+=np.asarray(components);factor_count+=1
                if rows:chaintraces.append(np.array(rows));mechanism.append(np.array(mech))
                events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
                tr=[v for v in events if v['event']=='transition' and v.get('stage')=='production' and v.get('sweep',0)<a.milestone]
                orbit=[v for v in events if v['event']=='orbit_update' and v['sweep']<=a.milestone]
                telemetry.append(dict(chain=folder.name,transitions=len(tr),divergences=sum(v['divergence'] for v in tr),
                    leapfrogs=finite_summary([v['leapfrogs'] for v in tr]),depth_caps=sum(v['depth_cap'] for v in tr),
                    acceptance=finite_summary([v['acceptance'] for v in tr]),orbit_seconds=sum(v['total_seconds'] for v in orbit),
                    orbit_blocks=len(orbit),max_expression_error=max([v['expression_relative_error'] for v in orbit],default=0.)))
            record=dict(primary=base,telemetry=telemetry,all_chains_reached_milestone=all(v['sweeps']>=a.milestone for v in statuses) and len(statuses)==4,
                analysis_window=f'New continuation sweeps 1 through {a.milestone}; latest frozen retention epoch only; no truth-selected exclusion',
                interpretability='Continuation endpoints not certified stationary. Epoch resets or failed/missing chains prevent a clean matched comparison.')
            blocks={}
            for c in range(2):
                for d in range(c,2):
                    ix=np.ix_(types==c,types==d);blocks[f'{c}-{d}']=recovery(mean[ix],T[ix])
            record['cell_type_blocks']=blocks
            mean_factors=factor_sum/factor_count;factor_results=[]
            for k in range(len(mean_factors)):
                ct,_=covariance(truth['loading'][:,:,k:k+1],truth['alpha'][k:k+1],truth['zeta'][k:k+1],np.zeros_like(truth['sigma2']),truth['kernels'][k:k+1,cells][:,:,cells],ids,cells,genes)
                factor_results.append(recovery(mean_factors[k],ct))
            record['factor_covariance_recovery_sign_permutation_only']=factor_results
            if len(chaintraces)>=2 and min(map(len,chaintraces))>=20:
                m=min(map(len,chaintraces));cube=np.array([x[-m:] for x in chaintraces]);ds=xr.Dataset({'probe':(('chain','draw','quantity'),cube)})
                stats={
                    'rhat':az.rhat(ds,method='rank')['probe'].values,
                    'ess_bulk':az.ess(ds,method='bulk')['probe'].values,
                    'ess_tail':az.ess(ds,method='tail')['probe'].values,
                    'mcse_mean':az.mcse(ds,method='mean')['probe'].values,
                    'mcse_lower':az.mcse(ds,method='quantile',prob=.025)['probe'].values,
                    'mcse_upper':az.mcse(ds,method='quantile',prob=.975)['probe'].values}
                pooled=cube.reshape(-1,cube.shape[-1]);lo,hi=np.quantile(pooled,[.025,.975],axis=0)
                np.savez_compressed(armout/'extended-metrics.npz',traces=cube,lower=lo,upper=hi,**stats)
                np.savez_compressed(armout/'mechanism-traces.npz',**{f'chain{j}':v for j,v in enumerate(mechanism)})
                record['extended_mixing']={k:finite_summary(v) for k,v in stats.items()}
                record['matched_chains']=len(cube);record['matched_draws']=m
                record['posterior_mean_recovery_delta_method_mcse']=dict(relative_frobenius=float(stats['mcse_mean'][-2]),covariance_cosine=float(stats['mcse_mean'][-1]),
                    caveat='Linearized Monte Carlo error conditional on the explored chains; not bias or basin uncertainty')
                record['ess_per_total_cpu_second']=finite_summary(stats['ess_bulk']/max(1.,base['total_seconds']))
            else:record['extended_mixing']={'status':'Too few chains/draws'}
            results[arm]=record;json_write(armout/'comparison-metrics.json',record)
        except Exception as exc:
            import traceback
            failures[arm]=dict(error=repr(exc),traceback=traceback.format_exc())
    differences={}
    if set(results)=={'control','orbits'}:
        for key in ('relative_frobenius','covariance_cosine'):
            differences[key]=results['orbits']['primary']['actual_inference_covariance'][key]-results['control']['primary']['actual_inference_covariance'][key]
    report=dict(milestone=a.milestone,source_commit=spec['source_commit'],results=results,failures=failures,treatment_minus_control=differences,
        primary_scoring='Posterior mean of actual inference covariances, existing fixed bank; intervals, Rhat, ESS, MCSE, costs and mechanisms',
        truth_policy='Evaluation only; no truth-based stopping or further-run authorization',next_budget='Stop at 200 for review. Up to 300 further sweeps requires a named MC-uncertainty question.')
    json_write(out/'comparison.json',report)
    import html
    text='<meta charset="utf-8"><title>Matched orbit continuations</title><style>body{font:16px system-ui;max-width:1200px;margin:30px auto}pre{white-space:pre-wrap}</style><h1>Matched loading/paint orbit continuations</h1>'
    text+='<p>Four paired saved states; unchanged harmonic NUTS and priors. New continuation output only. No claim of convergence from a resource milestone.</p>'
    for arm,rec in results.items():
        text+=f'<h2>{arm}</h2><a href="{arm}/report.html">Covariance figures and original scoring</a><pre>'+html.escape(json.dumps(rec,indent=2))+'</pre>'
    text+='<pre>'+html.escape(json.dumps(failures,indent=2))+'</pre>'
    (out/'report.html').write_text(text)
    print('AUTOMATIC_COMPARISON_COMPLETE',str(out),list(failures),flush=True)
    if failures:raise RuntimeError('Some comparison arms could not be scored; see comparison.json')


if __name__=='__main__':main()
