"""Observable-covariance-first scoring of independently adapted full fits."""
import argparse, csv, html, json, math
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from .score import score, covariance, recovery
from .prepare import json_write


def components(d,ids,cells,genes,order=None):
    K=len(d['alpha']);order=np.arange(K) if order is None else order
    ci=np.repeat(np.arange(len(cells)),len(genes));gg=np.tile(genes,len(cells))
    B=d['loading'][ids[cells[ci]],gg,:]*d['alpha'];same=ci[:,None]==ci[None,:]
    spatial=[];nugget=[]
    for k in order:
        outer=np.outer(B[:,k],B[:,k])
        spatial.append(outer*d['zeta'][k]*d['kernels'][k][ci[:,None],ci[None,:]])
        nugget.append(outer*(1-d['zeta'][k])*same)
    return np.array(spatial),np.array(nugget),np.diag(d['sigma2'][gg])


def statistics(cube):
    import arviz as az
    import xarray as xr
    ds=xr.Dataset({'x':(('chain','draw','quantity'),cube)})
    result={k:np.asarray(fn(ds)['x']) for k,fn in dict(
        rhat=lambda d:az.rhat(d,method='rank'),bulk_ess=lambda d:az.ess(d,method='bulk'),
        tail_ess=lambda d:az.ess(d,method='tail'),mcse=lambda d:az.mcse(d,method='mean')).items()}
    return result


def finite_summary(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return dict(min=float(x.min()),median=float(np.median(x)),max=float(x.max())) if len(x) else None


def analyze(root, runs_override=None, output=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec=json.loads((root/'run-spec.json').read_text());inputs=root/'inputs'
    out=output or root/'analysis';out.mkdir(exist_ok=True,parents=True)
    data=dict(np.load(inputs/'data.npz'));truth=dict(np.load(inputs/'truth.npz'));bank=dict(np.load(inputs/'bank.npz'))
    cells,genes=bank['cells'],bank['genes'];ids=data['cell_id'];K=len(truth['alpha'])
    td=dict(truth,kernels=truth['kernels'][:,cells][:,:,cells])
    TS,TN,TE=components(td,ids,cells,genes);T=TS.sum(0)+TN.sum(0)+TE
    trueB=truth['loading']*truth['alpha'];tb=trueB.reshape(-1,K);trueF=truth['eta']/truth['alpha'][:,None]
    records={};failures={};pictures={'Truth':T};traceplots={}
    for arm in ('O','A'):
        runs=(runs_override or root/'runs')/arm;armout=out/arm;armout.mkdir(exist_ok=True)
        try:
            score(inputs,runs,armout)
            rec=next(x for x in json.loads((armout/'metrics.json').read_text()) if x['model']=='harmonic')
            if not rec.get('draws'):
                records[arm]=dict(status='No retained draws in final epoch',base=rec);continue
            M=np.load(armout/'harmonic-covariance.npz')['mean'];pictures[arm]=M
            probes=np.load(armout/'scoring-bank.npz');ii,jj=probes['rows'],probes['cols']
            err=M-T;normT=np.linalg.norm(T);rf=np.linalg.norm(err)/normT
            gf=err/(max(np.linalg.norm(err),1e-300)*normT)
            cosine=np.sum(M*T)/(np.linalg.norm(M)*normT)
            gc=T/(np.linalg.norm(M)*normT)-cosine*M/np.linalg.norm(M)**2
            sums=np.zeros((2,K,*T.shape));noise=np.zeros_like(T);count=0;drawerrors=[]
            chains=[];traces=[];mechanisms=[];telemetry=[];meanB=np.zeros_like(trueB);meanF=np.zeros_like(trueF)
            meanR=np.zeros((K,len(cells),len(cells)));native=[]
            for folder in sorted(runs.glob('harmonic-*')):
                if not (folder/'status.json').exists():continue
                status=json.loads((folder/'status.json').read_text());rows=[];mech=[];nat=[];chainmean=np.zeros_like(T)
                for f in sorted((folder/'draws').glob('sweep-*.npz')):
                    if '.tmp.' in f.name:continue
                    d=dict(np.load(f))
                    if int(d['epoch'])!=status['epoch']:continue
                    B=d['loading']*d['alpha'];F=d['eta']/d['alpha'][:,None]
                    b=B.reshape(-1,K);corr=tb.T@b/(np.linalg.norm(tb,axis=0)[:,None]*np.linalg.norm(b,axis=0)[None,:])
                    rr,order=linear_sum_assignment(-abs(corr));sg=np.sign(corr[rr,order]);sg[sg==0]=1
                    S,N,E=components(d,ids,cells,genes,order);C=S.sum(0)+N.sum(0)+E
                    independent,_=covariance(d['loading'],d['alpha'],d['zeta'],d['sigma2'],d['kernels'],ids,cells,genes)
                    np.testing.assert_allclose(C,independent,rtol=3e-13,atol=3e-12)
                    rows.append(np.r_[C[ii,jj],np.trace(C),np.linalg.norm(C),np.sum(gf*C),np.sum(gc*C)])
                    alignedB=B[:,:,order]*sg;alignedF=F[order]*sg[:,None]
                    norm=np.sum(alignedB**2,axis=(0,1));z=d['zeta'][order]
                    h=np.array([np.mean(d['kernels'][k]**2) for k in order])
                    mech.append(np.r_[d['sweep'],norm*z,norm*(1-z),z,d['tau'][order],
                        np.mean(d['phi'][:,order],axis=0),np.mean(d['sigma2']),h,
                        d['q'][order,1],abs(corr[rr,order])])
                    nat.append(np.r_[d['q'].ravel(),d['logn'],d['delta'],np.mean(d['sigma2'])])
                    meanB+=alignedB;meanF+=alignedF;meanR+=d['kernels'][order]
                    sums[0]+=S;sums[1]+=N;noise+=E;count+=1;chainmean+=C
                    drawerrors.append(recovery(C,T)['relative_frobenius'])
                if rows:
                    traces.append(np.array(rows));mechanisms.append(np.array(mech));native.append(np.array(nat))
                    chains.append(dict(name=folder.name,draws=len(rows),status=status,recovery=recovery(chainmean/len(rows),T)))
                events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
                trans=[x for x in events if x['event']=='transition'];prod=[x for x in trans if x['stage']=='production']
                telemetry.append(dict(chain=folder.name,status=status,transitions=len(trans),
                    all_divergences=sum(x['divergence'] for x in trans),production_divergences=sum(x['divergence'] for x in prod),
                    final_epoch_divergences=sum(x['divergence'] for x in prod if x['epoch']==status['epoch']),
                    final_epoch_transitions=sum(x['epoch']==status['epoch'] for x in prod),
                    depth_hits=sum(x['depth_cap'] for x in trans),leapfrogs=finite_summary([x['leapfrogs'] for x in trans]),
                    acceptance=finite_summary([x['acceptance'] for x in prod]),
                    rewarm_events=[x for x in events if x['event']=='rewarm_trigger'],
                    transition_seconds=sum(x['seconds'] for x in trans),
                    orbit_seconds=sum(x['total_seconds'] for x in events if x['event']=='orbit_update')))
            assert count==rec['draws']
            sums/=count;noise/=count;meanB/=count;meanF/=count;meanR/=count
            np.testing.assert_allclose(M,sums.sum(axis=(0,1))+noise,rtol=3e-13,atol=3e-12)
            factor=[];budget_contributions={}
            for k in range(K):
                factor.append(dict(factor=k+1,spatial=recovery(sums[0,k],TS[k]),nugget=recovery(sums[1,k],TN[k]),
                    total=recovery(sums[:,k].sum(0),TS[k]+TN[k]),correlation=recovery(meanR[k],td['kernels'][k]),
                    loading_mean_relative_error=float(np.linalg.norm(meanB[:,:,k]-trueB[:,:,k])/np.linalg.norm(trueB[:,:,k])),
                    paint_mean_relative_error=float(np.linalg.norm(meanF[k]-trueF[k])/np.linalg.norm(trueF[k]))))
                for j,label in enumerate(('spatial','nugget')):
                    target=TS[k] if j==0 else TN[k]
                    budget_contributions[f'{label}_factor_{k+1}']=float(np.sum((sums[j,k]-target)*err)/normT**2)
            budget_contributions['noise']=float(np.sum((noise-TE)*err)/normT**2)
            assert abs(sum(budget_contributions.values())-rf**2)<1e-10
            rec.update(mean_drawwise_rfrob=float(np.mean(drawerrors)),factor_covariances=factor,
                noise_recovery=recovery(noise,TE),signed_squared_rfrob_contributions=budget_contributions,
                contribution_definition='inner(component error, total error)/||true total||^2; signed terms sum to total RFrob squared',
                per_chain=chains,telemetry=telemetry)
            mechcols=['sweep']+[f'{name}_{k+1}' for name in ('spatial_power','nugget_power','zeta','tau','mean_phi') for k in range(K)]+['mean_noise']+[
                f'{name}_{k+1}' for name in ('correlation_energy','log_smoothing','loading_cosine') for k in range(K)]
            np.savez_compressed(armout/'mechanisms.npz',columns=mechcols,**{f'chain{i}':x for i,x in enumerate(mechanisms)})
            np.savez_compressed(armout/'component-means.npz',spatial=sums[0],nugget=sums[1],noise=noise,loading=meanB,paint=meanF,correlation=meanR)
            pooled=np.concatenate(mechanisms);rec['physical_and_nuisance_summary']={c:dict(mean=float(pooled[:,i].mean()),median=float(np.median(pooled[:,i])),q025=float(np.quantile(pooled[:,i],.025)),q975=float(np.quantile(pooled[:,i],.975))) for i,c in enumerate(mechcols) if c!='sweep'}
            complete=len(chains)==4 and all(x['status']['status']=='complete' and x['draws']==spec['recipe']['draws'] for x in chains)
            rec['all_four_completed']=complete;rec['comparison_adequate']=False
            if len(traces)>=2 and min(map(len,traces))>=20:
                m=min(map(len,traces));cube=np.array([x[-m:] for x in traces]);stats=statistics(cube)
                ms=statistics(np.array([x[-m:,1:] for x in mechanisms]));ns=statistics(np.array([x[-m:] for x in native]))
                np.savez_compressed(armout/'full-mixing.npz',traces=cube,**stats)
                rec['covariance_mixing']={k:finite_summary(v[:-2]) for k,v in stats.items()}
                rec['mechanism_mixing']={k:finite_summary(v) for k,v in ms.items()}
                rec['native_mixing']={k:finite_summary(v) for k,v in ns.items()}
                rec['rfrob_delta_method_mcse']=float(stats['mcse'][-2]);rec['cosine_delta_method_mcse']=float(stats['mcse'][-1])
                rec['mcse_scope']='Local linearization, ordered draws; conditional on exploration. Unequal/incomplete chains invalidate a resolved comparison.'
                rec['covariance_ess_per_cpu_second']=finite_summary(stats['bulk_ess'][:-2]/max(1.,rec['total_seconds']))
                rec['comparison_adequate']=bool(complete and np.all(stats['rhat'][:-2]<1.01) and np.all(stats['bulk_ess'][:-2]>=100))
                rec['mixing_screen']='Four completed chains; covariance-probe rank Rhat<1.01, bulk ESS>=100. Necessary screen, not proof of convergence.'
                rec['mechanism_mixing_by_quantity']={name:{k:float(v[i]) for k,v in ms.items()} for i,name in enumerate(mechcols[1:])}
            rec['temporal_windows']=[]
            # Matrix recovery is scored by chain above; window probe changes expose drift.
            for i,x in enumerate(traces):
                h=len(x)//2
                if h:rec['temporal_windows'].append(dict(chain=i,first_trace=float(x[:h,-4].mean()),second_trace=float(x[h:,-4].mean()),first_covariance_norm=float(x[:h,-3].mean()),second_covariance_norm=float(x[h:,-3].mean())))
            records[arm]=rec;traceplots[arm]=mechanisms
            json_write(armout/'full-results.json',rec)
        except Exception as e:
            import traceback
            failures[arm]=dict(error=repr(e),traceback=traceback.format_exc())
    comparison={}
    if all(records.get(a,{}).get('draws') for a in ('O','A')):
        o,a=records['O'],records['A'];ov=o['actual_inference_covariance']['relative_frobenius'];av=a['actual_inference_covariance']['relative_frobenius']
        comparison=dict(original_rfrob=ov,alternative_rfrob=av,alternative_minus_original=av-ov,
                        benchmark_context=.13,alternative_minus_contextual_benchmark=av-.13,
                        benchmark_caveat='Historical single-factor benchmark, not the same inferential problem.',
                        resolved_by_declared_screen=bool(o['comparison_adequate'] and a['comparison_adequate']))
        if all('rfrob_delta_method_mcse' in r for r in (o,a)):
            comparison['independent_arm_difference_mcse']=math.hypot(o['rfrob_delta_method_mcse'],a['rfrob_delta_method_mcse'])
    report=dict(source_commit=spec['source_commit'],results=records,comparison=comparison,failures=failures,
                scope=spec.get('scoring_scope','Same observed dataset; model-wide prior change; four independently adapted paired-start chains per arm. No generalization claim.'),
                truth_policy=spec.get('truth_policy','Alignment/scoring only. All scientific draws use the final retention epoch; earlier epochs are preserved.'),
                budget_policy='Fixed predeclared schedule and resource ceiling. No recovery-based extension.')
    json_write(out/'comparison.json',report)
    with (out/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['arm','draws','rfrob_of_mean','mean_drawwise_rfrob','cosine','mcse_rfrob','seconds','rewarms','all_four_complete','covariance_screen'])
        for a,r in records.items():
            if r.get('draws'):w.writerow([a,r['draws'],r['actual_inference_covariance']['relative_frobenius'],r['mean_drawwise_rfrob'],r['actual_inference_covariance']['covariance_cosine'],r.get('rfrob_delta_method_mcse'),r['total_seconds'],r['rewarm_count'],r['all_four_completed'],r['comparison_adequate']])
    fig,axes=plt.subplots(1,len(pictures),figsize=(5*len(pictures),4),squeeze=False);lim=np.quantile(abs(T),.995)
    for ax,(name,M) in zip(axes[0],pictures.items()):im=ax.imshow(M,cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set_title(name)
    fig.colorbar(im,ax=axes.ravel().tolist());fig.savefig(out/'covariance.png',dpi=160,bbox_inches='tight');fig.savefig(out/'covariance.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(14,12))
    for arm,chains in traceplots.items():
        for j,x in enumerate(chains):
            for k in range(K):
                for col,offset in enumerate((1,1+K,1+2*K)):
                    axes[k,col].plot(x[:,0],x[:,offset+k],color='C0' if arm=='O' else 'C1',alpha=.55,lw=.6,label=arm if j==0 else None)
    for k in range(K):
        for col,label in enumerate(('physical spatial power','physical nugget power','zeta')):axes[k,col].set_title(f'Factor {k+1}: {label}')
    axes[0,0].legend();fig.tight_layout();fig.savefig(out/'powers.png',dpi=160);plt.close(fig)
    text=['Full-model loading-prior comparison.']
    if comparison:
        text.append(f"Original RFrob(mean covariance): {comparison['original_rfrob']:.6f}; alternative: {comparison['alternative_rfrob']:.6f}.")
        text.append('Comparison passes the declared covariance mixing screen.' if comparison['resolved_by_declared_screen'] else 'The budget does not establish a resolved comparison: completion and/or covariance mixing screen failed. Retain the measured differences as provisional.')
        text.append('Consult factor, nugget, noise and geometry decomposition; lower spatial power alone is not success.')
    else:text.append('A paired recovery comparison is not yet available; see statuses and failures.')
    text.append('Good recovery is not convergence; poor recovery is not itself poor mixing. No automatic extensions.')
    (out/'RESULTS_FOR_REVIEW.txt').write_text('\n'.join(text)+'\n')
    page='<meta charset="utf-8"><title>Full BSFM prior comparison</title><style>body{font:16px system-ui;max-width:1200px;margin:30px auto}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>Full BSFM: original versus nugget-anchored hierarchy</h1>'
    page+='<p>'+html.escape(' '.join(text))+'</p><img src="covariance.png"><img src="powers.png">'
    page+='<p><a href="comparison.csv">Comparison table</a> · <a href="comparison.json">Complete metrics</a></p>'
    for arm in records:page+=f'<h2>Arm {arm}</h2><a href="{arm}/report.html">Recovery, coverage and figures</a><pre>'+html.escape(json.dumps(records[arm],indent=2))+'</pre>'
    page+='<pre>'+html.escape(json.dumps(failures,indent=2))+'</pre>'; (out/'report.html').write_text(page)
    print('FULL_COMPARISON_SCORED',comparison,failures,flush=True)
    if failures:raise RuntimeError('Scoring failure preserved in comparison.json')
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);args=ap.parse_args();analyze(args.root)
