"""Post-process bounded frozen harmonic chains; truth is evaluation only here."""
import argparse, csv, hashlib, html, json, time
from pathlib import Path
import numpy as np
import arviz as az
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .scale_audit import load, dump, components
from .score import recovery


def table(path, rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def mc(cube, names):
    """Rank diagnostics preserve the four distinct chains within one arm."""
    ds=xr.Dataset({'v':(('chain','draw','quantity'),cube)})
    arrays={'rhat':az.rhat(ds,method='rank')['v'].values,
            'ess_bulk':az.ess(ds,method='bulk')['v'].values,
            'ess_tail':az.ess(ds,method='tail')['v'].values,
            'mcse_mean':az.mcse(ds,method='mean')['v'].values}
    pooled=cube.reshape(-1,cube.shape[-1]);quant=np.quantile(pooled,[.025,.5,.975],axis=0)
    return [dict(quantity=n,mean=float(pooled[:,i].mean()),sd=float(pooled[:,i].std(ddof=1)),
                 lower=float(quant[0,i]),median=float(quant[1,i]),upper=float(quant[2,i]),
                 **{key:float(val[i]) for key,val in arrays.items()}) for i,n in enumerate(names)]


def telemetry(events):
    if not events:return {}
    e=np.array([x.get('energy',np.nan) for x in events]);ok=np.isfinite(e).all()
    return dict(transitions=len(events),divergences=sum(x['divergence'] for x in events),
        depth_hits=sum(x['depth_cap'] for x in events),acceptance_mean=float(np.mean([x['acceptance'] for x in events])),
        acceptance_min=float(min(x['acceptance'] for x in events)),leapfrogs_median=float(np.median([x['leapfrogs'] for x in events])),
        leapfrogs_max=max(x['leapfrogs'] for x in events),gradient_evaluations=sum(x['evaluations'] for x in events),
        transition_seconds=sum(x['seconds'] for x in events),movement_mean=float(np.mean([x['movement'] for x in events])),
        unmoved=sum(x['movement']==0 for x in events),bfmi=float(np.mean(np.diff(e)**2)/np.var(e)) if ok and len(e)>1 and np.var(e)>0 else None)


def run(root):
    tick=time.perf_counter();out=root/'analysis';out.mkdir(exist_ok=True)
    s=json.loads((root/'run-spec.json').read_text());k=s['raw_factor'];warm=s['initial_transitions'];draws=s['retained_transitions']
    for name,h in {**s['input_hashes'],**s['code_hashes']}.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
    # Truth is first accessed here, after the bounded sampling tasks have ended.
    a=load(root/'inputs/endpoint.npz');data=load(root/'inputs/data.npz');bank=load(root/'inputs/bank.npz')
    reduced=load(root/'inputs/reduced.npz');truth=load(root/'inputs/truth.npz')
    cells,genes=bank['cells'],bank['genes'];nc,ng=len(cells),len(genes);ci=np.repeat(np.arange(nc),ng);gg=np.tile(genes,nc)
    raw=a['loading'][data['cell_id'][cells[ci]],gg,k];outer=np.outer(raw,raw)
    other=reduced['S'].sum(0)-reduced['S'][k]+reduced['noise']
    fixed=other+outer*np.exp(a['logn'][k])*(ci[:,None]==ci[None,:]);T=reduced['truth']
    trueR=truth['kernels'][s['aligned_factor']-1][np.ix_(cells,cells)]
    # One immutable held-out scoring bank; same cell/gene ordering as prior audit.
    assert T.shape==(nc*ng,nc*ng)
    def expression(V):return fixed+outer*V[ci[:,None],ci[None,:]]
    initial_covariances=[]
    from .target import features,load_rule
    init=load(root/'inputs/initializations.npz');rule=load_rule(root/'inputs/rule.json')
    for label in ('learned','laml'):
        f=features(init[label+'_warped'],*rule);R=f@f.T;v=np.exp(init[label][0])*R[np.ix_(cells,cells)]
        C=expression(v);initial_covariances.append(C)
        # Independent covariance assembly checks physical units and nugget placement.
        K=np.exp(init[label][0])*R[np.ix_(cells,cells)]+np.exp(a['logn'][k])*np.eye(nc)
        independent=other+components(a['loading'],np.ones(len(a['q'])),np.array([K]*len(a['q'])),data['cell_id'],cells,genes)[0][k]
        np.testing.assert_allclose(C,independent,rtol=1e-12,atol=1e-12)
    chains={};chain_rows=[];phase_rows=[];mix_rows=[];families=[];arms={};figures=[]
    for task in s['tasks']:
        i=task['id'];folder=root/'chains'/f'chain-{i}';status=json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else {'status':'missing','completed':0,'retained':0}
        rec=dict(chain=i,start=task['start'],policy=task['policy'],seed=task['seed'],status=status['status'],completed=status['completed'],retained=status['retained'])
        if not (folder/'draws.npz').exists():chain_rows.append(rec);continue
        d=load(folder/'draws.npz');names=list(d['metric_names']);m={n:d['metrics'][:,j] for j,n in enumerate(names)}
        ev=[json.loads(x) for x in (folder/'transitions.jsonl').read_text().splitlines()]
        for phase,events in [('initial',[v for v in ev if not v['retained']]),('retained',[v for v in ev if v['retained']])]:
            phase_rows.append(dict(chain=i,start=task['start'],policy=task['policy'],phase=phase,**telemetry(events)))
        complete=status['status']=='complete' and status['retained']==draws and len(d['q'])==warm+draws+1
        row=dict(task=task,status=status,draws=d,metrics=m,events=ev,complete=complete)
        chains[i]=row;rec['total_seconds']=status['seconds']
        if len(d['correlation_bank']):
            it=d['bank_iterations'].astype(int);V=np.exp(d['q'][it,0,None,None])*d['correlation_bank']
            Csmean=expression(V.mean(0));score=recovery(Csmean,T);Cdraw=[]
            for R,v in zip(d['correlation_bank'],V):
                C=expression(v);r=recovery(C,T)
                Cdraw.append([np.trace(C),np.linalg.norm(C),r['relative_frobenius'],r['covariance_cosine'],recovery(R,trueR)['relative_frobenius']])
            Cdraw=np.asarray(Cdraw);row.update(V=V,Cmean=Csmean,covtraces=Cdraw)
            rec.update(RFrob_of_mean_covariance=score['relative_frobenius'],cosine_of_mean_covariance=score['covariance_cosine'],
                       mean_draw_RFrob=float(Cdraw[:,2].mean()),mean_h=float(m['h'][it].mean()),mean_S=float(m['S'][it].mean()))
            np.savez_compressed(out/f'chain-{i}-covariance.npz',mean=Csmean,mean_vsR=V.mean(0),covariance_traces=Cdraw,
                                names=['trace','norm','draw_RFrob','draw_cosine','correlation_bank_RFrob'])
        chain_rows.append(rec)
    table(out/'chains.csv',chain_rows);table(out/'transition-phases.csv',phase_rows)
    if not chains:
        dump(out/'summary.json',dict(complete=False,chains=chain_rows,error='No chain draws available; inspect gate and job logs.'))
        (out/'report.html').write_text('<h1>No chain draws available</h1><p>Inspect validation.json and job logs. No automatic replacement.</p>')
        (root/'RESULTS_FOR_REVIEW.txt').write_text('No chain draws available; inspect validation and job logs. No automatic replacement or extension.\n')
        return
    scientific=['h','S','zeta','smoothing','log_likelihood','total_target','distance_learned','distance_laml','mean_offdiagonal_correlation']+[f'R_entry_{i}' for i in range(len(s['correlation_entries']))]
    native=['log_vs','log_smoothing','affine_v0','affine_v1','affine_v2']+[f'beta_{i}' for i in range(20)]
    covnames=['covariance_trace','covariance_norm','draw_RFrob','draw_cosine','correlation_bank_RFrob']
    for policy in ('inherited','fresh'):
        group=[chains[t['id']] for t in s['tasks'] if t['policy']==policy and t['id'] in chains]
        if len(group)!=4 or not all(c['complete'] for c in group):
            arms[policy]={'status':'incomplete; no four-chain convergence claim'};continue
        cube=np.array([np.column_stack([c['metrics'][n][warm+1:] for n in scientific]+[c['draws']['q'][warm+1:,j] for j in range(25)]+[c['covtraces'][:,j] for j in range(5)]) for c in group])
        names=scientific+native+covnames;stats=mc(cube,names);seconds=sum(c['status']['seconds'] for c in group)
        for r in stats:r.update(policy=policy,ess_bulk_per_total_cpu_wall_second=r['ess_bulk']/seconds)
        mix_rows+=stats
        V=np.array([c['V'] for c in group]);meanV=V.mean((0,1));Cmean=expression(meanV);rec=recovery(Cmean,T)
        # Direct per-draw averaging, never mean(power)*mean(correlation).
        np.testing.assert_allclose(Cmean,np.mean([c['Cmean'] for c in group],axis=0),rtol=1e-12,atol=1e-12)
        grad=(Cmean-T)/(np.linalg.norm(T)*np.linalg.norm(Cmean-T))
        cos=rec['covariance_cosine'];gc=T/(np.linalg.norm(Cmean)*np.linalg.norm(T))-cos*Cmean/np.linalg.norm(Cmean)**2
        # Contract gene indices before the Monte Carlo dot products, exactly.
        contract=lambda g:(g*outer).reshape(nc,ng,nc,ng).sum((1,3))
        projections=np.stack([np.einsum('cdij,ij->cd',V,contract(g)) for g in (grad,gc)],axis=-1)
        delta=mc(projections,['RFrob_mean_delta','cosine_mean_delta'])
        vstats=mc(V.reshape(4,draws,nc*nc),[f'V_{i}_{j}' for i in range(nc) for j in range(nc)])
        vmc=np.array([v['mcse_mean'] for v in vstats]).reshape(nc,nc);cmc=abs(outer)*vmc[ci[:,None],ci[None,:]]
        naive=np.mean([np.exp(c['draws']['q'][warm+1:,0]).mean() for c in group])*np.mean([c['draws']['correlation_bank'].mean(0) for c in group],axis=0)
        arms[policy]=dict(status='complete',chains=4,retained_per_chain=draws,
            RFrob_of_mean_covariance=rec['relative_frobenius'],cosine_of_mean_covariance=cos,
            mean_draw_RFrob=float(np.mean([c['covtraces'][:,2].mean() for c in group])),
            RFrob_mean_linearized_MCSE=delta[0]['mcse_mean'],cosine_mean_linearized_MCSE=delta[1]['mcse_mean'],
            covariance_entry_MCSE_rms=float(np.sqrt(np.mean(cmc**2))),covariance_entry_MCSE_max=float(cmc.max()),
            difference_from_incorrect_product_of_means=float(np.linalg.norm(meanV-naive)/np.linalg.norm(meanV)),
            total_chain_seconds=seconds,max_chain_seconds=max(c['status']['seconds'] for c in group),
            scientific_rhat_max=max(r['rhat'] for r in stats if r['quantity'] in scientific+covnames),
            native_rhat_max=max(r['rhat'] for r in stats if r['quantity'] in native),
            mcse_scope='Conditional on exploration attained; not bias, model uncertainty, or between-basin error. Rhat disagreement invalidates a stationarity reading.')
        table(out/f'{policy}-covariance-entry-diagnostics.csv',vstats)
        np.savez_compressed(out/f'{policy}-covariance.npz',mean=Cmean,mean_vsR=meanV,entry_mcse=cmc,truth=T,
                            linearized_recovery_projections=projections,diagnostic_traces=cube,names=names)
        for start in ('learned','laml'):
            ix=[i for i,c in enumerate(group) if c['task']['start']==start];rows=mc(cube[ix],names)
            for r in rows:r.update(policy=policy,start=start)
            families+=rows
    table(out/'mixing.csv',mix_rows);table(out/'start-family-summaries.csv',families)
    # All initial states and transitions are included in trace plots.
    colors={'learned':'#1764ac','laml':'#d16b19'}
    tracekeys=['h','S','zeta','smoothing','log_likelihood','total_target','distance_learned','distance_laml']
    def savefig(fig,name):
        fig.savefig(out/(name+'.png'),dpi=170,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig);figures.append(name)
    for policy in ('inherited','fresh'):
        group=[c for c in chains.values() if c['task']['policy']==policy]
        fig,axes=plt.subplots(4,2,figsize=(13,12),sharex=True)
        for ax,key in zip(axes.ravel(),tracekeys):
            for c in group:
                task=c['task'];ax.plot(c['metrics']['iteration'],c['metrics'][key],color=colors[task['start']],alpha=.8,lw=.7,
                    ls='-' if task['replicate']==0 else '--',label=f"{task['start']} {task['replicate']+1}")
            ax.axvline(warm+.5,color='black',ls=':',lw=1);ax.set_ylabel(key);ax.grid(alpha=.15)
        axes[0,0].legend(fontsize=8);fig.suptitle(policy+' tuning: initial transitions left of dotted line');savefig(fig,policy+'-traces')
        fig,axes=plt.subplots(3,2,figsize=(13,9),sharex=True)
        for ax,key in zip(axes.ravel(),['acceptance','leapfrogs','energy','max_energy_error','evaluations','movement']):
            for c in group:
                ev=c['events'];task=c['task'];x=[v['iteration'] for v in ev];y=[v.get(key,np.nan) for v in ev]
                ax.plot(x,y,lw=.6,alpha=.75,color=colors[task['start']],ls='-' if task['replicate']==0 else '--')
                div=[v for v in ev if v['divergence']];ax.scatter([v['iteration'] for v in div],[v.get(key,np.nan) for v in div],s=12,color='red',zorder=4)
            ax.axvline(warm+.5,color='black',ls=':',lw=1);ax.set_ylabel(key)
            if key=='max_energy_error':ax.set_yscale('symlog',linthresh=1)
        fig.suptitle(policy+' NUTS diagnostics; red marks divergences');savefig(fig,policy+'-nuts')
        for fields,prefix in [(native,'native'),([n for n in next(iter(chains.values()))['metrics'] if n.startswith('prior_')],'prior')]:
            ncol=5 if prefix=='native' else 2;nrow=int(np.ceil(len(fields)/ncol));fig,axes=plt.subplots(nrow,ncol,figsize=(15,2*nrow),sharex=True,squeeze=False)
            for j,(ax,key) in enumerate(zip(axes.ravel(),fields)):
                for c in group:
                    y=c['draws']['q'][:,j] if prefix=='native' else c['metrics'][key];task=c['task']
                    ax.plot(c['metrics']['iteration'],y,color=colors[task['start']],lw=.5,alpha=.8,ls='-' if task['replicate']==0 else '--')
                ax.set_title(key,fontsize=8);ax.axvline(warm+.5,color='black',ls=':',lw=.7)
            for ax in axes.ravel()[len(fields):]:ax.axis('off')
            fig.suptitle(policy+' '+prefix+' traces');savefig(fig,policy+'-'+prefix)
    fig,axes=plt.subplots(2,2,figsize=(11,7))
    for row,policy in enumerate(('inherited','fresh')):
        for col,key in enumerate(('h','S')):
            for c in chains.values():
                if c['task']['policy']!=policy:continue
                vals=c['metrics'][key][warm+1:]
                if not len(vals):continue
                x=np.sort(vals);axes[row,col].plot(x,np.arange(1,len(x)+1)/len(x),color=colors[c['task']['start']],ls='-' if c['task']['replicate']==0 else '--',label=f"{c['task']['start']} {c['task']['replicate']+1}")
            axes[row,col].set(xlabel=key,ylabel=policy+' retained ECDF');axes[row,col].legend(fontsize=8)
    savefig(fig,'retained-distributions')
    matrices=[T,*initial_covariances]+[load(out/(p+'-covariance.npz'))['mean'] for p in ('inherited','fresh') if (out/(p+'-covariance.npz')).exists()]
    labels=['Truth (evaluation)','Saved learned start','Privileged LAML start']+[p+' retained mean' for p in ('inherited','fresh') if (out/(p+'-covariance.npz')).exists()]
    fig,axes=plt.subplots(1,len(matrices),figsize=(3.5*len(matrices),3.4));lim=np.quantile(abs(T),.99)
    for ax,C,label in zip(axes,matrices,labels):
        im=ax.imshow(C,cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set_title(label,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(im,ax=list(axes),shrink=.7,label='Covariance (scale clipped at truth 99th percentile)');savefig(fig,'covariance-means')
    allcomplete=len(chains)==8 and all(c['complete'] for c in chains.values())
    # Do not claim posterior mass from heights or acceptance, even if threshold checks pass.
    verdict='Incomplete bounded experiment: preserve failures/partial draws; no automatic replacement or extension.'
    if allcomplete:
        good={p:arms[p]['scientific_rhat_max']<1.01 and min(r['ess_bulk'] for r in mix_rows if r['policy']==p and r['quantity'] in scientific+covnames)>100 for p in arms}
        if good.get('fresh') and not good.get('inherited'):
            verdict='Fresh adaptation gives better agreement of scientific summaries than inherited tuning in this frozen conditional. Inspect MCSE and start-family traces before attributing all disagreement to tuning.'
        elif all(good.values()):
            verdict='Both tuning policies pass the declared local scientific-summary Rhat/ESS checks. Compare arm distributions and initial trajectories; this finite same-algorithm experiment is not a certified posterior reference.'
        else:verdict='Exploration remains unresolved within the declared budget. Scientific-summary convergence checks do not establish that the chains forgot their starts; point target heights do not determine regional mass.'
    failures=sum(r.get('divergences',0) for r in phase_rows if r['phase']=='retained')
    if failures:verdict+=f' There were {failures} retained divergences, which qualify posterior interpretation.'
    report=dict(source_commit=s['source_commit'],complete=allcomplete,verdict=verdict,arms=arms,chains=chain_rows,
                transitions=phase_rows,truth_policy='Only this post-processing stage reads truth; no tuning/stopping uses recovery.',
                budget='Eight chains only; 500 initial + 500 retained each; no continuation, automatic retuning or production change.',seconds=time.perf_counter()-tick)
    dump(out/'summary.json',report)
    review='FROZEN NATIVE GEOMETRY DIAGNOSTIC\n\n'+verdict+'\n\n'+json.dumps(arms,indent=2)+'\n\n'+report['budget']+'\nTruth-paint LAML supplied a privileged diagnostic initialization. It was not a blind fit.\nCovariance means average each draw of vs*R before adding fixed nugget, other factors and noise.\nMCSE concerns Monte Carlo error conditional on attained exploration, not bias or missed basins.\n'
    (root/'RESULTS_FOR_REVIEW.txt').write_text(review)
    page='<meta charset="utf-8"><title>Frozen harmonic geometry exploration</title><style>body{font:16px system-ui;max-width:1400px;margin:30px auto;padding:15px}img{max-width:100%}pre{white-space:pre-wrap}td,th{padding:6px;border-bottom:1px solid #ccc}</style><h1>Frozen harmonic geometry exploration</h1>'
    page+='<p>'+html.escape(verdict)+'</p><p>Endpoint 1, raw factor 0 (aligned factor 2); unchanged 25-dimensional target. Every initial transition is shown. No full Gibbs updates. The two tuning arms are analyzed separately.</p>'
    page+='<p>LAML is a disclosed true-paint, privileged initialization. Truth otherwise enters evaluation only. Correlation projection h=0 and h=1 identify the two initial geometries; h is not a probability and is not clipped.</p>'
    for fname in ['chains.csv','transition-phases.csv','mixing.csv','start-family-summaries.csv','summary.json']:
        page+=f'<a href="{fname}">{fname}</a> &nbsp; '
    page+='<pre>'+html.escape(json.dumps(arms,indent=2))+'</pre>'
    for fig in figures:page+=f'<h2>{fig.replace("-"," ")}</h2><a href="{fig}.pdf">PDF</a><img src="{fig}.png">'
    page+='<p>Covariance recovery uses the established 40-cell by 6-gene Cartesian bank. Covariance entry MCSE and delta-method recovery MCSE assume adequate exploration; disagreement between chains limits their interpretation. No automatic extension follows this report.</p>'
    (out/'report.html').write_text(page)
    (root/'report.html').write_text('<meta http-equiv="refresh" content="0;url=analysis/report.html"><a href="analysis/report.html">Open report</a>')
    print('FROZEN_ANALYSIS_COMPLETE',allcomplete,time.perf_counter()-tick,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
