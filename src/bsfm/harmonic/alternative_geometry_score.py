"""Direct-draw comparison of two frozen conditionals; never importance weights."""
import argparse, hashlib, html, json, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .alternative_geometry import prepare
from .frozen_geometry_score import mc, table, telemetry
from .geometry_reweight_score import mean_uncertainty
from .scale_audit import load, dump, components
from .target import features, load_rule
from .score import recovery


def check_hashes(root, hashes):
    for name, value in hashes.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value,name


def run(root,preflight=False):
    started=time.perf_counter();out=root/('preflight-analysis' if preflight else 'analysis');out.mkdir(exist_ok=True)
    target,c=prepare(root);s=c['spec'];parent=Path(s['original_root'])
    check_hashes(parent,s['original_comparison_hashes'])
    original_spec=json.loads((parent/'run-spec.json').read_text())
    a=c['endpoint'];bank=c['bank'];data=c['data'];k=s['raw_factor'];warm=s['initial_transitions']
    # Truth enters only this post-sampling scoring process.
    truth=load(root/'inputs/truth.npz');reduced=load(root/'inputs/reduced.npz')
    cells,genes=bank['cells'],bank['genes'];nc,ng=len(cells),len(genes)
    ci=np.repeat(np.arange(nc),ng);gg=np.tile(genes,nc)
    raw=a['loading'][data['cell_id'][cells[ci]],gg,k];outer=np.outer(raw,raw)
    nugget=outer*np.exp(a['logn'][k])*(ci[:,None]==ci[None,:])
    fixed=reduced['S'].sum(0)-reduced['S'][k]+reduced['noise']+nugget
    trueC=reduced['truth'];trueFactor=reduced['true_components'][s['aligned_factor']-1]
    trueR=truth['kernels'][s['aligned_factor']-1]
    rule=load_rule(root/'inputs/rule.json');n=len(trueR);vn=np.exp(target.nugget)
    expression=lambda V:fixed+outer*V[ci[:,None],ci[None,:]]
    factor=lambda V:nugget+outer*V[ci[:,None],ci[None,:]]
    contract=lambda g:(g*outer).reshape(nc,ng,nc,ng).sum((1,3))
    # Independent convention check against established component constructor.
    q=c['initializations']['learned'];Rb=c['references'][0][np.ix_(cells,cells)]
    Ck=np.exp(q[0])*Rb+vn*np.eye(nc)
    independent=components(a['loading'],np.ones(len(a['q'])),np.array([Ck]*len(a['q'])),data['cell_id'],cells,genes)[0][k]
    np.testing.assert_allclose(factor(np.exp(q[0])*Rb),independent,rtol=1e-12,atol=1e-12)
    chains={};phase_rows=[];chain_rows=[];group_rows=[];mix_rows=[];figures=[]
    native=['log_vs','log_smoothing']+[f'affine_v{i}' for i in range(3)]+[f'beta_{i}' for i in range(20)]
    scientific=['S','N','zeta','smoothing','h','distance_learned','distance_laml',
        'log_likelihood','original_total_target','alternative_total_target','loading_prior_change',
        'original_loading_prior','alternative_loading_prior','mean_offdiagonal_correlation']
    scientific += ['prior_'+x for x in target.parts(q,target.nugget) if not x.startswith('loading_')]
    scientific += [f'R_entry_{j}' for j in range(len(s['correlation_entries']))]
    scientific += [f'C_entry_{j}' for j in range(len(s['covariance_entries']))]
    scientific += ['draw_correlation_RFrob','draw_expression_RFrob','draw_factor2_RFrob','draw_expression_cosine']
    def Rof(q):
        z=target.geometry(q)[0];f=features(z,*rule);return f@f.T
    def savefig(fig,name):
        for ext in ('png','pdf'):fig.savefig(out/(name+'.'+ext),dpi=160,bbox_inches='tight')
        plt.close(fig);figures.append(name)
    tasks=[('original',parent,t) for t in original_spec['tasks'] if t['policy']=='fresh']
    tasks += [('alternative',root,t) for t in s['tasks']]
    for arm,base,task in tasks:
        folder=base/'chains'/f"chain-{task['id']}";status_path=folder/'status.json'
        status=json.loads(status_path.read_text()) if status_path.exists() else dict(status='missing',retained=0,completed=0)
        key=f"{arm}-{task['id']}";rec=dict(arm=arm,chain=task['id'],start=task['start'],seed=task['seed'],**status)
        rec.pop('task',None);chain_rows.append(rec)
        if not (folder/'draws.npz').exists():continue
        d=load(folder/'draws.npz');it=d['bank_iterations'].astype(int);q=d['q'][it]
        m={name:d['metrics'][:,j] for j,name in enumerate(d['metric_names'])}
        events=[json.loads(line) for line in (folder/'transitions.jsonl').read_text().splitlines()]
        for phase in ('warmup','retained'):
            selected=[e for e in events if e['retained']==(phase=='retained')]
            phase_rows.append(dict(arm=arm,chain=task['id'],start=task['start'],phase=phase,**telemetry(selected)))
        original_loading=m['prior_loading_normalization']+m['prior_loading_quadratic']
        if arm=='original':
            delta=np.array([target.correction(qq)[0] for qq in d['q']])
            m.update(original_total_target=m['total_target'],alternative_total_target=m['total_target']+delta,
                loading_prior_change=delta,original_loading_prior=original_loading,alternative_loading_prior=original_loading+delta)
        else:m['alternative_total_target']=m['total_target']
        row=dict(task=task,arm=arm,d=d,metrics=m,q=q,iterations=it,events=events,status=status,folder=folder)
        chains[key]=row
        if not len(it):continue
        assert len(it)==len(d['correlation_bank'])
        vs=np.exp(q[:,0]);V=vs[:,None,None]*d['correlation_bank'];sumR=np.zeros((n,n));sumSR=np.zeros((n,n))
        perdraw=[];groups={}
        edges=np.asarray(s['smoothing_log_edges'],float)
        for j,qq in enumerate(q):
            R=Rof(qq);np.testing.assert_allclose(R[np.ix_(cells,cells)],d['correlation_bank'][j],rtol=0,atol=1e-10)
            sumR+=R;sumSR+=c['norm']*vs[j]*R;C=expression(V[j]);Fk=factor(V[j])
            perdraw.append([recovery(R,trueR)['relative_frobenius'],recovery(C,trueC)['relative_frobenius'],
                            recovery(Fk,trueFactor)['relative_frobenius'],recovery(C,trueC)['covariance_cosine']])
            band=int(np.searchsorted(edges,qq[1],side='right')-1)
            for label in ('all','first_half' if j<len(it)//2 else 'second_half',f'band_{band}'):
                g=groups.setdefault(label,dict(count=0,R=np.zeros((n,n)),V=np.zeros((nc,nc)),indices=[]))
                g['count']+=1;g['R']+=R;g['V']+=V[j];g['indices'].append(j)
        perdraw=np.asarray(perdraw)
        derived=dict(zip(scientific[-4:],perdraw.T))
        for jj,(ii,kk) in enumerate(s['covariance_entries']):derived[f'C_entry_{jj}']=np.array([expression(v)[ii,kk] for v in V])
        cube=np.column_stack([derived[name] if name in derived else m[name][it] for name in scientific]+[q[:,j] for j in range(25)])
        names=scientific+native;row.update(cube=cube,V=V,meanR=sumR/len(q),meanSR=sumSR/len(q),groups=groups)
        np.testing.assert_allclose(m['N'],c['norm']*vn,rtol=0,atol=1e-12)
        np.savez_compressed(out/(key+'-summary.npz'),mean_correlation=row['meanR'],mean_physical_spatial_covariance=row['meanSR'],
                            mean_expression=expression(V.mean(0)),mean_factor2=factor(V.mean(0)),traces=cube,names=names)
        table(out/(key+'-diagnostics.csv'),mc(cube[None],names))
        print('SCORED',key,len(it),flush=True)
    table(out/'chains.csv',chain_rows);table(out/'transition-phases.csv',phase_rows)
    summary={};stats_by_arm={};mean_matrices={};uncertainty_rows=[]
    for arm in ('original','alternative'):
        cs=[v for v in chains.values() if v['arm']==arm and 'cube' in v]
        complete=len(cs)==4 and all(x['status']['status']=='complete' and len(x['q'])==500 for x in cs)
        if not complete:
            summary[arm]=dict(complete=False,qualification='Incomplete declared budget; preserve partial results; no replacement or extension.');continue
        cube=np.array([x['cube'] for x in cs]);V=np.array([x['V'] for x in cs]);meanV=V.mean((0,1))
        stats=mc(cube,names);unc=mean_uncertainty(cube)
        seconds=sum(x['status']['seconds'] for x in cs)
        for j,r in enumerate(stats):r.update(arm=arm,mcse_conservative=float(unc['mcse_max'][j]),ess_bulk_per_cpu_second=r['ess_bulk']/seconds)
        mix_rows+=stats;stats_by_arm[arm]={r['quantity']:r for r in stats}
        means=dict(correlation=np.mean([x['meanR'] for x in cs],axis=0),expression=expression(meanV),factor2=factor(meanV))
        refs=dict(correlation=trueR,expression=trueC,factor2=trueFactor)
        mean_matrices[arm]=means;rec=dict(complete=True,total_chain_seconds=seconds)
        # MCSE of nonlinear recovery of means: linearized influence, ordered chains.
        projections=[];projection_names=[]
        for name in ('expression','factor2'):
            M=means[name];T=refs[name];r=recovery(M,T);rec[name]=r
            grad=(M-T)/(np.linalg.norm(T)*np.linalg.norm(M-T))
            gc=T/(np.linalg.norm(M)*np.linalg.norm(T))-r['covariance_cosine']*M/np.linalg.norm(M)**2
            for label,g in [('RFrob',grad),('cosine',gc)]:
                projections.append(np.einsum('cdij,ij->cd',V-meanV,contract(g)));projection_names.append(name+'_'+label)
        Rmean=means['correlation'];r=recovery(Rmean,trueR);rec['correlation']=r
        gr=(Rmean-trueR)/(np.linalg.norm(trueR)*np.linalg.norm(Rmean-trueR))
        gc=trueR/(np.linalg.norm(Rmean)*np.linalg.norm(trueR))-r['covariance_cosine']*Rmean/np.linalg.norm(Rmean)**2
        full_proj=np.empty((4,500,2))
        for i,chain in enumerate(cs):
            for j,qq in enumerate(chain['q']):
                rr=Rof(qq)-Rmean;full_proj[i,j]=[np.sum(rr*gr),np.sum(rr*gc)]
        projections += [full_proj[:,:,0],full_proj[:,:,1]];projection_names+=['correlation_RFrob','correlation_cosine']
        uu=mean_uncertainty(np.stack(projections,-1))
        for j,name in enumerate(projection_names):
            v=dict(arm=arm,quantity=name,**{k:float(a[j]) for k,a in uu.items()})
            uncertainty_rows.append(v);rec[name+'_MCSE']=v['mcse_max']
        naive=np.exp(np.array([x['q'] for x in cs])[:,:,0]).mean()*np.mean([x['d']['correlation_bank'].mean(0) for x in cs],axis=0)
        rec['product_of_means_relative_error']=float(np.linalg.norm(meanV-naive)/np.linalg.norm(meanV))
        rec['smoothing']=stats_by_arm[arm]['log_smoothing']
        rec['retained_divergences']=sum(x['divergences'] for x in phase_rows if x['arm']==arm and x['phase']=='retained')
        rec['retained_depth_hits']=sum(x['depth_hits'] for x in phase_rows if x['arm']==arm and x['phase']=='retained')
        rec['bfmi']=[x['bfmi'] for x in phase_rows if x['arm']==arm and x['phase']=='retained']
        rec['max_native_rhat']=max(stats_by_arm[arm][n]['rhat'] for n in native)
        rec['scientific_rhat_max']=max(stats_by_arm[arm][n]['rhat'] for n in scientific if n!='N')
        summary[arm]=rec
        np.savez_compressed(out/(arm+'-mean-covariances.npz'),**means,mean_vsR=meanV,truth_correlation=trueR,truth_expression=trueC,truth_factor2=trueFactor)
        # Family and temporal diagnostics do not concatenate chains into a fake chain.
        for family in ('learned','laml'):
            ix=[i for i,x in enumerate(cs) if x['task']['start']==family]
            for r in mc(cube[ix],names):group_rows.append(dict(arm=arm,group='family_'+family,**r))
        for label,sl in [('first_half',slice(0,250)),('second_half',slice(250,None))]:
            for r in mc(cube[:,sl],names):group_rows.append(dict(arm=arm,group=label,**r))
    table(out/'mixing.csv',mix_rows);table(out/'family-window-diagnostics.csv',group_rows)
    table(out/'mean-recovery-uncertainty.csv',uncertainty_rows)
    # Conditional-on-visited-band descriptive summaries; no band-conditioned ESS claims.
    groups=[]
    for arm in ('original','alternative'):
        cs=[x for x in chains.values() if x['arm']==arm and 'groups' in x]
        selections=[('chain_'+str(x['task']['id']),[x]) for x in cs]
        selections += [('family_'+f,[x for x in cs if x['task']['start']==f]) for f in ('learned','laml')]+[('ensemble',cs)]
        for selection,selected in selections:
            for label in sorted(set(k for x in selected for k in x['groups'])):
                gs=[(x,x['groups'][label]) for x in selected if label in x['groups']];count=sum(g['count'] for _,g in gs)
                R=sum(g['R'] for _,g in gs)/count;V=sum(g['V'] for _,g in gs)/count
                traces=np.concatenate([x['cube'][g['indices']] for x,g in gs])
                groups.append(dict(arm=arm,selection=selection,window_or_band=label,count=count,chains_present=len(gs),
                    mean_h=float(traces[:,names.index('h')].mean()),mean_S=float(traces[:,names.index('S')].mean()),
                    mean_draw_correlation_RFrob=float(traces[:,names.index('draw_correlation_RFrob')].mean()),
                    mean_draw_expression_RFrob=float(traces[:,names.index('draw_expression_RFrob')].mean()),
                    correlation_RFrob_of_mean=recovery(R,trueR)['relative_frobenius'],
                    expression_RFrob_of_mean=recovery(expression(V),trueC)['relative_frobenius'],
                    factor2_RFrob_of_mean=recovery(factor(V),trueFactor)['relative_frobenius']))
    table(out/'chain-family-window-smoothing-recovery.csv',groups)
    effects=[]
    if all(summary.get(a,{}).get('complete') for a in ('original','alternative')):
        for name in names:
            a,b=(stats_by_arm[arm][name] for arm in ('original','alternative'))
            effects.append(dict(quantity=name,original=a['mean'],alternative=b['mean'],change=b['mean']-a['mean'],
                independent_chain_MCSE=float(np.hypot(a['mcse_conservative'],b['mcse_conservative']))))
        for kind in ('correlation','expression','factor2'):
            for metric,key in [('relative_frobenius','RFrob'),('covariance_cosine','cosine')]:
                a,b=(summary[arm] for arm in ('original','alternative'))
                effects.append(dict(quantity=kind+'_mean_'+key,original=a[kind][metric],alternative=b[kind][metric],change=b[kind][metric]-a[kind][metric],
                    independent_chain_MCSE=float(np.hypot(a[kind+'_'+key+'_MCSE'],b[kind+'_'+key+'_MCSE']))))
    table(out/'original-versus-alternative.csv',effects)
    colors={'learned':'#175eaa','laml':'#c06115'}
    for arm in ('original','alternative'):
        cs=[x for x in chains.values() if x['arm']==arm]
        for prefix,fields in [('scientific',['h','S','zeta','smoothing','log_likelihood','original_total_target','alternative_total_target','loading_prior_change']),
                              ('nuts',['acceptance','leapfrogs','energy','max_energy_error','evaluations','movement']),
                              ('prior',['original_loading_prior','alternative_loading_prior']+[n for n in scientific if n.startswith('prior_')]),
                              ('native',native)]:
            cols=5 if prefix=='native' else 2;rows=int(np.ceil(len(fields)/cols))
            fig,axes=plt.subplots(rows,cols,figsize=(14,2.5*rows),squeeze=False)
            for j,(ax,name) in enumerate(zip(axes.flat,fields)):
                for ch in cs:
                    task=ch['task'];style=dict(color=colors[task['start']],lw=.65,alpha=.8,ls='-' if task['replicate']==0 else '--',label=f"{task['start']} {task['replicate']+1}")
                    if prefix=='nuts':
                        ev=ch['events'];x=[e['iteration'] for e in ev];y=[e.get(name,np.nan) for e in ev]
                        ax.plot(x,y,**style);dd=[e for e in ev if e['divergence']];ax.scatter([e['iteration'] for e in dd],[e.get(name,np.nan) for e in dd],s=10,color='red')
                    else:
                        y=ch['d']['q'][:,j] if prefix=='native' else ch['metrics'][name]
                        ax.plot(ch['metrics']['iteration'],y,**style)
                    ax.axvline(warm+.5,color='black',ls=':',lw=.6)
                if name=='smoothing':ax.set_yscale('log')
                if name=='max_energy_error':ax.set_yscale('symlog',linthresh=1)
                ax.set_title(name,fontsize=9)
            for ax in list(axes.flat)[len(fields):]:ax.axis('off')
            axes[0,0].legend(fontsize=7);fig.suptitle(arm+' — initialization and all warmup retained in plots');savefig(fig,arm+'-'+prefix)
    if mean_matrices:
        for kind,T in [('correlation',trueR),('expression',trueC),('factor2',trueFactor)]:
            matrices=[T]+[m[kind] for m in mean_matrices.values()];labels=['Truth (evaluation only)']+list(mean_matrices)
            lim=max(np.quantile(abs(M),.99) for M in matrices)
            fig,axes=plt.subplots(1,len(matrices),figsize=(5*len(matrices),4))
            for ax,M,label in zip(axes,matrices,labels):
                im=ax.imshow(M,cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set_title(label);ax.set_xticks([]);ax.set_yticks([])
            fig.colorbar(im,ax=list(axes),shrink=.8,label='Common scale, clipped at pooled maximum 99th percentile');savefig(fig,kind+'-means')
    qualifications=[]
    for arm,v in summary.items():
        if not v.get('complete'):qualifications.append(arm+': incomplete');continue
        if v['smoothing']['rhat']>=1.01 or v['smoothing']['ess_bulk']<100:qualifications.append(arm+': smoothing remains incompletely resolved')
        if any(x is None or x<.3 for x in v['bfmi']):qualifications.append(arm+': low energy/BFMI in at least one chain')
        if v['retained_divergences']:qualifications.append(arm+': retained divergences')
        if v['scientific_rhat_max']>=1.01:qualifications.append(arm+': at least one scientific summary has Rhat >= 1.01')
    interpretation='; '.join(qualifications) or 'No listed threshold flags; finite same-algorithm checks do not certify complete exploration.'
    report=dict(arms=summary,qualifications=qualifications,complete=all(summary.get(a,{}).get('complete') for a in ('original','alternative')),
        source=s['source_commit'],seconds=time.perf_counter()-started,nugget_power=c['norm']*vn,
        scope='Frozen conditional only. Smoothing free. Direct retained draws only. No importance weighting, truth-based convergence, or automatic extensions.',
        uncertainty='MCSE describes attained exploration, not missed modes. Between-target differences use independent-chain uncertainty. Band summaries describe visited states only.')
    dump(out/'summary.json',report)
    review='DIRECT ALTERNATIVE FROZEN-CONDITIONAL COMPARISON\n\n'+interpretation+'\n\n'+report['scope']+'\n'+report['uncertainty']+'\n\n'+json.dumps(summary,indent=2)+'\n\nSee original-versus-alternative.csv and chain-family-window-smoothing-recovery.csv. The LAML initialization is privileged and was supplied unchanged. No full-fit conclusion is justified.\n'
    ((out if preflight else root)/'RESULTS_FOR_REVIEW.txt').write_text(review)
    page='<meta charset="utf-8"><title>Direct alternative conditional</title><style>body{font:16px/1.5 system-ui;max-width:1400px;margin:25px auto}img{max-width:100%}pre{white-space:pre-wrap}.warn{background:#fff1ce;padding:16px}</style><h1>Direct alternative conditional versus fresh original chains</h1>'
    page+='<p class="warn">'+html.escape(interpretation)+'</p><p>'+html.escape(report['scope']+' '+report['uncertainty'])+'</p><p>All trajectories begin at initialization; dotted lines mark the end of 500 warmup transitions. Red dots mark divergences. No draws are discarded because of recovery or diagnostic outcomes.</p>'
    for name in figures:page+=f'<h2>{name}</h2><a href="{name}.pdf">PDF</a><img src="{name}.png">'
    page+='<h2>Tables and arrays</h2><ul>'
    for p in sorted(out.iterdir()):
        if p.suffix in ('.csv','.json','.npz'):page+=f'<li><a href="{p.name}">{p.name}</a></li>'
    page+='</ul><pre>'+html.escape(review)+'</pre>';(out/'report.html').write_text(page)
    print('ALTERNATIVE_ANALYSIS_COMPLETE',time.perf_counter()-started,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--preflight',action='store_true');args=ap.parse_args();run(args.root,args.preflight)
