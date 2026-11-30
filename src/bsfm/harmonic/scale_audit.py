"""Saved-state covariance scale audit; all truth-assisted operations are evaluation.

No fitting, tuning, prior, checkpoint or existing score is changed. Components
are averaged as matrices, never reconstructed from averaged parameters.
"""
import argparse, csv, hashlib, html, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, nnls
from .score import covariance, recovery
from .orbits import rotate, scale


VARIANTS = ('original', 'true_loading_norms', 'true_zeta', 'true_loading_norms_and_zeta', 'true_kernel_shapes')


def dump(path, data):
    def default(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=default))


def load(path):
    with np.load(path, allow_pickle=False) as d: return {k:d[k].copy() for k in d.files}


def align(B, F, trueB):
    k = B.shape[-1]; a = trueB.reshape(-1,k); b = B.reshape(-1,k)
    na, nb = np.linalg.norm(a,axis=0), np.linalg.norm(b,axis=0)
    co = np.divide(a.T@b,na[:,None]*nb[None,:],out=np.zeros((k,k)),where=(na[:,None]*nb[None,:])>0)
    rr, cc = linear_sum_assignment(-abs(co)); order = np.empty(k,dtype=int);order[rr]=cc
    sign = np.where(co[np.arange(k),order]<0,-1.,1.)
    return B[:,:,order]*sign, F[order]*sign[:,None], order, abs(co[np.arange(k),order])


def components(B,zeta,R,ids,cells,genes):
    """K PSD contributions to expression covariance, plus split spatial/nugget."""
    ci = np.repeat(np.arange(len(cells)),len(genes)); gg = np.tile(genes,len(cells))
    bb = B[ids[cells[ci]],gg,:].T
    outer = bb[:,:,None]*bb[:,None,:]
    spatial = outer*zeta[:,None,None]*R[:,ci[:,None],ci[None,:]]
    independent = outer*(1-zeta[:,None,None])*(ci[:,None]==ci[None,:])
    return spatial+independent, spatial, independent


def norm_substitute(B,trueB):
    norm = np.linalg.norm(B,axis=1); target = np.linalg.norm(trueB,axis=1)
    if np.any((norm==0)&(target>0)):
        raise ValueError('Cannot substitute a nonzero true norm into an undefined zero estimated direction')
    ratio=np.divide(target,norm,out=np.zeros_like(target),where=norm>0)
    return B*ratio[:,None,:]


def matrix_stats(C):
    diag=np.diag(C); off=C.copy();np.fill_diagonal(off,0)
    return dict(trace=float(diag.sum()),diagonal_mean=float(diag.mean()),
                norm=float(np.linalg.norm(C)),off_diagonal_norm=float(np.linalg.norm(off)))


def scale_shape(C,T):
    x=recovery(C,T); nc=np.linalg.norm(C); nt=np.linalg.norm(T)
    r=nc/nt; c=x['covariance_cosine']; a=np.sum(C*T)/max(np.sum(C*C),np.finfo(float).tiny)
    x.update(norm_estimate=float(nc),norm_truth=float(nt),norm_ratio=float(r),
             optimal_scalar=float(a),oracle_rescaled_error=float(np.linalg.norm(a*C-T)/nt),
             identity_residual=float(abs(x['relative_frobenius']**2-(r*r+1-2*r*c))))
    return x


def oracle(S,noise,T):
    X=S.reshape(len(S),-1).T; y=(T-noise).ravel()
    weights,_=nnls(X,y); C=np.einsum('k,kij->ij',weights,S)+noise
    return dict(weights=weights,recovery=recovery(C,T),
                minimum_eigenvalue=float(np.linalg.eigvalsh(C)[0]),
                description='Truth-assisted nonnegative factor weights; fitted observation noise fixed; PSD sum on the scoring bank')


def chain(spec,arm,index):
    tick=time.perf_counter();r=Path(spec['parent_root']);out=Path(spec['output_root'])/'chains'/arm/f'chain-{index}'
    out.mkdir(parents=True,exist_ok=True)
    root=Path(spec['inputs']);data=load(root/'data.npz');truth=load(root/'truth.npz');bank=load(root/'bank.npz')
    ids,cells,genes=data['cell_id'],bank['cells'],bank['genes'];K=len(truth['alpha']);types=truth['loading'].shape[0]
    trueB=truth['loading']*truth['alpha'];trueF=truth['eta']/truth['alpha'][:,None]
    trueR=truth['kernels'][:,cells][:,:,cells]
    TS,_,_=components(trueB,truth['zeta'],trueR,ids,cells,genes)
    ng=len(genes);size=len(cells)*ng
    TN=np.diag(np.tile(truth['sigma2'][genes],len(cells)));T=TS.sum(0)+TN
    folder=r/'runs'/arm/f'harmonic-{index}';status=json.loads((folder/'status.json').read_text())
    events=[json.loads(v) for v in (folder/'events.jsonl').read_text().splitlines()]
    orbit={v['sweep']:v for v in events if v['event']=='orbit_update'}
    transitions=[v for v in events if v['event']=='transition']
    sweeps={v['sweep']:v for v in events if v['event']=='sweep'}
    rewarms=[v for v in events if v['event']=='rewarm_trigger']
    parent=load(Path(spec['parents'][index]))
    paths=[None]+sorted((folder/'draws').glob('sweep-*.npz'))
    sumS=np.zeros((K,size,size));sumN=np.zeros((size,size));sumV=np.zeros((len(VARIANTS),size,size));lastS=[];lastN=[]
    trace=[];physical=[];gene_variances=[];retained=[];filehashes={};state_results=[];endpoint=None
    mismatch=0.;diagerror=0.;component_sum_error=0.;normrecords=[]
    trace_keys=['sweep','epoch','retained','true_factor','raw_factor','type','loading_norm','true_loading_norm','loading_norm_ratio',
        'paint_norm','true_paint_norm','paint_norm_ratio','paint_variance','true_paint_variance','paint_variance_ratio','zeta','true_zeta',
        'spatial_gene_variance_sum','independent_gene_variance_sum','cov_trace','cov_norm','cov_offdiag_norm','true_cov_norm',
        'factor_cov_norm_ratio','factor_cov_error','factor_cov_cosine','loading_cosine','tau']
    timeline_keys=['sweep','epoch','retained','true_factor','raw_factor','Bnorm_ratio','Fnorm_ratio','zeta','cov_norm_ratio',
        'pre_orbit_Bnorm_ratio','after_rotation_Bnorm_ratio','post_orbit_Bnorm_ratio','log_scale','divergences','leapfrogs','max_energy_error']
    for path in paths:
        d=parent if path is None else load(path);sw=0 if path is None else int(d['sweep']);ep=-1 if path is None else int(d['epoch'])
        keep=path is not None and ep==status['epoch'] and sw<=spec['milestone']
        if path is not None:filehashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        Braw=d['loading']*d['alpha'];Fraw=d['eta']/d['alpha'][:,None]
        B,F,order,loading_cos=align(Braw,Fraw,trueB);zeta=d['zeta'][order];R=d['kernels'][order]
        diagerror=max(diagerror,float(np.max(abs(np.diagonal(R,axis1=1,axis2=2)-1))))
        S,sp,ind=components(B,zeta,R,ids,cells,genes);N=np.diag(np.tile(d['sigma2'][genes],len(cells)))
        old,_=covariance(d['loading'],d['alpha'],d['zeta'],d['sigma2'],d['kernels'],ids,cells,genes)
        component_sum_error=max(component_sum_error,float(np.max(abs(S.sum(0)+N-old))))
        Bn=norm_substitute(B,trueB)
        Vs=[old]
        for b,z,rr in [(Bn,zeta,R),(B,truth['zeta'],R),(Bn,truth['zeta'],R),(B,zeta,trueR)]:
            Vs.append(components(b,z,rr,ids,cells,genes)[0].sum(0)+N)
        Vs=np.asarray(Vs)
        if keep:
            retained.append(sw);sumS+=S;sumN+=N;sumV+=Vs;lastS.append(S);lastN.append(N)
            lastS=lastS[-25:];lastN=lastN[-25:]
        if sw in (0,50,100,150,200):
            state_results.append(dict(sweep=sw,epoch=ep,retained=keep,substitutions={key:recovery(v,T) for key,v in zip(VARIANTS,Vs)},oracle=oracle(S,N,T)))
        if sw==spec['milestone']:
            endpoint=(B,F,order,zeta,R,d)
            np.savez_compressed(out/'endpoint.npz',B=B,F=F,order=order,zeta=zeta,R=R,S=S,noise=N,
                sigma2=d['sigma2'],trueB=trueB,trueF=trueF,true_zeta=truth['zeta'],trueR=trueR,
                slocs=data['slocs'],ids=ids,cells=cells,genes=genes,source_sha256=filehashes[str(path)])
        pre=Braw.copy();fp=Fraw.copy();after_rotation=Braw.copy();scale_logs=np.zeros(K)
        if sw in orbit:
            for m in reversed(orbit[sw]['moves']):
                if m['kind']=='scale':
                    pre,fp=scale(pre,fp,m['factor'],-m['log_scale']);scale_logs[m['factor']]=m['log_scale']
            after_rotation=pre.copy()
            for m in reversed(orbit[sw]['moves']):
                if m['kind']=='rotation':pre,fp=rotate(pre,fp,*m['factors'],-m['theta'])
        bn=np.linalg.norm(B.reshape(-1,K),axis=0);tn=np.linalg.norm(trueB.reshape(-1,K),axis=0)
        tr=[v for v in transitions if v.get('stage')!='rewarm' and v['sweep']==sw-1]
        for k in range(K):
            met=scale_shape(S[k],TS[k]);raw=int(order[k]);st=[v for v in tr if v['factor']==raw]
            trace.append([sw,ep,int(keep),k,raw,bn[k]/tn[k],np.linalg.norm(F[k])/np.linalg.norm(trueF[k]),zeta[k],met['norm_ratio'],
                np.linalg.norm(pre[:,:,raw])/tn[k],np.linalg.norm(after_rotation[:,:,raw])/tn[k],bn[k]/tn[k],scale_logs[raw],
                sum(v['divergence'] for v in st),sum(v['leapfrogs'] for v in st),max([abs(v['max_energy_error']) for v in st],default=0.)])
            for c in range(types):
                use=ids==c;ln=np.linalg.norm(B[c,:,k]);lnt=np.linalg.norm(trueB[c,:,k]);pn=np.linalg.norm(F[k,use]);pnt=np.linalg.norm(trueF[k,use]);pv=np.var(F[k,use]);pvt=np.var(trueF[k,use])
                ix=np.repeat(ids[cells]==c,ng);sc=matrix_stats(S[k][np.ix_(ix,ix)]);tc=matrix_stats(TS[k][np.ix_(ix,ix)])
                physical.append([sw,ep,int(keep),k,raw,c,ln,lnt,ln/lnt if lnt else np.nan,pn,pnt,pn/pnt if pnt else np.nan,pv,pvt,pv/pvt if pvt else np.nan,zeta[k],truth['zeta'][k],
                    np.sum(B[c,:,k]**2*zeta[k]),np.sum(B[c,:,k]**2*(1-zeta[k])),sc['trace'],sc['norm'],sc['off_diagonal_norm'],tc['norm'],met['norm_ratio'],met['relative_frobenius'],met['covariance_cosine'],loading_cos[k],d['tau'][raw]])
        gene_variances.append(np.stack((B**2*zeta,B**2*(1-zeta)),axis=-1))
        normrecords.append([sw,ep,int(keep)])
    count=len(retained);meanS=sumS/count;meanN=sumN/count;meanV=sumV/count
    np.savez_compressed(out/'matrices.npz',components=meanS,noise=meanN,variants=meanV,
        last25_components=np.mean(lastS,axis=0),last25_noise=np.mean(lastN,axis=0),truth=T,true_components=TS,true_noise=TN)
    np.savez_compressed(out/'traces.npz',physical=np.array(physical),physical_columns=trace_keys,
        timeline=np.array(trace),timeline_columns=timeline_keys,gene_variances=np.array(gene_variances),gene_variance_index=normrecords)
    with (out/'physical-scales.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(trace_keys);w.writerows(physical)
    P=np.array(physical);physical_summary=[]
    for k in range(K):
        for c in range(types):
            a=P[(P[:,2]==1)&(P[:,3]==k)&(P[:,5]==c)]
            physical_summary.append(dict(factor=k+1,type=c,quantiles={key:np.quantile(a[:,j],[.025,.5,.975]).tolist() for j,key in enumerate(trace_keys) if j>=6}))
    buckets={}
    keep_set=set(retained)
    for v in transitions:
        stage=v['stage'];category='rewarm_adaptation' if stage=='rewarm' else ('retained_production' if stage=='production' and v['sweep']+1 in keep_set and v['epoch']==status['epoch'] else 'excluded_production' if stage=='production' else stage)
        q=buckets.setdefault(category,dict(transitions=0,divergences=0,leapfrogs=0,nuts_seconds=0.))
        q['transitions']+=1;q['divergences']+=int(v['divergence']);q['leapfrogs']+=v['leapfrogs'];q['nuts_seconds']+=v['seconds']
    nuts=sum(v['seconds'] for v in transitions);eta=sum(v['joint_eta_seconds'] for v in sweeps.values());orb=sum(v['total_seconds'] for v in orbit.values());elapsed=status['seconds']
    result=dict(arm=arm,chain=index,count=count,retained_sweeps=retained,status=status,
        primary=scale_shape(meanV[0],T),substitutions={key:recovery(v,T) for key,v in zip(VARIANTS,meanV)},
        factor_covariances=[scale_shape(c,t) for c,t in zip(meanS,TS)],oracle=oracle(meanS,meanN,T),
        physical_scales=physical_summary,saved_state_comparisons=state_results,telemetry_by_retention=buckets,rewarm_events=rewarms,
        time=dict(total=elapsed,nuts_all=nuts,joint_eta=eta,orbit=orb,unpartitioned=elapsed-nuts-eta-orb),
        checks=dict(component_sum_max_abs_error=component_sum_error,kernel_diagonal_max_error=diagerror),
        input_hashes=filehashes,analysis_seconds=time.perf_counter()-tick)
    if component_sum_error>1e-10 or diagerror>1e-10:raise AssertionError(result['checks'])
    dump(out/'results.json',result);print('SCALE_CHAIN_COMPLETE',arm,index,count,flush=True)


def aggregate(spec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(spec['output_root']);out=root/'report';out.mkdir(exist_ok=True)
    allresults={};records={};arrays={}
    def summary(S,N,T,TS):
        C=S.sum(0)+N
        return dict(full=scale_shape(C,T),factors=[scale_shape(c,t) for c,t in zip(S,TS)],oracle=oracle(S,N,T))
    for arm in ('control','orbits'):
        rec=[json.loads((root/'chains'/arm/f'chain-{j}'/'results.json').read_text()) for j in range(4)]
        arr=[load(root/'chains'/arm/f'chain-{j}'/'matrices.npz') for j in range(4)]
        records[arm]=rec;arrays[arm]=arr;T=arr[0]['truth'];TS=arr[0]['true_components'];n=np.array([v['count'] for v in rec]);weights=n/n.sum()
        S=np.einsum('j,jkxy->kxy',weights,np.array([a['components'] for a in arr]));N=np.einsum('j,jxy->xy',weights,np.array([a['noise'] for a in arr]))
        Vs=np.einsum('j,jvxy->vxy',weights,np.array([a['variants'] for a in arr]))
        windows={'original_draw_weighted':summary(S,N,T,TS),
            'equal_chain_means':summary(np.mean([a['components'] for a in arr],0),np.mean([a['noise'] for a in arr],0),T,TS),
            'last25_each_chain':summary(np.mean([a['last25_components'] for a in arr],0),np.mean([a['last25_noise'] for a in arr],0),T,TS)}
        for j in range(4):
            use=np.arange(4)!=j;w=n[use]/n[use].sum()
            windows[f'leave_out_chain_{j}']=summary(np.einsum('j,jkxy->kxy',w,np.array([a['components'] for a in arr])[use]),np.einsum('j,jxy->xy',w,np.array([a['noise'] for a in arr])[use]),T,TS)
        old=json.loads((Path(spec['parent_root'])/'reports/sweep-0200/comparison.json').read_text())['results'][arm]
        oldmean=load(Path(spec['parent_root'])/'reports/sweep-0200'/arm/'harmonic-covariance.npz')['mean']
        diff=float(np.max(abs(S.sum(0)+N-oldmean)));assert diff<1e-10
        for k,met in enumerate(windows['original_draw_weighted']['factors']):
            for key in ('relative_frobenius','covariance_cosine'):
                assert abs(met[key]-old['factor_covariance_recovery_sign_permutation_only'][k][key])<1e-10
        allresults[arm]=dict(counts=n,chain_weights=weights,windows=windows,
            substitutions={key:recovery(v,T) for key,v in zip(VARIANTS,Vs)},
            per_chain=[{k:v[k] for k in ('chain','count','primary','factor_covariances','oracle','physical_scales','telemetry_by_retention','rewarm_events','time')} for v in rec],
            scorer_reproduction_max_absolute_error=diff,
            runtime={key:sum(v['time'][key] for v in rec) for key in rec[0]['time']})
        np.savez_compressed(out/f'{arm}-component-means.npz',components=S,noise=N,truth=T,true_components=TS,variants=Vs)
    definitions=dict(primary='Full 240x240 expression covariance: 40 fixed cells, 6 fixed genes; rows cell then gene. All entries have equal Frobenius weight, including both triangles and diagonal.',
        factor='Loading-weighted expression covariance S_k[(i,g),(j,h)] = B[type_i,g,k] B[type_j,h,k] (zeta_k R_k[i,j] + (1-zeta_k) 1[i=j]); excludes observation noise.',
        physical='B=Lambda*alpha, F=eta/alpha. The full physical paint includes its independent factor nugget. Compare empirical paint variance with the same realized true F, not with 1.',
        noise='Observation noise diag(sigma2_g), included exactly once; each oracle/substitution holds the fitted noise of that same draw/window fixed.',
        averages='Coherently sign/permutation-match with physical B across both cell types, form each draw covariance, then average matrices. No truth-assisted demixing. Original latest-epoch retention preserved.',
        substitutions='Loading magnitude uses all 40 genes separately for each type/factor; directions fixed. zeta substitution changes spatial fraction only; true kernel row changes correlation shapes only. No reoptimization.',
        oracle='Four NNLS weights on averaged factor contributions, with the original full-matrix entry weights. Oracle uses truth, is not a fitted estimator, and is not an additive attribution.',
        timeline='Saved draws are after the entire orbit block. Pre-block and post-rotation loading norms are reconstructed by exactly inverting the recorded rotations/scales with fixed hyperparameters. Association with later divergences is descriptive, not a causal integration diagnosis.',
        telemetry='A production transition at event sweep s belongs to saved draw s+1. Retained iff its epoch is latest and s+1 appears in retained draw set. Rewarm adaptations and cooldown remain separate.',
        receipts='Existing actual-target Jacobian/density/distribution and composite restart receipts are retained; no broad validation rerun.')
    dump(out/'results.json',dict(definitions=definitions,results=allresults,source_commit=spec['source_commit']))
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['arm','analysis','relative_frobenius','cosine'])
        for arm,v in allresults.items():
            for name,a in v['windows'].items():w.writerow([arm,name,a['full']['relative_frobenius'],a['full']['covariance_cosine']])
            for name,a in v['substitutions'].items():w.writerow([arm,name,a['relative_frobenius'],a['covariance_cosine']])
            a=v['windows']['original_draw_weighted']['oracle']['recovery'];w.writerow([arm,'oracle_factor_weights',a['relative_frobenius'],a['covariance_cosine']])
    fig,ax=plt.subplots(figsize=(10,4.6));x=np.arange(6)
    for off,(arm,color) in zip([-.18,.18],[('control','#426b9e'),('orbits','#d96333')]):
        v=allresults[arm];vals=[v['substitutions'][k]['relative_frobenius'] for k in VARIANTS]+[v['windows']['original_draw_weighted']['oracle']['recovery']['relative_frobenius']]
        ax.bar(x+off,vals,.36,label=arm,color=color)
    ax.set_xticks(x,['Original','True loading\nnorms','True spatial\nfractions','Both norms\nand fractions','True kernel\nshapes','Oracle four\nfactor weights']);ax.set_ylabel('Relative Frobenius error');ax.legend();ax.set_title('Same pooled covariance target; fitted observation noise held fixed')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'substitutions.{ext}',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(4,3,figsize=(13,11),sharex=True)
    for j in range(4):
        for arm,style,color in [('control','--','#426b9e'),('orbits','-','#d96333')]:
            a=load(root/'chains'/arm/f'chain-{j}'/'traces.npz');t=a['timeline'];t=t[t[:,3]==1]
            for col,(ix,title) in enumerate([(5,'Physical loading norm / truth'),(6,'Physical paint norm / realized truth'),(8,'Factor-2 covariance norm / truth')]):
                ax=axes[j,col];ax.plot(t[:,0],t[:,ix],style,color=color,lw=1,label=arm)
                div=t[:,list(a['timeline_columns']).index('divergences')]>0
                ax.scatter(t[div,0],t[div,ix],marker='x',color=color,s=25)
                ax.axhline(1,color='black',lw=.5)
                if j==0:ax.set_title(title)
                if col==0:ax.set_ylabel(f'Chain {j}')
                if arm=='orbits':
                    for v in records[arm][j]['rewarm_events']:ax.axvline(v['sweep'],color='purple',ls=':',lw=1)
        if j==3:
            for ax in axes[j]:ax.set_xlabel('New sweep (0 = original parent)')
    axes[0,0].legend();fig.suptitle('Factor 2: post-sweep scales; crosses = divergent factor transitions; purple = rewarm')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'factor2-traces.{ext}',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(13,6),sharex=True)
    for arm,color,marker in [('control','#426b9e','o'),('orbits','#d96333','s')]:
        for j in range(4):
            for v in records[arm][j]['physical_scales']:
                k,c=v['factor']-1,v['type'];q=v['quantiles']['loading_norm_ratio'];xx=j+(-.08 if arm=='control' else .08)
                axes[c,k].errorbar(xx,q[1],yerr=[[q[1]-q[0]],[q[2]-q[1]]],fmt=marker,color=color,capsize=2)
    for c in range(2):
        for k in range(4):
            ax=axes[c,k];ax.axhline(1,color='black',lw=.6);ax.set_title(f'Type {c}, factor {k+1}');ax.set_xticks(range(4));ax.set_xlabel('Chain');ax.set_ylabel('B norm / true B norm')
    fig.suptitle('Physical loading norms: median and 95% draw range; blue control, orange orbit')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'physical-loading-scales.{ext}',dpi=160)
    plt.close(fig)
    # Use named columns for telemetry: divergence count and integration effort
    # are adjacent but have very different meanings.
    for arm in ('control','orbits'):
        fig,axes=plt.subplots(4,3,figsize=(13,11),sharex=True)
        for j in range(4):
            a=load(root/'chains'/arm/f'chain-{j}'/'traces.npz')
            cols=list(a['timeline_columns']);pc=list(a['physical_columns'])
            for k in range(4):
                t=a['timeline'];t=t[t[:,cols.index('true_factor')]==k]
                p=a['physical'];p=p[p[:,pc.index('true_factor')]==k]
                sw=np.unique(p[:,pc.index('sweep')])
                sv=[sum(p[p[:,pc.index('sweep')]==s,pc.index('spatial_gene_variance_sum')]) for s in sw]
                nv=[sum(p[p[:,pc.index('sweep')]==s,pc.index('independent_gene_variance_sum')]) for s in sw]
                axes[j,0].plot(t[:,0],t[:,cols.index('zeta')],label=f'Factor {k+1}')
                axes[j,1].plot(sw,sv,label=f'Factor {k+1} spatial')
                axes[j,1].plot(sw,nv,ls='--',color=axes[j,1].lines[-1].get_color())
                axes[j,2].plot(t[:,0],t[:,cols.index('leapfrogs')])
                div=t[:,cols.index('divergences')]>0
                axes[j,2].scatter(t[div,0],t[div,cols.index('leapfrogs')],marker='x',s=30,color=axes[j,2].lines[-1].get_color())
            for ax in axes[j]:
                for v in records[arm][j]['rewarm_events']:ax.axvline(v['sweep'],color='purple',ls=':')
                if j==3:ax.set_xlabel('Sweep')
            axes[j,0].set_ylabel(f'Chain {j}');axes[j,0].set_ylim(0,1)
        for ax,title in zip(axes[0],['Spatial fraction','Gene variance: spatial solid, nugget dashed','Leapfrogs; crosses = divergences']):ax.set_title(title)
        axes[0,0].legend(fontsize=8);fig.suptitle(arm+': physical variance and integration telemetry (all saved epochs)');fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(out/f'{arm}-variance-telemetry.{ext}',dpi=150)
        plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(12,10),sharex=True)
    for j in range(4):
        a=load(root/'chains/orbits'/f'chain-{j}'/'traces.npz');cols=list(a['timeline_columns'])
        t=a['timeline'];t=t[t[:,cols.index('true_factor')]==1]
        for name,label,style in [('pre_orbit_Bnorm_ratio','Before orbit','--'),('after_rotation_Bnorm_ratio','After rotation',':'),('post_orbit_Bnorm_ratio','After scale','-')]:
            axes[j,0].plot(t[:,0],t[:,cols.index(name)],style,lw=1,label=label)
        axes[j,0].axhline(1,color='black',lw=.5);axes[j,0].set_ylabel(f'Chain {j}: B norm / truth')
        axes[j,1].plot(t[:,0],t[:,cols.index('log_scale')],lw=.8)
        axes[j,1].axhline(0,color='black',lw=.5)
        for ax in axes[j]:
            for v in records['orbits'][j]['rewarm_events']:ax.axvline(v['sweep'],color='purple',ls=':')
            if j==3:ax.set_xlabel('Sweep')
    axes[0,0].legend();axes[0,0].set_title('Factor 2: within-sweep physical loading changes');axes[0,1].set_title('Recorded scale move: log(B multiplier)')
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'factor2-orbit-changes.{ext}',dpi=150)
    plt.close(fig)
    def table(rows,headers):
        return '<table><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    doc='<!doctype html><meta charset="utf-8"><title>Locate the harmonic factor scale error</title><style>body{font:16px/1.5 system-ui;max-width:1250px;margin:32px auto;padding:0 20px;color:#203445}img{width:100%}table{border-collapse:collapse;width:100%}td,th{padding:7px;border-bottom:1px solid #ccd}pre{white-space:pre-wrap;overflow-wrap:anywhere}.warn{background:#fff2d9;padding:14px}</style><h1>Saved-state covariance scale audit</h1>'
    doc+='<p class="warn">Truth-assisted diagnostics only. No new MCMC, no altered priors, no amplitude correction applied to the sampler. These results do not establish posterior convergence or prior-induced bias.</p>'
    doc+='<h2>Covariance definitions</h2>'+''.join('<p><b>'+k+': </b>'+html.escape(v)+'</p>' for k,v in definitions.items())
    doc+='<h2>Direct substitutions and oracle amplitudes</h2><img src="substitutions.png">'
    rows=[]
    for arm,v in allresults.items():
        for name,a in v['substitutions'].items():rows.append([arm,name,f"{a['relative_frobenius']:.5f}",f"{a['covariance_cosine']:.5f}"])
        o=v['windows']['original_draw_weighted']['oracle'];rows.append([arm,'Oracle weights '+np.array2string(np.asarray(o['weights']),precision=3),f"{o['recovery']['relative_frobenius']:.5f}",f"{o['recovery']['covariance_cosine']:.5f}"])
    doc+=table(rows,['Arm','Calculation','Relative error','Cosine'])
    doc+='<h2>Window sensitivity</h2><p>Last-25 summaries use the same number of draws in both arms, but do not repair convergence. Leave-one-out rows retain the original draw weighting among the remaining chains.</p>'
    rows=[]
    for arm,v in allresults.items():
        for name,a in v['windows'].items():rows.append([arm,name,f"{a['full']['relative_frobenius']:.5f}",f"{a['full']['covariance_cosine']:.5f}"])
        for a in v['per_chain']:rows.append([arm,'chain '+str(a['chain'])+' ('+str(a['count'])+' draws)',f"{a['primary']['relative_frobenius']:.5f}",f"{a['primary']['covariance_cosine']:.5f}"])
    doc+=table(rows,['Arm','Window','Relative error','Cosine'])
    doc+='<h2>Factor scale versus shape</h2>'
    rows=[]
    for arm,v in allresults.items():
        for k,a in enumerate(v['windows']['original_draw_weighted']['factors']):rows.append([arm,k+1,*[f'{a[key]:.6f}' for key in ('norm_ratio','relative_frobenius','covariance_cosine','optimal_scalar','oracle_rescaled_error')]])
    doc+=table(rows,['Arm','Factor','Norm ratio','Error','Cosine','Oracle scalar','Rescaled error'])
    doc+='<h2>Physical scales and timing</h2><img src="physical-loading-scales.png"><img src="factor2-traces.png">'
    doc+='<img src="factor2-orbit-changes.png"><img src="control-variance-telemetry.png"><img src="orbits-variance-telemetry.png">'
    doc+='<p>Raw per-draw, per-type scale tables and inverse-orbit traces are linked below. Physical paint is eta/alpha, including its nugget; no empirical-variance normalization is performed.</p>'
    for arm in ('control','orbits'):
        for j in range(4):doc+=f'<p>{arm} chain {j}: <a href="../chains/{arm}/chain-{j}/physical-scales.csv">scale CSV</a> · <a href="../chains/{arm}/chain-{j}/results.json">summaries, events and endpoint substitutions</a></p>'
    for arm,v in allresults.items():doc+='<h3>'+arm+' runtime (seconds)</h3><pre>'+html.escape(json.dumps(v['runtime'],indent=2))+'</pre>'
    doc+='<p><a href="results.json">All results and definitions</a> · <a href="summary.csv">Summary CSV</a>. Figures are also saved as PDF.</p>'
    (out/'report.html').write_text(doc,encoding='utf-8');print('SCALE_AUDIT_COMPLETE',out,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--arm');p.add_argument('--chain',type=int);p.add_argument('--aggregate',action='store_true');a=p.parse_args();spec=json.loads(a.spec.read_text())
    if a.aggregate:aggregate(spec)
    else:chain(spec,a.arm,a.chain)


if __name__=='__main__':main()
