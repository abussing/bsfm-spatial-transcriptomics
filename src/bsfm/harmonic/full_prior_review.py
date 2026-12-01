"""Read-only, joint-draw covariance review of a completed paired prior experiment.

Truth is used exclusively for retrospective evaluation and explicitly labelled
nonnegative oracle reweighting. No sampler or model parameters are changed.
"""
import argparse, csv, hashlib, html, itertools, json, math, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, nnls
from scipy.spatial.distance import pdist
from .full_prior_score import components, statistics
from .score import recovery

WINDOWS={'all':slice(None),'first_half':slice(0,250),
         'second_half':slice(250,500),'final_quarter':slice(375,500)}
PARTS=[f'spatial_{k+1}' for k in range(4)]+[f'nugget_{k+1}' for k in range(4)]+['noise']

def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)

def dump(path,obj):path.write_text(json.dumps(obj,indent=2,default=serial),encoding='utf-8')

def csvwrite(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def scale_shape(M,T):
    ans=recovery(M,T);den=np.sum(M*M);inner=np.sum(M*T)
    a=max(0.,inner/den);normratio=np.linalg.norm(M)/np.linalg.norm(T)
    identity=normratio**2+1-2*normratio*ans['covariance_cosine']
    assert abs(ans['relative_frobenius']**2-identity)<1e-10
    ans.update(norm_ratio=normratio,whole_matrix_multiplier=a,
               whole_matrix_oracle_rfrob=recovery(a*M,T)['relative_frobenius'])
    # This reference rescales observation noise too; the component oracles do not.
    return ans

def oracle(parts,T):
    noise=parts[-1];S=parts[:4]+parts[4:8]
    out=dict(A=scale_shape(parts.sum(0),T))
    for name,blocks in [('B_four_factors',S),('C_spatial_and_nugget',parts[:8])]:
        X=blocks.reshape(len(blocks),-1).T; y=(T-noise).ravel()
        norms=np.linalg.norm(X,axis=0);Xn=X/norms
        coef,res=nnls(Xn,y,maxiter=2000);weights=coef/norms
        M=noise+np.einsum('k,kij->ij',weights,blocks)
        grad=Xn.T@(Xn@coef-y)
        kkt=max(float(np.max(np.maximum(-grad,0))),float(np.max(abs(grad[coef>1e-9]))) if np.any(coef>1e-9) else 0.)
        assert kkt<1e-6*max(1.,np.linalg.norm(y)),kkt
        out[name]=dict(weights=weights,recovery=recovery(M,T),kkt_residual=kkt,
                       normalized_design_condition_number=np.linalg.cond(Xn))
    assert out['B_four_factors']['recovery']['relative_frobenius']<=out['A']['relative_frobenius']+1e-10
    assert out['C_spatial_and_nugget']['recovery']['relative_frobenius']<=out['B_four_factors']['recovery']['relative_frobenius']+1e-10
    return out

def gram_errors(P,TP,T):
    E=(P-TP).reshape(len(P),-1); G=E@E.T/np.sum(T*T)
    assert abs(G.sum()-recovery(P.sum(0),T)['relative_frobenius']**2)<1e-10
    return G

def analyze(root,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    began=time.perf_counter();out.mkdir(parents=True,exist_ok=False)
    used={};manifest=json.loads((root/'output-manifest.json').read_text())
    def authenticate(p):
        key=p.relative_to(root).as_posix(); digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if key in manifest:assert digest==manifest[key],key
        used[key]=digest
    spec=json.loads((root/'run-spec.json').read_text())
    assert spec['source_commit']=='639a57117e9f2c9f4e68372bbecb134c5358a7d2'
    for n,h in spec['input_hashes'].items():
        if n in ('inputs/data.npz','inputs/truth.npz','inputs/bank.npz'):
            p=root/n;authenticate(p);assert used[n]==h
    data=dict(np.load(root/'inputs/data.npz'));truth=dict(np.load(root/'inputs/truth.npz'))
    bank=dict(np.load(root/'inputs/bank.npz'));cells,genes=bank['cells'],bank['genes'];ids=data['cell_id']
    K=4;assert len(truth['alpha'])==K
    td=dict(truth,kernels=truth['kernels'][:,cells][:,:,cells])
    ts,tn,te=components(td,ids,cells,genes);TP=np.concatenate([ts,tn,te[None]])
    T=TP.sum(0);nt=np.linalg.norm(T);trueB=truth['loading']*truth['alpha'];tb=trueB.reshape(-1,K)
    trueF=truth['eta']/truth['alpha'][:,None];trueNorm=np.sum(trueB**2,axis=(0,1))
    windows=[];oracles=[];factors=[];distances=[];grams=[];probes_rows=[];divergences=[];retention=[]
    reports={};matrix_out={'truth':T,'truth_components':TP};figures=[]
    mech_names=['spatial_power','nugget_power','loading_norm_sq','loading_norm','zeta',
        'log_smoothing','log_tau','log_mean_phi','correlation_energy','correlation_rfrob',
        'loading_cosine','paint_correlation','warped_distance_rfrob','mean_warped_distance','minimum_det']
    mechcols=[f'{n}_F{k+1}' for k in range(K) for n in mech_names]+['mean_noise']+[f'noise_gene_{g}' for g in genes]+[f'log_delta_raw_{k}' for k in range(K)]
    def savefig(fig,name):
        fig.savefig(out/(name+'.png'),dpi=130,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig);figures.append(name)
    for arm in ('O','A'):
        print('REVIEW_ARM',arm,flush=True)
        prior=json.loads((root/'analysis/comparison.json').read_text())['results'][arm]
        pp=root/f'analysis/{arm}/scoring-bank.npz';authenticate(pp);p=np.load(pp)
        ii,jj=p['rows'],p['cols'];np.testing.assert_allclose(T,p['truth_covariance'],rtol=1e-13,atol=1e-13)
        fp=root/f'analysis/{arm}/full-mixing.npz';authenticate(fp);mix=dict(np.load(fp))
        assert mix['traces'].shape==(4,500,1028)
        # 1024 entries, trace, norm; final two linearized-error probes are excluded.
        selected=np.unique(np.r_[np.argsort(mix['rhat'][:1026])[-3:],np.argsort(mix['bulk_ess'][:1026])[:3]])
        labels=[]
        for j in selected:
            if j<1024:
                i1,g1=divmod(int(ii[j]),len(genes));i2,g2=divmod(int(jj[j]),len(genes))
                labels.append(f'probe {j}: cell {cells[i1]} type {ids[cells[i1]]} gene {genes[g1]} / cell {cells[i2]} type {ids[cells[i2]]} gene {genes[g2]}')
            else:labels.append('full matrix trace' if j==1024 else 'full matrix Frobenius norm')
        means=np.zeros((4,4,9,*T.shape));Rmeans=np.zeros((4,4,K,len(cells),len(cells)))
        Bmeans=np.zeros((4,4,*trueB.shape));Fmeans=np.zeros((4,4,*trueF.shape))
        mechanisms=[];probe_components=[];native_orders=[];sweeps=[];factor_metrics=[]
        for chain in range(4):
            folder=root/f'runs/{arm}/harmonic-{chain}'
            for n in ('status.json','events.jsonl'):authenticate(folder/n)
            status=json.loads((folder/'status.json').read_text());assert status['status']=='complete' and status['retained']==500
            files=[];excluded=[]
            for path in sorted((folder/'draws').glob('sweep-*.npz')):
                if '.tmp.' in path.name:continue
                with np.load(path) as d:epoch=int(d['epoch'])
                (files if epoch==status['epoch'] else excluded).append(path)
            assert len(files)==500
            mech=[];pc=[];orders=[];ss=[];fm=[]
            for draw,path in enumerate(files):
                authenticate(path)
                with np.load(path) as z:d={k:z[k] for k in z.files}
                B=d['loading']*d['alpha'];b=B.reshape(-1,K)
                corr=tb.T@b/(np.linalg.norm(tb,axis=0)[:,None]*np.linalg.norm(b,axis=0)[None,:])
                rr,order=linear_sum_assignment(-abs(corr));sg=np.sign(corr[rr,order]);sg[sg==0]=1
                AB=B[:,:,order]*sg;AF=d['eta'][order]/d['alpha'][order,None]*sg[:,None]
                S,N,E=components(d,ids,cells,genes,order);P=np.concatenate([S,N,E[None]])
                C=P.sum(0);np.testing.assert_allclose(C[ii,jj],mix['traces'][chain,draw,:1024],rtol=1e-11,atol=1e-12)
                np.testing.assert_allclose([np.trace(C),np.linalg.norm(C)],mix['traces'][chain,draw,1024:1026],rtol=1e-12)
                for wi,sl in enumerate(WINDOWS.values()):
                    if draw in range(*sl.indices(500)):
                        means[chain,wi]+=P;Rmeans[chain,wi]+=d['kernels'][order];Bmeans[chain,wi]+=AB;Fmeans[chain,wi]+=AF
                vals=[];fmrow=[]
                for k,raw in enumerate(order):
                    norm=np.sum(AB[:,:,k]**2);zeta=d['zeta'][raw];R=d['kernels'][raw]
                    wd=pdist(d['warped'][raw,cells]);dt=pdist(truth['warped'][k,cells])
                    vals.extend([norm*zeta,norm*(1-zeta),norm,math.sqrt(norm),zeta,d['q'][raw,1],np.log(d['tau'][raw]),np.log(np.mean(d['phi'][:,raw])),np.mean(R*R),recovery(R,td['kernels'][k])['relative_frobenius'],abs(corr[k,raw]),np.corrcoef(AF[k],trueF[k])[0,1],np.linalg.norm(wd-dt)/np.linalg.norm(dt),np.mean(wd),d['minimum_det'][raw]])
                    fmrow.append([recovery(S[k]+N[k],ts[k]+tn[k])['relative_frobenius'],np.linalg.norm(S[k]+N[k])])
                vals.extend([np.mean(d['sigma2']),*d['sigma2'][genes],*np.log(d['delta'])])
                mech.append(vals);fm.append(fmrow);orders.append(order);ss.append(int(d['sweep']))
                pc.append(np.array([P[:,ii[j],jj[j]] if j<1024 else np.trace(P,axis1=1,axis2=2) if j==1024 else np.linalg.norm(P,axis=(1,2)) for j in selected]))
            for wi,sl in enumerate(WINDOWS.values()):
                count=len(range(*sl.indices(500)))
                for x in (means,Rmeans,Bmeans,Fmeans):x[chain,wi]/=count
            mechanisms.append(np.array(mech));probe_components.append(np.array(pc));native_orders.append(np.array(orders));sweeps.append(np.array(ss));factor_metrics.append(np.array(fm))
            events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
            rewarm=[x for x in events if x['event']=='rewarm_trigger']
            retention.append(dict(arm=arm,chain=chain,final_epoch=status['epoch'],retained_first=ss[0],retained_last=ss[-1],retained_count=500,earlier_epoch_draws=len(excluded),rewarm_events=rewarm))
            for ev in events:
                if ev['event']=='transition' and ev['divergence']:
                    saved_sweep=int(ev['sweep'])+1 # transition logs the counter before sweep increments
                    match=np.where(np.array(ss)==saved_sweep)[0]
                    kept=ev['stage']=='production' and ev['epoch']==status['epoch'] and len(match)==1
                    aligned=int(np.where(np.array(orders)[int(match[0])]==int(ev['factor']))[0][0])+1 if kept else None
                    divergences.append(dict(arm=arm,chain=chain,stage=ev['stage'],epoch=ev['epoch'],logged_sweep=ev['sweep'],associated_completed_sweep=saved_sweep,raw_factor=ev['factor'],aligned_factor=aligned,retained=kept,retained_index=int(match[0])+1 if kept else None,energy_error=ev.get('energy_error'),max_energy_error=ev.get('max_energy_error'),acceptance=ev['acceptance'],leapfrogs=ev['leapfrogs']))
            print('REVIEW_CHAIN',arm,chain,'retained',ss[0],ss[-1],flush=True)
        mech=np.array(mechanisms);pcs=np.array(probe_components);sw=np.array(sweeps);orders=np.array(native_orders)
        # Recompute the worst probes independently through the same declared rank diagnostic.
        check=statistics(mix['traces'][:,:,selected]);np.testing.assert_allclose(check['rhat'],mix['rhat'][selected],rtol=1e-12)
        np.testing.assert_allclose(check['bulk_ess'],mix['bulk_ess'][selected],rtol=1e-12)
        np.savez_compressed(out/(arm+'-review-traces.npz'),mechanisms=mech,columns=mechcols,probe_components=pcs,selected=selected,probe_traces=mix['traces'][:,:,selected],sweeps=sw,orders=orders,factor_metrics=factor_metrics)
        matrix_out[arm+'_window_components']=means;matrix_out[arm+'_window_correlations']=Rmeans
        pooled=means.mean(0);full=pooled[0].sum(0)
        original=np.load(root/f'analysis/{arm}/harmonic-covariance.npz')['mean'];np.testing.assert_allclose(full,original,rtol=1e-12,atol=1e-12)
        saved=np.load(root/f'analysis/{arm}/component-means.npz')
        for x,y in [(pooled[0,:4],saved['spatial']),(pooled[0,4:8],saved['nugget']),(pooled[0,8],saved['noise'])]:np.testing.assert_allclose(x,y,rtol=1e-12,atol=1e-12)
        for chain in list(range(4))+['pooled']:
            cm=pooled if chain=='pooled' else means[chain]
            for wi,(name,sl) in enumerate(WINDOWS.items()):
                M=cm[wi].sum(0);met=scale_shape(M,T)
                windows.append(dict(arm=arm,chain=chain,window=name,draws=len(range(*sl.indices(500)))*(4 if chain=='pooled' else 1),**met))
                pm=cm[wi];o=oracle(pm,T) if name=='all' else None
                if o:oracles.append(dict(arm=arm,chain=chain,**o))
                if name=='all':
                    G=gram_errors(pm,TP,T);pf=np.r_[pm[:4]+pm[4:8],pm[8:]];tf=np.r_[ts+tn,te[None]]
                    GF=gram_errors(pf,tf,T)
                    grams.append(dict(arm=arm,chain=chain,parts=PARTS,gram=G,factor_gram=GF))
            for wi,name in enumerate(WINDOWS):
                mc=mech[:,:, :] if chain=='pooled' else mech[chain:chain+1]
                mm=mc[:,list(WINDOWS.values())[wi]].reshape(-1,len(mechcols))
                rm=Rmeans[:,wi].mean(0) if chain=='pooled' else Rmeans[chain,wi]
                bm=Bmeans[:,wi].mean(0) if chain=='pooled' else Bmeans[chain,wi]
                ff=Fmeans[:,wi].mean(0) if chain=='pooled' else Fmeans[chain,wi]
                for k in range(K):
                    row=dict(arm=arm,chain=chain,window=name,factor=k+1)
                    for j,n in enumerate(mech_names[:5]):
                        vals=mm[:,k*len(mech_names)+j];row[n]=np.mean(vals);row[n+'_sd']=np.std(vals)
                    row.update(correlation_rfrob=recovery(rm[k],td['kernels'][k])['relative_frobenius'],correlation_cosine=recovery(rm[k],td['kernels'][k])['covariance_cosine'],factor_covariance_rfrob=recovery(cm[wi,k]+cm[wi,k+4],ts[k]+tn[k])['relative_frobenius'],paint_mean_correlation=np.corrcoef(ff[k],trueF[k])[0,1],paint_mean_rfrob=np.linalg.norm(ff[k]-trueF[k])/np.linalg.norm(trueF[k]),loading_mean_rfrob=np.linalg.norm(bm[:,:,k]-trueB[:,:,k])/np.linalg.norm(trueB[:,:,k]))
                    factors.append(row)
        bywindow={}
        for wi,name in enumerate(WINDOWS):
            cs=means[:,wi].sum(1);M=cs.mean(0);dif=cs-M;spread=np.sqrt(np.mean(np.sum(dif*dif,axis=(1,2))))/nt
            D=np.zeros((4,4))
            for i,j in itertools.combinations(range(4),2):
                D[i,j]=D[j,i]=np.linalg.norm(cs[i]-cs[j])/nt
                row=dict(arm=arm,window=name,chain1=i,chain2=j,relative_distance=D[i,j],relative_to_pooled_fit=np.linalg.norm(cs[i]-cs[j])/np.linalg.norm(M))
                for k in range(K):row[f'factor_{k+1}_distance']=np.linalg.norm(means[i,wi,k]+means[i,wi,k+4]-means[j,wi,k]-means[j,wi,k+4])/nt
                distances.append(row)
            bywindow[name]=dict(distance_matrix=D,maximum_pair_distance=float(D.max()),rms_distance_from_chain_average=float(spread))
        disagreement=np.mean((means[:,0].sum(1)-full)**2,axis=0)/nt**2
        matrix_out[arm+'_between_chain_entry_energy']=disagreement
        failed=(mix['rhat'][:1024]>=1.01)|(mix['bulk_ess'][:1024]<100)
        mask=np.zeros(T.shape,bool);mask[ii[failed],jj[failed]]=True;mask[jj[failed],ii[failed]]=True
        unmasked=np.zeros(T.shape,bool);unmasked[ii,jj]=True;unmasked[jj,ii]=True
        report=dict(windows=bywindow,probe_count=1024,screen_quantity_count=1026,failed_entry_probes=int(failed.sum()),failed_probe_energy_fraction=float(disagreement[mask].sum()/disagreement.sum()),sampled_entry_energy_fraction=float(disagreement[unmasked].sum()/disagreement.sum()),probes=[],factor_alignment_raw_indices={f'factor_{k+1}':np.unique(orders[:,:,k],return_counts=True) for k in range(K)})
        # Quantify both largest norm-relevant disagreement and worst standardized diagnostics.
        rank=np.argsort(disagreement.ravel())[::-1];cum=np.cumsum(disagreement.ravel()[rank])/disagreement.sum()
        report['entries_for_half_between_chain_energy']=int(np.searchsorted(cum,.5)+1)
        report['largest_disagreement_entries']=[dict(row=int(v//len(T)),column=int(v%len(T)),energy_fraction=float(disagreement.ravel()[v]/disagreement.sum()),chain_means=means[:,0].sum(1).reshape(4,-1)[:,v]) for v in rank[:10]]
        for si,j in enumerate(selected):
            vals=mix['traces'][:,:,j];meansq=vals.mean(1)
            # Within-chain demeaning avoids treating four chain offsets as 2,000 independent observations.
            vx=(vals-vals.mean(1,keepdims=True)).ravel();mx=(mech-mech.mean(1,keepdims=True)).reshape(-1,len(mechcols))
            denom=np.linalg.norm(vx)*np.linalg.norm(mx,axis=0)
            assoc=np.divide(vx@mx,denom,out=np.zeros(len(mechcols)),where=denom>0)
            top=np.argsort(abs(assoc))[-8:][::-1]
            entry=dict(index=int(j),label=labels[si],rhat=float(mix['rhat'][j]),bulk_ess=float(mix['bulk_ess'][j]),tail_ess=float(mix['tail_ess'][j]),chain_means=meansq,chain_sd=vals.std(1),between_chain_range=float(np.ptp(meansq)),within_chain_correlations={mechcols[x]:float(assoc[x]) for x in top},component_chain_means=pcs[:,:,si,:].mean(1))
            if j<1024:
                i1,g1=divmod(int(ii[j]),len(genes));i2,g2=divmod(int(jj[j]),len(genes))
                entry.update(row=int(ii[j]),column=int(jj[j]),cell1=int(cells[i1]),cell2=int(cells[i2]),type1=int(ids[cells[i1]]),type2=int(ids[cells[i2]]),gene1=int(genes[g1]),gene2=int(genes[g2]),truth=float(T[ii[j],jj[j]]),between_chain_entry_energy_fraction=float((1 if ii[j]==jj[j] else 2)*disagreement[ii[j],jj[j]]/disagreement.sum()))
            report['probes'].append(entry);probes_rows.append(dict(arm=arm,**{k:v for k,v in entry.items() if not isinstance(v,(dict,list,np.ndarray))}))
        reports[arm]=report
        fig,axes=plt.subplots(len(selected),2,figsize=(14,3*len(selected)),squeeze=False)
        for si,j in enumerate(selected):
            for ch in range(4):axes[si,0].plot(np.arange(1,501),mix['traces'][ch,:,j],lw=.65,alpha=.8,label=f'chain {ch}')
            axes[si,0].set_title(f'{labels[si]}\nRhat {mix["rhat"][j]:.3f}, bulk ESS {mix["bulk_ess"][j]:.1f}',fontsize=9)
            axes[si,0].set_xlabel('Retained draw index (rewarm epochs excluded)')
            cmeans=pcs[:,:,si,:].mean(1)
            for ch in range(4):axes[si,1].plot(np.arange(9),cmeans[ch]-cmeans.mean(0),'.-',label=f'chain {ch}')
            axes[si,1].axhline(0,color='k',lw=.5);axes[si,1].set_xticks(range(9),PARTS,rotation=45,ha='right')
            axes[si,1].set_title('Component mean departures from four-chain average'+(' (norms are not additive)' if j==1025 else ''),fontsize=9)
        axes[0,0].legend(ncol=4);fig.tight_layout();savefig(fig,arm+'-worst-probes')
        fig,axes=plt.subplots(4,7,figsize=(23,12),squeeze=False)
        names=['spatial_power','nugget_power','loading_norm','zeta','correlation_energy','log_smoothing','log_tau']
        for k in range(K):
            for col,n in enumerate(names):
                index=mechcols.index(f'{n}_F{k+1}')
                for ch in range(4):axes[k,col].plot(range(1,501),mech[ch,:,index],lw=.55,alpha=.7,label=f'chain {ch}')
                axes[k,col].set_title(f'F{k+1} {n}',fontsize=9)
        axes[0,0].legend(fontsize=7);fig.tight_layout();savefig(fig,arm+'-factor-trajectories')
        fig,axes=plt.subplots(2,4,figsize=(15,6))
        cols=[mechcols.index(f'log_mean_phi_F{k+1}') for k in range(K)]+[mechcols.index('mean_noise')]+[mechcols.index(f'noise_gene_{g}') for g in genes[:3]]
        for ax,col in zip(axes.ravel(),cols):
            for ch in range(4):ax.plot(range(1,501),mech[ch,:,col],lw=.6,alpha=.7)
            ax.set_title(mechcols[col]);ax.set_xlabel('Retained index')
        fig.tight_layout();savefig(fig,arm+'-shrinkage-noise')
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        im=axes[0].imshow(bywindow['all']['distance_matrix'],cmap='viridis',vmin=0);fig.colorbar(im,ax=axes[0]);axes[0].set_title('Chain-mean distances / ||truth||')
        im=axes[1].imshow(np.sqrt(disagreement),cmap='magma');fig.colorbar(im,ax=axes[1]);axes[1].set_title('Between-chain RMS entry differences / ||truth||')
        fig.tight_layout();savefig(fig,arm+'-matrix-disagreement')
    # Joint matched-pair stability plot, without selecting a favorable window.
    fig,axes=plt.subplots(2,4,figsize=(15,7))
    for ch in range(4):
        for arm in ('O','A'):
            rr=[x for x in windows if x['arm']==arm and x['chain']==ch]
            for ax,key in zip(axes[:,ch],['relative_frobenius','covariance_cosine']):
                ax.plot(range(4),[x[key] for x in rr],'o-',label=arm)
                ax.set_xticks(range(4),list(WINDOWS),rotation=25,ha='right');ax.set_title(f'Pair {ch}: {key}')
        axes[0,ch].legend()
    fig.tight_layout();savefig(fig,'window-recovery')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,arm in zip(axes,('O','A')):
        oo=[x for x in oracles if x['arm']==arm]
        for x in oo:
            ax.plot(range(4),[x['A']['relative_frobenius'],x['A']['whole_matrix_oracle_rfrob'],x['B_four_factors']['recovery']['relative_frobenius'],x['C_spatial_and_nugget']['recovery']['relative_frobenius']],'o-',lw=2 if x['chain']=='pooled' else .8,label=str(x['chain']))
        ax.axhline(.13,color='k',ls='--',label='0.13 contextual reference');ax.set_xticks(range(4),['A: posterior','Whole scale','B: 4 factors','C: 8 parts'],rotation=20);ax.set_title(arm+' retrospective oracle diagnostics');ax.legend()
    fig.tight_layout();savefig(fig,'oracle-reallocation')
    fig,axes=plt.subplots(1,2,figsize=(12,5));gs=[next(x for x in grams if x['arm']==arm and x['chain']=='pooled')['factor_gram'] for arm in ('O','A')];lim=max(abs(g).max() for g in gs)
    for ax,arm,g in zip(axes,('O','A'),gs):
        im=ax.imshow(g,cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set_title(arm+' error inner products / ||truth||²');ax.set_xticks(range(5),['F1','F2','F3','F4','noise']);ax.set_yticks(range(5),['F1','F2','F3','F4','noise'])
        for i in range(5):
            for j in range(5):ax.text(j,i,f'{g[i,j]:.3g}',ha='center',va='center',fontsize=8)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.7);savefig(fig,'error-inner-products')
    np.savez_compressed(out/'window-component-means.npz',**matrix_out)
    csvwrite(out/'windows.csv',windows);csvwrite(out/'matrix-distances.csv',distances);csvwrite(out/'factor-summaries.csv',factors)
    csvwrite(out/'worst-probes.csv',probes_rows);csvwrite(out/'divergences.csv',divergences)
    csvwrite(out/'oracles.csv',[dict(arm=x['arm'],chain=x['chain'],posterior_rfrob=x['A']['relative_frobenius'],whole_multiplier=x['A']['whole_matrix_multiplier'],whole_rfrob=x['A']['whole_matrix_oracle_rfrob'],four_rfrob=x['B_four_factors']['recovery']['relative_frobenius'],eight_rfrob=x['C_spatial_and_nugget']['recovery']['relative_frobenius'],four_weights=json.dumps(x['B_four_factors']['weights'].tolist()),eight_weights=json.dumps(x['C_spatial_and_nugget']['weights'].tolist())) for x in oracles])
    truth_summary=[dict(factor=k+1,loading_norm_sq=trueNorm[k],loading_norm=np.sqrt(trueNorm[k]),spatial_power=trueNorm[k]*truth['zeta'][k],nugget_power=trueNorm[k]*(1-truth['zeta'][k]),zeta=truth['zeta'][k]) for k in range(K)]
    result=dict(source=spec['source_commit'],windows=windows,oracles=oracles,factors=factors,truth_factors=truth_summary,error_inner_products=grams,mixing=reports,retention=retention,divergences=divergences,elapsed_seconds=time.perf_counter()-began,
        definitions=dict(scoring='40 fixed cells x 6 fixed genes = 240 observations. Full 240x240 ordered-entry Frobenius inner product, both triangles and diagonal, equal weights. RFrob and cosine use exactly the same entries. Whole scaling includes fitted noise; B/C keep it fixed.',probes='1024 upper-triangle entries sampled without replacement using seed 511, plus full matrix trace and Frobenius norm. Rank-normalized split R-hat (including folded rank diagnostic) and bulk/tail ESS via ArviZ. Final two RFrob/cosine delta-method projections in full-mixing.npz are excluded from the screen.',windows='All 500, first 250, last 250, final 125; no choice of preferred window. All final-epoch draws, including divergence-associated states.',alignment='Drawwise Hungarian absolute physical-loading cosine to truth, sign corrected for paint/loading summaries only. Evaluation only; total covariance invariant to permutation/sign.',powers='Physical B=alpha*loading, F=eta/alpha. Spatial power ||B_k||^2*zeta, nugget power ||B_k||^2*(1-zeta), across all C*G loadings; joint products averaged per draw. Loading norm=sqrt(sum B^2); both E[norm] and E[norm^2] reported.',paint='Saved eta/alpha includes factor nugget; paint correlation is Pearson correlation of the aligned posterior mean latent factor, distinct from correlation-matrix recovery and expression covariance cosine.',retention='Transition event sweep is the pre-increment counter; its completed draw is sweep+1. All production draws saved before health check. Rewarm increments epoch and resets retention; 300 per-factor adaptation transitions then 25 Gibbs cooldown, then new production. Two bad consecutive 25-transition windows (acceptance<0.6 or divergences>0.05) trigger a selected-factor rewarm. No discarded divergent draws within the final epoch.',oracle='Truth-only NNLS after joint-draw averaging, with positive column normalization and KKT checks. These are retrospective attainable-span diagnostics, not fitted estimates, prior tuning, or posterior corrections.',error_gram='G_ab=<component_error_a,component_error_b>/||true_full_covariance||^2. Sum of ALL entries equals RFrob^2. Off-diagonal interaction enters twice; negative values cancel. Factor-specific relative errors cannot be added.',causality='Saved-state associations and temporal co-movement do not identify an update as a cause. Recommendations must distinguish observed weak quantities from demonstrated conditional mechanisms.'))
    dump(out/'review.json',result);dump(out/'used-input-hashes.json',used)
    page='<!doctype html><meta charset="utf-8"><title>Saved-draw prior review</title><style>body{font:16px system-ui;max-width:1400px;margin:32px auto;padding:12px}img{width:100%}pre{white-space:pre-wrap}a{color:#135b8b}</style><h1>Saved-draw covariance review</h1><p>No new chains or model changes. All windows retained as diagnostics; oracle weights use truth retrospectively only.</p>'
    page+='<p><a href="review.json">All calculations</a> | <a href="windows.csv">Every window</a> | <a href="oracles.csv">Oracle table</a> | <a href="factor-summaries.csv">Factor summaries</a> | <a href="matrix-distances.csv">Matrix distances</a> | <a href="divergences.csv">Every divergence</a></p>'
    page+='<h2>Definitions</h2><pre>'+html.escape(json.dumps(result['definitions'],indent=2))+'</pre>'
    for name in ['window-recovery','oracle-reallocation','error-inner-products']+[n for n in figures if n not in ('window-recovery','oracle-reallocation','error-inner-products')]:page+=f'<h2>{html.escape(name)}</h2><a href="{name}.pdf">PDF</a><img src="{name}.png">'
    (out/'report.html').write_text(page,encoding='utf-8');print('REVIEW_COMPLETE',out,'seconds',result['elapsed_seconds'],flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('output',type=Path);args=ap.parse_args();analyze(args.root,args.output)
