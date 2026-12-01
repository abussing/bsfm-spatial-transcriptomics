"""Correlated saved-geometry reweighting, with explicit overlap qualifications."""
import argparse, hashlib, html, json, time, zipfile
from pathlib import Path
import numpy as np
import arviz as az
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from .geometry_reweight import setup
from .scale_audit import load, dump
from .score import recovery
from .frozen_geometry_score import table


def mean_uncertainty(x):
    """MC error for equally long independent chains; retain within-chain order.

    Ratio estimators supply their centered influence function to this routine.
    Batch sizes are fixed in the external recipe, not selected for small error.
    """
    x=np.asarray(x,float);x=x[:,:,None] if x.ndim==2 else x
    C,N,P=x.shape;out={}
    ds=xr.Dataset({'v':(('chain','draw','quantity'),x)})
    out['spectral_mcse']=az.mcse(ds,method='mean')['v'].values
    out['ess_mean']=az.ess(ds,method='mean')['v'].values
    out['rhat']=az.rhat(ds,method='rank')['v'].values if C>1 else np.full(P,np.nan)
    for b in (25,50,100):
        B=N//b
        if B<2:out['batch_'+str(b)]=np.full(P,np.nan);continue
        batches=x[:,:B*b].reshape(C,B,b,P).mean(2)
        out['batch_'+str(b)]=np.sqrt(np.sum(np.var(batches,axis=1,ddof=1)/B,axis=0))/C
    out['mcse_max']=np.nanmax(np.array([out[k] for k in ['spectral_mcse','batch_25','batch_50','batch_100']]),axis=0)
    return out


def estimate(g0,g1,logw):
    """Original, ratio-weighted alternative, and PAIRED effect MCSE."""
    w=np.exp(logw-logsumexp(logw))*logw.size
    a=float(np.mean(g0)); b=float(np.mean(w*g1))
    f0=g0-a; f1=w*(g1-b); diff=f1-f0
    cube=np.stack([f0,f1,diff],axis=-1);unc=mean_uncertainty(cube)
    return dict(original=a,alternative=b,change=b-a,
        **{key+'_'+label:float(v[i]) for key,v in unc.items() for i,label in enumerate(('original','alternative','change'))})


def concentration(logw):
    w=np.exp(logw-logsumexp(logw));flat=w.ravel();C,N=w.shape
    hist=np.sort(flat)[::-1];top=max(1,int(np.ceil(len(flat)*.01)))
    return dict(concentration_ess=float(1/np.sum(w*w)),max_weight=float(w.max()),top_one_percent=float(hist[:top].sum()),
        top_ten_percent=float(hist[:max(1,int(np.ceil(len(flat)*.1)))].sum()),
        chain_weight_shares=w.sum(1),first_half_share=float(w[:,:N//2].sum()),
        draws_for_half_mass=int(np.searchsorted(np.cumsum(hist),.5)+1),
        log_geometry_normalizer=float(logsumexp(logw)-np.log(logw.size)))


def run(root):
    tick=time.perf_counter();t,c=setup(root);spec=c['new_spec'];out=root/'analysis';out.mkdir(exist_ok=True)
    chains={};checks=[];scalar=[]
    for task in c['spec']['tasks']:
        i=task['id'];p=root/'results'/f'chain-{i}.json'
        r=json.loads(p.read_text()); assert r['completed']==500
        records=r['records'];d=load(c['parent']/f'chains/chain-{i}/draws.npz');it=d['bank_iterations'].astype(int)
        m={n:d['metrics'][it,j] for j,n in enumerate(d['metric_names'])};q=d['q'][it]
        E=lambda key:np.array([x[key] for x in records])
        rb=d['correlation_bank'];meanvs=E('mean_vs');lw=E('log_weight')
        g={n:m[n] for n in ['h','distance_learned','distance_laml','mean_offdiagonal_correlation','beta_norm']}
        g.update(log_smoothing=q[:,1],smoothing=np.exp(q[:,1]),bounded_beta_norm=E('bounded_beta_norm'),
                 coefficient_penalty=E('coefficient_penalty'),correlation_rfrob=E('correlation_rfrob'),
                 correlation_bank_rfrob=E('correlation_bank_rfrob'))
        for n in m:
            if n.startswith('R_entry_'):g[n]=m[n]
        vals={n:np.column_stack([v,v]) for n,v in g.items()}
        vals.update(S=c['norm']*meanvs,zeta=E('mean_zeta'),mean_drawwise_RFrob=E('mean_draw_rfrob'),
                    nugget_power=np.full_like(meanvs,c['norm']*np.exp(t.nugget)))
        old=load(c['parent']/f'analysis/chain-{i}-covariance.npz')
        direct={n:g[n] for n in g};direct.update(S=m['S'],zeta=m['zeta'],mean_drawwise_RFrob=old['covariance_traces'][:,2],
                                               nugget_power=np.full(len(q),c['norm']*np.exp(t.nugget)))
        chains[i]=dict(task=task,q=q,R=rb,vs=meanvs,logw=lw,values=vals,direct=direct,seconds=r['seconds'])
        scalar.append(dict(chain=i,policy=task['policy'],start=task['start'],geometries=len(q),seconds=r['seconds'],
             max_refinement=float(E('refinement').max()),max_tail=float(E('tail_relative').max()),
             max_tail_error=float(E('tail_error_estimate').max()),min_bound=float(E('bounds')[:,0].min()),
             max_bound=float(E('bounds')[:,1].max()),max_expansions=int(E('expansions').max()),
             min_singular=float(E('smallest_singular').min()),likelihood_evaluations=int(E('likelihood_evaluations').sum())))
    table(out/'scalar-integration.csv',scalar)
    summaries=[];group_rows=[];bands=[];bandcounts=[];overlap={};covstats=[];means={};warnings=[];weightrows=[];baseline=[]
    figlist=[]
    def savefig(fig,name):
        fig.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight');fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig);figlist.append(name)
    def expression(V):return c['fixed']+c['outer']*V[c['ci'][:,None],c['ci'][None,:]]
    def contract(A):
        nc=len(c['cells']);ng=len(c['bank']['genes']);return (A*c['outer']).reshape(nc,ng,nc,ng).sum((1,3))
    def cov_compare(group,policy):
        lw=np.array([x['logw'] for x in group]);wn=np.exp(lw-logsumexp(lw))*lw.size
        R=np.array([x['R'] for x in group]);v=np.array([x['vs'] for x in group]);q=np.array([x['q'] for x in group])
        V0=v[:,:,0,None,None]*R;V1=v[:,:,1,None,None]*R;VD=np.exp(q[:,:,0,None,None])*R
        meanV=[VD.mean((0,1)),V0.mean((0,1)),np.mean(wn[:,:,None,None]*V1,axis=(0,1))]
        Cs=[expression(V) for V in meanV];T=c['truth_cov'];bnames=['direct_original','integrated_original','alternative']
        gradient=lambda C:(C-T)/(np.linalg.norm(T)*np.linalg.norm(C-T))
        gradcos=lambda C:T/(np.linalg.norm(C)*np.linalg.norm(T))-np.sum(C*T)/(np.linalg.norm(C)**3*np.linalg.norm(T))*C
        columns=[];names=[]
        inf=[VD-meanV[0],V0-meanV[1],wn[:,:,None,None]*(V1-meanV[2])]
        for C,F,label in zip(Cs,inf,bnames):
            for fun,name in [(gradient,'RFrob_mean'),(gradcos,'cosine_mean')]:
                columns.append(np.einsum('cdij,ij->cd',F,contract(fun(C))));names.append(label+'_'+name)
        # Paired differences account for using the same geometry draws.
        columns += [columns[2]-columns[0],columns[3]-columns[1],columns[4]-columns[2],columns[5]-columns[3]]
        names += ['baseline_RFrob_difference','baseline_cosine_difference','effect_RFrob_difference','effect_cosine_difference']
        u=mean_uncertainty(np.stack(columns,-1));recs=[]
        for j,(C,label) in enumerate(zip(Cs,bnames)):
            rec=dict(policy=policy,method=label,**recovery(C,T))
            rec.update(RFrob_MCSE=float(u['mcse_max'][2*j]),cosine_MCSE=float(u['mcse_max'][2*j+1]));recs.append(rec)
        effect=dict(policy=policy,RFrob_change=recs[2]['relative_frobenius']-recs[1]['relative_frobenius'],
            RFrob_change_MCSE=float(u['mcse_max'][8]),cosine_change=recs[2]['covariance_cosine']-recs[1]['covariance_cosine'],
            cosine_change_MCSE=float(u['mcse_max'][9]),baseline_RFrob_difference=recs[1]['relative_frobenius']-recs[0]['relative_frobenius'],
            baseline_RFrob_difference_MCSE=float(u['mcse_max'][6]),baseline_cov_relative_difference=float(np.linalg.norm(Cs[1]-Cs[0])/np.linalg.norm(Cs[0])))
        # Full entry uncertainty for the fixed scoring bank, retaining correlation.
        nc=len(c['cells']);entry=[]
        for j,label in [(1,'integrated_original'),(2,'alternative')]:
            U=mean_uncertainty(inf[j].reshape(len(group),500,nc*nc));E=U['mcse_max'].reshape(nc,nc)
            for a in range(nc):
                for b in range(nc):entry.append(dict(policy=policy,method=label,row=a,column=b,mean_vsR=float(meanV[j][a,b]),MCSE=float(E[a,b])))
        table(out/(policy+'-covariance-entry-uncertainty.csv'),entry)
        # Check integrated-original covariance against direct original using paired MCSE.
        D=mean_uncertainty((V0-VD).reshape(len(group),500,nc*nc))['mcse_max']
        delta=(meanV[1]-meanV[0]).ravel();valid=D>1e-14
        effect.update(baseline_entry_rms_z=float(np.sqrt(np.mean((delta[valid]/D[valid])**2))),
                      baseline_entry_max_abs_z=float(np.max(abs(delta[valid]/D[valid]))),
                      baseline_fraction_entries_above_3mcse=float(np.mean(abs(delta[valid])>3*D[valid])))
        wrong=np.mean(wn*v[:,:,1])*np.mean(wn[:,:,None,None]*R,axis=(0,1))
        effect['alternative_product_of_means_relative_error']=float(np.linalg.norm(wrong-meanV[2])/np.linalg.norm(meanV[2]))
        np.savez_compressed(out/(policy+'-covariance.npz'),truth=T,direct=Cs[0],original=Cs[1],alternative=Cs[2],
              direct_vsR=meanV[0],original_vsR=meanV[1],alternative_vsR=meanV[2],paired_original_entry_MCSE=D.reshape(nc,nc))
        means[policy]=Cs
        return recs,effect
    for policy in ['fresh','inherited']:
        group=[x for x in chains.values() if x['task']['policy']==policy];ids=[x['task']['id'] for x in group]
        lw=np.array([x['logw'] for x in group]);w=np.exp(lw-logsumexp(lw));overlap[policy]=concentration(lw)
        weight_unc=mean_uncertainty(np.exp(lw-logw_max(lw)))
        overlap[policy].update(weight_ess_mean=float(weight_unc['ess_mean'][0]),weight_rhat=float(weight_unc['rhat'][0]),
                              chain_ids=ids)
        for row,x in enumerate(group):
            for j in range(500):weightrows.append(dict(policy=policy,chain=x['task']['id'],start=x['task']['start'],
                    retained_index=j,log_geometry_weight=float(lw[row,j]),normalized_weight=float(w[row,j]),
                    log_smoothing=float(x['q'][j,1]),h=float(x['values']['h'][j,0])))
        for name in group[0]['values']:
            g=np.array([x['values'][name] for x in group]);res=estimate(g[:,:,0],g[:,:,1],lw)
            summaries.append(dict(policy=policy,quantity=name,**res))
            if name in ['S','zeta','mean_drawwise_RFrob']:
                direct=np.array([x['direct'][name] for x in group]);diff=g[:,:,0]-direct
                un=mean_uncertainty(diff)
                baseline.append(dict(policy=policy,quantity=name,direct=float(direct.mean()),integrated=float(g[:,:,0].mean()),
                    difference=float(diff.mean()),paired_MCSE=float(un['mcse_max'][0]),paired_z=float(diff.mean()/un['mcse_max'][0])))
        # Predeclared separate chain, family and temporal diagnostics.
        selectors=[('chain_'+str(x['task']['id']),[j],slice(None)) for j,x in enumerate(group)]
        selectors += [('start_'+start,[j for j,x in enumerate(group) if x['task']['start']==start],slice(None)) for start in ['learned','laml']]
        selectors += [('first_half',list(range(4)),slice(0,250)),('second_half',list(range(4)),slice(250,500))]
        for label,ix,sl in selectors:
            L=lw[ix,sl];diag=concentration(L)
            for name in ['h','S','distance_learned','distance_laml','correlation_rfrob','mean_drawwise_RFrob','log_smoothing']:
                g=np.array([x['values'][name] for x in group])[ix,sl]
                group_rows.append(dict(policy=policy,group=label,quantity=name,draws=L.size,**estimate(g[:,:,0],g[:,:,1],L),
                                      max_weight=diag['max_weight'],concentration_ess=diag['concentration_ess']))
        # Shared fixed smoothing bands. No smoothing values are replaced or integrated.
        rho=np.array([x['q'][:,1] for x in group]);edges=spec['smoothing_log_bands'];edges=np.array([-np.inf]+edges+[np.inf])
        for b,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            mask=(rho>=lo)&(rho<hi);nn=int(mask.sum());mass=float(w[mask].sum())
            for j,x in enumerate(group):bandcounts.append(dict(policy=policy,band=b,lower=lo,upper=hi,chain=x['task']['id'],count=int(mask[j].sum()),weighted_mass=float(w[j][mask[j]].sum())))
            if not nn:continue
            for name in ['h','S','correlation_rfrob','distance_laml','mean_drawwise_RFrob','beta_norm','bounded_beta_norm','coefficient_penalty']:
                g=np.array([x['values'][name] for x in group]);a=float(g[:,:,0][mask].mean());bb=float(np.sum(w[mask]*g[:,:,1][mask])/mass)
                # Within-band ratio influence retains zeros outside the band and chain order.
                f0=mask*(g[:,:,0]-a)/mask.mean();f1=w*lw.size*mask*(g[:,:,1]-bb)/mass
                un=mean_uncertainty(np.stack([f0,f1,f1-f0],axis=-1))
                bands.append(dict(policy=policy,band=b,lower=lo,upper=hi,quantity=name,count=nn,original_mass=float(mask.mean()),
                     alternative_mass=mass,original=a,alternative=bb,change=bb-a,original_MCSE=float(un['mcse_max'][0]),
                     alternative_MCSE=float(un['mcse_max'][1]),change_MCSE=float(un['mcse_max'][2]),
                     populated_chains=int(sum(mask.any(1)))))
        rec,effect=cov_compare(group,policy);covstats+=rec;checks.append(effect)
        # Global full-cell mean correlation saved by workers without storing 4000 dense matrices.
        ars=[load(root/'results'/f'chain-{i}-correlations.npz') for i in ids]
        logmax=max(float(a['log_weight_scale']) for a in ars)
        r1=sum(a['weighted_sum']*np.exp(a['log_weight_scale']-logmax) for a in ars)/sum(a['scaled_weight_sum']*np.exp(a['log_weight_scale']-logmax) for a in ars)
        r0=sum(a['original_sum'] for a in ars)/2000
        dump(out/(policy+'-mean-correlation-recovery.json'),dict(original=recovery(r0,c['trueR']),alternative=recovery(r1,c['trueR']),
              scope='Full 400-cell mean correlations; entry MCSE supplied separately for the fixed 40-cell bank'))
        np.savez_compressed(out/(policy+'-mean-correlations.npz'),original=r0,alternative=r1,truth=c['trueR'],
                            learned=c['references'][0],laml=c['references'][1])
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for ax,key in zip(axes.ravel(),['h','S','correlation_rfrob','log_smoothing']):
            g=np.array([x['values'][key] for x in group]);ax.hist(g[:,:,0].ravel(),bins=35,density=True,histtype='step',lw=1.5,label='Original')
            ax.hist(g[:,:,1].ravel(),weights=w.ravel(),bins=35,density=True,histtype='step',lw=1.5,label='Alternative')
            ax.set_xlabel(key+(' (conditional mean)' if key=='S' else ''));ax.legend()
        fig.suptitle(policy+' saved geometry distributions');savefig(fig,policy+'-distributions')
        fig,axes=plt.subplots(2,2,figsize=(11,7))
        for j,x in enumerate(group):
            axes[0,0].plot(np.arange(500),w[j],label=f"chain {x['task']['id']}",lw=.65)
            axes[0,1].scatter(x['values']['h'][:,0],lw[j],s=5,alpha=.5)
            axes[1,0].scatter(rho[j],lw[j],s=5,alpha=.5)
            axes[1,1].plot(rho[j],lw=.65,label=str(x['task']['id']))
        axes[0,0].set(xlabel='Retained index',ylabel='Normalized geometry weight');axes[0,0].legend()
        axes[0,1].set(xlabel='h',ylabel='log marginal weight');axes[1,0].set(xlabel='log smoothing',ylabel='log marginal weight')
        axes[1,1].set(xlabel='Retained index',ylabel='log smoothing');savefig(fig,policy+'-weights')
        fig,axes=plt.subplots(1,4,figsize=(14,3.5));lim=np.quantile(abs(c['truth_cov']),.99)
        for ax,C,label in zip(axes,[c['truth_cov']]+means[policy],['Truth (evaluation)','Direct original','Integrated original','Alternative']):
            im=ax.imshow(C,cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set_title(label);ax.set_xticks([]);ax.set_yticks([])
        fig.colorbar(im,ax=list(axes),shrink=.7);savefig(fig,policy+'-covariances')
        fig,axes=plt.subplots(1,3,figsize=(12,3.5))
        for ax,key in zip(axes,['h','S','correlation_rfrob']):
            br=[b for b in bands if b['policy']==policy and b['quantity']==key]
            for label,offset in [('original',-.08),('alternative',.08)]:
                ax.errorbar([r['band']+offset for r in br],[r[label] for r in br],yerr=[2*r[label+'_MCSE'] for r in br],fmt='o-',label=label)
            ax.set(xlabel='Fixed log-smoothing band',ylabel=key);ax.legend(fontsize=8)
        savefig(fig,policy+'-smoothing')
    table(out/'summaries.csv',summaries);table(out/'groups.csv',group_rows);table(out/'baseline-reconstruction.csv',baseline)
    table(out/'smoothing-bands.csv',bands);table(out/'smoothing-chain-counts.csv',bandcounts)
    table(out/'geometry-weights.csv',weightrows);table(out/'covariance-recovery.csv',covstats)
    dump(out/'overlap.json',overlap);dump(out/'covariance-checks.json',checks)
    for r in baseline:
        if abs(r['paired_z'])>4:warnings.append('Original-target reconstruction discrepancy: '+str(r))
    for policy,d in overlap.items():
        if d['max_weight']>.05 or d['concentration_ess']<100 or max(d['chain_weight_shares'])>.6:
            warnings.append(policy+': concentrated marginal-geometry weights; treat full alternative estimates as unresolved')
    report=dict(parent_source=spec['parent_source'],source=spec['source_commit'],scope='One frozen native conditional, raw factor 0 / aligned factor 2',
        primary='fresh',sensitivity='inherited',summaries=summaries,overlap=overlap,covariance=covstats,checks=checks,
        warnings=warnings,scalar_validation=scalar,analysis_seconds=time.perf_counter()-tick,
        total_integration_cpu_seconds=sum(x['seconds'] for x in chains.values()),
        qualifications=['Fresh arm has zero retained divergences, but slow smoothing and low BFMI remain.',
                        'Inherited arm retains every draw, including its three divergent-associated transitions.',
                        'MCSE describes attained exploration only, not missing geometry/smoothing regions.',
                        'The nugget power is exactly fixed. The earlier 15% increase is outside this conditional.',
                        'Loading, shrinkage, other paints and gene noise are fixed; no full-fit conclusion.',
                        'Weight ESS is a concentration measure, not an independent-sample accuracy claim.',
                        'S distributions in plots are conditional means, not complete marginal spatial-power densities.'])
    dump(out/'summary.json',report)
    text='SAVED-GEOMETRY NUGGET-ANCHORED PRIOR DIAGNOSTIC\n\n'
    text+='Numerically integrated spatial variance at all 4,000 saved geometries. No new MCMC.\n'
    text+='Fresh and inherited arms are separate. Complete original hierarchy retained. Anchor c0=0.5.\n'
    for policy in ['fresh','inherited']:
        text+='\n'+policy.upper()+'\n'
        for name in ['h','S','correlation_rfrob','distance_laml','nugget_power']:
            r=next(x for x in summaries if x['policy']==policy and x['quantity']==name)
            text+=f"{name}: {r['original']:.6g} -> {r['alternative']:.6g}; change {r['change']:.6g}, MCSE {r['mcse_max_change']:.3g}\n"
        text+='Weight concentration: '+json.dumps(overlap[policy],default=lambda x:x.tolist())+'\n'
    text+='\nQUALIFICATIONS\n'+'\n'.join(report['qualifications'])+'\n'+'\n'.join(warnings)
    text+='\n\nRead group and smoothing tables before treating the alternative as resolved. No further experiment launched.\n'
    (root/'RESULTS_FOR_REVIEW.txt').write_text(text)
    page='<meta charset="utf-8"><title>Geometry and physical power: saved-draw prior sensitivity</title><style>body{font:16px system-ui;max-width:1350px;margin:30px auto;padding:15px}img{max-width:100%}pre{white-space:pre-wrap}td,th{padding:6px;border-bottom:1px solid #ddd}</style><h1>Geometry and physical power under one alternative loading prior</h1>'
    page+='<pre>'+html.escape(text)+'</pre><p>The geometry prior cancels only from the scalar normalizer ratio. It remains represented by the sampled geometry distribution. Smoothing is neither fixed nor integrated here.</p>'
    for f in ['summaries.csv','baseline-reconstruction.csv','groups.csv','smoothing-bands.csv','smoothing-chain-counts.csv','overlap.json','geometry-weights.csv','covariance-recovery.csv','scalar-integration.csv','summary.json']:
        page+=f'<a href="{f}">{f}</a> &nbsp; '
    for fig in figlist:page+=f'<h2>{fig.replace("-"," ")}</h2><a href="{fig}.pdf">PDF</a><img src="{fig}.png">'
    page+='<p>Intervals on smoothing plots are ±2 MCSE, not posterior credible bands. Within-band precision is limited by its populated chains and correlated visits. Direct and integrated original summaries use identical saved geometries; paired Monte Carlo differences are reported. RFrob of mean covariance differs from conditional-then-marginal mean draw-wise RFrob.</p>'
    (out/'report.html').write_text(page);(root/'report.html').write_text('<meta http-equiv="refresh" content="0;url=analysis/report.html">')
    print('REWEIGHT_ANALYSIS_COMPLETE',time.perf_counter()-tick,flush=True)


def logw_max(x):return float(np.max(x))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);args=ap.parse_args();run(args.root)
