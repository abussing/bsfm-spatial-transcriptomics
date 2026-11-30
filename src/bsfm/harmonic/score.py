"""Automatic truth-only evaluation; never imported by the fitting path."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from .prepare import json_write


def covariance(loading,alpha,zeta,sigma2,R,ids,cells,genes):
    ni=len(cells);ng=len(genes)
    ci=np.repeat(np.arange(ni),ng);gg=np.tile(genes,ni)
    B=loading[ids[cells[ci]],gg,:]*alpha
    same=ci[:,None]==ci[None,:]
    C=np.zeros((ni*ng,ni*ng))
    for k in range(len(alpha)):
        kernel=zeta[k]*R[k][ci[:,None],ci[None,:]]+(1-zeta[k])*same
        C+=B[:,k,None]*B[None,:,k]*kernel
    latent=C.copy();C.flat[::len(C)+1]+=sigma2[gg]
    return C,latent


def recovery(C,T):
    return dict(relative_frobenius=float(np.linalg.norm(C-T)/np.linalg.norm(T)),
        covariance_cosine=float(np.sum(C*T)/(np.linalg.norm(C)*np.linalg.norm(T))))


def score(root,runs,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=dict(np.load(root/'data.npz'));truth=dict(np.load(root/'truth.npz'));bank=dict(np.load(root/'bank.npz'))
    out.mkdir(parents=True,exist_ok=True)
    ids=data['cell_id'];cells=bank['cells'];genes=bank['genes']
    Rt=truth['kernels'][:,cells][:,:,cells]
    T,TL=covariance(truth['loading'],truth['alpha'],truth['zeta'],truth['sigma2'],Rt,ids,cells,genes)
    ij=np.triu_indices(len(T));rng=np.random.default_rng(511)
    selected=rng.choice(len(ij[0]),min(1024,len(ij[0])),replace=False)
    ii,jj=ij[0][selected],ij[1][selected]
    np.savez(out/'scoring-bank.npz',cells=cells,genes=genes,rows=ii,cols=jj,truth_covariance=T)
    records=[];pictures={};tracebanks={}
    for model in ('harmonic','flat'):
        mean=np.zeros_like(T);mean_exact=np.zeros_like(T);mean_latent=np.zeros_like(T)
        count=0;intervals=[];chaintraces=[];chains=[];flips=0;matched=[]
        trueB=(truth['loading']*truth['alpha']).reshape(-1,len(truth['alpha']))
        for folder in sorted(runs.glob(model+'-*')):
            status_path=folder/'status.json'
            if not status_path.exists():continue
            status=json.loads(status_path.read_text());epoch=status['epoch'];traces=[]
            for path in sorted((folder/'draws').glob('sweep-*.npz')):
                if '.tmp.' in path.name:continue
                with np.load(path) as d:
                    if int(d['epoch'])!=epoch:continue
                    C,L=covariance(d['loading'],d['alpha'],d['zeta'],d['sigma2'],d['kernels'],ids,cells,genes)
                    rexact=np.array([np.exp(-.5*cdist(z[cells],z[cells],'sqeuclidean')) for z in d['warped']])
                    Ce,_=covariance(d['loading'],d['alpha'],d['zeta'],d['sigma2'],rexact,ids,cells,genes)
                    mean+=C;mean_exact+=Ce;mean_latent+=L;count+=1
                    values=C[ii,jj];intervals.append(values)
                    traces.append(np.r_[values[:64],np.trace(C),np.linalg.norm(C),np.mean(C[:len(C)//2,len(C)//2:]**2)])
                    flips+=int(np.any(d['triangle_flips']>0))
                    # Sign/permutation matching is evaluation only, never a
                    # constraint or start supplied to the sampler.
                    fitB=(d['loading']*d['alpha']).reshape(trueB.shape)
                    cos=trueB.T@fitB/(np.linalg.norm(trueB,axis=0)[:,None]*np.linalg.norm(fitB,axis=0)[None,:])
                    rows,cols=linear_sum_assignment(-abs(cos))
                    factor_rows=[]
                    for r,c in zip(rows,cols):
                        Dt=cdist(truth['warped'][r,cells],truth['warped'][r,cells])
                        Df=cdist(d['warped'][c,cells],d['warped'][c,cells])
                        paint=np.corrcoef(truth['eta'][r],d['eta'][c])[0,1]*np.sign(cos[r,c])
                        factor_rows.append([abs(cos[r,c]),paint,np.linalg.norm(Df-Dt)/np.linalg.norm(Dt)])
                    matched.append(factor_rows)
            if traces:chaintraces.append(np.array(traces));chains.append(dict(name=folder.name,draws=len(traces),**status))
        if not count:
            records.append(dict(model=model,status='no frozen-epoch draws yet'));continue
        mean/=count;mean_exact/=count;mean_latent/=count
        intervals=np.array(intervals);lo,hi=np.quantile(intervals,[.025,.975],axis=0)
        coverage=np.mean((T[ii,jj]>=lo)&(T[ii,jj]<=hi))
        record=dict(model=model,status='interim',draws=count,chains=chains,
            actual_inference_covariance=recovery(mean,T),exact_kernel_at_fitted_parameters=recovery(mean_exact,T),
            latent_covariance=recovery(mean_latent,TL),pointwise_95_coverage=float(coverage),
            coverage_scope='one simulated data set, 1024 correlated entries; not repeated-data calibration',
            median_interval_width=float(np.median(hi-lo)),draws_with_folded_triangles=flips,
            total_seconds=sum(x['seconds'] for x in chains),rewarm_count=sum(x['rewarms'] for x in chains))
        record['matched_factor_recovery']=dict(
            interpretation='Secondary, sign/permutation-matched diagnostics; covariance remains primary.',
            columns=['loading_cosine','paint_correlation','warped_distance_relative_frobenius'],
            median_by_true_factor=np.median(matched,axis=0).tolist())
        m=min(map(len,chaintraces))
        if len(chaintraces)>=2 and m>=20:
            import arviz as az
            import xarray as xr
            cube=np.array([a[-m:] for a in chaintraces])
            # Dataset input works across ArviZ's InferenceData/DataTree API change.
            idata=xr.Dataset({'covariance_probe': (('chain', 'draw', 'probe'), cube)})
            rh=np.asarray(az.rhat(idata,method='rank')['covariance_probe'])
            ess=np.asarray(az.ess(idata,method='bulk')['covariance_probe'])
            tail=np.asarray(az.ess(idata,method='tail')['covariance_probe'])
            mc=np.asarray(az.mcse(idata,method='mean')['covariance_probe'])
            record['mixing']=dict(chains=len(cube),matched_draws=m,rhat_max=float(np.max(rh)),
                rhat_median=float(np.median(rh)),bulk_ess_min=float(np.min(ess)),bulk_ess_median=float(np.median(ess)),
                tail_ess_min=float(np.min(tail)),mcse_median=float(np.median(mc)),
                median_bulk_ess_per_total_second=float(np.median(ess)/record['total_seconds']))
            np.savez_compressed(out/f'{model}-mixing.npz',traces=cube,rhat=rh,bulk_ess=ess,tail_ess=tail,mcse=mc)
        else:record['mixing']=dict(status='too few completed frozen-epoch draws/chains')
        np.savez_compressed(out/f'{model}-covariance.npz',mean=mean,exact_plugin=mean_exact,latent=mean_latent,
                            lower=lo,upper=hi,probe_draws=intervals)
        records.append(record);pictures[model]=mean
    fig,ax=plt.subplots(1,1+len(pictures),figsize=(5*(1+len(pictures)),4),squeeze=False)
    vmax=np.quantile(abs(T),.995)
    for a,(name,C) in zip(ax[0],[('True covariance',T),*pictures.items()]):
        im=a.imshow(C,cmap='RdBu_r',vmin=-vmax,vmax=vmax);a.set_title(name);a.axhline(len(T)/2-.5,color='black',lw=.7);a.axvline(len(T)/2-.5,color='black',lw=.7)
        a.set_xlabel('Type → cell → gene')
    fig.colorbar(im,ax=ax.ravel().tolist(),shrink=.75);fig.savefig(out/'covariance.png',dpi=160,bbox_inches='tight');fig.savefig(out/'covariance.pdf',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(3,4,figsize=(14,9))
    for k in range(4):
        z=truth['warped'][k];s=data['slocs']
        axes[0,k].scatter(s[:,0],s[:,1],c=truth['smooth'][k],s=10,cmap='magma');axes[0,k].set_title(f'Ordinary paint {k+1}')
        axes[1,k].scatter(z[:,0],z[:,1],c=s[:,0]+s[:,1],s=8,cmap='viridis');axes[1,k].set_title('Harmonic warp / range')
        axes[2,k].plot(truth['loading'][:,:,k].T);axes[2,k].set_title('Loadings by type')
    fig.tight_layout();fig.savefig(out/'simulation.png',dpi=160);fig.savefig(out/'simulation.pdf');plt.close(fig)
    json_write(out/'metrics.json',records)
    text='''<!doctype html><meta charset="utf-8"><title>Harmonic factor pilot</title><style>body{font:16px system-ui;max-width:1250px;margin:30px auto;color:#17334b}img{max-width:100%}pre{white-space:pre-wrap;background:#f1f5f8;padding:20px}</style><h1>Harmonic BSFM factor pilot</h1><p>One conjugate subcycle; canonical loadings, shrinkage, GPINIT and exact PX. Harmonic FEM warp, joint NUTS with separate nugget slice. Fits never read truth. This is an informative, small pilot—not evidence of general identifiability.</p><p>Metrics use the covariance actually employed during inference; the exact-kernel plug-in is reported separately. Only each chain’s latest frozen epoch is pooled. Recovery, mixing, and pointwise coverage answer different questions.</p>'''
    text+='<img src="simulation.png"><img src="covariance.png"><h2>Results and run status</h2><pre>'+html.escape(json.dumps(records,indent=2))+'</pre>'
    (out/'report.html').write_text(text)
    print(json.dumps(records,indent=2),flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--runs',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    args=a.parse_args();score(args.root,args.runs,args.out)
