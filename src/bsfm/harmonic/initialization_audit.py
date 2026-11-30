"""Evaluator-only recovery along initialization and Gibbs sampling.

Truth substitutions are diagnostic counterfactuals, not fitted models or input
to selection. Expanded loadings B=alpha*Lambda avoid a PX gauge artifact.
"""
import argparse
import csv
import html
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from .score import covariance,recovery
from .prepare import json_write


def summarize(root,initializers,runs,out,control=None):
    out.mkdir(parents=True,exist_ok=True)
    data=dict(np.load(root/'data.npz'));truth=dict(np.load(root/'truth.npz'));bank=dict(np.load(root/'bank.npz'))
    ids=data['cell_id'];cells=bank['cells'];genes=bank['genes'];k=len(truth['alpha'])
    Rt=truth['kernels'][:,cells][:,:,cells]
    T,TL=covariance(truth['loading'],truth['alpha'],truth['zeta'],truth['sigma2'],Rt,ids,cells,genes)
    trueB=(truth['loading']*truth['alpha']).reshape(-1,k)
    records=[];factor_rows=[];sources=[]
    for folder in sorted(initializers.glob('chain-*')):
        for name,phase in [('flat-lift','flat_endpoint'),('optimized','optimized_warps')]:
            if (folder/(name+'.npz')).exists():sources.append((folder.name,phase,folder/(name+'.npz')))
    for folder in sorted(runs.glob('harmonic-*')):
        for path in sorted((folder/'audit').glob('*.npz')):
            if '.tmp.' not in path.name:sources.append((folder.name,'deep_'+path.stem,path))
    if control:
        for folder in sorted(control.glob('harmonic-*')):
            for path in sorted((folder/'draws').glob('sweep-*.npz')):
                if '.tmp.' not in path.name and int(path.stem.split('-')[-1])%50==0:
                    sources.append(('control_'+folder.name,'identity_start_production',path))
    for chain,phase,path in sources:
        with np.load(path) as f:d={key:f[key] for key in f.files}
        B=d['loading']*d['alpha'];flatB=B.reshape(-1,k)
        cos=trueB.T@flatB/(np.linalg.norm(trueB,axis=0)[:,None]*np.linalg.norm(flatB,axis=0)[None,:])
        rr,cc=linear_sum_assignment(-abs(cos));order=np.empty(k,int);order[rr]=cc
        C,L=covariance(d['loading'],d['alpha'],d['zeta'],d['sigma2'],d['kernels'],ids,cells,genes)
        # Both swaps use the same truth observation noise; report LATENT error
        # so sigma cannot silently contribute to either comparison.
        _,loadings_fixed=covariance(truth['loading'],truth['alpha'],d['zeta'][order],truth['sigma2'],
                                   d['kernels'][order],ids,cells,genes)
        _,kernels_fixed=covariance(B[:,:,order],np.ones(k),truth['zeta'],truth['sigma2'],Rt,ids,cells,genes)
        yhat=np.empty_like(data['Y'])
        for typ in range(len(d['loading'])):
            ix=np.flatnonzero(ids==typ);yhat[:,ix]=d['loading'][typ]@d['eta'][:,ix]
        rec=dict(chain=chain,phase=phase,sweep=int(d['sweep']),epoch=int(d['epoch']),
                 **recovery(C,T),latent_relative_frobenius=recovery(L,TL)['relative_frobenius'],
                 true_expanded_loadings_relative_frobenius=recovery(loadings_fixed,TL)['relative_frobenius'],
                 true_normalized_factor_kernels_relative_frobenius=recovery(kernels_fixed,TL)['relative_frobenius'],
                 fitted_value_rmse=float(np.sqrt(np.mean((yhat-data['Y'])**2))),
                 covariance_norm_ratio=float(np.linalg.norm(C)/np.linalg.norm(T)),
                 folds=int(np.sum(d['triangle_flips'])),file=str(path))
        records.append(rec)
        for r,c in enumerate(order):
            normfit=d['zeta'][c]*d['kernels'][c]+(1-d['zeta'][c])*np.eye(len(cells))
            normtrue=truth['zeta'][r]*Rt[r]+(1-truth['zeta'][r])*np.eye(len(cells))
            signed=flatB[:,c]*np.sign(cos[r,c])
            factor_rows.append(dict(chain=chain,phase=phase,sweep=int(d['sweep']),true_factor=r+1,fit_factor=int(c)+1,
                loading_cosine=float(abs(cos[r,c])),
                expanded_loading_relative_error=float(np.linalg.norm(signed-trueB[:,r])/np.linalg.norm(trueB[:,r])),
                expanded_loading_norm_ratio=float(np.linalg.norm(signed)/np.linalg.norm(trueB[:,r])),
                normalized_kernel_relative_frobenius=recovery(normfit,normtrue)['relative_frobenius'],
                warped_distance_relative_frobenius=recovery(cdist(d['warped'][c,cells],d['warped'][c,cells]),
                    cdist(truth['warped'][r,cells],truth['warped'][r,cells]))['relative_frobenius'],
                paint_correlation=float(np.corrcoef(d['eta'][c],truth['eta'][r])[0,1]*np.sign(cos[r,c]))))
    for name,rows in [('stages',records),('factors',factor_rows)]:
        if rows:
            with (out/(name+'.csv')).open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(scope='One dataset, original prespecified covariance bank. Truth used only in this evaluator.',
                counterfactuals='Separate replacements of expanded loadings or normalized factor kernels. '
                'Not an additive error decomposition, not posterior samples, and not evidence that a Gibbs update is buggy.',
                interpretation='Factor matching is by absolute expanded-loading cosine, evaluation only. '
                'Loading pattern similarity does not measure loading magnitude or kernel accuracy.',records=records,factors=factor_rows)
    json_write(out/'stages.json',result)
    if not records:return result
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,4.5))
    for chain in sorted({r['chain'] for r in records if r['phase'] in ('flat_endpoint','optimized_warps')}):
        rows=[r for r in records if r['chain']==chain and r['phase'] in ('flat_endpoint','optimized_warps')]
        if len(rows)==2:axes[0].plot([0,1],[r['relative_frobenius'] for r in rows],'o-',label=chain)
    axes[0].set_xticks([0,1],['Flat endpoint','Optimized warps']);axes[0].set_ylabel('Covariance relative Frobenius error');axes[0].legend(fontsize=8)
    for chain in sorted({r['chain'] for r in records if r['phase'].startswith('deep_')}):
        rows=[r for r in records if r['chain']==chain and r['phase'].startswith('deep_')]
        axes[1].plot([r['sweep'] for r in rows],[r['relative_frobenius'] for r in rows],'.-',label=chain)
    axes[1].set_xlabel('Deep Gibbs sweep (warmup stages also shown)');axes[1].set_ylabel('Individual-state covariance error')
    if axes[1].lines:axes[1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'stages.png',dpi=160);fig.savefig(out/'stages.pdf');plt.close(fig)
    cols=['chain','phase','sweep','relative_frobenius','covariance_cosine','true_expanded_loadings_relative_frobenius',
          'true_normalized_factor_kernels_relative_frobenius']
    table='<table><tr>'+''.join('<th>'+html.escape(c)+'</th>' for c in cols)+'</tr>'
    for row in records:
        table+='<tr>'+''.join('<td>'+html.escape(f'{row[c]:.4f}' if isinstance(row[c],float) else str(row[c]))+'</td>' for c in cols)+'</tr>'
    table+='</table>'
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Harmonic initialization audit</title>'
        '<style>body{font:15px system-ui;margin:25px;color:#17334b}img{max-width:100%}td,th{padding:7px;border-bottom:1px solid #ccd}table{border-collapse:collapse}th{max-width:150px;overflow-wrap:anywhere}</style>'
        '<h1>Flat state to optimized harmonic warps</h1><p>'+html.escape(result['scope'])+'</p><p>'+html.escape(result['counterfactuals'])+
        '</p><p>'+html.escape(result['interpretation'])+'</p><p>The graph shows individual states, not posterior-mean recovery or convergence.</p>'
        '<img src="stages.png"><p><a href="stages.csv">Stage table</a> | <a href="factors.csv">Per-factor patterns, amplitudes, kernels and paints</a></p>'+table)
    return result


if __name__=='__main__':
    a=argparse.ArgumentParser()
    for key in ('root','initializers','runs','out'):a.add_argument('--'+key,type=Path,required=True)
    a.add_argument('--control',type=Path)
    x=a.parse_args();summarize(x.root,x.initializers,x.runs,x.out,x.control)
