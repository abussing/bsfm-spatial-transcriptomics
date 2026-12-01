"""Matched sampled-versus-fixed smoothing comparison using existing scorers."""
import argparse,csv,html,json,itertools,hashlib
from pathlib import Path
import numpy as np
from .full_prior_score import analyze,components
from .full_prior_review import oracle,dump,csvwrite
from .score import recovery


def score(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    spec=json.loads((root/'run-spec.json').read_text())
    current=analyze(root)
    baseline=Path(spec['comparison_baseline']['root'])
    for name,digest in spec['comparison_baseline']['hashes'].items():
        if hashlib.sha256((baseline/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Historical comparison artifact changed: '+name)
    old=json.loads((baseline/'analysis/comparison.json').read_text())
    out=root/'analysis';data=dict(np.load(root/'inputs/data.npz'))
    truth=dict(np.load(root/'inputs/truth.npz'));bank=dict(np.load(root/'inputs/bank.npz'))
    cells,genes=bank['cells'],bank['genes'];ids=data['cell_id'];K=len(truth['alpha'])
    TS,TN,TE=components(dict(truth,kernels=truth['kernels'][:,cells][:,:,cells]),ids,cells,genes)
    T=TS.sum(0)+TN.sum(0)+TE
    table=[];windows=[];distances=[];allocations={};constants=[];matched=[]
    names=['all','first_half','second_half','final_quarter']
    for condition,folder,report in [('sampled',baseline,old),('fixed',root,current)]:
        for arm in ('O','A'):
            rec=report['results'].get(arm,{})
            if not rec.get('draws'):continue
            tel=rec['telemetry'];cov=rec['actual_inference_covariance'];mix=rec.get('covariance_mixing',{})
            table.append(dict(condition=condition,arm=arm,draws=rec['draws'],
                rfrob=cov['relative_frobenius'],cosine=cov['covariance_cosine'],
                rhat_max=mix.get('rhat',{}).get('max'),bulk_ess_min=mix.get('bulk_ess',{}).get('min'),
                seconds=rec['total_seconds'],rewarms=rec['rewarm_count'],
                retained_divergences=sum(x['final_epoch_divergences'] for x in tel),
                retained_transitions=sum(x['final_epoch_transitions'] for x in tel),
                complete=rec['all_four_completed'],covariance_screen=rec['comparison_adequate']))
            means=[]
            for pair in range(4):
                run=folder/f'runs/{arm}/harmonic-{pair}'
                if not (run/'status.json').exists():continue
                status=json.loads((run/'status.json').read_text());entries=[]
                for f in sorted((run/'draws').glob('sweep-*.npz')):
                    if '.tmp' in f.name:continue
                    d=dict(np.load(f))
                    if int(d['epoch'])!=status['epoch']:continue
                    if condition=='fixed':
                        task=next(t for t in spec['tasks'] if t['arm']==arm and t['pair']==pair)
                        np.testing.assert_array_equal(d['q'][:,1],task['fixed_log_precision'])
                    S,N,E=components(d,ids,cells,genes)
                    entries.append(S.sum(0)+N.sum(0)+E)
                if not entries:continue
                entries=np.asarray(entries);n=len(entries)
                slices=[slice(None),slice(0,n//2),slice(n//2,n),slice(3*n//4,n)]
                mean=entries.mean(0);means.append((pair,mean))
                for name,sl in zip(names,slices):
                    if not len(entries[sl]):continue
                    rr=recovery(entries[sl].mean(0),T)
                    windows.append(dict(condition=condition,arm=arm,pair=pair,window=name,
                        draws=len(entries[sl]),rfrob=rr['relative_frobenius'],cosine=rr['covariance_cosine']))
                if condition=='fixed':constants.append(dict(arm=arm,pair=pair,draws=n,fixed=True))
            for (i,a),(j,b) in itertools.combinations(means,2):
                distances.append(dict(condition=condition,arm=arm,pair_i=i,pair_j=j,
                    relative_matrix_distance=float(np.linalg.norm(a-b)/np.linalg.norm(T))))
            # Scorer components already preserve alignment and joint-draw averaging.
            parts=np.load(folder/'analysis'/arm/'component-means.npz')
            P=np.concatenate([parts['spatial'],parts['nugget'],parts['noise'][None]],axis=0)
            allocations[condition+'_'+arm]=oracle(P,T)
    for arm in ('O','A'):
        for pair in range(4):
            for window in names:
                rr=[r for r in windows if r['arm']==arm and r['pair']==pair and r['window']==window]
                if len(rr)==2:
                    rr={r['condition']:r for r in rr}
                    matched.append(dict(arm=arm,pair=pair,window=window,
                        fixed_minus_sampled_rfrob=rr['fixed']['rfrob']-rr['sampled']['rfrob'],
                        fixed_minus_sampled_cosine=rr['fixed']['cosine']-rr['sampled']['cosine']))
    csvwrite(out/'fixed-versus-sampled.csv',table);csvwrite(out/'smoothing-windows.csv',windows)
    csvwrite(out/'smoothing-matrix-distances.csv',distances);csvwrite(out/'smoothing-paired-differences.csv',matched)
    dump(out/'fixed-smoothing-comparison.json',dict(table=table,windows=windows,distances=distances,
        paired_differences=matched,allocation_oracles=allocations,fixed_coordinate_checks=constants,
        interpretation='Fixing a generating hyperparameter changes the posterior; this experiment does not by itself isolate algorithmic efficiency from regularization and omitted smoothing uncertainty.',
        baseline=spec['comparison_baseline'],truth_policy=spec['truth_policy']))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,arm in zip(axes,('O','A')):
        for condition,color in [('sampled','C0'),('fixed','C1')]:
            for pair in range(4):
                rr=[r for r in windows if r['condition']==condition and r['arm']==arm and r['pair']==pair]
                ax.plot([names.index(r['window']) for r in rr],[r['rfrob'] for r in rr],'-o',color=color,alpha=.65,label=condition if pair==0 else None)
        ax.set_xticks(range(4),names,rotation=15);ax.set_title('Prior '+arm);ax.set_ylabel('RFrob of mean covariance');ax.legend()
    fig.tight_layout();fig.savefig(out/'smoothing-windows.png',dpi=170);fig.savefig(out/'smoothing-windows.pdf');plt.close(fig)
    page='<meta charset="utf-8"><title>Fixed versus sampled smoothing</title><style>body{font:16px system-ui;max-width:1200px;margin:30px auto}td,th{padding:8px;border-bottom:1px solid #ddd}img{max-width:100%}</style><h1>Fixed generating smoothing versus sampled smoothing</h1>'
    page+='<p>'+html.escape(spec['truth_policy'])+'</p><p>Same data, paired initial states, seeds, sampling schedule and recovery policy. Generating precision is fixed before adaptation and absent from the 24-dimensional NUTS block. This changes the posterior as well as the sampling problem.</p>'
    fields=['condition','arm','draws','rfrob','cosine','rhat_max','bulk_ess_min','rewarms','retained_divergences','seconds']
    page+='<table><tr>'+''.join('<th>'+x+'</th>' for x in fields)+'</tr>'
    for row in table:page+='<tr>'+''.join('<td>'+html.escape(str(round(row[x],5)) if isinstance(row[x],float) else str(row[x]))+'</td>' for x in fields)+'</tr>'
    page+='</table><img src="smoothing-windows.png"><p><a href="fixed-smoothing-comparison.json">Complete comparison and oracle diagnostics</a> | <a href="report.html">Detailed fixed-smoothing metrics</a></p>'
    (out/'fixed-smoothing-report.html').write_text(page,encoding='utf-8')
    print('FIXED_SMOOTHING_COMPARISON_COMPLETE',table,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);score(p.parse_args().root)
