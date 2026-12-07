"""Read-only matched-adaptation report: physical expression covariance, no truth.

Uses the existing bank and actual inference kernel, with joint-draw loadings,
variances, nugget and noise. ESS uses the final frozen epoch only; all earlier
epochs, adaptation, failures and rewarms remain in the cost denominator.
One chain per arm is an efficiency pilot, not an R-hat convergence assessment.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from ..harmonic.score import covariance


def transition_summary(events, depth):
    if not events: return dict(transitions=0)
    return dict(transitions=len(events),
                leapfrogs_mean=float(np.mean([e['leapfrogs'] for e in events])),
                leapfrogs_median=float(np.median([e['leapfrogs'] for e in events])),
                leapfrogs_total=sum(e['leapfrogs'] for e in events),
                target_gradient_evaluations=sum(e['evaluations'] for e in events),
                acceptance=float(np.mean([e['acceptance'] for e in events])),
                divergences=sum(e['divergence'] for e in events),
                reached_depth_limit=sum(e['depth'] >= depth for e in events),
                seconds=sum(e['seconds'] for e in events),
                step_size_last=events[-1]['step_size'], step_size_bar_last=events[-1]['step_size_bar'])


def report_arm(root, run, out):
    import arviz as az
    status = json.loads((run/'status.json').read_text())
    events = [json.loads(s) for s in (run/'events.jsonl').read_text().splitlines()]
    ancestry = next(e for e in events if e['event'] == 'comparison_fork')
    recipe = json.loads((run.parent/(run.name+'-recipe.json')).read_text())
    tr = [e for e in events if e['event'] == 'transition']
    data = np.load(root/'data.npz'); bank = np.load(root/'bank.npz')
    cells, genes = bank['cells'], bank['genes']; ids = data['cell_id']
    m = len(cells)*len(genes)
    ii, jj = np.triu_indices(m)
    choose = np.random.default_rng(511).choice(len(ii), min(64, len(ii)), replace=False)
    ii, jj = ii[choose], jj[choose]
    types = np.repeat(ids[cells], len(genes)); cross = types[:,None] != types[None,:]
    names = ['C[%d,%d]' % (i,j) for i,j in zip(ii,jj)] + ['trace(C)', 'Frobenius(C)', 'cross_type_RMS(C)']
    traces=[]; all_parameters=[]; epochs=[]; sweeps=[]; mean_sum=np.zeros((m,m)); count=0
    for file in sorted((run/'draws').glob('sweep-*.npz')):
        if '.tmp.' in file.name: continue
        with np.load(file) as d:
            C, _ = covariance(d['loading'],d['alpha'],d['zeta'],d['sigma2'],d['kernels'],ids,cells,genes)
            traces.append(np.r_[C[ii,jj], np.trace(C), np.linalg.norm(C), np.sqrt(np.mean(C[cross]**2))])
            epochs.append(int(d['epoch'])); sweeps.append(int(d['sweep']))
            B=d['loading']*d['alpha']
            all_parameters.append(np.r_[np.log(d['sigma2']),np.log(d['tau']),
                                        np.linalg.norm(B.reshape(-1,len(d['alpha'])),axis=0),
                                        d['q'][:,:5].ravel(), d['logn']])
            if int(d['epoch']) == status['epoch']: mean_sum+=C; count+=1
    stages={}
    for stage in ('final_adapt','production','rewarm','cooldown'):
        stages[stage]={}
        for j in sorted({e['factor'] for e in tr}):
            z=[e for e in tr if e['stage']==stage and e['factor']==j]
            stages[stage][j]=dict(all=transition_summary(z,recipe['depth']),
                windows_50=[transition_summary(z[a:a+50],recipe['depth']) for a in range(0,len(z),50)])
    answer=dict(status=status, adaptation_start=recipe['adaptation_start'], stages=stages,
                common_precomparison_seconds=ancestry['source_seconds'],
                branch_seconds=status['seconds'], full_path_seconds=ancestry['source_seconds']+status['seconds'],
                all_branch_gradient_evaluations=sum(e['evaluations'] for e in tr),
                rewarms=[e for e in events if e['event']=='rewarm_trigger'],
                health_windows=[e for e in events if e['event']=='health_window'],
                limitation='One chain per arm; single-chain ESS is not evidence of between-chain convergence.')
    if traces:
        traces=np.asarray(traces); epochs=np.asarray(epochs); sweeps=np.asarray(sweeps)
        retained=traces[epochs==status['epoch']]
        epoch_tr=[e for e in tr if e['stage']=='production' and e['epoch']==status['epoch']]
        g=sum(e['evaluations'] for e in epoch_tr)
        costs=answer['all_branch_gradient_evaluations']
        ess=[]
        for column in retained.T:
            ess.append(float(az.ess(np.ascontiguousarray(column)[None,:],method='bulk'))
                       if len(column)>=4 and np.ptp(column)>0 else float('nan'))
        ess=np.asarray(ess)
        finite=ess[np.isfinite(ess)]
        answer['covariance']=dict(epoch=status['epoch'],draws=len(retained),
            at_least_300_draws=len(retained)>=300,summary_names=names,
            bulk_ess=[float(x) if np.isfinite(x) else None for x in ess],
            median_ess=float(np.median(finite)) if len(finite) else None,
            min_ess=float(np.min(finite)) if len(finite) else None,
            median_ess_per_1000_production_gradients=float(1000*np.median(finite)/g) if len(finite) and g else None,
            median_ess_per_1000_branch_gradients=float(1000*np.median(finite)/costs) if len(finite) and costs else None,
            median_ess_per_full_path_second=float(np.median(finite)/answer['full_path_seconds']) if len(finite) else None)
        np.savez_compressed(out/(run.name+'-traces.npz'), covariance=traces, names=names,
                            parameters=all_parameters, epochs=epochs, sweeps=sweeps, rows=ii, cols=jj,
                            cells=cells, genes=genes, ess=ess,
                            mean_covariance=mean_sum/count if count else np.array([]))
    (out/(run.name+'-metrics.json')).write_text(json.dumps(answer,indent=2)+'\n')
    return answer


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    results={name:report_arm(a.root,a.runs/name,a.out) for name in ('identity','previous')
             if (a.runs/name/'status.json').exists()}
    (a.out/'comparison.json').write_text(json.dumps(results,indent=2)+'\n')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax=plt.subplots(2,2,figsize=(11,7))
    for name,r in results.items():
        f=a.out/(name+'-traces.npz')
        if f.exists():
            d=np.load(f)
            for k,title in enumerate(('trace(C)','Frobenius(C)','cross_type_RMS(C)')):
                aa=ax.flat[k];aa.plot(d['sweeps'],d['covariance'][:,-3+k],label=name);aa.set_title(title)
                aa.set_xlabel('Gibbs sweep')
        z=r['stages']['final_adapt']
        for j,s in z.items():
            ax.flat[3].plot(range(1,len(s['windows_50'])+1),[w['leapfrogs_mean'] for w in s['windows_50']],
                           label=name+' factor '+str(int(j)+1))
    ax.flat[3].set_title('Final adaptation: leapfrogs per transition');ax.flat[3].set_xlabel('50-transition window')
    for aa in ax.flat:aa.legend(fontsize=7)
    fig.tight_layout();fig.savefig(a.out/'comparison.png',dpi=170);fig.savefig(a.out/'comparison.pdf')
    print(json.dumps(results,indent=2))


if __name__=='__main__': main()
