"""Completion-triggered paired Fourier-budget recovery, mixing and cost metrics."""
import argparse,json,hashlib,html
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from .score import score,covariance,recovery
from .full_prior_score import statistics,finite_summary
from .prepare import json_write


def analyze(root,group):
    spec=json.loads((root/'run-spec.json').read_text());scenario,order=spec['score_groups'][group]
    inputs=root/'cases'/scenario;ev=inputs/'evaluation';runs=root/'runs'/scenario/f'L{order}'
    out=root/'analysis'/scenario/f'L{order}';out.mkdir(parents=True,exist_ok=True)
    receipt=json.loads((inputs/'prepared.json').read_text())
    for name,h in receipt['hashes'].items():
        if hashlib.sha256((inputs/name).read_bytes()).hexdigest()!=h:raise ValueError('Scoring input drift')
    score(ev,runs,out)
    records=json.loads((out/'metrics.json').read_text());truth=dict(np.load(ev/'truth.npz'));data=dict(np.load(inputs/'data.npz'));bank=dict(np.load(inputs/'bank.npz'))
    cells,genes=bank['cells'],bank['genes'];ids=data['cell_id'];K=len(truth['alpha'])
    T,_=covariance(truth['loading'],truth['alpha'],truth['zeta'],truth['sigma2'],truth['kernels'][:,cells][:,:,cells],ids,cells,genes)
    tb=(truth['loading']*truth['alpha']).reshape(-1,K);tf=truth['eta']/truth['alpha'][:,None]
    # Fixed local neighbor geometry, independent of truth and fitted responses.
    nearest=cKDTree(data['slocs']).query(data['slocs'][cells],k=9)[1][:,1:]
    X=data['slocs'][nearest]-data['slocs'][cells,None,:];pinv=np.linalg.pinv(X)
    def metric(z):
        D=z[nearest]-z[cells,None,:];J=np.einsum('aij,ajk->aik',pinv,D)
        return J@np.swapaxes(J,-1,-2)
    true_metric=np.array([metric(z) for z in truth['warped']])
    true_dist=np.linalg.norm(truth['warped'][:,nearest]-truth['warped'][:,cells,None,:],axis=-1)
    probe=np.load(out/'scoring-bank.npz');ii,jj=probe['rows'],probe['cols']
    for rec in records:
        model=rec['model'];folders=sorted(runs.glob(model+'-*'));chains=[];cubes=[];means=[];powercubes=[];telemetry=[]
        if not rec.get('draws'):continue
        M=np.load(out/f'{model}-covariance.npz')['mean'];e=M-T
        gf=e/(max(np.linalg.norm(e),1e-300)*np.linalg.norm(T))
        meanB=np.zeros_like(tb);meanF=np.zeros_like(tf);count=0;geometry=[];powerrows=[]
        for folder in folders:
            if not (folder/'status.json').exists():continue
            status=json.loads((folder/'status.json').read_text());paths=[]
            for f in sorted((folder/'draws').glob('sweep-*.npz')):
                with np.load(f) as d:
                    if int(d['epoch'])==status['epoch']:paths.append(f)
            if not paths:continue
            sums=[np.zeros_like(T) for _ in range(4)];counts=np.zeros(4,int);trace=[];powers=[]
            for ix,f in enumerate(paths):
                with np.load(f) as d:
                    C,_=covariance(d['loading'],d['alpha'],d['zeta'],d['sigma2'],d['kernels'],ids,cells,genes)
                    trace.append(np.r_[C[ii,jj],np.trace(C),np.linalg.norm(C),np.sum(gf*C)])
                    windows=[True,ix<len(paths)//2,ix>=len(paths)//2,ix>=3*len(paths)//4]
                    for j,use in enumerate(windows):
                        if use:sums[j]+=C;counts[j]+=1
                    B=(d['loading']*d['alpha']).reshape(-1,K);cos=tb.T@B/(np.linalg.norm(tb,axis=0)[:,None]*np.linalg.norm(B,axis=0)[None,:])
                    rr,per=linear_sum_assignment(-abs(cos));sg=np.sign(cos[rr,per]);sg[sg==0]=1
                    aligned=B[:,per]*sg;meanB+=aligned;meanF+=(d['eta']/d['alpha'][:,None])[per]*sg[:,None];count+=1
                    norm=np.sum(aligned**2,axis=0);zeta=d['zeta'][per]
                    powers.append(np.r_[norm*zeta,norm*(1-zeta),norm,zeta,d['q'][per,1],d['tau'][per],np.mean(d['sigma2'])])
                    z=d['warped'][per];dist=np.linalg.norm(z[:,nearest]-z[:,cells,None,:],axis=-1)
                    geom=np.array([metric(zz) for zz in z])
                    geometry.append([np.linalg.norm(dist-true_dist)/np.linalg.norm(true_dist),np.linalg.norm(geom-true_metric)/np.linalg.norm(true_metric)])
            cm=sums[0]/counts[0];means.append(cm);cubes.append(np.array(trace));powercubes.append(np.array(powers));powerrows.extend(powers)
            chains.append(dict(name=folder.name,status=status,windows={name:recovery(s/count,T) for name,s,count in zip(('all','first_half','second_half','final_quarter'),sums,counts) if count}))
            events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
            transitions=[v for v in events if v['event']=='transition'];prod=[v for v in transitions if v['stage']=='production']
            telemetry.append(dict(chain=folder.name,all_divergences=sum(v['divergence'] for v in transitions),
                production_divergences=sum(v['divergence'] for v in prod),rewarm_events=[v for v in events if v['event']=='rewarm_trigger'],
                divergence_locations=[dict(factor=v['factor'],sweep_before_transition=v['sweep'],stage=v['stage'],epoch=v['epoch']) for v in transitions if v['divergence']],
                leapfrogs=finite_summary([v['leapfrogs'] for v in prod]),depth_hits=sum(v['depth_cap'] for v in prod),
                acceptance=finite_summary([v['acceptance'] for v in prod]),retained_states_filtered_for_divergence=False,
                prediction=json.loads((folder/'prediction.json').read_text()) if (folder/'prediction.json').exists() else None))
        rec.update(per_chain=chains,telemetry=telemetry,
            between_chain_matrix_distance_over_truth_norm=[[float(np.linalg.norm(a-b)/np.linalg.norm(T)) for b in means] for a in means],
            loading_posterior_mean_rfrob=float(np.linalg.norm(meanB/count-tb)/np.linalg.norm(tb)),
            standardized_paint_posterior_mean_rfrob=float(np.linalg.norm(meanF/count-tf)/np.linalg.norm(tf)),
            local_geometry=dict(columns=['local_distance_rfrob','local_pullback_metric_rfrob'],median=np.median(geometry,axis=0).tolist()),
            factor_power_columns=[f'{name}_{k+1}' for name in ('spatial','nugget','loading_norm_squared','zeta','range_or_smoothing','tau') for k in range(K)]+['mean_sigma2'],
            factor_power_mean=np.mean(powerrows,axis=0).tolist())
        if len(cubes)>=2 and min(map(len,cubes))>=20:
            n=min(map(len,cubes));cube=np.array([x[-n:] for x in cubes]);st=statistics(cube);ps=statistics(np.array([x[-n:] for x in powercubes]))
            rec['full_probe_diagnostics']={key:finite_summary(value[:-1]) for key,value in st.items()}
            rec['rfrob_delta_method_mcse']=float(st['mcse'][-1]);rec['factor_power_diagnostics']={key:finite_summary(value) for key,value in ps.items()}
            rec['ess_per_total_second']=finite_summary(st['bulk_ess'][:-1]/max(rec['total_seconds'],1))
            np.savez_compressed(out/f'{model}-all-probes.npz',traces=cube,**st)
    json_write(out/'metrics.json',records)
    with (out/'report.html').open('a') as f:f.write('<h2>Paired recovery, geometry, powers and complete sampling diagnostics</h2><pre>'+html.escape(json.dumps(records,indent=2))+'</pre>')
    print('BUDGET_GROUP_SCORED',scenario,order,flush=True)


def catalogue(root):
    rows=[]
    for p in sorted((root/'analysis').glob('*/*/metrics.json')):
        for v in json.loads(p.read_text()):
            if v.get('draws'):rows.append(dict(scenario=p.parent.parent.name,order=p.parent.name,**v))
    json_write(root/'panel-results.json',rows)
    content='<html><meta charset="utf-8"><title>Harmonic feature-budget recovery</title><style>body{font:16px system-ui;max-width:1300px;margin:30px auto}td,th{padding:9px;border-bottom:1px solid #ddd}</style><h1>Matched Fourier-budget recovery</h1><p>Actual fitted inference covariance. Each scenario has one ordinary paint per factor; two chains do not constitute independent datasets. Flat retains its declared stationary range prior; harmonic retains its affine and smoothing priors. No divergence-based draw removal.</p><table><tr><th>Scenario</th><th>Features</th><th>Model</th><th>RFrob</th><th>Cosine</th><th>Coverage</th><th>Draws</th><th>Report</th></tr>'
    for v in rows:
        c=v['actual_inference_covariance'];rel=f"analysis/{v['scenario']}/{v['order']}/report.html"
        content+=f"<tr><td>{v['scenario']}</td><td>{4*int(v['order'][1:])**2}</td><td>{v['model']}</td><td>{c['relative_frobenius']:.4f}</td><td>{c['covariance_cosine']:.4f}</td><td>{v['pointwise_95_coverage']:.3f}</td><td>{v['draws']}</td><td><a href='{rel}'>Details</a></td></tr>"
    content+='</table><p>RFrob and coverage refer to the common declared cell/gene scoring bank, not all entries of the enormous expression covariance. Exact-kernel plug-in recovery is secondary and is never substituted for inference covariance recovery.</p>'
    (root/'report.html').write_text(content)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('group');v=a.parse_args()
    catalogue(v.root) if v.group=='catalogue' else analyze(v.root,int(v.group))
