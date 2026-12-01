"""Authenticated saved-endpoint joint scale/zeta reference and presentation."""
import argparse,csv,hashlib,html,json,platform,time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import expit
from scipy.integrate import cumulative_trapezoid
from .scale_audit import load,dump,components
from .score import recovery
from .target import features,load_rule
from .scale_reference import trapezoid_weights
from .scale_zeta_reference import reference,validate_new,gp_logit


def checked(root,spec,name):
    p=root/name
    if hashlib.sha256(p.read_bytes()).hexdigest()!=spec['input_hashes'][name]:raise ValueError('Input changed: '+name)
    return p


def summarize_only(r):return {k:v for k,v in r.items() if k!='densities'}


def compare(a,b):
    d={'log_normalizer_absolute':abs(a['log_normalizer']-b['log_normalizer'])}
    for variable in ['scale','zeta','nugget_power','spatial_power','tau']:
        for stat in ['mean','quantiles']:
            x=np.array([f[variable][stat] for f in a['factors']]);y=np.array([f[variable][stat] for f in b['factors']])
            d[variable+'_'+stat+'_max_relative']=float(np.max(abs(x-y)/np.maximum(abs(y),1e-30)))
    d['score_absolute']=abs(a['covariance_recovery']['relative_frobenius']-b['covariance_recovery']['relative_frobenius'])
    return d


def adequate(d,tol):
    return all(val<tol['quantile_relative' if 'quantiles' in key else 'mean_relative' if 'mean' in key else 'log_normalizer_absolute' if 'log_normalizer' in key else 'score_absolute'] for key,val in d.items())


def joint_probability(d,umax,zmax):
    u,v=d['u'],d['v'];j=d['joint_density_du_dv'];wv=trapezoid_weights(v)
    c=cumulative_trapezoid(j,v,axis=1,initial=0)
    vv=np.log(zmax)-np.log1p(-zmax)
    values=np.array([np.interp(vv,v,row) for row in c])
    cu=cumulative_trapezoid(values,u,initial=0)
    return float(np.interp(umax,u,cu))


def run_chain(spec,chain):
    start=time.perf_counter();root=Path(spec['output_root']);out=root/'references'/f'chain-{chain}';out.mkdir(parents=True,exist_ok=True)
    a=load(checked(root,spec,f'inputs/chain-{chain}.npz'))
    e=load(checked(root,spec,f'inputs/reduced-{chain}.npz'))
    data=load(checked(root,spec,'inputs/data.npz'));bank=load(checked(root,spec,'inputs/bank.npz'))
    old=json.loads(checked(root,spec,f'inputs/old-reference-{chain}.json').read_text())
    rule=load_rule(checked(root,spec,'inputs/rule.json'))
    G,N=data['Y'].shape;C=a['loading'].shape[0];K=len(a['alpha']);B=a['loading']*a['alpha'];F=a['eta']/a['alpha'][:,None]
    np.testing.assert_array_equal(B,e['B']);np.testing.assert_array_equal(F,e['F'])
    assert (G,C,N,K)==(40,2,400,4) and int(a['sweep'])==200
    spectra=[];checks=[];norms=np.sum(B*B,axis=(0,1));Rs=[]
    H=.8*np.eye(C)+.2*np.ones((C,C));q=np.einsum('cgk,cd,dgk->gk',B,np.linalg.inv(H),B)
    np.testing.assert_allclose(q,e['q'],rtol=1e-12,atol=1e-12)
    for k in range(K):
        phi=features(a['warped'][k],*rule);R=phi@phi.T
        # SVD is PSD preserving and keeps all paint projections; no rank truncation.
        U,s,_=np.linalg.svd(phi,full_matrices=False);r=s*s;c2=(U.T@F[k])**2;spectra.append((r,c2));Rs.append(R)
        checks_k=[]
        for z in [.2,float(a['zeta'][k]),.99,.9999]:
            cf=cho_factor((1-z)*np.eye(N)+z*R,lower=True)
            D,ld,_=gp_logit([np.log(z/(1-z))],r,c2)
            checks_k.append(dict(zeta=z,D_relative=abs(D[0]/(F[k]@cho_solve(cf,F[k]))-1),
                                 logdet_absolute=abs(ld[0]-2*np.log(np.diag(cf[0])).sum())))
        Dfit=gp_logit([np.log(a['zeta'][k]/(1-a['zeta'][k]))],r,c2)[0][0]
        assert abs(Dfit/e['D'][k]-1)<1e-9
        assert max(x['D_relative'] for x in checks_k)<1e-7 and max(x['logdet_absolute'] for x in checks_k)<1e-7
        err=float(np.max(abs(R[np.ix_(bank['cells'],bank['cells'])]-a['kernels'][k])))
        assert err<1e-11
        checks.append(dict(raw_factor=k,spectral_checks=checks_k,original_D_error=abs(Dfit-e['D'][k]),bank_kernel_max_error=err,
                           min_singular_value=float(s.min()),max_singular_value=float(s.max()),
                           rank_at_machine_tolerance=int(np.sum(s>s.max()*max(phi.shape)*np.finfo(float).eps)),
                           no_rank_truncation=True,additional_jitter=0))
    # Reuse authenticated bank and coefficient products; noise enters once.
    SR=components(B,np.ones(K),a['kernels'],data['cell_id'],bank['cells'],bank['genes'])[0]
    SI=components(B,np.zeros(K),a['kernels'],data['cell_id'],bank['cells'],bank['genes'])[0]
    np.testing.assert_allclose(a['zeta'][:,None,None]*SR+(1-a['zeta'])[:,None,None]*SI,e['S'],rtol=1e-12,atol=1e-12)
    assert e['noise'].shape==e['truth'].shape==(240,240)
    levels=[];deltas=[];prev=None;r=None;cov=None
    for idx,numeric in enumerate(spec['grids']):
        if idx>=spec['mandatory_levels'] and adequate(deltas[-1],spec['tolerances']) and adequate(deltas[-2],spec['tolerances']):break
        r=reference(q,spectra,C,N,spec['prior'],numeric,norms)
        ms=np.array([f['mu_spatial'] for f in r['factors']]);mn=np.array([f['mu_nugget'] for f in r['factors']])
        cov=np.einsum('k,kij->ij',ms,SR)+np.einsum('k,kij->ij',mn,SI)+e['noise']
        r['covariance_recovery']=recovery(cov,e['truth'])
        if prev is not None:deltas.append(compare(prev,r))
        levels.append(summarize_only(r));prev=summarize_only(r)
        dump(out/'progress.json',dict(completed_levels=len(levels),last_grid=numeric,last_difference=deltas[-1] if deltas else None,
                                     elapsed=time.perf_counter()-start))
        print('JOINT_REFERENCE_LEVEL',chain,idx,r['covariance_recovery'],flush=True)
    good=adequate(deltas[-1],spec['tolerances']) and adequate(deltas[-2],spec['tolerances'])
    max_edge=max(v for f in r['factors'] for x in f['edge_probability'].values() for v in x)
    max_moment_edge=max(v for f in r['factors'] for p in f['edge_fraction_of_moment'].values() for x in p.values() for v in x)
    good=good and max_edge<spec['tolerances']['edge_mass'] and max_moment_edge<spec['tolerances']['edge_moment']
    # Truth first used here for evaluation, never passed to reference().
    truth=load(checked(root,spec,'inputs/truth.npz'));tb=truth['loading']*truth['alpha'];order=e['order'];inverse=np.argsort(order)
    evaluation=[]
    for k,f in enumerate(r['factors']):
        aligned=int(inverse[k]);tstar=float(np.sum(tb[:,:,aligned]**2)/norms[k]);zt=float(truth['zeta'][aligned]);z0=float(a['zeta'][k])
        evaluation.append(dict(raw_factor_zero_based=k,aligned_factor_one_based=aligned+1,original_scale=1.,original_zeta=z0,
            truth_loading_norm_scale=tstar,true_zeta=zt,true_nugget_power=float(np.sum(tb[:,:,aligned]**2)*(1-zt)),
            true_spatial_power=float(np.sum(tb[:,:,aligned]**2)*zt),original_nugget_power=norms[k]*(1-z0),original_spatial_power=norms[k]*z0,
            probability_lower_scale_and_zeta=joint_probability(r['densities'][k],0.,z0),
            probability_scale_below_truth_norm=joint_probability(r['densities'][k],.5*np.log(tstar),1-1e-14),
            nugget_preserving_zeta_at_truth_scale=1-(1-z0)/tstar))
    result=dict(chain=chain,source_commit=spec['source_commit'],prior=spec['prior'],true_to_raw=order,
        original_endpoint=old['original_endpoint'],old_fixed_zeta_reference=old['priors']['old'],
        joint=summarize_only(r),evaluation=evaluation,checks=checks,
        accuracy=dict(status='passed' if good else 'unresolved',differences=deltas,tolerances=spec['tolerances'],
            max_edge_mass=max_edge,max_edge_moment_fraction=max_moment_edge,
            tail_scope='Expanded finite domains and grid refinement, not a rigorous whole-tail bound. No new support cutoff. No fixed-D upper envelope used.'),
        seconds=time.perf_counter()-start,environment=dict(python=platform.python_version(),numpy=np.__version__),
        interpretation='Joint conditional of all scales, zeta, local/global shrinkage given fixed directions, expression products and R. Not full-model draws or coverage.')
    dump(out/'results.json',result);dump(out/'refinement-levels.json',levels)
    for k,d in enumerate(r['densities']):np.savez_compressed(out/f'joint-raw-{k}.npz',**d)
    np.savez_compressed(out/'covariance-means.npz',joint=cov,original=e['S'].sum(0)+e['noise'],truth=e['truth'],
                        fixed_zeta=np.einsum('k,kij->ij',[f['scale']['mean'] for f in old['priors']['old']['factors']],e['S'])+e['noise'])
    print('JOINT_REFERENCE_COMPLETE',chain,result['accuracy']['status'],result['seconds'],flush=True)


def report(spec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(spec['output_root']);figdir=root/'figures';figdir.mkdir(exist_ok=True)
    rr=[json.loads((root/'references'/f'chain-{j}'/'results.json').read_text()) for j in range(4)]
    rows=[];scores=[]
    for r in rr:
        j=r['chain'];scores.append(dict(chain=j,calculation='original endpoint',**r['original_endpoint']))
        scores.append(dict(chain=j,calculation='fixed zeta reference',**r['old_fixed_zeta_reference']['covariance_recovery']))
        scores.append(dict(chain=j,calculation='joint scale-zeta reference',**r['joint']['covariance_recovery']))
        for k,f in enumerate(r['joint']['factors']):
            ev=r['evaluation'][k]
            for key in ['scale','zeta','nugget_power','spatial_power','tau']:
                s=f[key];rows.append(dict(chain=j,raw_factor=k,aligned_factor=ev['aligned_factor_one_based'],variable=key,
                    mean=s['mean'],median=s['median'],q025=s['interval95'][0],q25=s['interval50'][0],q75=s['interval50'][1],q975=s['interval95'][1]))
    for name,data in [('summaries.csv',rows),('covariance-comparison.csv',scores)]:
        with (root/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(figdir/(name+'.'+ext),dpi=160,bbox_inches='tight')
        plt.close(fig)
    # Probability density in u, v (not a mislabeled positive-scale density).
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    for r,ax in zip(rr,axes.ravel()):
        j=r['chain'];k=r['true_to_raw'][1];d=load(root/'references'/f'chain-{j}'/f'joint-raw-{k}.npz');ev=r['evaluation'][k]
        u,v,p=d['u'],d['v'],d['joint_density_du_dv'];f=r['joint']['factors'][k]
        ulo,uhi=.5*np.log(f['scale']['interval95']);vlo,vhi=np.log(np.array(f['zeta']['interval95'])/(1-np.array(f['zeta']['interval95'])))
        ulo=min(ulo-.2,0.,.5*np.log(ev['truth_loading_norm_scale']));uhi=max(uhi+.2,0.)
        z0=ev['original_zeta'];zt=ev['true_zeta'];vlo=min(vlo-.4,np.log(zt/(1-zt)));vhi=max(vhi+.4,np.log(z0/(1-z0)))
        ui=np.flatnonzero((u>=ulo)&(u<=uhi));vi=np.flatnonzero((v>=vlo)&(v<=vhi))
        im=ax.pcolormesh(u[ui],v[vi],p[np.ix_(ui,vi)].T,shading='auto',cmap='magma')
        ax.plot(0,np.log(z0/(1-z0)),'wo',ms=6,mec='black',label='Original endpoint')
        ax.plot(.5*np.log(ev['truth_loading_norm_scale']),np.log(zt/(1-zt)),'c+',ms=10,mew=2,label='Truth scale / zeta (evaluation)')
        t=np.exp(2*u[ui]);zpath=1-(1-z0)/t;ok=(zpath>0)&(zpath<1)
        ax.plot(u[ui][ok],np.log(zpath[ok]/(1-zpath[ok])),'--',color='#7bdcb5',lw=1,label='Original nugget preserved')
        ax.set(xlim=(ulo,uhi),ylim=(vlo,vhi),xlabel='u = log loading multiplier',ylabel='v = logit(zeta)',title=f'Endpoint {j}: aligned factor 2')
        fig.colorbar(im,ax=ax,label='Density with respect to du dv')
    axes[0,0].legend(fontsize=7);save(fig,'factor2-joint')
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for col,key in enumerate(['nugget_power','spatial_power']):
        ax=axes[col]
        for j,r in enumerate(rr):
            k=r['true_to_raw'][1];f=r['joint']['factors'][k][key];ev=r['evaluation'][k];tr=ev['true_'+key]
            ax.errorbar(j,f['median']/tr,yerr=np.array([[f['median']-f['interval95'][0]],[f['interval95'][1]-f['median']]])/tr,fmt='o',color='#225c92',capsize=4)
            ax.plot([j,j],np.array(f['interval50'])/tr,color='#225c92',lw=6)
            ax.scatter(j,f['mean']/tr,color='#d77c24',marker='D',s=35,label='Mean' if j==0 else None)
            ax.scatter(j,ev['original_'+key]/tr,color='#777',marker='x',s=55,label='Original' if j==0 else None)
        ax.axhline(1,color='black',ls=':',label='Generating value');ax.set_xticks(range(4));ax.set(xlabel='Endpoint',ylabel='Power / generating power',title=key.replace('_',' ').title());ax.legend(fontsize=8)
    save(fig,'factor2-powers')
    fig,ax=plt.subplots(figsize=(10,5));labels=['original endpoint','fixed zeta reference','joint scale-zeta reference']
    for shift,label,color in zip([-.25,0,.25],labels,['#999','#c58850','#2b7391']):
        ax.bar(np.arange(4)+shift,[x['relative_frobenius'] for x in scores if x['calculation']==label],.24,label=label,color=color)
    ax.set_xticks(range(4));ax.set(xlabel='Endpoint',ylabel='Relative Frobenius error');ax.legend();save(fig,'covariance-comparison')
    def table(rows,head):return '<table><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in head)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'
    doc='<!doctype html><meta charset="utf-8"><title>Joint scale and spatial-fraction reference</title><style>body{font:16px/1.5 system-ui;max-width:1300px;margin:30px auto;padding:0 20px;color:#243546}table{border-collapse:collapse;width:100%}th,td{padding:7px;border-bottom:1px solid #ccc;text-align:right}img{max-width:100%}pre{white-space:pre-wrap}</style><h1>Joint physical scale and spatial fraction</h1>'
    doc+='<p>Four saved sweep-200 endpoints. All four scales, spatial fractions and local/global shrinkage precisions integrated under the existing model. Loading/paint directions, expression products, fitted 784-feature correlations, sharing and observation noise held fixed. No new full chain, prior, optimization or geometry.</p>'
    doc+='<p><a href="RESULTS_FOR_REVIEW.txt">Copyable findings</a> | <a href="summaries.csv">All conditional intervals</a> | <a href="covariance-comparison.csv">Scores</a> | <a href="results.json">Numerical details</a></p>'
    doc+='<h2>Matched covariance scores</h2>'+table([[x['chain'],x['calculation'],f"{x['relative_frobenius']:.6f}",f"{x['covariance_cosine']:.6f}"] for x in scores],['Endpoint','Calculation','Relative Frobenius','Cosine'])+'<img src="figures/covariance-comparison.png">'
    doc+='<h2>Factor 2: joint probability and physical power</h2><p>Density is shown in log loading multiplier and logit spatial fraction, with the correct Jacobian. Truth markers enter evaluation only. Power intervals condition on the fixed learned representation and are not full-model coverage.</p><img src="figures/factor2-joint.png"><img src="figures/factor2-powers.png">'
    doc+='<h2>Factor 2 summaries</h2>'+table([[x['chain'],x['variable'],*[f"{x[k]:.5g}" for k in ['mean','median','q025','q25','q75','q975']]] for x in rows if x['aligned_factor']==2],['Endpoint','Quantity','Mean','Median','2.5%','25%','75%','97.5%'])
    doc+='<h2>Accuracy and scope</h2>'+table([[r['chain'],r['accuracy']['status'],f"{r['accuracy']['max_edge_mass']:.2g}",f"{r['accuracy']['max_edge_moment_fraction']:.2g}",round(r['seconds'],2)] for r in rr],['Endpoint','Refinement','Largest edge mass','Largest moment edge fraction','CPU-task seconds'])
    doc+='<p>Numerical domain expansion is not a new support restriction or a rigorous whole-tail theorem. The prior is Beta(2,2), with 0 &lt; zeta &lt; 1. Actual spectral checks and expansion/refinement receipts are retained. Mean covariance uses E[t zeta] and E[t(1-zeta)], not products of marginal means, and includes gene noise exactly once.</p>'
    doc+='<p>The earlier negative independent-global-prior result is unchanged. A difference between an endpoint and this conditional mean does not itself prove poor mixing or full-posterior bias.</p>'
    result=dict(endpoints=rr,validation=json.loads((root/'numerical-validation.json').read_text()),spec=spec)
    dump(root/'results.json',result)
    doc+='<details><summary>Prior, implementation and numerical specification</summary><pre>'+html.escape(json.dumps(spec,indent=2))+'</pre></details>'
    (root/'index.html').write_text(doc,encoding='utf-8')
    print('JOINT_REFERENCE_REPORT_COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--chain',type=int);p.add_argument('--validate',action='store_true');p.add_argument('--report',action='store_true');a=p.parse_args();s=json.loads(a.spec.read_text())
    if a.validate:dump(Path(s['output_root'])/'numerical-validation.json',validate_new())
    elif a.report:report(s)
    else:run_chain(s,a.chain)


if __name__=='__main__':main()
