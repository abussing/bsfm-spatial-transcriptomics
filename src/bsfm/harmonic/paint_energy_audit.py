"""Saved-state paint/GP compatibility and eigen-energy diagnostics, not fitting."""
import argparse,csv,hashlib,html,json,platform,shutil,sys,time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve,eigh
from scipy.spatial.distance import cdist
from .scale_audit import load,dump
from .target import features,load_rule


def verified(path,sha):
    p=Path(path); got=hashlib.sha256(p.read_bytes()).hexdigest()
    if got!=sha:raise ValueError(f'Input changed: {p}')
    return p


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def covariance_summary(O):
    sym=float(np.max(abs(O-O.T)))
    if sym>1e-11:raise ValueError('Asymmetric covariance')
    cf=cho_factor(O,lower=True)
    return cf,dict(logdet=float(2*np.log(np.diag(cf[0])).sum()),symmetry_error=sym,
                   diagonal_min=float(np.diag(O).min()),diagonal_max=float(np.diag(O).max()),
                   minimum_cholesky_pivot=float(np.diag(cf[0]).min()),positive_definite=True)


def run(spec):
    start=time.perf_counter();out=Path(spec['output_root']);out.mkdir(parents=True,exist_ok=True)
    archive=out/'inputs';archive.mkdir(exist_ok=True)
    for name,rec in spec['inputs'].items():shutil.copy2(verified(rec['path'],rec['sha256']),archive/name)
    truth=load(archive/'truth.npz');data=load(archive/'data.npz');bank=load(archive/'bank.npz')
    rule=load_rule(archive/'rule.json');k=spec['aligned_factor_zero_based'];jitter=spec['generating_spatial_jitter']
    Bt=truth['loading'][:,:,k]*truth['alpha'][k];Ft=truth['eta'][k]/truth['alpha'][k];zt=float(truth['zeta'][k]);N=len(Ft)
    assert data['Y'].shape==(40,400) and Bt.shape==(2,40) and N==400
    Rt=truth['kernels'][k];np.testing.assert_allclose(Rt,np.exp(-.5*cdist(truth['warped'][k],truth['warped'][k],'sqeuclidean')),rtol=0,atol=1e-13)
    # prepare.py draws the smooth GP from R_star+1e-12 I, then adds independent nugget.
    # Keep that generating adjustment explicit, not an invented stabilizing jitter.
    Ot=zt*Rt+(1-zt+zt*jitter)*np.eye(N);true_cf,true_meta=covariance_summary(Ot)
    rows=[];decomps=[];endpoints=[];spectrum_rows=[];check_rows=[]
    for item in spec['endpoints']:
        t0=time.perf_counter();chain=item['chain'];p=verified(item['checkpoint'],item['sha256']);d=load(p)
        shutil.copy2(p,archive/f'chain-{chain}.npz')
        receipt=json.loads(verified(item['receipt'],item['receipt_sha256']).read_text())
        previous=load(verified(item['reduced'],item['reduced_sha256']))
        shutil.copy2(item['receipt'],archive/f'endpoint-{chain}.json')
        assert int(d['sweep'])==receipt['sweep']==200 and int(d['epoch'])==receipt['epoch'] and receipt['retained']
        order=np.asarray(receipt['true_to_raw'],int);raw=int(order[k]);assert np.array_equal(order,previous['order'])
        Braw=d['loading']*d['alpha'];Fraw=d['eta']/d['alpha'][:,None]
        np.testing.assert_allclose(Braw,previous['B'],rtol=0,atol=0);np.testing.assert_allclose(Fraw,previous['F'],rtol=0,atol=0)
        # Reuse recorded permutation and its coherent loading-based sign. Never align paint separately.
        sign=1 if np.sum(Braw[:,:,raw]*Bt)>=0 else -1
        B=Braw[:,:,raw]*sign;F=Fraw[raw]*sign;bf=np.linalg.norm(B);bt=np.linalg.norm(Bt);nf=np.linalg.norm(F);nt=np.linalg.norm(Ft)
        cB=bt/bf;oracle=float(receipt['oracle']['weights'][raw]);assert oracle>0
        multipliers={'actual':1.,'restored':1/cB,'oracle':1/np.sqrt(oracle),'direction':nt/nf}
        paints={'true':Ft,**{name:mult*F for name,mult in multipliers.items()}}
        z=d['warped'][raw];zf=float(d['zeta'][raw]);Phi=features(z,*rule);R=Phi@Phi.T;Rd=np.exp(-.5*cdist(z,z,'sqeuclidean'));I=np.eye(N)
        kernel_err=float(np.max(abs(R[np.ix_(bank['cells'],bank['cells'])]-d['kernels'][raw])))
        assert kernel_err<1e-11 and np.max(abs(np.diag(R)-1))<1e-12
        covs={
            'fit_features':(zf*R+(1-zf)*I,0.,'fitted 784 features',zf),
            'fit_dense':(zf*Rd+(1-zf)*I,0.,'dense unit-SE at identical fitted z',zf),
            'fit_features_true_zeta':(zt*R+(1-zt)*I,0.,'fitted 784 features',zt),
            'fit_dense_true_zeta':(zt*Rd+(1-zt)*I,0.,'dense unit-SE at identical fitted z',zt),
            'true_corr_fit_zeta':(zf*Rt+(1-zf+zf*jitter)*I,zf*jitter,'generating dense correlation',zf),
            'generating':(Ot,zt*jitter,'generating dense correlation',zt)}
        metrics={};matrix_meta={};solutions={};eigen_arrays={}
        for name,(O,adjust,construction,zet) in covs.items():
            cf,meta=(true_cf,true_meta.copy()) if name=='generating' else covariance_summary(O)
            sol=cho_solve(cf,np.column_stack([F,Ft]));DF=float(F@sol[:,0]);DT=float(Ft@sol[:,1]);J=float(Ft@sol[:,0])
            cross_sym=abs(J-float(F@sol[:,1]));assert cross_sym<1e-8
            solutions[name]=sol
            matrix_meta[name]=dict(**meta,zeta=zet,extra_diagonal=adjust,construction=construction,cross_solve_symmetry_error=cross_sym)
            metrics[name]={}
            for paint,x in paints.items():
                D=DT if paint=='true' else multipliers[paint]**2*DF
                lp=-.5*(D+meta['logdet']+N*np.log(2*np.pi))
                metrics[name][paint]=dict(D=D,D_over_N=D/N,logdet=meta['logdet'],log_density=lp)
            for paint in ['restored','direction']:
                a=multipliers[paint];e=paints[paint]-Ft;inv_e=a*sol[:,0]-sol[:,1]
                residual=float(e@inv_e);cross=float(2*Ft@inv_e);total=metrics[name][paint]['D']
                err=abs(total-(DT+cross+residual));assert err<1e-8*max(1,total)
                decomps.append(dict(chain=chain,covariance=name,paint=paint,true_energy=DT,cross_term=cross,residual_energy=residual,total_energy=total,
                                    identity_absolute_error=err,residual_norm_relative=float(np.linalg.norm(e)/nt)))
        baseline=metrics['fit_features']
        assert abs(baseline['actual']['D']-previous['D'][raw])<2e-8
        for cov,pp in metrics.items():
            for paint,m in pp.items():
                deltaD=m['D']-baseline[paint]['D'];deltaLD=m['logdet']-baseline[paint]['logdet']
                rows.append(dict(chain=chain,raw_factor_zero_based=raw,aligned_factor_one_based=k+1,covariance=cov,paint=paint,**m,
                                 delta_D_vs_fitted=deltaD,delta_logdet_vs_fitted=deltaLD,
                                 quadratic_log_density_change=-.5*deltaD,determinant_log_density_change=-.5*deltaLD,
                                 delta_log_density_vs_fitted=m['log_density']-baseline[paint]['log_density']))
        vals,U=eigh(covs['fit_features'][0]);assert vals[0]>0
        coeff={name:U.T@x for name,x in paints.items()}
        for paint,x in paints.items():
            energy=coeff[paint]**2/vals;assert abs(energy.sum()-baseline[paint]['D'])<1e-7
            eigen_arrays['energy_'+paint]=energy
        for paint in ['restored','direction']:
            ec=coeff[paint]-coeff['true'];cross=2*coeff['true']*ec/vals;res=ec**2/vals
            eigen_arrays['cross_'+paint]=cross;eigen_arrays['residual_'+paint]=res
            np.testing.assert_allclose(eigen_arrays['energy_'+paint],eigen_arrays['energy_true']+cross+res,rtol=1e-10,atol=1e-9)
        for ix,ev in enumerate(vals):
            spectrum_rows.append(dict(chain=chain,sorted_index=ix+1,eigenvalue=float(ev),**{key:float(v[ix]) for key,v in eigen_arrays.items()}))
        np.savez_compressed(out/f'eigen-chain-{chain}.npz',eigenvalues=vals,**eigen_arrays)
        np.savez_compressed(out/f'paints-chain-{chain}.npz',locations=data['slocs'],loading_fitted=B,loading_true=Bt,**paints)
        expression_error=float(np.max(abs(np.einsum('cg,n->cgn',cB*B,F/cB)-np.einsum('cg,n->cgn',B,F))))
        assert expression_error<1e-12
        endpoint=dict(chain=chain,sweep=int(d['sweep']),epoch=int(d['epoch']),checkpoint_sha256=item['sha256'],
                      true_to_raw_zero_based=order,raw_to_true_zero_based=np.argsort(order),selected_raw_zero_based=raw,coherent_sign=sign,
                      B_norm=bf,B_true_norm=bt,F_norm=nf,F_true_norm=nt,BF_norm_product=bf*nf,BF_true_norm_product=bt*nt,
                      paint_cosine=float(F@Ft/(nf*nt)),loading_cosine=float(np.sum(B*Bt)/(bf*bt)),
                      cB=cB,loading_norm_covariance_multiplier=cB**2,oracle_covariance_multiplier=oracle,
                      fitted_zeta=zf,true_zeta=zt,paint_scale_multipliers=multipliers,
                      oracle_required_D=518*oracle,necessary_D_reduction=1-518*oracle/baseline['actual']['D'],
                      metrics=metrics,covariances=matrix_meta,kernel_bank_max_error=kernel_err,
                      previous_D_absolute_error=abs(baseline['actual']['D']-previous['D'][raw]),expression_preservation_error=expression_error,
                      feature_vs_dense_R_relative_frobenius=float(np.linalg.norm(R-Rd)/np.linalg.norm(Rd)),
                      fitted_R_vs_generating_R_relative_frobenius=float(np.linalg.norm(R-Rt)/np.linalg.norm(Rt)),
                      eigenvalue_min=float(vals[0]),eigenvalue_max=float(vals[-1]),seconds=time.perf_counter()-t0)
        endpoints.append(endpoint);print('PAINT_ENERGY_ENDPOINT_COMPLETE',chain,flush=True)
    write_csv(out/'energies.csv',rows);write_csv(out/'decomposition.csv',decomps);write_csv(out/'eigenmodes.csv',spectrum_rows)
    result=dict(endpoints=endpoints,generating_covariance=dict(construction='dense exp(-||z_i-z_j||^2/2), smooth draw jitter then independent factor nugget',
               spatial_jitter=jitter,physical_diagonal_adjustment=zt*jitter,true_zeta=zt,true_paint_energy=endpoints[0]['metrics']['generating']['true']['D'],
               source=spec['generating_source']),
               validation=dict(status='passed',all_N=400,all_G=40,all_C=2,max_decomposition_error=max(r['identity_absolute_error'] for r in decomps),
                    previous_D_max_error=max(r['previous_D_absolute_error'] for r in endpoints),
                    eigen_energy_check=True,symmetry_and_positive_definiteness=True,additional_adaptive_jitter=False),
               input_spec=spec,environment=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()),seconds=time.perf_counter()-start,
               interpretation='GP compatibility only; no observation-likelihood or full-posterior comparison. Truth substitutions are diagnostics, never fitting.')
    dump(out/'results.json',result);make_report(out,result,rows,decomps);result['total_seconds_including_report']=time.perf_counter()-start;dump(out/'results.json',result)
    print('PAINT_ENERGY_COMPLETE',result['total_seconds_including_report'],flush=True)


def make_report(out,result,rows,decomps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ep=result['endpoints'];figdir=out/'figures';figdir.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ['png','pdf']:fig.savefig(figdir/(name+'.'+ext),dpi=160,bbox_inches='tight')
        plt.close(fig)
    colors={'true':'#247a45','actual':'#777777','restored':'#b64c2b','direction':'#2866ad','oracle':'#8c4b94'}
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    covs=['fit_features','fit_dense','fit_features_true_zeta','true_corr_fit_zeta','generating']
    labels=['Fitted\n784 features','Same fit\ndense SE','Fitted R\ntrue zeta','True R\nfitted zeta','Generating']
    for j,ax in enumerate(axes.ravel()):
        for paint in ['true','restored','direction','actual','oracle']:
            ax.plot(range(len(covs)),[ep[j]['metrics'][c][paint]['D']/400 for c in covs],'-o',label=paint,color=colors[paint],markersize=4)
        ax.axhline(ep[j]['metrics']['generating']['true']['D']/400,color='black',ls=':',lw=1,label='Realized true reference')
        ax.set_xticks(range(len(covs)),labels,fontsize=8);ax.set_ylabel('Gaussian quadratic energy / N');ax.set_title(f'Endpoint {j}')
    axes[0,0].legend(fontsize=8);fig.suptitle('Same paints evaluated under different fixed covariances; energy alone is not GP density')
    save(fig,'crossed-energies')
    fig,axes=plt.subplots(4,3,figsize=(15,14))
    for j in range(4):
        a=load(out/f'eigen-chain-{j}.npz');x=np.arange(1,len(a['eigenvalues'])+1)
        for name in ['true','actual','restored','oracle']:
            axes[j,0].plot(x,np.cumsum(a['energy_'+name]),label=name,color=colors[name])
        for col,paint in [(1,'restored'),(2,'direction')]:
            ax=axes[j,col]
            for key,label,color in [('energy_true','true','#247a45'),('cross_'+paint,'cross term','#8c4b94'),('residual_'+paint,'residual','#d49124'),('energy_'+paint,'total','#2866ad')]:
                ax.plot(x,np.cumsum(a[key]),label=label,color=color)
            ax.axhline(0,color='#aaa',lw=.5)
        axes[j,0].set_ylabel(f'Endpoint {j}\ncumulative energy')
    for i,title in enumerate(['Paint energies','Restored = true + cross + residual','Direction matched = true + cross + residual']):
        axes[0,i].set_title(title,fontsize=10);axes[0,i].legend(fontsize=8)
        axes[-1,i].set_xlabel('Modes sorted by increasing fitted eigenvalue')
    fig.suptitle('Energy in the fitted covariance eigenbasis; mode numbers are not matched across covariances')
    save(fig,'eigen-energy')
    fig,axes=plt.subplots(4,3,figsize=(11,13))
    for j in range(4):
        a=load(out/f'paints-chain-{j}.npz');lim=max(np.max(abs(a[k])) for k in ['true','actual','restored']);s=a['locations']
        for col,name in enumerate(['true','actual','restored']):
            ax=axes[j,col];im=ax.scatter(s[:,0],s[:,1],c=a[name],s=11,cmap='RdBu_r',vmin=-lim,vmax=lim)
            ax.set_aspect('equal');ax.set_xticks([]);ax.set_yticks([]);ax.set_title(f'{name}; norm {np.linalg.norm(a[name]):.2f}')
        axes[j,0].set_ylabel(f'Endpoint {j}');fig.colorbar(im,ax=axes[j,:],shrink=.75,pad=.02)
    fig.suptitle('Full physical factor paint, including factor nugget; no centering or standardization')
    # colorbar axes use explicit subplots adjustment rather than tight_layout.
    fig.subplots_adjust(top=.94,hspace=.26,wspace=.12,right=.86)
    for ext in ['png','pdf']:fig.savefig(figdir/('paints.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)
    def table(rs,heads):return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in heads)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rs)+'</table>'
    doc='<!doctype html><meta charset="utf-8"><title>Paint covariance energy audit</title><style>body{font:16px/1.5 system-ui;max-width:1350px;margin:30px auto;padding:0 20px;color:#243546}table{border-collapse:collapse;width:100%}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:right}img{max-width:100%}pre{white-space:pre-wrap}details{margin:20px 0}</style><h1>Why does the fitted GP resist the scale correction?</h1>'
    doc+='<p>Four saved sweep-200 treatment endpoints; aligned factor 2. This is a fixed-state compatibility audit, with no new fitting or sampling. Actual fitted covariance uses 784 features. The generating covariance is dense unit-SE with 10<sup>−12</sup> smooth-field jitter before adding the factor nugget.</p>'
    doc+='<p><a href="energies.csv">All energies and GP densities</a> · <a href="decomposition.csv">Residual decomposition</a> · <a href="eigenmodes.csv">Per-mode energies</a> · <a href="results.json">Full results and provenance</a></p>'
    doc+='<h2>Paint and loading magnitudes</h2>'+table([[e['chain'],e['selected_raw_zero_based'],e['coherent_sign'],f"{e['B_norm']:.4f}",f"{e['B_true_norm']:.4f}",f"{e['F_norm']:.4f}",f"{e['F_true_norm']:.4f}",f"{e['paint_cosine']:.5f}",f"{e['loading_norm_covariance_multiplier']:.5f}",f"{e['oracle_covariance_multiplier']:.5f}",f"{e['fitted_zeta']:.5f}"] for e in ep],['Chain','Raw index (0-based)','Sign','B norm','True B norm','F norm','True F norm','Paint cosine','Loading-norm t','Oracle t','Fitted zeta'])
    doc+='<p>Restored paint divides the fitted paint by cB = true loading norm / fitted loading norm. Direction-matched paint instead matches the true paint norm. Oracle paint uses that endpoint\'s own four-factor covariance optimizer. These are distinct diagnostics; only the first two expression-preserving scale orbits (restored and oracle, with reciprocal loading scaling) retain the fitted expression.</p>'
    doc+='<h2>Crossed energies</h2><img src="figures/crossed-energies.png"><p>True-paint generating energy is the realized reference, not exactly N and not a calibrated goodness-of-fit threshold for these fitted states.</p>'
    for j in range(4):
        doc+=f'<h3>Endpoint {j}</h3>'+table([[paint,*[f"{ep[j]['metrics'][cov][paint]['D']:.4f}" for cov in covs]] for paint in ['true','actual','restored','oracle','direction']],['Paint',*covs])
    doc+='<h2>GP density changes at the same paint</h2><p>All changes are relative to fitted feature covariance. Positive Δ log density favors the substituted covariance for that fixed paint only; this is not a full-posterior comparison. The CSV also includes every absolute log determinant and log density.</p>'+table([[r['chain'],r['paint'],r['covariance'],f"{r['quadratic_log_density_change']:.3f}",f"{r['determinant_log_density_change']:.3f}",f"{r['delta_log_density_vs_fitted']:.3f}"] for r in rows if r['paint'] in ['true','restored'] and r['covariance']!='fit_features'],['Chain','Paint','Covariance','Quadratic Δ log p','Determinant Δ log p','Total Δ log p'])
    doc+='<h2>Residual decomposition and eigenmodes</h2>'+table([[r['chain'],r['covariance'],r['paint'],*[f"{r[x]:.4f}" for x in ['true_energy','cross_term','residual_energy','total_energy','residual_norm_relative']]] for r in decomps if r['covariance'] in ['fit_features','generating']],['Chain','Covariance','Paint','True','Cross','Residual','Total','Relative residual norm'])+'<img src="figures/eigen-energy.png">'
    doc+='<h2>Physical paints</h2><img src="figures/paints.png"><p>Each row shares a color scale. Both cell types and every cell are retained. These show full latent paint, not smooth-only paint.</p>'
    doc+='<h2>Numerical checks and scope</h2><pre>'+html.escape(json.dumps(result['validation'],indent=2))+'</pre><p>No extra stabilizing jitter was added. The fitted baseline has no numerical diagonal term; the generating matrices retain the documented zeta × 10<sup>−12</sup> adjustment. These calculations cannot establish full-posterior bias, convergence, an information limit at N=400, or coverage.</p>'
    doc+='<p>PDFs: '+ ' · '.join(f'<a href="figures/{name}.pdf">{name}</a>' for name in ['crossed-energies','eigen-energy','paints'])+'</p>'
    (out/'index.html').write_text(doc,encoding='utf-8')


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);a=p.parse_args();run(json.loads(a.spec.read_text()))


if __name__=='__main__':main()
