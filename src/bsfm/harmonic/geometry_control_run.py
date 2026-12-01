"""Bounded correlation substitutions and one declared prior sensitivity."""
import argparse,hashlib,json,time,gc
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import expit
from scipy.spatial.distance import cdist
from scipy.integrate import cumulative_trapezoid
from .scale_audit import load,dump,components
from .score import recovery
from .target import features,load_rule,FactorTarget,WIDTHS,scales
from .geometry import PDE
from .scale_zeta_reference import reference,gp_logit,validate_new
from .scale_zeta_run import compare,adequate,joint_probability
from .scale_reference import trapezoid_weights
from .geometry_controls import decompose,fixed_nugget_curves

def stripped(r):return {k:v for k,v in r.items() if k not in ['densities','decomposition_inputs']}

def verify(root,s):
    for name,sha in {**s['code_hashes'],**s['input_hashes']}.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha,name

def prepare(root,s,j):
    a=load(root/f'inputs/chain-{j}.npz');e=load(root/f'inputs/reduced-{j}.npz')
    data=load(root/'inputs/data.npz');truth=load(root/'inputs/truth.npz');bank=load(root/'inputs/bank.npz')
    fit=load(root/'inputs/laml-fit.npz');meta=json.loads((root/'inputs/laml-selected.json').read_text())
    assert meta['task']['kind']=='true_paint' and meta['task']['factor']==1
    assert np.array_equal(e['order'],[1,0,3,2]);raw=int(e['order'][1]);assert raw==0
    B=a['loading']*a['alpha'];F=a['eta']/a['alpha'][:,None];G,N=data['Y'].shape;C=B.shape[0];K=B.shape[-1]
    np.testing.assert_array_equal(B,e['B']);np.testing.assert_array_equal(F,e['F'])
    rule=load_rule(root/'inputs/rule.json');p=PDE(data['slocs']);x=fit['x']
    # Archived x stores physical affine coordinates; production q stores tanh coordinates.
    q=np.r_[0.,np.log(meta['selected']['lambda_']),np.arctanh(x[:3]/WIDTHS),x[3:]]
    target=FactorTarget(p,rule,G,C,'deep');replayed=target.geometry(q)
    coefficient_replay_error=float(np.max(abs(replayed[0]-fit['z'])))
    # The archived warp itself is authoritative. Rebuilding a numerically
    # eigendecomposed spline basis can change coefficient coordinates. Reuse W,
    # the unchanged mesh interpolation, and the saved physical affine map.
    A=np.array([[np.exp(x[0]),0.],[x[1],np.exp(x[2])]])
    z=(p.P@fit['W'])@A.T*13.;phi=features(z,*rule);R=phi@phi.T
    np.testing.assert_allclose(z,fit['z'],atol=2e-9,rtol=2e-9)
    np.testing.assert_allclose(fit['W'][p.ni:],p.p[p.ni:],atol=1e-13,rtol=0)
    Rd=np.exp(-.5*cdist(z,z,'sqeuclidean'));np.testing.assert_allclose(Rd,fit['R'],atol=1e-9,rtol=1e-9)
    np.testing.assert_allclose(fit['Omega'],float(fit['known_zeta'])*Rd+(1-float(fit['known_zeta']))*np.eye(N),atol=1e-10)
    Rs=[];spectra=[]
    for k in range(K):
        ph=features(a['warped'][k],*rule);U,sv,_=np.linalg.svd(ph,full_matrices=False)
        Rs.append(ph@ph.T);spectra.append((sv*sv,(U.T@F[k])**2))
    Rstar=truth['kernels'][1];np.testing.assert_allclose(Rstar,np.exp(-.5*cdist(truth['warped'][1],truth['warped'][1],'sqeuclidean')),atol=1e-13,rtol=0)
    # Keep the ORIGINAL smooth-draw addition explicit. It scales with zeta, not nugget.
    Rgen=Rstar+1e-12*np.eye(N);L=np.linalg.cholesky(Rgen);Ug,sg,_=np.linalg.svd(L,full_matrices=False)
    Ua,sa,_=np.linalg.svd(phi,full_matrices=False)
    control={'learned_R':(Rs[raw],spectra[raw]),'generating_R':(Rgen,(sg*sg,(Ug.T@F[raw])**2)),
             'archived_true_paint_LAML_R':(R,(sa*sa,(Ua.T@F[raw])**2))}
    checks={};native=[]
    for k in range(K):
        alpha,zeta=scales(a['q'][k,0],a['logn'][k]);np.testing.assert_allclose([alpha,zeta],[a['alpha'][k],a['zeta'][k]],rtol=1e-12)
        normraw=np.sum(a['loading'][:,:,k]**2);normB=np.sum(B[:,:,k]**2)
        native.append(dict(raw=k,nugget_identity_error=abs(normB*(1-zeta)-normraw*np.exp(a['logn'][k])),
                           spatial_identity_error=abs(normB*zeta-normraw*np.exp(a['q'][k,0]))))
    for name,(rr,sp) in control.items():
        err=[]
        for zz in [.5,float(a['zeta'][raw]),.9999]:
            cf=cho_factor((1-zz)*np.eye(N)+zz*rr,lower=True);dd,ld,_=gp_logit([np.log(zz/(1-zz))],*sp)
            err.append(dict(zeta=zz,D_relative=abs(dd[0]/(F[raw]@cho_solve(cf,F[raw]))-1),ld_absolute=abs(ld[0]-2*np.log(np.diag(cf[0])).sum())))
        assert max(max(v['D_relative'],v['ld_absolute']) for v in err)<1e-7
        checks[name]=dict(matrix_sha256=hashlib.sha256(rr.tobytes()).hexdigest(),spectral=err,
                          vs_generating_relative_frobenius=float(np.linalg.norm(rr-Rstar)/np.linalg.norm(Rstar)),
                          eigenvalue_quantiles=np.quantile(sp[0],[0,.25,.5,.75,1]),modes=len(sp[0]))
    checks['archived_feature_dense']=dict(relative_frobenius=float(np.linalg.norm(R-Rd)/np.linalg.norm(Rd)),
        max_absolute=float(np.max(abs(R-Rd))),geometry=p.geom(fit['W']),archived_z_max_error=float(np.max(abs(z-fit['z']))),task=meta['task'],
        coefficient_replay_max_error=coefficient_replay_error,
        lambda_=meta['selected']['lambda_'],construction='Saved harmonic vertex warp W + same mesh interpolation + saved affine transform + actual factor-model 784 features; no optimization',
        replay_caveat='Rebuilding the spline basis did not reproduce archived coefficient coordinates. Saved W and z are preserved and cross-checked; no claim of coefficient replay.')
    checks['native_variance_mapping']=native
    checks['generating_definition']='R_star is unit-diagonal dense SE BEFORE original smooth-draw 1e-12 I. This control uses R_star+1e-12 I, giving zeta*1e-12 I in Omega; nugget and gene noise unchanged.'
    return a,e,data,truth,bank,B,F,np.array(Rs),spectra,control,checks

def evaluate(root,s,j,label,stage,inputs,cache):
    a,e,data,truth,bank,B,F,Rs,spectra,controls,checks=inputs
    raw=0;N=F.shape[1];G=data['Y'].shape[0];C=B.shape[0];K=B.shape[-1];norms=np.sum(B*B,axis=(0,1))
    rr,sp=controls['learned_R' if label=='factor2_logit_normal' else label]
    rrs=Rs.copy();rrs[raw]=rr;sps=list(spectra);sps[raw]=sp
    priors=[dict(kind='beta',a=2.,b=2.) for _ in range(K)]
    if label=='factor2_logit_normal':priors[raw]=dict(kind='normal',sd=s['sensitivity_sd'])
    kernels=rrs[:,bank['cells']][:,:,bank['cells']]
    SR=components(B,np.ones(K),kernels,data['cell_id'],bank['cells'],bank['genes'])[0]
    SI=components(B,np.zeros(K),kernels,data['cell_id'],bank['cells'],bank['genes'])[0]
    out=root/'references'/f'chain-{j}'/label;out.mkdir(parents=True,exist_ok=True)
    levels=[];deltas=[];baseline=json.loads((root/f'inputs/baseline-{j}.json').read_text())
    grids=s['grids'] if label!='learned_R' else [baseline['joint']['grid']]
    r=None;last=None;beg=time.perf_counter()
    for ix,grid in enumerate(grids):
        if label!='learned_R' and ix>=s['mandatory_levels'] and adequate(deltas[-1],s['tolerances']) and adequate(deltas[-2],s['tolerances']):break
        r=None;gc.collect()
        r=reference(e['q'],sps,C,N,s['prior'],grid,norms,logit_priors=priors,diagnostic_factor=raw,spectral_cache=cache)
        ms=np.array([f['mu_spatial'] for f in r['factors']]);mn=np.array([f['mu_nugget'] for f in r['factors']])
        cov=np.einsum('k,kij->ij',ms,SR)+np.einsum('k,kij->ij',mn,SI)+e['noise'];r['covariance_recovery']=recovery(cov,e['truth'])
        if last is not None:deltas.append(compare(last,r))
        levels.append(stripped(r));last=stripped(r)
        dump(out/'progress.json',dict(level=ix,grid=grid,seconds=time.perf_counter()-beg,score=r['covariance_recovery']))
        print('GEOMETRY_LEVEL',j,label,ix,r['covariance_recovery'],flush=True)
    if label=='learned_R':
        differences=compare(baseline['joint'],r);good=adequate(differences,s['tolerances'])
    else:good=adequate(deltas[-1],s['tolerances']) and adequate(deltas[-2],s['tolerances'])
    edge=max(v for f in r['factors'] for x in f['edge_probability'].values() for v in x)
    medge=max(v for f in r['factors'] for p in f['edge_fraction_of_moment'].values() for x in p.values() for v in x)
    good=good and edge<s['tolerances']['edge_mass'] and medge<s['tolerances']['edge_moment']
    arrays,dd=decompose(r,e['q'][:,raw],sp,C,N,s['prior'],priors[raw],norms[raw],raw)
    # Functions compared on a common interpolation grid if refinements differ.
    basepath=root/'references'/f'chain-{j}'/'learned_R'/'decomposition.npz'
    if label!='learned_R':
        b=load(basepath);inner=(arrays['u']>=-2)&(arrays['u']<=2)
        diff=arrays['logW'][inner]-np.interp(arrays['u'][inner],b['u'],b['logW']);dd['logW_agreement_after_constant_max_error']=float(np.max(abs(diff-diff[len(diff)//2])))
        # Direct incoming functions agree on shared T nodes independently of posterior weights.
        tc=arrays['T'];ok=(tc>=max(tc[0],b['T'][0]))&(tc<=min(tc[-1],b['T'][-1]))
        diff=arrays['logC'][ok]-np.interp(tc[ok],b['T'],b['logC']);dd['incoming_agreement_max_error']=float(np.max(abs(diff)))
        assert dd['logW_agreement_after_constant_max_error']<2e-3 and dd['incoming_agreement_max_error']<2e-3
    evaluations=[]
    for k,f in enumerate(r['factors']):
        aligned=int(np.argsort(e['order'])[k]);bt=truth['loading'][:,:,aligned]*truth['alpha'][aligned];tstar=float(np.sum(bt*bt)/norms[k]);zt=float(truth['zeta'][aligned]);d=r['densities'][k]
        ct=cumulative_trapezoid(d['pu'],d['u'],initial=0)
        from .scale_zeta_reference import row_interp
        def power_cdf(value,kind):
            xx=d['v'] if kind=='spatial' else -d['v'][::-1]
            jj=d['joint_density_du_dv'] if kind=='spatial' else d['joint_density_du_dv'][:,::-1]
            cc=cumulative_trapezoid(jj,xx,axis=1,initial=0)
            ratio=value/(norms[k]*np.exp(2*d['u']));inside=ratio<1;threshold=np.full_like(ratio,xx[-1]+1)
            threshold[inside]=np.log(ratio[inside])-np.log1p(-ratio[inside])
            return float(trapezoid_weights(d['u'])@row_interp(threshold,xx,cc))
        cv=cumulative_trapezoid(d['pv'],d['v'],initial=0)
        ratio_summary=dict(mean=float(trapezoid_weights(d['v'])@(d['pv']*np.exp(d['v']))),quantiles=np.exp(np.interp([.025,.25,.5,.75,.975],cv,d['v'])))
        evaluations.append(dict(raw_factor=k,aligned_factor=aligned+1,truth_scale=tstar,true_zeta=zt,spatial_nugget_ratio=ratio_summary,
             true_nugget_power=float(np.sum(bt*bt)*(1-zt)),true_spatial_power=float(np.sum(bt*bt)*zt),
             probability_nugget_below_truth=power_cdf(float(np.sum(bt*bt)*(1-zt)),'nugget'),
             probability_spatial_below_truth=power_cdf(float(np.sum(bt*bt)*zt),'spatial'),
             probability_scale_below_truth=float(np.interp(.5*np.log(tstar),d['u'],ct)),
             probability_zeta_below_truth=float(np.interp(np.log(zt/(1-zt)),d['v'],cumulative_trapezoid(d['pv'],d['v'],initial=0)))))
    basefactor=baseline['joint']['factors'][raw];nuggets=basefactor['nugget_power']['quantiles'][[1,2,3]] if isinstance(basefactor['nugget_power']['quantiles'],np.ndarray) else [basefactor['nugget_power']['quantiles'][i] for i in [1,2,3]]
    # Broad common axes derived from validated numerical domains, not truth.
    zb=np.array(basefactor['zeta']['interval95']);xb=np.log(zb/(1-zb))
    xx=np.linspace(xb[0]-2,xb[1]+2,401)
    curves=fixed_nugget_curves(nuggets,xx,norms[raw],arrays['T'],arrays['logC'],e['q'][:,raw],C,N,s['prior'],sp,priors[raw])
    result=dict(chain=j,label=label,joint=stripped(r),evaluation=evaluations,decomposition=dd,checks=checks,prior=priors,
                accuracy=dict(status='passed' if good else 'unresolved',differences=deltas,max_edge_mass=edge,max_edge_moment_fraction=medge),
                seconds=time.perf_counter()-beg,source_commit=s['source_commit'],baseline_summary_check=compare(baseline['joint'],r) if label=='learned_R' else None)
    np.savez_compressed(out/'decomposition.npz',**arrays);np.savez_compressed(out/'covariance.npz',mean=cov,truth=e['truth'])
    # Save only the selected full joint grid; other-factor marginal summaries are retained.
    np.savez_compressed(out/'factor2-joint.npz',**r['densities'][raw])
    dump(out/'curves.json',curves);dump(out/'results.json',result);dump(out/'refinements.json',levels)
    print('GEOMETRY_COMPLETE',j,label,result['accuracy']['status'],flush=True)
    if not good:raise RuntimeError('Reference failed numerical checks; results retained for review')
    return result

def run(s,j,stage):
    root=Path(s['output_root']);verify(root,s);inputs=prepare(root,s,j);cache={}
    cp=root/f'cache-{j}.npz'
    if cp.exists():
        with np.load(cp) as f:
            for key in f.files:
                if key.endswith('_D'):cache[key[:-2]]=(f[key],f[key[:-2]+'_ld'])
    labels=['learned_R','generating_R','archived_true_paint_LAML_R'] if stage=='geometry' else ['factor2_logit_normal']
    for label in labels:
        evaluate(root,s,j,label,stage,inputs,cache)
    np.savez_compressed(cp,**{key+suffix:a for key,pair in cache.items() for suffix,a in zip(['_D','_ld'],pair)})

def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--chain',type=int);p.add_argument('--stage',choices=['geometry','sensitivity']);p.add_argument('--validate',action='store_true');a=p.parse_args();s=json.loads(a.spec.read_text())
    if a.validate:
        from scipy.stats import beta,norm
        validation=validate_new();sd=np.log(beta.ppf(.75,2,2)/(1-beta.ppf(.75,2,2)))/norm.ppf(.75)
        np.testing.assert_allclose(sd,s['sensitivity_sd'],rtol=1e-14)
        validation['prior_check']=dict(sd=sd,tail90=float(norm.sf(np.log(9)/sd)),tail95=float(norm.sf(np.log(19)/sd)))
        dump(Path(s['output_root'])/'numerical-validation.json',validation)
    else:run(s,a.chain,a.stage)

if __name__=='__main__':main()
