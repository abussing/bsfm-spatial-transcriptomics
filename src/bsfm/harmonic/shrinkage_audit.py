"""Saved-state shrinkage sensitivity; never alters a chain or its posterior label."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.special import gammaln,logsumexp
from .scale_audit import load,dump,components,align,oracle
from .score import recovery
from .target import load_rule,features


def loggamma_log(x,a,b):
    return a*x-b*np.exp(x)+a*np.log(b)-gammaln(a)


def logweights(tau,shapes,rates,a,b):
    T=np.log(tau);V=np.diff(np.c_[np.zeros(len(T)),T],axis=1)
    lw=np.sum(loggamma_log(T,a,b)-loggamma_log(V,shapes,rates),axis=1)
    positive=np.sum(loggamma_log(T,a,b)-T-(loggamma_log(V,shapes,rates)-V),axis=1)+T[:,:-1].sum(1)
    assert np.max(abs(lw-positive))<1e-10
    return lw,float(np.max(abs(lw-positive)))


def prepare(spec):
    start=time.perf_counter();root=Path(spec['output_root']);root.mkdir(parents=True,exist_ok=True)
    parent=Path(spec['parent_root']);audit=Path(spec['scale_audit_root'])
    data=load(Path(spec['inputs'])/'data.npz');truth=load(Path(spec['inputs'])/'truth.npz');bank=load(Path(spec['inputs'])/'bank.npz')
    cells,genes,ids=bank['cells'],bank['genes'],data['cell_id']
    cfg=spec['prior'];shape=np.array(cfg['old_shapes']);rate=np.array(cfg['old_rates']);a,b=cfg['new_shape'],cfg['new_rate']
    trueB=truth['loading']*truth['alpha'];trueR=truth['kernels'][:,cells][:,:,cells]
    TS=components(trueB,truth['zeta'],trueR,ids,cells,genes)[0]
    TN=np.diag(np.tile(truth['sigma2'][genes],len(cells)));TC=TS.sum(0)+TN
    rule=load_rule(Path(spec['rule']));paths=[];metadata=[];checks=[]
    for chain in range(4):
        receipt=json.loads((audit/'chains/orbits'/f'chain-{chain}'/'results.json').read_text())
        for sw in receipt['retained_sweeps']:
            p=parent/'runs/orbits'/f'harmonic-{chain}'/'draws'/f'sweep-{sw:06d}.npz'
            sha=hashlib.sha256(p.read_bytes()).hexdigest();assert sha==receipt['input_hashes'][str(p)]
            d=load(p);assert int(d['epoch'])==receipt['status']['epoch']
            if 'tau' not in d or 'delta' not in d:raise RuntimeError('Actual global states absent; archive weighting unavailable')
            np.testing.assert_allclose(d['tau'],np.cumprod(d['delta']),rtol=2e-13)
            paths.append(p);metadata.append(dict(chain=chain,sweep=sw,sha256=sha,tau=d['tau'],delta=d['delta']))
    assert len(paths)==spec['retained_count']
    tau=np.array([v['tau'] for v in metadata]);lw,wcheck=logweights(tau,shape,rate,a,b)
    chainids=np.array([v['chain'] for v in metadata]);groups={}
    for group in ['pooled',*range(4)]:
        ix=np.ones(len(paths),dtype=bool) if group=='pooled' else chainids==group
        w=np.exp(lw[ix]-logsumexp(lw[ix]));full=np.zeros(len(paths));full[ix]=w
        diag=dict(count=int(ix.sum()),max_weight=float(w.max()),weight_ess=float(1/(w@w)),
            top5_mass=float(np.sort(w)[-5:].sum()),top10_mass=float(np.sort(w)[-10:].sum()),
            logweight_range=[float(lw[ix].min()),float(lw[ix].max())])
        try:
            import arviz as az
            smooth,k=az.psislw(lw[ix]);diag['psis_pareto_k']=float(k)
            diag['psis_weight_ess']=float(1/np.sum(np.exp(smooth)**2))
        except Exception as exc:diag['psis_unavailable']=type(exc).__name__+': '+str(exc)
        groups[str(group)]=dict(weights=full,diagnostics=diag,weighted_C=np.zeros_like(TC),original_C=np.zeros_like(TC),
            weighted_Bnorm=np.zeros((2,4)),original_Bnorm=np.zeros((2,4)),weighted_Snorm=np.zeros(4),original_Snorm=np.zeros(4))
    normrows=[]
    for i,p in enumerate(paths):
        d=load(p);B0=d['loading']*d['alpha'];F0=d['eta']/d['alpha'][:,None]
        B,F,order,_=align(B0,F0,trueB)
        S=components(B,d['zeta'][order],d['kernels'][order],ids,cells,genes)[0]
        N=np.diag(np.tile(d['sigma2'][genes],len(cells)));C=S.sum(0)+N
        bn=np.linalg.norm(B,axis=1);sn=np.linalg.norm(S,axis=(1,2))
        normrows.append([*bn.ravel(),*sn])
        for key,v in groups.items():
            if key!='pooled' and int(key)!=chainids[i]:continue
            w=v['weights'][i];ow=1/v['diagnostics']['count']
            for name,x in [('C',C),('Bnorm',bn),('Snorm',sn)]:
                v['weighted_'+name]+=w*x;v['original_'+name]+=ow*x
        if int(d['sweep'])!=spec['endpoint']:continue
        chain=int(chainids[i]);G,Ncells=data['Y'].shape;Ctypes=B0.shape[0];K=len(F0)
        assert (G,Ctypes,Ncells,K)==(40,2,400,4)
        H=(1-cfg['sharing'])*np.eye(Ctypes)+cfg['sharing']*np.ones((Ctypes,Ctypes))
        hc=cho_factor(H,lower=True);q=np.empty((G,K));D=np.empty(K);kernel_checks=[]
        for k in range(K):
            q[:,k]=np.sum(B0[:,:,k]*cho_solve(hc,B0[:,:,k]),axis=0)
            Phi=features(d['warped'][k],*rule);R=Phi@Phi.T
            err=float(np.max(abs(R[np.ix_(cells,cells)]-d['kernels'][k])));assert err<1e-11
            Omega=d['zeta'][k]*R+(1-d['zeta'][k])*np.eye(Ncells)
            assert np.max(abs(np.diag(Omega)-1))<1e-12
            D[k]=F0[k]@cho_solve(cho_factor(Omega,lower=True),F0[k]);kernel_checks.append(err)
        assert np.all(q>=0) and np.all(D>0)
        Sraw=components(B0,d['zeta'],d['kernels'],ids,cells,genes)[0]
        np.savez_compressed(root/f'endpoint-{chain}.npz',q=q,D=D,B=B0,F=F0,phi=d['phi'],tau=d['tau'],delta=d['delta'],
            S=Sraw,noise=N,truth=TC,true_components=TS,order=order,G=G,C=Ctypes,N=Ncells,zeta=d['zeta'])
        A=d['tau']*np.sum(d['phi']*q,axis=0);low=(Ncells-Ctypes*G)/2;high=low+(cfg['a_phi']+Ctypes/2)*G
        receipt=dict(chain=chain,sweep=int(d['sweep']),epoch=int(d['epoch']),retained=True,raw_order=list(range(K)),
            true_to_raw=order,loading_dimension=Ctypes*G,paint_dimension=Ncells,A_loading=A,D=D,D_over_N=D/Ncells,
            scale_log_derivative=(Ctypes*G-Ncells)+D-A,mean_scale_lower=D/(2*(high-1)),mean_scale_upper=D/(2*(low-1)),
            fitted_kernel_reproduction=kernel_checks,source_sha256=metadata[i]['sha256'],
            current_recovery=recovery(C,TC),oracle=oracle(Sraw,N,TC),
            note='Raw sampler identities define the prior. order[true factor] gives its raw column. Truth is used only in score/oracle/alignment.')
        dump(root/f'endpoint-{chain}.json',receipt);checks.append(receipt)
    assert len(checks)==4
    result={}
    for key,v in groups.items():
        np.savez_compressed(root/f'archive-{key}.npz',weighted_C=v['weighted_C'],original_C=v['original_C'],truth=TC,weights=v['weights'])
        result[key]={k:x for k,x in v.items() if k not in ('weights','weighted_C','original_C')}
        result[key].update(original_recovery=recovery(v['original_C'],TC),weighted_recovery=recovery(v['weighted_C'],TC))
    old=json.loads((audit/'report/results.json').read_text())['results']['orbits']['substitutions']['original']
    assert abs(result['pooled']['original_recovery']['relative_frobenius']-old['relative_frobenius'])<1e-11
    np.savez_compressed(root/'archive-weights.npz',chain=chainids,sweep=[v['sweep'] for v in metadata],tau=tau,
        log_weight=lw,norm_summaries=np.array(normrows))
    dump(root/'archive.json',dict(prior=cfg,groups=result,weight_identity_error=wcheck,
        physical_summary_order='Truth-aligned B norm by type/factor; factor contribution Frobenius norms. Weights themselves use RAW identities.',
        interpretation='Exploratory reweighting of unconverged chains. Importance-weight ESS is not time-series ESS. No new posterior intervals or coverage.',
        source_draws=metadata,seconds=time.perf_counter()-start))
    print('SHRINKAGE_INPUTS_COMPLETE',len(paths),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--prepare',action='store_true')
    args=p.parse_args();spec=json.loads(args.spec.read_text())
    if args.prepare:prepare(spec)


if __name__=='__main__':main()
