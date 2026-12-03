"""Recipe-driven harmonic simulations; truth is never a fitting input."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from .frozen_geometry import authenticated_pde
from .prepare import json_write
from .target import SCALE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(root, index):
    spec=json.loads((root/'design.json').read_text())
    for name,h in spec['source_hashes'].items():
        if sha(root/name)!=h:raise ValueError('Source drift: '+name)
    if sha(root/spec['basis'])!=spec['basis_sha256']:raise ValueError('Basis drift')
    case=spec['scenarios'][index];folder=root/'cases'/case['name'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'prepared.json').exists():
        rec=json.loads((folder/'prepared.json').read_text())
        if rec['design_sha256']!=sha(root/'design.json'):raise ValueError('Design drift')
        for name,h in rec['hashes'].items():
            if sha(folder/name)!=h:raise ValueError('Prepared input drift')
        return
    nside=spec['nside'];axis=np.linspace(-.475,.475,nside);x,y=np.meshgrid(axis,axis)
    s=np.c_[x.ravel(),y.ravel()];ids=(np.indices((nside,nside)).sum(axis=0)%2).ravel()
    order=np.argsort(ids,kind='stable');ids,s=ids[order],s[order]
    p=authenticated_pde(s,root/spec['basis']);K=spec['factors'];G=spec['genes'];C=2;n=len(s)
    alpha=np.asarray(spec['alpha']);zeta=np.asarray(spec['zeta'])
    beta=np.random.default_rng(case['warp_seed']).normal(size=(K,2*p.q))*case['coefficient_sd']
    ranges=case['range']*np.asarray(spec['range_multipliers'])
    rng=np.random.default_rng(spec['loading_seed']);loading=np.zeros((C,G,K))
    markers=spec['markers_per_factor']
    for k in range(K):
        for t in range(C):loading[t,markers*k:markers*(k+1),k]=rng.uniform(1.,1.5,markers)*(1+.12*(-1)**(k+t))
    loading[:,markers*K:,:]=rng.normal(0,.5,(C,G-markers*K,K))
    noise=np.full(G,spec['noise_sd']**2)
    white=np.random.default_rng(case['paint_seed']);smooth=[];eta=[];physical=[];warped=[];kernels=[];geometries=[]
    affine=[]
    for k in range(K):
        W=p.map(beta[k]);geom=p.geom(W)
        if geom['flips']:raise ValueError('Predetermined generating warp folds; no redraw or selection')
        # Same affine family, spline basis, cap and external boundary as fitting.
        a=np.log(1/(SCALE*ranges[k]));v=np.array([a,spec['shears'][k],a+spec['anisotropy'][k]])
        A=np.array([[np.exp(v[0]),0.],[v[1],np.exp(v[2])]])
        w=p.P@W;z=w@A.T*SCALE;R=np.exp(-.5*cdist(z,z,'sqeuclidean'))
        f=np.linalg.cholesky(R+1e-12*np.eye(n))@white.standard_normal(n)
        paint=alpha[k]*np.sqrt(zeta[k])*f
        smooth.append(paint);eta.append(paint+alpha[k]*np.sqrt(1-zeta[k])*white.standard_normal(n))
        physical.append(w);warped.append(z);kernels.append(R);geometries.append(geom);affine.append(v)
    eta=np.asarray(eta);Y=np.empty((G,n))
    for t in range(C):
        ii=np.flatnonzero(ids==t);Y[:,ii]=loading[t]@eta[:,ii]+np.sqrt(noise)[:,None]*white.standard_normal((G,len(ii)))
    # A fixed, coordinate-only random holdout shared by every arm. Its responses
    # live exclusively in evaluation and never enter GPINIT or sampling.
    selector=np.random.default_rng(spec['holdout_seed'])
    held=np.sort(np.concatenate([selector.choice(np.flatnonzero(ids==t),spec['holdout_per_type'],replace=False) for t in range(C)]))
    keep=np.setdiff1d(np.arange(n),held)
    data=dict(Y=Y[:,keep],slocs=s[keep],cell_id=ids[keep],cell_names=np.array([f'cell-{i}' for i in order[keep]]),
              source_row_indices=order[keep],gene_names=np.array([f'gene-{i}' for i in range(G)]),
              cell_type_names=np.array(['type-A','type-B']))
    np.savez_compressed(folder/'data.npz',**data)
    fitids=ids[keep]
    cells=np.concatenate([np.flatnonzero(fitids==t)[np.linspace(0,(fitids==t).sum()-1,spec['bank_cells_per_type'],dtype=int)] for t in range(C)])
    np.savez(folder/'bank.npz',cells=cells,genes=np.asarray(spec['bank_genes']))
    evaluation=folder/'evaluation';evaluation.mkdir(exist_ok=True)
    np.savez_compressed(evaluation/'truth.npz',alpha=alpha,zeta=zeta,loading=loading,eta=eta[:,keep],smooth=np.asarray(smooth)[:,keep],
        physical=np.asarray(physical)[:,keep],warped=np.asarray(warped)[:,keep],kernels=np.asarray(kernels)[:,keep][:,:,keep],beta=beta,affine=affine,sigma2=noise,ranges=ranges)
    np.savez_compressed(evaluation/'prediction.npz',slocs=s[held],cell_id=ids[held],Y=Y[:,held],
        signal=Y[:,held]*0+np.column_stack([loading[ids[j]]@eta[:,j] for j in held]),
        smooth_signal=np.column_stack([loading[ids[j]]@np.asarray(smooth)[:,j] for j in held]),
        source_row_indices=order[held])
    import shutil
    for name in ('data.npz','bank.npz'):shutil.copyfile(folder/name,evaluation/name)
    json_write(evaluation/'simulation.json',dict(scenario=case,geometry=geometries,ordinary_paints=True,
        generation='Exact SE on the fixed authenticated harmonic mesh; Cholesky diagonal 1e-12',
        initialization='Data-only canonical GP smoothing/SVD, common across feature budgets',truth_used_for_fitting=False))
    from ..initialization import gp_svd
    cfg=json.loads(gp_svd.CONFIG.read_text());cfg['threads']=1
    arrays,report=gp_svd.fit(data,factors=K,nfit=spec['gpinit_nfit'],seed=case['init_seed'],config=cfg)
    np.savez_compressed(folder/'gpinit.npz',**arrays);json_write(folder/'gpinit-report.json',report)
    hashes={name:sha(folder/name) for name in ('data.npz','bank.npz','gpinit.npz','evaluation/data.npz','evaluation/bank.npz','evaluation/truth.npz','evaluation/prediction.npz','evaluation/simulation.json')}
    json_write(folder/'prepared.tmp.json',dict(design_sha256=sha(root/'design.json'),scenario=case['name'],hashes=hashes))
    os.replace(folder/'prepared.tmp.json',folder/'prepared.json')
    print('PREPARED',case['name'],n,K,flush=True)


def seal(root):
    design=json.loads((root/'design.json').read_text());spec=json.loads((root/'run-template.json').read_text())
    for i,case in enumerate(design['scenarios']):
        p=root/'cases'/case['name'];rec=json.loads((p/'prepared.json').read_text())
        if rec['design_sha256']!=sha(root/'design.json'):raise ValueError('Preparation identity mismatch')
        for name,h in rec['hashes'].items():
            if sha(p/name)!=h:raise ValueError('Input corruption')
            if not name.startswith('evaluation/'):
                spec['input_hashes'][str((p/name).relative_to(root))]=h
    # No truth path or truth hash is read by any sampling job.
    if (root/'run-spec.json').exists():
        if json.loads((root/'run-spec.json').read_text())!=spec:raise ValueError('Frozen run changed')
    else:json_write(root/'run-spec.json',spec)
    json_write(root/'seal-receipt.json',dict(run_spec_sha256=sha(root/'run-spec.json'),tasks=len(spec['tasks']),
                                          truth_in_fit_manifest=False))
    print('SEALED',len(spec['tasks']),sha(root/'run-spec.json'),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('task')
    a=ap.parse_args();seal(a.root) if a.task=='seal' else prepare(a.root,int(a.task))
