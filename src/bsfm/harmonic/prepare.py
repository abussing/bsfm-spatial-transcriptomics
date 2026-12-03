"""Frozen synthetic design, then canonical data-only GP-smooth/SVD initialization.

Truth and fitting inputs are separate files. The fitting CLI only reads data.npz
and gpinit.npz; it cannot select starts or tune precision from truth.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from .geometry import PDE
from .target import SCALE, WIDTHS, load_rule, features


def json_write(path, data):
    def default(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(data, indent=2, default=default)+'\n')


def prepare(root, rule_path, *, nside=20, seed=2026112901):
    root.mkdir(parents=True, exist_ok=True)
    if (root/'data.npz').exists(): raise FileExistsError('Never overwrite a simulation')
    rng = np.random.default_rng(seed)
    axis = np.linspace(-.475, .475, nside)
    x, y = np.meshgrid(axis, axis)
    s = np.c_[x.ravel(), y.ravel()]
    # Both types cover the entire tissue; coordinates and response stay aligned.
    ids = (np.indices((nside, nside)).sum(axis=0)%2).ravel()
    order = np.argsort(ids, kind='stable'); ids, s = ids[order], s[order]
    p = PDE(s, k=11)
    pf = PDE(s, N=40, k=11, bs=p.bs)
    k, g, c, n = 4, 40, 2, len(s)
    alpha = np.array([1.2, 1., .85, .7])
    zeta = np.array([.95, .90, .85, .80])
    ranges = np.array([.10, .12, .14, .16])
    beta = rng.normal(size=(k, 2*p.q))*np.array([1.3, 1.6, 1.4, 1.7])[:, None]
    affine = np.c_[np.log(1/(SCALE*ranges)), [.10, -.12, .14, -.08],
                   np.log(1/(SCALE*ranges))+[.08, -.08, .10, -.10]]
    physical, warped, kernels, eta, smooth, geometry = [], [], [], [], [], []
    omega, weights = load_rule(rule_path)
    approximation_error = []
    for j in range(k):
        W = pf.map(beta[j]); geom = pf.geom(W)
        if geom['flips']: raise RuntimeError('Generating warp folds; report, do not search for a lucky paint')
        a, shear, d = affine[j]; A = np.array([[np.exp(a), 0], [shear, np.exp(d)]])
        z = (pf.P@W)@A.T*SCALE
        R = np.exp(-.5*cdist(z,z,'sqeuclidean'))
        # Ordinary Gaussian paint: no extrema conditioning or outcome selection.
        f = np.linalg.cholesky(R+1e-12*np.eye(n))@rng.standard_normal(n)
        paint = alpha[j]*np.sqrt(zeta[j])*f
        e = paint+alpha[j]*np.sqrt(1-zeta[j])*rng.standard_normal(n)
        phi = features(z, omega, weights)
        approximation_error.append(np.linalg.norm(phi@phi.T-R)/np.linalg.norm(R))
        physical.append(pf.P@W); warped.append(z); kernels.append(R)
        smooth.append(paint); eta.append(e); geometry.append(geom)
    eta = np.asarray(eta)
    loading = np.zeros((c,g,k))
    # Eight marker genes per factor plus eight genuinely mixed genes. The
    # sampler is not told marker assignments, zero positions, or factor labels.
    for j in range(k):
        for t in range(c):
            loading[t, 8*j:8*(j+1), j] = rng.uniform(1.0, 1.5, 8)*(1+.12*(-1)**(j+t))
    loading[:,32:,:] = rng.normal(0,.5,(c,8,k))
    noise = np.full(g, .12**2)
    Y = np.empty((g,n))
    for t in range(c):
        ix = np.flatnonzero(ids==t)
        Y[:,ix] = loading[t]@eta[:,ix]+np.sqrt(noise)[:,None]*rng.standard_normal((g,len(ix)))
    # Zero model mean is known in this simulation. Do not project random factor
    # means out of Y; canonical GPINIT may center its private smoothing copy.
    data = dict(Y=Y,slocs=s,cell_id=ids,cell_names=np.array([f'cell-{i}' for i in order]),
                source_row_indices=order,gene_names=np.array([f'gene-{i}' for i in range(g)]),
                cell_type_names=np.array(['type-A','type-B']))
    np.savez_compressed(root/'data.npz', **data)
    np.savez_compressed(root/'truth.npz', alpha=alpha,zeta=zeta,loading=loading,eta=eta,
                        smooth=smooth,warped=warped,physical=physical,kernels=kernels,
                        beta=beta,affine=affine,sigma2=noise,ranges=ranges)
    # A fixed index bank chosen without looking at values: cell type -> cell -> gene.
    cells = np.concatenate([np.flatnonzero(ids==t)[np.linspace(0,(ids==t).sum()-1,20,dtype=int)] for t in range(c)])
    genes = np.array([0,8,16,24,32,36])
    np.savez(root/'bank.npz',cells=cells,genes=genes)
    rec = dict(seed=seed,cells=n,genes=g,factors=k,types=c,fit_mesh_nodes=len(p.p),
        generating_mesh_nodes=len(pf.p),spline_coefficients=2*p.q,cap=2.,radius=1.5,
        truth_use='generation/evaluation only',ordinary_paints=True,geometry=geometry,
        tqff_truth_relative_error=approximation_error,
        signal_to_noise_by_gene=np.var(Y,axis=1)/noise,
        loading_column_cosines=np.corrcoef(loading.reshape(c*g,k).T),
        paint_correlations=np.corrcoef(eta),
        note='Designed informative pilot, not a general identifiability proof or repeated-data coverage study.')
    json_write(root/'simulation.json',rec)
    print('SIMULATION', json.dumps({k:rec[k] for k in ('cells','genes','factors','tqff_truth_relative_error')}),flush=True)
    from ..initialization import gp_svd
    cfg=json.loads(gp_svd.CONFIG.read_text());cfg['threads']=1
    arrays, report = gp_svd.fit(data, factors=k,nfit=min(200,n//2),seed=seed+1,config=cfg)
    np.savez_compressed(root/'gpinit.npz',**arrays)
    json_write(root/'gpinit-report.json',report)
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('*.npz')}
    json_write(root/'prepared.json',dict(status='complete',hashes=hashes))
    print('GPINIT_COMPLETE',report['elapsed_seconds'],flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--rule',type=Path,required=True)
    args=a.parse_args();prepare(args.root,args.rule)
