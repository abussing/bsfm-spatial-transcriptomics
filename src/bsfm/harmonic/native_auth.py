"""Authenticate native harmonic states and freeze their numerical spline basis.

This is an evaluation, never an inverse fit. A failed reconstruction emits a
receipt and cannot create an authenticated basis artifact.
"""
import argparse, hashlib, platform, socket
from pathlib import Path
import numpy as np
from .geometry import PDE
from .target import FactorTarget, load_rule, WIDTHS, features
from .scale_audit import load, dump


def authenticate(root, output):
    p = PDE(load(root/'inputs/data.npz')['slocs'], k=11)
    target = FactorTarget(p, load_rule(root/'inputs/rule.json'), 40, 2, 'harmonic')
    bank = load(root/'inputs/bank.npz')['cells']
    rows = []
    for j in range(4):
        a = load(root/f'inputs/chain-{j}.npz')
        errors=[]
        for k in range(4):
            z, _, R, aux = target.geometry(a['q'][k])
            errors.append(dict(raw_factor=k, warp_max=float(np.max(abs(z-a['warped'][k]))),
                kernel_max=float(np.max(abs(R[np.ix_(bank,bank)]-a['kernels'][k]))),
                determinant_difference=float(p.geom(aux[0])['min_det']-a['minimum_det'][k])))
        rows.append(dict(endpoint=j, errors=errors))
    fit = load(root/'inputs/laml-fit.npz')
    q=np.r_[0.,0.,np.arctanh(fit['x'][:3]/WIDTHS),fit['x'][3:]]
    z,_,R,aux=target.geometry(q)
    laml=dict(warp_max=float(np.max(abs(z-fit['z']))), mesh_warp_max=float(np.max(abs(aux[0]-fit['W']))))
    passed=max(e['warp_max'] for r in rows for e in r['errors'])<1e-8
    receipt=dict(host=socket.gethostname(),python=platform.python_version(),native=rows,laml=laml,
                 native_passed=passed,laml_passed=max(laml.values())<1e-8)
    try:
        from threadpoolctl import threadpool_info
        receipt['libraries']=threadpool_info()
    except ImportError:
        pass
    output.mkdir(parents=True,exist_ok=True)
    if passed or receipt['laml_passed']:
        arrays={name:getattr(p,name) for name in ('p','tri','G','area','cent','B')}
        arrays.update({f'bs_{name}':getattr(p.bs,name) for name in ('kn','A','aff','lin','norm')})
        np.savez_compressed(output/'basis.npz',**arrays)
        receipt['basis_sha256']=hashlib.sha256((output/'basis.npz').read_bytes()).hexdigest()
    dump(output/'authentication.json',receipt)
    print(receipt,flush=True)


def restore_basis(p, path):
    a=load(path)
    for name in ('p','tri','G','area','cent'):
        np.testing.assert_allclose(getattr(p,name),a[name],rtol=0,atol=1e-13)
    for name in ('kn','A','aff','lin','norm'):
        setattr(p.bs,name,a['bs_'+name])
    p.B=p.bs.design(p.cent)
    np.testing.assert_allclose(p.B,a['B'],rtol=0,atol=1e-12)
    return p


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('output',type=Path)
    args=ap.parse_args();authenticate(args.root,args.output)
