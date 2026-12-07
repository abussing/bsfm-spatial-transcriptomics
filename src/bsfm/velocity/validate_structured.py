"""Matched validation and timing of two exact algebras for one torus model.

Fixed probe states and a supplied basis are used; this command performs no fits.
Additional cell counts sample the same bounding box with a deterministic seed
and resample the conditioning vectors. They measure computational scaling, not
statistical recovery. All timing calls materialize both value and gradient.
"""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import time

import jax
import numpy as np

from .feature import VelocityFeatureTarget
from .geometry import ThinPlateBasis, VelocityGeometry
from .validate_gpu import write, discrepancy
from .rho_prior import from_recipe


def output(target, q, nugget):
    value, grad = target.value_gradient(q, nugget=nugget)
    return np.r_[value, grad, target.last_nugget_gradient]


def compare(left, right, tolerance=1e-10):
    return dict(discrepancy(left, right),
                allclose=bool(np.allclose(left, right, rtol=tolerance, atol=tolerance)),
                absolute_1e10=bool(np.max(np.abs(left-right)) <= tolerance))


def finite_differences(target, q, nugget, seed):
    rng = np.random.default_rng(seed)
    _, g = target.value_gradient(q, nugget=nugget)
    gradient = np.r_[g, target.last_nugget_gradient]
    position = np.r_[q, nugget]
    directions = []
    for i in (0, 1, 2, len(position)-1):
        v = np.zeros_like(position); v[i] = 1.; directions.append(v)
    v = rng.normal(size=len(position)); v /= np.linalg.norm(v); directions.append(v)
    rows = []
    for j, v in enumerate(directions):
        exact = float(gradient @ v)
        estimates = []
        for h in (1e-4, 1e-5, 1e-6):
            plus, minus = position+h*v, position-h*v
            a = target.value_gradient(plus[:-1], nugget=plus[-1], gradient=False)
            b = target.value_gradient(minus[:-1], nugget=minus[-1], gradient=False)
            estimates.append(float((a-b)/(2*h)))
        error = min(abs(x-exact) for x in estimates)
        rows.append(dict(direction=j, analytic=exact, finite_differences=estimates,
                         best_absolute_error=error, passed=error <= 1e-5*(1+abs(exact))))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('locations', 'basis', 'states', 'recipe', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--cells', type=int, nargs='+', default=[2372, 15000])
    p.add_argument('--features', type=int, nargs='+', default=[800, 1200, 1600])
    p.add_argument('--repeats', type=int, default=7)
    p.add_argument('--genes', type=int, required=True)
    p.add_argument('--types', type=int, required=True)
    p.add_argument('--platform', choices=('cpu', 'gpu'), default='gpu')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    with np.load(a.locations) as z: original = z['slocs'].copy()
    with np.load(a.states) as z: saved = {k:z[k].copy() for k in z.files}
    recipe = json.loads(a.recipe.read_text()); v = recipe['velocity']
    qstates = np.atleast_2d(saved['q']); nugget = float(saved['logn'])
    device = jax.devices(a.platform)[0]
    import importlib.metadata as md
    result = dict(environment=dict(device=str(device), kind=device.device_kind,
                      packages={n:md.version(n) for n in ('jax','jaxlib','numpy','scipy','pymc')},
                      x64=bool(jax.config.jax_enable_x64), XLA_FLAGS=os.getenv('XLA_FLAGS')),
                  inputs={str(f):hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in (a.locations,a.states,a.recipe)},
                  basis_files={f.name:hashlib.sha256(f.read_bytes()).hexdigest()
                               for f in sorted(a.basis.iterdir()) if f.is_file()},
                  scope='Algebra parity and cost only; no fitting or covariance recovery',
                  timing='Complete host-facing value+gradient+nugget gradient, synchronised; alternating order; compilation excluded',
                  tolerance=dict(rtol=1e-10,atol=1e-10), rows=[], passed=False)
    write(a.out/'results.json',result)
    failures = []
    for n in a.cells:
        rng = np.random.default_rng(2026120600+n)
        if n == len(original):
            cells = original.copy(); u = saved['u']; ct = saved['ct']
            kind = 'actual pilot locations and saved conditional'
        else:
            cells = rng.uniform(original.min(0),original.max(0),(n,2))
            # Preserve the domain bounds exactly for a common interpolation grid.
            cells[:2] = np.array([original.min(0),original.max(0)])
            take = rng.integers(0,len(original),n)
            u,ct = saved['u'][take],saved['ct'][take]
            kind = 'synthetic locations in same bounding box; resampled conditioning only'
        np.savez_compressed(a.out/f'inputs-{n}.npz',slocs=cells,u=u,ct=ct,q=qstates,logn=nugget)
        with jax.default_device(device):
            basis = ThinPlateBasis(a.basis)
            geometry = VelocityGeometry(cells,basis,flow=v['flow'],steps=v['steps'],
                grid_spacing=v['grid_spacing'],grid_margin=v['grid_margin'])
        for count in a.features:
            targets={};cold={}
            for algebra in ('features','structured'):
                with jax.default_device(device):
                    target = VelocityFeatureTarget(geometry,a.genes,a.types,platform=a.platform,
                        rho_prior=from_recipe(v['rho_prior']),quad_sd=v['quad_sd'],torus_algebra=algebra)
                    target.use_features(count)
                    target.set_context(u,ct,float(saved['penalty']),nugget)
                began=time.perf_counter(); output(target,qstates[0],nugget)
                cold[algebra]=time.perf_counter()-began;targets[algebra]=target
            assert np.array_equal(targets['features'].idx,targets['structured'].idx)
            rows=[]
            for state,q in enumerate(qstates):
                values={name:output(t,q,nugget) for name,t in targets.items()}
                parity=compare(values['structured'],values['features'])
                parts={name:compare(values['structured'][part],values['features'][part])
                       for name,part in [('value',slice(0,1)),('q_gradient',slice(1,-1)),('nugget_gradient',slice(-1,None))]}
                times={name:[] for name in targets}
                for repeat in range(a.repeats):
                    order=list(targets) if repeat%2==0 else list(reversed(targets))
                    for name in order:
                        began=time.perf_counter(); value=output(targets[name],q,nugget)
                        times[name].append(time.perf_counter()-began)
                        assert np.isfinite(value).all()
                row=dict(cells=n,location_kind=kind,requested_features=count,
                         actual_features=2*len(targets['features'].idx)+1,state=state,
                         parity=parity,parts=parts,seconds=times,
                         median_seconds={k:float(np.median(t)) for k,t in times.items()},
                         first_compile_and_call_seconds=cold)
                row['speedup']=row['median_seconds']['features']/row['median_seconds']['structured']
                if not parity['allclose']:failures.append((n,count,state,'algebra parity'))
                # This certificate also records if the approximate GP itself is adequate.
                # Its result is separate from equality of the two algebra implementations.
                with jax.default_device(device):
                    row['torus_certificate']=targets['structured'].torus_certificates(q)
                    wz,A=targets['structured']._torus_warped(q)
                    row['warped_extent']=np.ptp(np.asarray(wz) @ np.asarray(A).T,axis=0)
                if n==len(original) and count==1200 and state==1:
                    row['finite_difference_checks']=finite_differences(targets['structured'],q,nugget,921)
                    if not all(x['passed'] for x in row['finite_difference_checks']):
                        failures.append((n,count,state,'finite difference'))
                rows.append(row);result['rows'].append(row)
                write(a.out/'results.json',result)
                print(json.dumps({k:row[k] for k in ('cells','actual_features','state','parity','median_seconds','speedup')}),flush=True)
            # Save both gradients; numerical comparisons are independently reviewable.
            np.savez_compressed(a.out/f'values-{n}-{count}.npz',
                features=np.array([output(targets['features'],q,nugget) for q in qstates]),
                structured=np.array([output(targets['structured'],q,nugget) for q in qstates]))
            del targets,target
            jax.clear_caches();gc.collect()
        del geometry,basis
        jax.clear_caches();gc.collect()
    result['failures']=failures;result['passed']=not failures
    result['device_memory_stats']=device.memory_stats()
    write(a.out/'results.json',result)
    if failures:raise AssertionError(str(failures))


if __name__=='__main__': main()
