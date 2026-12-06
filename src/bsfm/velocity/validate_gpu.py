"""Bounded, reproducible device checks for the experimental velocity engine.

No sampler defaults or statistical targets are changed. Accuracy checks compare
the supplied torus engine with its dense reference at the same state and Gibbs
context. They are not covariance-recovery experiments.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import jax
import numpy as np

from .feature import VelocityFeatureTarget, VelocityFeatureRunner
from .geometry import ThinPlateBasis, VelocityGeometry, SCALE
from .target import VelocityFactorTarget, WIDTHS


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(obj, indent=2, default=lambda x: x.tolist()
                              if isinstance(x, np.ndarray) else x.item()) + '\n')
    temp.replace(path)


def versions():
    import importlib.metadata as md
    names = ('jax', 'jaxlib', 'numpy', 'scipy', 'pymc', 'pytensor', 'arviz')
    return dict(python=platform.python_version(), packages={n: md.version(n) for n in names},
                devices=[dict(platform=d.platform, kind=d.device_kind, id=d.id)
                         for p in ('cpu', 'gpu') for d in jax.devices(p)],
                x64=bool(jax.config.jax_enable_x64))


def discrepancy(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return dict(max_abs=float(np.max(abs(a-b))),
                relative_l2=float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30)))


def parity(out):
    fixture = Path(__file__).resolve().parents[3] / 'tests/fixtures/velocity_basis'
    s = np.loadtxt(fixture / 'cells.csv', delimiter=',', skiprows=1)
    targets = {}
    for p in ('cpu', 'gpu'):
        with jax.default_device(jax.devices(p)[0]):
            b = ThinPlateBasis(fixture / 'k16_m3')
            g = VelocityGeometry(s, b, flow='grid', steps=4, grid_spacing=1/30, grid_margin=1.5)
            t = VelocityFeatureTarget(g, 40, 2, platform=p)
            t.use_features(151)
            targets[p] = t
    rng = np.random.default_rng(903)
    u = rng.uniform(.5, 3., len(s)); ct = rng.standard_normal(len(s))
    n = float(np.log(.3))
    for t in targets.values():
        t.set_context(u, ct, 1., n)
    rows = []
    for j, ell in enumerate((.25, .12, .08)):
        aff = np.array([np.log(1/(SCALE*ell)), .05, np.log(1/(SCALE*ell))])
        q = np.r_[np.log(.6), .8, np.arctanh(aff/WIDTHS),
                  .25*rng.standard_normal(2*b.q)]
        outputs = {}
        for p, t in targets.items():
            v, grad = t.value_gradient(q)
            paint = t.draw_paint(np.random.default_rng(5), q, n)
            kernel = t.kernel_subset(q, np.arange(0, len(s), 11))[1]
            phi = t.feature_geometry(q)[1]
            assert phi.device.platform == p, (p, phi.device)
            outputs[p] = dict(value=v, gradient=grad, paint=paint, kernel=kernel)
        diffs = {k: discrepancy(outputs['gpu'][k], outputs['cpu'][k]) for k in outputs['cpu']}
        checks = dict(value=np.allclose(outputs['gpu']['value'], outputs['cpu']['value'], rtol=1e-9, atol=1e-10),
                      gradient=np.allclose(outputs['gpu']['gradient'], outputs['cpu']['gradient'], rtol=1e-9, atol=1e-9),
                      paint=diffs['paint']['max_abs'] <= 1e-8,
                      kernel=diffs['kernel']['max_abs'] <= 1e-10)
        rows.append(dict(state=j, ell=ell, differences=diffs,
                         checks={k:bool(v) for k,v in checks.items()}, passed=bool(all(checks.values()))))
    result = dict(stage='cpu_gpu_parity', environment=versions(), states=rows,
                  passed=all(x['passed'] for x in rows))
    write(out, result)
    if not result['passed']:
        raise AssertionError('CPU/GPU parity failed; see saved report')
    return result


def accuracy(root, basis, rule, recipe_path, out):
    recipe = json.loads(Path(recipe_path).read_text())
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    # Private validation initialization: no existing run or checkpoint is touched.
    r = VelocityFeatureRunner(Path(root), out/'initial-context', Path(rule), 171, recipe)
    r.context(0)
    t0 = r.targets[0]
    q0 = r.state['q'][0].copy(); n = float(r.state['logn'][0])
    q1 = q0.copy(); q1[5:] = .25*np.random.default_rng(904).standard_normal(len(q1)-5)
    q2 = q1.copy(); q2[2] += .3; q2[4] += .3
    states = [q0, q1, q2]
    np.savez(out/'evaluated-states.npz', q=states, logn=n, u=t0.u, ct=t0.ct, penalty=t0.penalty)
    dense = VelocityFactorTarget(r.vgeometry, r.g, r.c, rho_prior=r.rho_prior, engine='dense',
                                 quad_sd=r.velocity['quad_sd'])
    dense.set_context(t0.u, t0.ct, t0.penalty, n)
    references = []
    for i,q in enumerate(states):
        begin=time.perf_counter(); value, grad=dense.value_gradient(q)
        assert np.isfinite(value) and np.isfinite(grad).all()
        references.append((value,grad,time.perf_counter()-begin))
    rows=[]
    for count in (800,1200,1600):
        with jax.default_device(jax.devices('gpu')[0]):
            t=VelocityFeatureTarget(r.vgeometry,r.g,r.c,rho_prior=r.rho_prior,
                                    quad_sd=r.velocity['quad_sd'],platform='gpu')
            t.use_features(count); t.set_context(t0.u,t0.ct,t0.penalty,n)
        for i,q in enumerate(states):
            begin=time.perf_counter(); t.value_gradient(q); cold=time.perf_counter()-begin
            times=[]
            for _ in range(3):
                begin=time.perf_counter(); v,g=t.value_gradient(q); times.append(time.perf_counter()-begin)
            refv,refg,refsec=references[i]
            cert=t.torus_certificates(q)
            rows.append(dict(state=i,requested_features=count,certificate=cert,
                             signed_log_density_error=v-refv,gradient_error=discrepancy(g,refg),
                             dense_seconds=refsec,compile_or_first_seconds=cold,
                             gradient_seconds=times,median_gradient_seconds=float(np.median(times)),
                             accuracy_pass=bool(cert['captured_variance']>=.999 and abs(v-refv)<.1)))
            write(out/'accuracy.json',dict(cells=r.n,states='initial; deterministic nonlinear probe; finer affine probe',
                                          note='Probe states are not posterior draws. Prior cancels between engines.',rows=rows))
    r.log.close()
    return rows


def cost(root, rule, recipe_path, out, count):
    """Initial-state cost probe. Production costs must also come from smoke events."""
    recipe = json.loads(Path(recipe_path).read_text())
    recipe['velocity']['features'] = int(count)
    recipe['audit_stages'] = False
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    r=VelocityFeatureRunner(Path(root),out/'run',Path(rule),171,recipe)
    r.state['stage']='validation_cost'
    # Initial-state, unadapted transitions are labelled: they cannot establish
    # the cost or efficiency of an adapted production transition.
    for j in range(r.k):
        r.context(j); r.ensure_kernel(j,0)
    r.context(0)
    q=r.state['q'][0].copy(); t=r.targets[0]
    begin=time.perf_counter(); t.value_gradient(q); cold=time.perf_counter()-begin
    times=[]
    for _ in range(3):
        begin=time.perf_counter(); t.value_gradient(q); times.append(time.perf_counter()-begin)
    begin=time.perf_counter(); r.sweep(); first=time.perf_counter()-begin
    begin=time.perf_counter(); r.sweep(); warm=time.perf_counter()-begin
    r.log.close()
    events=[json.loads(s) for s in (out/'run/events.jsonl').read_text().splitlines()]
    result=dict(features_requested=count,features_actual=2*len(t.idx)+1,cells=r.n,factors=r.k,
                phase='initial state, unadapted kernel; cost only, not production efficiency',
                first_gradient_seconds=cold,gradient_seconds=times,
                first_sweep_seconds=first,second_sweep_seconds=warm,
                transitions=[x for x in events if x['event']=='transition'],
                joint_eta_solves=[x for x in events if x['event']=='joint_eta_solve'],
                device_memory_stats=r.device.memory_stats())
    write(out/'cost.json',result)
    return result


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('stage',choices=('parity','accuracy','cost'))
    a.add_argument('--out',required=True,type=Path)
    for name in ('root','basis','rule','recipe'): a.add_argument('--'+name,type=Path)
    a.add_argument('--features',type=int,default=1200)
    args=a.parse_args()
    if args.stage=='parity': result=parity(args.out)
    elif args.stage=='accuracy': result=accuracy(args.root,args.basis,args.rule,args.recipe,args.out)
    else: result=cost(args.root,args.rule,args.recipe,args.out,args.features)
    print(json.dumps(result,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()),flush=True)


if __name__=='__main__': main()
