"""Read-only component timing of a trusted harmonic factor checkpoint."""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path
import numpy as np
from .geometry import PDE
from . import target as module
from ..sampler.conjugate import compute_Yhat
from ..sampler.factor_statistics import sufficient_statistics
from ..sampler.shrinkage import compute_qgk


def profile(root, checkpoint, rule, out, repeats=10):
    raw = checkpoint.read_bytes()
    saved = pickle.loads(raw)  # Only a trusted checkpoint from our own run.
    state = saved['state']
    data = dict(np.load(root/'data.npz', allow_pickle=False))
    y, ids = data['Y'], data['cell_id']
    loading = state['loading']
    c, g, k = loading.shape
    slices = [slice(np.flatnonzero(ids == i)[0], np.flatnonzero(ids == i)[-1]+1) for i in range(c)]
    pde = PDE(data['slocs'], k=11)
    target = module.FactorTarget(pde, module.load_rule(rule), g, c, 'harmonic')
    clocks = {}

    def wrap(obj, name, label):
        fn = getattr(obj, name)
        def timed(*args, **kwargs):
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            clocks[label] = clocks.get(label, 0.) + time.perf_counter()-start
            return result
        setattr(obj, name, timed)

    for name in ('tensors', 'solveH', 'pullback'):
        wrap(pde, name, name)
    for name in ('features', 'cho_factor', 'cho_solve'):
        wrap(module, name, name)
    records = []
    yhat = compute_Yhat(loading, state['eta'], slices)
    qgk = compute_qgk(loading, np.full(k, .2), c)
    for j in range(k):
        u, ct = sufficient_statistics(y, yhat, loading, state['eta'], state['sigma2'], j, ids)
        penalty = state['tau'][j]*np.sum(state['phi'][:, j]*qgk[:, j])
        target.set_context(u, ct, penalty, state['logn'][j])
        q = state['q'][j]
        reference = target.value_gradient(q)
        clocks.clear()
        start = time.perf_counter()
        for _ in range(repeats):
            target.geometry_key = None  # Real NUTS changes geometry each evaluation.
            actual = target.value_gradient(q)
        elapsed = time.perf_counter()-start
        np.testing.assert_array_equal(actual[0], reference[0])
        np.testing.assert_array_equal(actual[1], reference[1])
        parts = {name: seconds/repeats for name, seconds in clocks.items()}
        parts['other_dense_algebra_and_overhead'] = (elapsed-sum(clocks.values()))/repeats
        records.append(dict(factor=j+1, total_seconds=elapsed/repeats, components_seconds=parts))
    result = dict(checkpoint_sha256=hashlib.sha256(raw).hexdigest(),
                  checkpoint_stage=state['stage'], sweeps=state['sweeps'],
                  repeats=repeats, scope='Fixed saved states; cache invalidated; CPU only; not a GPU speedup benchmark',
                  factors=records)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ('root', 'checkpoint', 'rule', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    profile(**vars(args))
