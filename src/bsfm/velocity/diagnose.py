"""Sampler geometry and mixing diagnostics for a velocity run (experimental; read-only).

Why NUTS needs long trajectories is a question about the posterior's shape, which can be
measured directly instead of inferred from long chains:

  width_report   Hessian of a factor's conditional at its current state (finite differences of
                 the exact gradient). Reports the ratio of widest to narrowest local posterior
                 width with an identity metric and under the metric NUTS actually learned, the
                 number of non-convex directions, which parameter blocks (variance + affine,
                 rho, wind u) the widest and sharpest directions load on, and the trajectory
                 length that implies at the adapted step size (about pi/2 * widest / step).
                 A large ratio under the learned metric means adaptation did not absorb the
                 disparity (too short, or curvature that varies across the posterior).

  covariance_ess Effective sample size of the quantities inference is about: each factor's
                 covariance between fixed bank-cell pairs, from the saved draws, per 1,000 NUTS
                 gradient evaluations. rho alone can mix slowly where the warp is near zero
                 without affecting these.

    python -m bsfm.velocity.diagnose --root ROOT --out RUN --rule RULE --seed SEED --recipe RECIPE.json

The run directory is never modified: the checkpoint is opened from a private copy.
"""
import argparse
import glob
import json
import shutil
import tempfile
import warnings
from pathlib import Path
import numpy as np

BLOCKS = {'variance+affine': [0, 2, 3, 4], 'rho': [1]}


def width_report(runner, j, h=1e-4):
    """Local posterior geometry of factor j at its current state (runner opened on a checkpoint)."""
    runner.context(j)
    t = runner.targets[j]; q = np.asarray(runner.state['q'][j], float); d = len(q)
    G = np.array([(t.value_gradient(q + h * e)[1] - t.value_gradient(q - h * e)[1]) / (2 * h) for e in np.eye(d)])
    P = -.5 * (G + G.T)
    ev, V = np.linalg.eigh(P); pos = ev > 0
    blocks = dict(BLOCKS, wind=list(range(5, d)))
    share = lambda v: {b: round(float(np.sum(v[ix] ** 2)), 3) for b, ix in blocks.items()}
    out = dict(factor=j, dimension=d, nonconvex_directions=int(np.sum(~pos)),
               width_ratio_identity=float(np.sqrt(ev[pos].max() / ev[pos].min())),
               widest_direction=share(V[:, pos][:, np.argmin(ev[pos])]),
               sharpest_direction=share(V[:, pos][:, np.argmax(ev[pos])]))
    kernel = runner.kernels[j]
    if kernel is not None:
        L = np.linalg.cholesky(kernel.step.potential._cov)
        em = np.linalg.eigvalsh(L.T @ P @ L); pm = em > 0
        step = float(kernel.step.step_size); widest = float(1 / np.sqrt(em[pm].min()))
        out.update(width_ratio_learned_metric=float(np.sqrt(em[pm].max() / em[pm].min())), step_size=step,
                   implied_leapfrogs=float(np.pi / 2 * widest / step))
    return out


def covariance_ess(run, pairs=12, epoch=None):
    """ESS of covariance entries between fixed bank-cell pairs, per factor, over saved draws."""
    import arviz as az
    files = sorted(glob.glob(str(Path(run) / 'draws' / 'sweep-*.npz')))
    draws = [np.load(f) for f in files]
    if epoch is None and draws:
        epoch = max(int(x['epoch']) for x in draws)
    draws = [x for x in draws if int(x['epoch']) == epoch]
    if len(draws) < 4:
        return dict(epoch=epoch, draws=len(draws), note='too few draws in the final epoch')
    K = np.array([x['kernels'] for x in draws])                       # draws x factors x bank x bank
    vs = np.exp(np.array([[q[0] for q in x['q']] for x in draws]))    # draws x factors
    m = K.shape[-1]; iu = np.triu_indices(m, 1)
    pick = np.linspace(0, len(iu[0]) - 1, min(pairs, len(iu[0]))).astype(int)
    out = []
    for j in range(K.shape[1]):
        F = vs[:, j, None] * K[:, j][:, iu[0][pick], iu[1][pick]]
        ess = [float(az.ess(np.ascontiguousarray(F[:, c])[None])) for c in range(F.shape[1])]
        out.append(dict(factor=j, min_ess=min(ess), median_ess=float(np.median(ess))))
    return dict(epoch=epoch, draws=len(draws), factors=out)


def leapfrog_summary(run, epoch=None):
    events = [json.loads(line) for line in (Path(run) / 'events.jsonl').open()]
    tr = [e for e in events if e.get('event') == 'transition' and e.get('stage') == 'production']
    if not tr:
        return {}
    per = {}
    for e in tr:
        per.setdefault(e['factor'], []).append(e)
    return {j: dict(transitions=len(x), leapfrogs_median=float(np.median([e['leapfrogs'] for e in x])),
                    acceptance=float(np.mean([e['acceptance'] for e in x])), divergences=int(sum(e['divergence'] for e in x)),
                    gradients=int(sum(e['leapfrogs'] for e in x)))
            for j, x in sorted(per.items())}


def diagnose(root, out, rule, seed, recipe, h=1e-4):
    from .run import VelocityRunner
    if 'numerical_backend' in recipe:                     # a run of the device-backed feature runner
        from .feature import VelocityFeatureRunner as VelocityRunner
    out = Path(out)
    with tempfile.TemporaryDirectory() as scratch, warnings.catch_warnings():
        warnings.simplefilter('ignore')
        shutil.copy2(out / 'checkpoint.pkl', Path(scratch) / 'checkpoint.pkl')
        runner = VelocityRunner(Path(root), Path(scratch), Path(rule), int(seed), recipe)
        widths = [width_report(runner, j, h) for j in range(runner.k)]
        runner.log.close()
    ess = covariance_ess(out); frogs = leapfrog_summary(out)
    if 'factors' in ess and frogs:
        for f in ess['factors']:
            g = frogs.get(f['factor'], {}).get('gradients')
            if g:
                f['min_ess_per_1k_gradients'] = 1000 * f['min_ess'] / g
    return dict(widths=widths, covariance_ess=ess, production=frogs)


def main():
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for key in ('root', 'out', 'rule', 'recipe'):
        a.add_argument('--' + key, type=Path, required=True)
    a.add_argument('--seed', type=int, required=True)
    args = a.parse_args()
    print(json.dumps(diagnose(args.root, args.out, args.rule, args.seed, json.loads(args.recipe.read_text())), indent=1))


if __name__ == '__main__':
    main()
