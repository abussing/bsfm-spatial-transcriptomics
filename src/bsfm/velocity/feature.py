"""Device-backed velocity runner: every Gibbs piece in torus feature space (experimental).

`VelocityRunner` with the torus engine already evaluates the NUTS target in feature space, but its
paint draws, joint paint, orbit moves and saved kernels go through the harmonic runner's dense
n x n covariance. Here those four pieces use the integration branch's device algebra
(bsfm.sampler.gaussian_device, the same kernels the harmonic FeatureRunner uses) on the torus
features Phi (n x R, Phi Phi^T = the feature correlation) of the current warp:

    single paint     gaussian_device.single_paint     (R x R Cholesky; n x R products)
    joint paint      gaussian_device.draw_joint       (canonical feature PCG, residual verified)
    orbit moves      harmonic.feature_target.FeatureOrbits
    saved kernels    Phi[cells] Phi[cells]^T          (bank cells only)

No n x n matrix is formed anywhere in the Gibbs sweep, so memory and time are O(n R) and O(n R^2).
The distributions are exactly those of VelocityRunner(engine="torus"): only the linear algebra
differs. Every factor uses the recipe's feature count. Should widths ever differ, the joint paint
stacks them by padding Phi with zero columns: a zero column adds an independent N(0, 1)
coordinate that never reaches the cells, so the draw of eta is unchanged
(tests/test_velocity_feature.py checks this exactly).

There is no dense fallback: if the recipe asks for at least as many features as there are cells
(small tissues), the runner stops at start-up and says so. Use VelocityRunner for such tissues.

Recipe: the VelocityRunner recipe with engine "torus", plus
    "numerical_backend": {"platform": "cpu" | "gpu"}
which is part of the run identity (a run resumes on the platform it started on), and
"feature_device_backend" added to method_selection.experimental_components.
Optional, as in the harmonic FeatureRunner: joint_eta_tolerance (1e-10),
joint_eta_maximum_iterations (500).

    python -m bsfm.velocity.feature --root ROOT --out OUT --rule RULE --recipe RECIPE.json --seed S
"""
import argparse
import json
import signal
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from ..harmonic import run as harmonic_run
from ..harmonic.feature_target import FeatureOrbits
from ..sampler import gaussian_device as gd
from .geometry import SCALE
from .run import VelocityRunner
from .target import VelocityFactorTarget
from . import torus as _torus

PLATFORMS = ('cpu', 'gpu')


class NoFeatureAdvantage(ValueError):
    """At least as many features as cells were requested; the feature runner has no dense path."""


class VelocityFeatureTarget(VelocityFactorTarget):
    """Velocity factor conditional whose features live on one explicit device."""

    def __init__(self, *args, platform, **kwargs):
        if kwargs.get('engine', 'torus') != 'torus':
            raise ValueError('The feature-space velocity target requires the torus engine')
        kwargs['engine'] = 'torus'
        self.device = gd.device_for(platform)
        self.feature_key = None
        self.feature_cache = None
        self.du = self.dct = None
        self.timings = dict(feature_seconds=0., paint_seconds=0.)
        super().__init__(*args, **kwargs)

    def put(self, x):
        return jax.device_put(x, self.device)

    # ---- index set: as the torus engine, but never the dense kernel ---------------------
    def use_index(self, idx):
        super().use_index(idx)
        self.feature_key = None
        if not self.torus_active:
            raise NoFeatureAdvantage(
                f'requested torus features >= {len(self.g.s)} cells; the feature runner has no dense fallback. '
                'Use VelocityRunner for this tissue, or fewer features.')
        idx = jnp.asarray(self.idx)
        warped = self._torus_warped
        self._features = jax.jit(lambda q: _torus.features(*warped(q), idx))

    # ---- Gibbs context on the device -----------------------------------------------------
    def set_context(self, u, ct, penalty, nugget):
        super().set_context(u, ct, penalty, nugget)
        self.du, self.dct = self.put(self.u), self.put(self.ct)

    def value_gradient(self, q, *, nugget=None, gradient=True):
        with jax.default_device(self.device):
            return super().value_gradient(q, nugget=nugget, gradient=gradient)

    # ---- feature geometry (the interface of harmonic.feature_target.FeatureTarget) ---------
    def feature_geometry(self, q):
        """(z, Phi, aux) at state q: warped coordinates z (n x 2, host), torus features Phi (n x R,
        device) and aux = (beta, w, A) for the fold report. Phi does not depend on q[0] (log v_s)."""
        key = np.asarray(q[1:], float)
        if self.feature_key is not None and np.array_equal(key, self.feature_key):
            return self.feature_cache
        began = time.perf_counter()
        with jax.default_device(self.device):
            dq = self.put(np.asarray(q, float))
            wz, A = self._torus_warped(dq)
            phi = self._features(dq)
            finite = bool(jnp.isfinite(phi).all())
        wz, A = np.asarray(wz), np.asarray(A)
        if not (finite and np.isfinite(wz).all()):
            raise FloatingPointError('Nonfinite torus features at the chain state')
        beta, _, _ = self.coefficients(q)
        self.feature_key = key.copy()
        self.feature_cache = (wz @ A.T, phi, (beta, wz / SCALE, A))
        self.timings['feature_seconds'] += time.perf_counter() - began
        return self.feature_cache

    def kernel_subset(self, q, cells):
        z, phi, aux = self.feature_geometry(q)
        part = phi[self.put(np.asarray(cells))]
        return z, np.asarray(part @ part.T), aux

    def draw_paint(self, rng, q, n):
        """One draw of eta_j | rest, as harmonic.target.draw_single_eta with C = v_s Phi Phi^T + v_n I."""
        began = time.perf_counter()
        _, phi, _ = self.feature_geometry(q)
        result = np.asarray(gd.single_paint(phi, self.put(float(q[0])), self.put(float(n)), self.du, self.dct,
                                            self.put(rng.standard_normal(phi.shape[1])),
                                            self.put(rng.standard_normal(phi.shape[0]))))
        if not np.isfinite(result).all():
            raise FloatingPointError('Nonfinite single paint draw')
        self.timings['paint_seconds'] += time.perf_counter() - began
        return result


def stack_features(features):
    """Stack per-factor feature matrices (n x R_j) to K x n x max R_j by zero-padding columns."""
    width = max(int(f.shape[1]) for f in features)
    return jnp.stack([jnp.pad(f, ((0, 0), (0, width - int(f.shape[1])))) for f in features])


def backend_settings(recipe):
    b = recipe.get('numerical_backend')
    if not isinstance(b, dict) or set(b) != {'platform'} or b['platform'] not in PLATFORMS:
        raise ValueError('Feature velocity recipe requires "numerical_backend": {"platform": "cpu" | "gpu"}')
    if recipe.get('velocity', {}).get('engine') != 'torus':
        raise ValueError('Feature velocity runner requires velocity.engine = "torus"')
    return b


class VelocityFeatureRunner(VelocityRunner):
    def __init__(self, root, out, rule, seed, recipe, initial=None):
        self.platform = backend_settings(recipe)['platform']
        self.device = gd.device_for(self.platform)
        super().__init__(root, out, rule, seed, recipe, initial)
        self.emit('numerical_backend', platform=self.platform, device=str(self.device),
                  device_kind=self.device.device_kind, joint_paint='canonical feature PCG, actual residual verified',
                  single_paint='feature-space Cholesky', saved_kernels='bank-cell feature products',
                  precision='float64', dense_cell_matrix_constructed=False)

    def method_components(self):
        return super().method_components() + ('feature_device_backend',)

    def make_velocity_target(self):
        v = self.velocity
        return VelocityFeatureTarget(self.vgeometry, self.g, self.c, rho_prior=self.rho_prior,
                                     engine='torus', quad_sd=v['quad_sd'], platform=self.platform,
                                     torus_algebra=v['torus_algebra'], loading_prior=self.loading_prior)

    def refresh_eta(self, j):
        s = self.state
        s['eta'][j] = self.targets[j].draw_paint(self.rng, s['q'][j], s['logn'][j])

    def joint_paint(self):
        s = self.state
        F = stack_features([t.feature_geometry(q)[1] for t, q in zip(self.targets, s['q'])])
        result, diag = gd.draw_joint(self.rng, y=self.Y, loading=s['loading'], sigma2=s['sigma2'], ids=self.ids,
                                     features_=F, logvs=np.asarray([q[0] for q in s['q']]), logvn=s['logn'],
                                     device=self.device, tolerance=self.recipe.get('joint_eta_tolerance', 1e-10),
                                     maximum_iterations=self.recipe.get('joint_eta_maximum_iterations', 500))
        self.emit('joint_eta_solve', sweep=s['sweeps'], epoch=s['epoch'],
                  features=[int(t.feature_geometry(q)[1].shape[1]) for t, q in zip(self.targets, s['q'])], **diag)
        return result

    def make_orbit(self):
        s = self.state
        return FeatureOrbits(self.targets, s['q'], s['logn'], s['alpha'], s['phi'], self.orbit_prior_tau(), self.sharing)

    def saved_geometry(self, target, q, cells):
        return target.kernel_subset(q, cells)


def main():
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for key in ('root', 'out', 'rule', 'recipe'):
        a.add_argument('--' + key, type=Path, required=True)
    a.add_argument('--seed', type=int, required=True)
    a.add_argument('--stop-after', type=int)
    args = a.parse_args()
    signal.signal(signal.SIGTERM, harmonic_run.stop_handler); signal.signal(signal.SIGUSR1, harmonic_run.stop_handler)
    VelocityFeatureRunner(args.root, args.out, args.rule, args.seed,
                          json.loads(args.recipe.read_text())).run(args.stop_after)


if __name__ == '__main__':
    main()
