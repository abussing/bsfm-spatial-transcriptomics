"""Checkpointed velocity-warp BSFM Gibbs runner (experimental).

Same Gibbs schedule, conjugate blocks, PX refresh, nugget slice, NUTS backend, adaptation,
health windows, checkpoints and resume rules as bsfm.harmonic.run.Runner. Only the factor
conditional differs (VelocityFactorTarget: per-factor velocity warp, outer affine, learned
smoothing rho = log lambda), plus one extra exact Gibbs move per factor transition: the
centered interweaving update of rho (bsfm.velocity.smoothing).

Recipe block (all keys required, so the frozen spec states every modelling choice):

    "velocity": {"basis": DIR, "engine": "dense" | "torus",
                 "rho_prior": {"type": "pc", "floor": float, "floor_probability": float}
                              | {"type": "normal", "mean": float, "sd": float},
                 "quad_sd": float, "steps": int, "interweave": bool, "flow": "grid" | "cells" | "mesh",
                 "grid_spacing": float, "grid_margin": float   (flow "grid": fractions of the
                                                                tissue's longest side),
                 "mesh_n": int                                 (flow "mesh"),
                 "features": int,                              (engine "torus")
                 "torus_algebra": "structured" | "features"    (engine "torus"; same density)}

Flow modes (bsfm.velocity.geometry): "grid" tabulates the thin-plate wind on a fixed grid and
every cell follows it (smooth, fold-free, fast); "cells" follows the exact wind per cell;
"mesh" interpolates a node flow with triangles.

Torus engine: the user fixes the number of features once, generously (e.g. 1,200 at 15,000 cells);
the index set is the lowest frequencies of the box around the unwarped tissue
(bsfm.velocity.torus.index_from_count) and never changes. Every saved state reports how much of
the kernel's variance the features capture at that state; if the outer range becomes so fine
(or the warp spreads the tissue so far) that it drops below torus.CAPTURED_ALERT, the runner
emits a torus_accuracy_alert event. Nothing in the chain reacts to it.
"""
import argparse
import hashlib
import json
import signal
from pathlib import Path
import numpy as np
from ..harmonic import run as harmonic_run
from ..harmonic.run import Runner
from ..harmonic.full_prior import native_prior_scale, physical_precision_multiplier, C0
from ..method_status import velocity_loading_prior
from ..harmonic.backend import Kernel
from .geometry import ThinPlateBasis, VelocityGeometry, SCALE
from .target import VelocityFactorTarget, WIDTHS, TORUS_ALGEBRAS
from .smoothing import interweave_rho
from . import torus as _torus
from . import rho_prior
from .prepare_basis import FILES

KEYS = {'basis', 'engine', 'rho_prior', 'quad_sd', 'steps', 'interweave', 'flow'}
# Recipe recommendation from the sandbox, not a mathematical minimum. PyMC
# updates the covariance every transition; windows replace its accumulators.
ADAPTATION_MINIMUM = 101 + 202
FLOW_KEYS = {'grid': {'grid_spacing', 'grid_margin'}, 'cells': set(), 'mesh': {'mesh_n'}}


def velocity_settings(recipe):
    v = recipe.get('velocity')
    if not isinstance(v, dict):
        raise ValueError('Velocity recipe requires a "velocity" block; see bsfm.velocity.run')
    if v.get('flow') not in FLOW_KEYS:
        raise ValueError('velocity flow must be grid, cells or mesh')
    need = KEYS | FLOW_KEYS[v['flow']] | ({'features', 'torus_algebra'} if v.get('engine') == 'torus' else set())
    if set(v) != need:
        raise ValueError('velocity block keys must be exactly ' + ', '.join(sorted(need))
                         + '; missing=' + str(sorted(need - set(v))) + ' unused=' + str(sorted(set(v) - need)))
    if v['engine'] not in ('dense', 'torus'):
        raise ValueError('velocity engine must be dense or torus')
    if type(v['interweave']) is not bool:
        raise ValueError('velocity interweave must be a JSON boolean')
    rho_prior.from_recipe(v['rho_prior'])                         # validates the block
    if not (v['quad_sd'] > 0 and int(v['steps']) >= 1):
        raise ValueError('velocity quad_sd must be positive; steps >= 1')
    if v['flow'] == 'mesh' and not int(v['mesh_n']) >= 3:
        raise ValueError('velocity mesh_n must be >= 3')
    if v['flow'] == 'grid' and not (0 < v['grid_spacing'] <= .25 and v['grid_margin'] > 0):
        raise ValueError('velocity grid_spacing must be in (0, 0.25] and grid_margin positive')
    if v['engine'] == 'torus' and not (type(v['features']) is int and v['features'] >= 3):
        raise ValueError('torus features must be an integer >= 3')
    if v['engine'] == 'torus' and v['torus_algebra'] not in TORUS_ALGEBRAS:
        raise ValueError('torus_algebra must be one of ' + ', '.join(TORUS_ALGEBRAS))
    return v


class VelocityRunner(Runner):
    def __init__(self, root, out, rule, seed, recipe, initial=None):
        if initial is not None:
            raise ValueError('Imported harmonic initial states do not apply to the velocity model')
        self.loading_prior = velocity_loading_prior(recipe)
        self.alternative = self.loading_prior == 'nugget_anchored'
        self.velocity = velocity_settings(recipe)
        super().__init__(root, out, rule, 'velocity', seed, recipe, None)

    def method_components(self):
        return ('torus_features',) if self.velocity['engine'] == 'torus' else ()

    def make_kernel(self, j, q, seed, tune):
        initial = None
        if self.recipe.get('adaptation_start', 'identity') == 'previous':
            initial = self.state.get('adaptation_initial', [None] * self.k)[j]
        return Kernel(self.targets[j], q, seed, tune, depth=self.recipe['depth'], initial_tuning=initial)

    def retire_kernel(self, j):
        if self.recipe.get('adaptation_start', 'identity') == 'previous':
            saved = self.state.setdefault('adaptation_initial', [None] * self.k)
            saved[j] = self.kernels[j].tuning_parameters()
            self.emit('adaptation_inherited', factor=j, stage=self.state['stage'],
                      sweep=self.state['sweeps'], initial_weight=10, **saved[j])
        super().retire_kernel(j)

    # ---- model hooks --------------------------------------------------------------------
    def loading_prior_scale(self):
        s = self.state
        return native_prior_scale(s['alpha'], s['logn'], self.alternative)

    def orbit_prior_tau(self):
        s = self.state
        return s['tau'] * physical_precision_multiplier(s['q'], s['logn'], self.alternative)

    def build_targets(self, rule, model):
        v = self.velocity
        directory = Path(v['basis'])
        cells = np.loadtxt(directory / 'cells.csv', delimiter=',', skiprows=1, ndmin=2)
        if cells.shape != self.data['slocs'].shape or np.max(abs(cells - self.data['slocs'])) > 1e-12:
            raise ValueError('Velocity basis was built for different cell coordinates')
        record = json.loads((directory / 'basis.json').read_text())
        if record.get('status') != 'admitted':
            raise ValueError('Velocity basis was not admitted by prepare_basis')
        self.basis = ThinPlateBasis(directory)
        flow = dict(mesh=dict(mesh_n=int(v.get('mesh_n', 0))), cells={},
                    grid=dict(grid_spacing=v.get('grid_spacing'), grid_margin=v.get('grid_margin')))[v['flow']]
        self.vgeometry = VelocityGeometry(self.data['slocs'], self.basis, flow=v['flow'], steps=int(v['steps']), **flow)
        self.rho_prior = rho_prior.from_recipe(v['rho_prior'])
        self.targets = [self.make_velocity_target() for _ in range(self.k)]

    def make_velocity_target(self):
        v = self.velocity
        return VelocityFactorTarget(self.vgeometry, self.g, self.c, rho_prior=self.rho_prior,
                                    engine=v['engine'], quad_sd=v['quad_sd'],
                                    torus_algebra=v.get('torus_algebra', 'features'), loading_prior=self.loading_prior)

    def identity_inputs(self):
        directory = Path(self.velocity['basis'])
        return {'velocity_basis/' + f: hashlib.sha256((directory / f).read_bytes()).hexdigest() for f in FILES}

    def initial_position(self, j, alpha, ell):
        aff = np.array([np.log(1 / (SCALE * ell)), 0, np.log(1 / (SCALE * ell))])
        aff = np.clip(aff, -.95 * WIDTHS, .95 * WIDTHS)
        return np.r_[np.log(alpha ** 2 * .5), self.rho_prior.median, np.arctanh(aff / WIDTHS),
                     np.zeros(2 * self.basis.q)]

    def prepare_state(self, resuming):
        s = self.state
        if 'velocity_invalid' not in s:
            s['velocity_invalid'] = [0] * self.k
            self.emit('velocity_prior', **self.prior_summary())
            short = {k: int(self.recipe[k]) for k in ('provisional', 'adaptation') if int(self.recipe[k]) < ADAPTATION_MINIMUM}
            if short:
                self.emit('adaptation_short', transitions=short, minimum=ADAPTATION_MINIMUM,
                          note='shorter than the sandbox recommendation; covariance updates every transition')
        if self.velocity['engine'] == 'torus':
            for t in self.targets:
                t.use_features(self.velocity['features'])
            t = self.targets[0]
            if not resuming:
                self.emit('torus_features', requested=self.velocity['features'],
                          features=0 if t.idx is None else 2 * int(len(t.idx)) + 1, exact_dense=not t.torus_active,
                          alert_below_captured_variance=_torus.CAPTURED_ALERT)

    def fold_report(self, j, target, q, aux):
        beta = aux[0]
        g = target.g.geom(beta, target.affine(q))
        report = dict(flips=g['flips'], min_det=g['min_area_ratio'])
        if self.velocity['engine'] == 'torus':
            report['torus'] = cert = target.torus_certificates(q)
            if cert['captured_variance'] < _torus.CAPTURED_ALERT:
                self.emit('torus_accuracy_alert', factor=j, sweep=self.state['sweeps'], stage=self.state['stage'],
                          captured_variance=cert['captured_variance'], reach=cert['reach'], features=cert['features'],
                          note='outer range fine relative to the tissue (or the warp spread it): the fixed feature '
                               'set no longer represents the kernel well; consider more features')
        self.emit('velocity_geometry', factor=j, sweep=self.state['sweeps'], **g,
                  **({'torus': report['torus']} if 'torus' in report else {}))
        return report

    # ---- one extra exact Gibbs move ----------------------------------------------------
    def transition(self, j):
        t = self.targets[j]
        before = t.invalid
        stats = super().transition(j)
        s = self.state
        if self.velocity['interweave']:
            rho = float(s['q'][j][1])
            s['q'][j], cost = interweave_rho(t, s['q'][j], self.rng)
            stats.update(interweave_slice=cost, rho_nuts=rho)
        stats.update(rho=float(s['q'][j][1]), invalid_states=t.invalid - before)
        s['velocity_invalid'][j] += t.invalid - before
        self.emit('velocity_transition', factor=j, sweep=s['sweeps'], stage=s['stage'], rho=stats['rho'],
                  rho_nuts=stats.get('rho_nuts'), interweave_slice=stats.get('interweave_slice'),
                  invalid_states=stats['invalid_states'])
        return stats

    # ---- diagnostics -------------------------------------------------------------------
    def prior_summary(self):
        """Implied prior scale of the velocity field at the rho prior's median, in tissue units per unit time.

        lambda multiplies the true thin-plate bending energy (scale.penalty = FALSE), so the
        implied scale depends only on rho and the tissue extent; this records it.
        """
        v = self.velocity; b = self.basis
        B = np.asarray(b(self.data['slocs']))
        lam = np.exp(self.rho_prior.median)
        pen = np.mean(np.sum(B[:, :b.n_penalized] ** 2 / (lam * b.penalty), axis=1))
        quad = np.mean(np.sum(B[:, b.n_penalized:] ** 2, axis=1)) * v['quad_sd'] ** 2
        extent = float(np.max(np.ptp(self.data['slocs'], axis=0)))
        return dict(loading_prior=self.loading_prior, loading_prior_c0=C0 if self.alternative else None,
                    rho_prior=self.rho_prior.describe(), tissue_extent=extent,
                    penalized_rms_speed_per_component=float(np.sqrt(pen)),
                    quadratic_rms_speed_per_component=float(np.sqrt(quad)),
                    coefficients_per_component=b.q, penalized=b.n_penalized, quadratic=b.n_quadratic)


def main():
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for key in ('root', 'out', 'rule', 'recipe'):
        a.add_argument('--' + key, type=Path, required=True)
    a.add_argument('--seed', type=int, required=True)
    a.add_argument('--stop-after', type=int)
    args = a.parse_args()
    signal.signal(signal.SIGTERM, harmonic_run.stop_handler); signal.signal(signal.SIGUSR1, harmonic_run.stop_handler)
    VelocityRunner(args.root, args.out, args.rule, args.seed, json.loads(args.recipe.read_text())).run(args.stop_after)


if __name__ == '__main__':
    main()
