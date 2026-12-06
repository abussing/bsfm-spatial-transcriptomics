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
                 "reach": float, "torus_margin": float         (engine "torus")}

Flow modes (bsfm.velocity.geometry): "grid" tabulates the thin-plate wind on a fixed grid and
every cell follows it (smooth, fold-free, fast); "cells" follows the exact wind per cell;
"mesh" interpolates a node flow with triangles.

Torus engine: a fixed feature set is accurate only up to a bounded extent of the warped tissue
in correlation lengths. Each state needs the integer frequencies inside an ellipse whose shape
follows the box and the affine A (bsfm.velocity.torus.shape). Like the NUTS metric, the index set
is therefore a warmup decision: during provisional warmup the set is sized at the initial state,
each factor's ellipse is recorded after every transition, and when provisional warmup ends the
index set becomes the covering ellipse of the second half of its warmup, times torus_margin.
It is then frozen for the rest of the run (settling, final adaptation, production, rewarms) and
stored in the chain state, so resume rebuilds the same target. If production later needs
frequencies outside it, accuracy degrades smoothly (the kernel becomes a band-limited SE, still
a valid smooth density); the per-state reach certificate logged with every saved state reports
it. Nothing in the chain reacts to it.
"""
import argparse
import hashlib
import json
import signal
from pathlib import Path
import numpy as np
from ..harmonic import run as harmonic_run
from ..harmonic.run import Runner
from .geometry import ThinPlateBasis, VelocityGeometry, SCALE
from .target import VelocityFactorTarget, WIDTHS
from .smoothing import interweave_rho
from . import torus as _torus
from . import rho_prior
from .prepare_basis import FILES

KEYS = {'basis', 'engine', 'rho_prior', 'quad_sd', 'steps', 'interweave', 'flow'}
# PyMC's full-metric adaptation (adapt_full) updates in windows of 101, then 202 transitions; a metric
# learned from fewer than two windows barely differs from the identity. Sandbox measurements: 40
# tuning transitions left the posterior width ratio under the learned metric at 53 and trajectories
# at the depth cap; 300 brought it to about 7 and raised effective samples per evaluation about 5x.
ADAPTATION_MINIMUM = 101 + 202
FLOW_KEYS = {'grid': {'grid_spacing', 'grid_margin'}, 'cells': set(), 'mesh': {'mesh_n'}}


def velocity_settings(recipe):
    v = recipe.get('velocity')
    if not isinstance(v, dict):
        raise ValueError('Velocity recipe requires a "velocity" block; see bsfm.velocity.run')
    if v.get('flow') not in FLOW_KEYS:
        raise ValueError('velocity flow must be grid, cells or mesh')
    need = KEYS | FLOW_KEYS[v['flow']] | ({'reach', 'torus_margin'} if v.get('engine') == 'torus' else set())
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
    if v['engine'] == 'torus' and not (v['reach'] > 0 and v['torus_margin'] >= 1):
        raise ValueError('torus reach must be positive and torus_margin >= 1')
    return v


class VelocityRunner(Runner):
    def __init__(self, root, out, rule, seed, recipe, initial=None):
        if initial is not None:
            raise ValueError('Imported harmonic initial states do not apply to the velocity model')
        self.velocity = velocity_settings(recipe)
        super().__init__(root, out, rule, 'velocity', seed, recipe, None)

    def method_components(self):
        return ('torus_features',) if self.velocity['engine'] == 'torus' else ()

    # ---- model hooks --------------------------------------------------------------------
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
        self.targets = [VelocityFactorTarget(self.vgeometry, self.g, self.c, rho_prior=self.rho_prior,
                                             engine=v['engine'], quad_sd=v['quad_sd']) for _ in range(self.k)]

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
        if 'velocity_reference' not in s:
            s['velocity_reference'] = [np.asarray(q, float).copy() for q in s['q']]
            s['velocity_invalid'] = [0] * self.k
            s['torus_shapes'] = [[] for _ in range(self.k)]
            s['torus_shape'] = None
            self.emit('velocity_prior', **self.prior_summary())
            short = {k: int(self.recipe[k]) for k in ('provisional', 'adaptation') if int(self.recipe[k]) < ADAPTATION_MINIMUM}
            if short:
                self.emit('adaptation_short', transitions=short, minimum=ADAPTATION_MINIMUM,
                          note='full-metric adaptation needs two PyMC windows; expect long NUTS trajectories')
        if self.velocity['engine'] == 'torus':
            for j, t in enumerate(self.targets):
                if s['torus_shape'] is None:
                    t.prepare_torus(s['velocity_reference'][j], reach=self.velocity['reach'])
                else:
                    t.use_shape(s['torus_shape'][j], self.velocity['reach'])

    def warm_step(self):
        s = self.state; stage, j = s['stage'], s['factor']
        super().warm_step()
        if self.velocity['engine'] != 'torus' or stage != 'provisional':
            return
        s['torus_shapes'][j].append(self.targets[j].torus_shape(s['q'][j]))
        if s['stage'] != 'provisional':
            self.size_torus()

    def size_torus(self):
        """End of provisional warmup: fix every factor's index set for the rest of the run.

        Each state needs the frequencies inside an ellipse with shape Sigma_t (torus.shape). The index
        set is the covering ellipse of the second half of the factor's provisional warmup, times
        torus_margin (torus.covering_shape), so it contains every one of those ellipses."""
        s = self.state; v = self.velocity; s['torus_shape'] = []
        for j, t in enumerate(self.targets):
            seen = s['torus_shapes'][j]; late = seen[len(seen) // 2:]
            if not late or any(x is None for x in late):
                Sigma = None
            else:
                Sigma = _torus.covering_shape(late, v['torus_margin'])
            t.use_shape(Sigma, v['reach']); s['torus_shape'].append(None if Sigma is None else np.asarray(Sigma).tolist())
            axes = None if Sigma is None else np.sqrt(np.linalg.eigvalsh(Sigma)) * v['reach'] / (2 * np.pi)
            self.emit('torus_sized', factor=j, frequencies=0 if t.idx is None else int(len(t.idx)),
                      features=0 if t.idx is None else 2 * int(len(t.idx)) + 1, exact_dense=not t.torus_active,
                      ellipse_semi_axes=None if axes is None else axes.tolist(), warmup_states=len(late))

    def fold_report(self, j, target, q, aux):
        beta = aux[0]
        g = target.g.geom(beta, target.affine(q))
        report = dict(flips=g['flips'], min_det=g['min_area_ratio'])
        if self.velocity['engine'] == 'torus':
            report['torus'] = target.torus_certificates(q)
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
        return dict(rho_prior=self.rho_prior.describe(), tissue_extent=extent,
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
