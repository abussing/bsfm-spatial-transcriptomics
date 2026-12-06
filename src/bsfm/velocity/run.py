"""Checkpointed velocity-warp BSFM Gibbs runner (experimental).

Same Gibbs schedule, conjugate blocks, PX refresh, nugget slice, NUTS backend, adaptation,
health windows, checkpoints and resume rules as bsfm.harmonic.run.Runner. Only the factor
conditional differs (VelocityFactorTarget: per-factor velocity warp, outer affine, learned
smoothing rho = log lambda), plus one extra exact Gibbs move per factor transition: the
centered interweaving update of rho (bsfm.velocity.smoothing).

Recipe block (all keys required, so the frozen spec states every modelling choice):

    "velocity": {"basis": DIR, "engine": "dense" | "torus", "rho_mean": float, "rho_sd": float,
                 "quad_sd": float, "mesh_n": int, "steps": int, "interweave": bool,
                 "reach": float, "reach_floor": float  (torus only)}

Torus engine: the frequency index set of each factor is fixed at a reference state and is part
of the target. The reference is the initial state, and is re-taken once at the start of every
warmup stage that rebuilds that factor's kernel (final adaptation, rewarm), i.e. only before
draws are retained. References are stored in the chain state, so resume rebuilds identical
targets. Per-state coverage/reach certificates are logged with every saved state. Because the
affine A keeps moving after the reference is taken, a retained state whose certified reach falls
below reach_floor triggers the ordinary rewarm of that factor (new epoch, retained count reset),
which re-takes its reference; the epoch containing the under-resolved state is abandoned, as for
any rewarm, so analysed draws come from an epoch in which every retained state passed the floor.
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
from .prepare_basis import FILES

KEYS = {'basis', 'engine', 'rho_mean', 'rho_sd', 'quad_sd', 'mesh_n', 'steps', 'interweave'}


def velocity_settings(recipe):
    v = recipe.get('velocity')
    if not isinstance(v, dict):
        raise ValueError('Velocity recipe requires a "velocity" block; see bsfm.velocity.run')
    need = KEYS | ({'reach', 'reach_floor'} if v.get('engine') == 'torus' else set())
    if set(v) != need:
        raise ValueError('velocity block keys must be exactly ' + ', '.join(sorted(need))
                         + '; missing=' + str(sorted(need - set(v))) + ' unused=' + str(sorted(set(v) - need)))
    if v['engine'] not in ('dense', 'torus'):
        raise ValueError('velocity engine must be dense or torus')
    if type(v['interweave']) is not bool:
        raise ValueError('velocity interweave must be a JSON boolean')
    if not (v['rho_sd'] > 0 and v['quad_sd'] > 0 and int(v['mesh_n']) >= 3 and int(v['steps']) >= 1):
        raise ValueError('velocity rho_sd, quad_sd must be positive; mesh_n >= 3; steps >= 1')
    if v['engine'] == 'torus' and not 0 < v['reach_floor'] < v['reach']:
        raise ValueError('torus reach_floor must be positive and below reach')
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
        self.vgeometry = VelocityGeometry(self.data['slocs'], self.basis, mesh_n=int(v['mesh_n']), steps=int(v['steps']))
        self.targets = [VelocityFactorTarget(self.vgeometry, self.g, self.c, rho_mean=v['rho_mean'], rho_sd=v['rho_sd'],
                                             engine=v['engine'], quad_sd=v['quad_sd']) for _ in range(self.k)]

    def identity_inputs(self):
        directory = Path(self.velocity['basis'])
        return {'velocity_basis/' + f: hashlib.sha256((directory / f).read_bytes()).hexdigest() for f in FILES}

    def initial_position(self, j, alpha, ell):
        aff = np.array([np.log(1 / (SCALE * ell)), 0, np.log(1 / (SCALE * ell))])
        aff = np.clip(aff, -.95 * WIDTHS, .95 * WIDTHS)
        return np.r_[np.log(alpha ** 2 * .5), self.velocity['rho_mean'], np.arctanh(aff / WIDTHS),
                     np.zeros(2 * self.basis.q)]

    def after_state_ready(self):
        s = self.state
        self.certified_reach = [None] * self.k
        if 'velocity_reference' not in s:
            s['velocity_reference'] = [np.asarray(q, float).copy() for q in s['q']]
            s['velocity_invalid'] = [0] * self.k
            self.emit('velocity_prior', **self.prior_summary())
        if self.velocity['engine'] == 'torus':
            for j, t in enumerate(self.targets):
                t.prepare_torus(s['velocity_reference'][j], reach=self.velocity['reach'])

    def ensure_kernel(self, j, tune):
        s = self.state
        if (self.kernels[j] is None and self.velocity['engine'] == 'torus'
                and s['stage'] in ('final_adapt', 'rewarm')):
            s['velocity_reference'][j] = np.asarray(s['q'][j], float).copy()
            self.targets[j].prepare_torus(s['velocity_reference'][j], reach=self.velocity['reach'])
            self.emit('torus_reference', factor=j, stage=s['stage'], epoch=s['epoch'],
                      frequencies=0 if self.targets[j].idx is None else int(len(self.targets[j].idx)),
                      certificates=self.targets[j].torus_certificates(s['q'][j]))
        super().ensure_kernel(j, tune)

    def fold_report(self, j, target, q, aux):
        beta = aux[0]
        g = target.g.geom(beta)
        report = dict(flips=g['flips'], min_det=g['min_area_ratio'])
        if self.velocity['engine'] == 'torus':
            report['torus'] = target.torus_certificates(q)
            self.certified_reach[j] = report['torus']['reach']
        self.emit('velocity_geometry', factor=j, sweep=self.state['sweeps'], **g,
                  **({'torus': report['torus']} if 'torus' in report else {}))
        return report

    def sweep(self):
        s = self.state
        retained = s['stage'] == 'production'
        super().sweep()
        if not (retained and s['stage'] == 'production' and self.velocity['engine'] == 'torus'):
            return
        low = [j for j, r in enumerate(self.certified_reach) if r is not None and r < self.velocity['reach_floor']]
        if low:
            j = low[0]; s['rewarms'] += 1; s['epoch'] += 1; s['retained'] = 0
            s['stage'] = 'rewarm'; s['factor'] = j; s['adapt_done'] = 0; self.kernels[j] = None
            self.emit('rewarm_trigger', factor=j, candidates=low, sweep=s['sweeps'], epoch=s['epoch'],
                      reason='torus_reach_below_floor', reach=self.certified_reach[j])
        self.certified_reach = [None] * self.k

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
        """Implied prior scale of the velocity field at rho_mean, in tissue units per unit time.

        lambda's scale follows mgcv's penalty scaling, which depends on the cell design, so the
        same rho_mean means different velocity amplitudes on different tissues; this records it.
        """
        v = self.velocity; b = self.basis
        B = np.asarray(b(self.data['slocs']))
        lam = np.exp(v['rho_mean'])
        pen = np.mean(np.sum(B[:, :b.n_penalized] ** 2 / (lam * b.penalty), axis=1))
        quad = np.mean(np.sum(B[:, b.n_penalized:] ** 2, axis=1)) * v['quad_sd'] ** 2
        extent = float(np.max(np.ptp(self.data['slocs'], axis=0)))
        return dict(rho_mean=v['rho_mean'], rho_sd=v['rho_sd'], tissue_extent=extent,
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
