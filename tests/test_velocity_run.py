"""Velocity runner: recipe validation, end-to-end Gibbs schedule, exact resume, torus reach guard."""
import json
import pickle
import shutil
import warnings
from pathlib import Path
import numpy as np
import pytest
from bsfm.velocity.run import VelocityRunner, velocity_settings

ROOT = Path(__file__).resolve().parents[1]
RULE = ROOT / 'docs/holdouts/s10-grid-20261103/L14_ell14.json'
STATE = ['loading', 'eta', 'alpha', 'zeta', 'sigma2', 'phi', 'delta', 'tau', 'q', 'logn',
         'velocity_reference', 'velocity_invalid']


def block(basis, engine='dense'):
    v = dict(basis=str(basis), engine=engine, rho_mean=float(np.log(10 ** 3.5)), rho_sd=2.5, quad_sd=.1,
             mesh_n=11, steps=4, interweave=True)
    if engine == 'torus':
        v.update(reach=5.0, reach_floor=3.5)
    return v


def recipe(basis, engine='dense', **extra):
    comps = ['harmonic_runner_schedule', 'variance_nugget_split', 'velocity_warp'] + (['torus_features'] if engine == 'torus' else [])
    r = dict(provisional=4, settle=2, adaptation=4, draws=4, depth=3, window=25, cooldown=2, maximum_sweeps=30,
             velocity=block(basis, engine),
             method_selection=dict(schema_version=1, intent='experiment', baseline_reference='harmonic runner',
                                   purpose='unit test', experimental_components=comps))
    r.update(extra)
    return r


@pytest.fixture(scope='module')
def prepared(tmp_path_factory):
    if shutil.which('Rscript') is None:
        pytest.skip('Rscript with mgcv is required to build the velocity basis')
    from bsfm.harmonic.prepare import prepare
    from bsfm.velocity.prepare_basis import build
    base = tmp_path_factory.mktemp('velocity')
    prepare(base / 'root', RULE, nside=9)
    slocs = np.load(base / 'root' / 'data.npz')['slocs']
    build(slocs, base / 'basis', k=16)
    return base / 'root', base / 'basis'


def run(root, out, r, steps):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        VelocityRunner(root, out, RULE, 171, r).run(stop_after=steps)
    return pickle.loads((out / 'checkpoint.pkl').read_bytes())


def test_recipe_block_must_state_every_choice(tmp_path):
    v = block(tmp_path)
    assert velocity_settings(dict(velocity=v)) is v
    for bad in ({k: x for k, x in v.items() if k != 'rho_sd'}, dict(v, extra=1), dict(v, engine='lattice'),
                dict(v, interweave=1), dict(v, engine='torus'), dict(block(tmp_path, 'torus'), reach_floor=6.)):
        with pytest.raises(ValueError):
            velocity_settings(dict(velocity=bad))
    with pytest.raises(ValueError):
        velocity_settings({})


def test_basis_must_match_cells(prepared, tmp_path):
    root, basis = prepared
    other = tmp_path / 'basis'; shutil.copytree(basis, other)
    cells = np.loadtxt(other / 'cells.csv', delimiter=',', skiprows=1); cells[0] += .01
    np.savetxt(other / 'cells.csv', cells, delimiter=',', header='x,y', comments='', fmt='%.17g')
    with pytest.raises(ValueError, match='different cell coordinates'):
        VelocityRunner(root, tmp_path / 'out', RULE, 171, recipe(other))


def test_dense_schedule_reaches_production_and_resumes_exactly(prepared, tmp_path):
    root, basis = prepared
    r = recipe(basis)
    a = run(root, tmp_path / 'a', r, 36)
    run(root, tmp_path / 'b', r, 17); b = run(root, tmp_path / 'b', r, 19)
    for key in STATE:
        np.testing.assert_array_equal(np.asarray(a['state'][key]), np.asarray(b['state'][key]), err_msg=key)
    assert a['rng'] == b['rng'] and a['gauge_rng'] == b['gauge_rng']
    assert a['state']['stage'] == 'production' and a['state']['retained'] >= 1
    assert all(np.isfinite(q).all() for q in a['state']['q'])
    events = [json.loads(line) for line in (tmp_path / 'a' / 'events.jsonl').open()]
    names = {e['event'] for e in events}
    assert {'velocity_prior', 'velocity_transition', 'velocity_geometry'} <= names
    assert all(e['flips'] == 0 for e in events if e['event'] == 'velocity_geometry')
    # Resume with a different basis file is refused (basis is part of the run identity).
    other = tmp_path / 'basis2'; shutil.copytree(basis, other)
    (other / 'meta.json').write_text((other / 'meta.json').read_text() + ' ')
    with pytest.raises(ValueError, match='drift'):
        VelocityRunner(root, tmp_path / 'a', RULE, 171, recipe(other))


def test_interweaving_off_leaves_rho_to_nuts(prepared, tmp_path):
    root, basis = prepared
    r = recipe(basis); r['velocity'] = dict(r['velocity'], interweave=False)
    run(root, tmp_path / 'c', r, 6)
    events = [json.loads(line) for line in (tmp_path / 'c' / 'events.jsonl').open()]
    moves = [e for e in events if e['event'] == 'velocity_transition']
    assert moves and all(e['interweave_slice'] is None for e in moves)


def test_torus_reach_below_floor_triggers_rewarm(prepared, tmp_path, monkeypatch):
    root, basis = prepared
    r = recipe(basis, 'torus')
    state = run(root, tmp_path / 't', r, 36)
    assert state['state']['stage'] == 'production'
    refs = [e for e in map(json.loads, (tmp_path / 't' / 'events.jsonl').open()) if e['event'] == 'torus_reference']
    # 81 cells: references typically need more features than cells, so factors run the exact
    # dense kernel (torus numerics are tested in test_velocity_torus); the guard logic is the same.
    assert len(refs) == 4 and all(e['certificates'].get('exact_dense') or e['certificates']['reach'] >= 4.9 for e in refs)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        runner = VelocityRunner(root, tmp_path / 't', RULE, 171, r)
        original = type(runner.targets[2]).torus_certificates
        def degraded(self, q, _target=runner.targets[2]):
            cert = original(self, q)
            return dict(cert, reach=1.0) if self is _target else cert
        monkeypatch.setattr(type(runner.targets[2]), 'torus_certificates', degraded)
        runner.sweep()
    s = runner.state
    assert s['stage'] == 'rewarm' and s['factor'] == 2 and s['epoch'] == 1 and s['retained'] == 0
    assert runner.kernels[2] is None
    runner.log.close()
    trigger = [e for e in map(json.loads, (tmp_path / 't' / 'events.jsonl').open()) if e['event'] == 'rewarm_trigger']
    assert trigger[-1]['reason'] == 'torus_reach_below_floor' and trigger[-1]['factor'] == 2
