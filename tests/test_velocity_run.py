"""Velocity runner: recipe validation, end-to-end Gibbs schedule, exact resume, torus reach guard."""
import json
import pickle
import shutil
import warnings
from pathlib import Path
import numpy as np
import pytest
from bsfm.velocity.run import VelocityRunner, velocity_settings
from bsfm.velocity.target import QUAD_SD

ROOT = Path(__file__).resolve().parents[1]
RULE = ROOT / 'docs/holdouts/s10-grid-20261103/L14_ell14.json'
STATE = ['loading', 'eta', 'alpha', 'zeta', 'sigma2', 'phi', 'delta', 'tau', 'q', 'logn',
         'velocity_reference', 'velocity_invalid']


def block(basis, engine='dense', flow='grid'):
    v = dict(basis=str(basis), engine=engine, rho_prior=dict(type='pc', floor=-3., floor_probability=.01), quad_sd=QUAD_SD,
             steps=4, interweave=True, flow=flow)
    v.update(dict(grid=dict(grid_spacing=1 / 30, grid_margin=1.5), mesh=dict(mesh_n=11), cells={})[flow])
    if engine == 'torus':
        v.update(reach=5.0, torus_margin=1.2)
    return v


def recipe(basis, engine='dense', flow='grid', **extra):
    comps = ['harmonic_runner_schedule', 'variance_nugget_split', 'velocity_warp'] + (['torus_features'] if engine == 'torus' else [])
    r = dict(provisional=4, settle=2, adaptation=4, draws=4, depth=3, window=25, cooldown=2, maximum_sweeps=30,
             velocity=block(basis, engine, flow),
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
    for flow in ('grid', 'cells', 'mesh'):
        assert velocity_settings(dict(velocity=block(tmp_path, flow=flow)))['flow'] == flow
    grid = block(tmp_path)
    for bad in ({k: x for k, x in v.items() if k != 'rho_prior'}, dict(v, rho_prior=dict(type='pc', floor=-3.)), dict(v, rho_mean=.39), dict(v, extra=1), dict(v, engine='lattice'),
                dict(v, interweave=1), dict(v, engine='torus'), dict(block(tmp_path, 'torus'), torus_margin=.9),
                dict(v, flow='triangles'), dict(grid, mesh_n=21), {k: x for k, x in grid.items() if k != 'grid_margin'},
                dict(grid, grid_spacing=0.), dict(block(tmp_path, flow='cells'), grid_spacing=.01),
                dict(block(tmp_path, flow='mesh'), mesh_n=2)):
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


@pytest.mark.parametrize('flow', ['grid', 'mesh'])
def test_dense_schedule_reaches_production_and_resumes_exactly(prepared, tmp_path, flow):
    root, basis = prepared
    r = recipe(basis, flow=flow)
    a = run(root, tmp_path / 'a', r, 36)
    run(root, tmp_path / 'b', r, 17); b = run(root, tmp_path / 'b', r, 19)
    for key in STATE:
        np.testing.assert_array_equal(np.asarray(a['state'][key]), np.asarray(b['state'][key]), err_msg=key)
    assert a['rng'] == b['rng'] and a['gauge_rng'] == b['gauge_rng']
    assert a['state']['stage'] == 'production' and a['state']['retained'] >= 1
    assert all(np.isfinite(q).all() for q in a['state']['q'])
    events = [json.loads(line) for line in (tmp_path / 'a' / 'events.jsonl').open()]
    names = {e['event'] for e in events}
    assert {'velocity_prior', 'velocity_transition', 'velocity_geometry', 'adaptation_short'} <= names
    short = next(e for e in events if e['event'] == 'adaptation_short')
    assert short['transitions'] == {'provisional': 4, 'adaptation': 4} and short['minimum'] == 303
    # Geometry is reported for every saved state. (No fold-freeness assertion here: an 81-cell chain
    # with a few warmup steps can visit near-blowup quadratic warps; folds are a reported diagnostic.)
    geometry = [e for e in events if e['event'] == 'velocity_geometry']
    assert len(geometry) >= 4 and len(geometry) % 4 == 0          # one per factor per saved state
    assert all({'flips', 'nonfinite', 'min_area_ratio', 'max_area_ratio', 'approx_error_corr'} <= set(e) for e in geometry)
    if flow == 'grid':
        assert all('out_of_grid' in e for e in geometry)
    # Resume with a different basis file is refused (basis is part of the run identity).
    other = tmp_path / 'basis2'; shutil.copytree(basis, other)
    (other / 'meta.json').write_text((other / 'meta.json').read_text() + ' ')
    with pytest.raises(ValueError, match='drift'):
        VelocityRunner(root, tmp_path / 'a', RULE, 171, recipe(other, flow=flow))


def test_interweaving_off_leaves_rho_to_nuts(prepared, tmp_path):
    root, basis = prepared
    r = recipe(basis); r['velocity'] = dict(r['velocity'], interweave=False)
    run(root, tmp_path / 'c', r, 6)
    events = [json.loads(line) for line in (tmp_path / 'c' / 'events.jsonl').open()]
    moves = [e for e in events if e['event'] == 'velocity_transition']
    assert moves and all(e['interweave_slice'] is None for e in moves)


def test_torus_index_set_is_sized_in_warmup_then_frozen(prepared, tmp_path):
    root, basis = prepared
    r = recipe(basis, 'torus')
    a = run(root, tmp_path / 'a', r, 36)
    run(root, tmp_path / 'b', r, 17); b = run(root, tmp_path / 'b', r, 19)
    for key in STATE:
        np.testing.assert_array_equal(np.asarray(a['state'][key]), np.asarray(b['state'][key]), err_msg=key)
    assert a['state']['torus_shape'] == b['state']['torus_shape']
    assert a['state']['stage'] == 'production'
    events = [json.loads(line) for line in (tmp_path / 'a' / 'events.jsonl').open()]
    sized = [i for i, e in enumerate(events) if e['event'] == 'torus_sized']
    first_settle = min(i for i, e in enumerate(events) if e['event'] == 'transition' and e['stage'] == 'settle')
    assert len(sized) == 4 and max(sized) < first_settle            # decided once, at the end of provisional warmup
    shapes = a['state']['torus_shape']
    # the frozen ellipse contains every late-warmup state's ellipse (Loewner order, with margin)
    for j, Sigma in enumerate(shapes):
        late = a['state']['torus_shapes'][j]; late = late[len(late) // 2:]
        if Sigma is not None:
            for St in late:
                gap = np.asarray(Sigma) - 1.2 ** 2 * np.asarray(St)                # covering shape >= margin^2 * each
                assert np.linalg.eigvalsh(gap).min() >= -1e-9 * np.abs(np.asarray(Sigma)).max()
    assert all(np.isfinite(e['torus']['reach']) or e['torus'].get('exact_dense')
               for e in events if e['event'] == 'velocity_geometry')
    # A rewarm re-adapts the kernel but never touches the index set.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        runner = VelocityRunner(root, tmp_path / 'a', RULE, 171, r)
        before = [None if t.idx is None else t.idx.copy() for t in runner.targets]
        s = runner.state
        s['stage'] = 'rewarm'; s['factor'] = 1; s['adapt_done'] = 0; s['epoch'] += 1; runner.kernels[1] = None
        for _ in range(r['adaptation']):
            runner.warm_step()
    assert runner.state['stage'] == 'cooldown' and runner.state['torus_shape'] == shapes
    for x, t in zip(before, runner.targets):
        assert (x is None and t.idx is None) or np.array_equal(x, t.idx)
    runner.log.close()


def test_diagnostics_measure_geometry_without_touching_the_run(prepared, tmp_path):
    import hashlib
    from bsfm.velocity.diagnose import diagnose
    root, basis = prepared
    r = recipe(basis, draws=8)
    run(root, tmp_path / 'd', r, 50)
    digest = lambda: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / 'd').iterdir() if p.is_file()}
    before = digest()
    report = diagnose(root, tmp_path / 'd', RULE, 171, r)
    assert digest() == before                                         # read-only
    assert len(report['widths']) == 4
    for w in report['widths']:
        assert np.isfinite(w['width_ratio_identity']) and w['width_ratio_identity'] >= 1
        assert abs(sum(w['widest_direction'].values()) - 1) < 2e-3         # shares are rounded to 3 decimals
        if 'width_ratio_learned_metric' in w:
            assert w['width_ratio_learned_metric'] >= 1 and w['implied_leapfrogs'] > 0
    ess = report['covariance_ess']
    assert ess['draws'] >= 4 and len(ess['factors']) == 4 and all(f['min_ess'] > 0 for f in ess['factors'])
    assert set(report['production']) == {0, 1, 2, 3}
