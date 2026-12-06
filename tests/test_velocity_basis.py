"""Basis export: the penalty is the true thin-plate bending energy, so lambda means the same on any design."""
import json
import shutil
import numpy as np
import pytest
from bsfm.velocity.geometry import ThinPlateBasis
from bsfm.velocity.prepare_basis import build

pytestmark = pytest.mark.skipif(shutil.which('Rscript') is None, reason='Rscript with mgcv is required')


def field(x):
    return np.sin(3 * x[:, 0]) * np.cos(2 * x[:, 1]) + x[:, 0] * x[:, 1] ** 2


def energy(basis, cells, scale=1.):
    """Bending energy beta' S beta of the least-squares projection of a fixed function."""
    X = np.asarray(basis.raw(cells)) @ basis.UZ
    beta = np.linalg.lstsq(X, field(cells), rcond=None)[0]
    return float(beta @ (basis.S / scale) @ beta)


def test_bending_energy_is_design_invariant(tmp_path):
    rng = np.random.default_rng(3)
    g = (np.arange(20) + .5) / 20 - .5
    designs = {'grid400': np.array([[a, b] for a in g for b in g]) + rng.normal(0, .005, (400, 2)),
               'uniform1000': rng.uniform(-.5, .5, (1000, 2))}
    true, default = {}, {}
    for name, cells in designs.items():
        build(cells, tmp_path / name, k=40)
        basis = ThinPlateBasis(tmp_path / name)
        assert basis.meta['scale_penalty'] is False
        true[name] = energy(basis, cells)
        default[name] = energy(basis, cells, basis.meta['default_penalty_scale'])
    a, b = true.values()
    assert abs(a - b) / max(a, b) < .05                 # same function, same energy, any design
    a, b = default.values()
    assert max(a, b) / min(a, b) > 2                    # mgcv's default scaling is design-dependent


def test_old_scaled_basis_is_refused(tmp_path):
    from pathlib import Path
    src = Path(__file__).parent / 'fixtures' / 'velocity_basis' / 'k16_m3'
    shutil.copytree(src, tmp_path / 'b')
    meta = json.loads((tmp_path / 'b' / 'meta.json').read_text()); meta.pop('scale_penalty')
    (tmp_path / 'b' / 'meta.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='scale.penalty'):
        ThinPlateBasis(tmp_path / 'b')
