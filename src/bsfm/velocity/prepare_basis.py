"""Build the mgcv thin-plate velocity basis for a prepared root (experimental).

Writes the observed cell coordinates and a seeded set of interior test points, runs
export_basis.R (mgcv smoothCon, bs="tp"), and admits the basis only if the Python
evaluation reproduces mgcv's PredictMat at the test points. The basis depends on the cell
design (knot placement and mgcv's penalty scaling), so it is built once per root and its
files are pinned in the run identity.

    python -m bsfm.velocity.prepare_basis --root ROOT --out BASIS_DIR [--k 40 --m 3]
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np
from .geometry import ThinPlateBasis, _read

SCRIPT = Path(__file__).with_name('export_basis.R')
FILES = ('cells.csv', 'Xu.csv', 'UZ.csv', 'S.csv', 'shift.txt', 'meta.json')


def _write_xy(path, xy):
    np.savetxt(path, xy, delimiter=',', header='x,y', comments='', fmt='%.17g')


def build(slocs, out, *, k=40, m=3, max_knots=2000, seed=0, tolerance=1e-9):
    out = Path(out)
    if (out / 'basis.json').exists():
        raise FileExistsError('Never overwrite an admitted basis')
    out.mkdir(parents=True, exist_ok=True)
    s = np.asarray(slocs, float)
    lo, hi = s.min(0), s.max(0)
    test = np.random.default_rng(seed).uniform(lo + .05 * (hi - lo), hi - .05 * (hi - lo), (50, 2))
    _write_xy(out / 'cells.csv', s)
    _write_xy(out / 'test_points.csv', test)
    subprocess.run(['Rscript', str(SCRIPT), str(out / 'cells.csv'), str(out / 'test_points.csv'), str(out),
                    str(k), str(m), str(max_knots)], check=True)
    basis = ThinPlateBasis(out)
    error = float(np.max(np.abs(np.asarray(basis.raw(test)) @ basis.UZ - _read(out / 'predictmat.csv'))))
    if not error < tolerance:
        raise RuntimeError(f'Python basis does not reproduce mgcv PredictMat (max error {error:.3g})')
    record = dict(status='admitted', k=k, m=m, max_knots=max_knots, test_seed=seed,
                  predictmat_max_error=error, coefficients_per_component=basis.q,
                  penalized=basis.n_penalized, quadratic=basis.n_quadratic,
                  sha256={f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in FILES})
    (out / 'basis.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def main():
    a = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    a.add_argument('--root', type=Path, required=True)
    a.add_argument('--out', type=Path, required=True)
    a.add_argument('--k', type=int, default=40)
    a.add_argument('--m', type=int, default=3)
    a.add_argument('--max-knots', type=int, default=2000)
    args = a.parse_args()
    slocs = np.load(args.root / 'data.npz', allow_pickle=False)['slocs']
    print(json.dumps(build(slocs, args.out, k=args.k, m=args.m, max_knots=args.max_knots)), flush=True)


if __name__ == '__main__':
    main()
