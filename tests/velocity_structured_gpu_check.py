"""Small GPU plumbing check for structured algebra, followed by actual SIGTERM/resume.

Four-step adaptation is intentionally only a mechanical test. It provides no
acceptance, mixing, or scientific recovery evidence. Existing runs are untouched.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--loading-prior', choices=['original', 'nugget_anchored'], default='original')
    p.add_argument('--orbits', action='store_true')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False)
    if '--xla_gpu_deterministic_ops=true' not in os.environ.get('XLA_FLAGS',''):
        raise ValueError('Start the entire validation process with deterministic GPU operations')
    from bsfm.harmonic.prepare import prepare
    from bsfm.velocity.prepare_basis import build
    from bsfm.velocity.feature import VelocityFeatureRunner
    from test_velocity_feature import recipe
    source=Path(__file__).resolve().parents[1]
    rule=source/'docs/holdouts/s10-grid-20261103/L14_ell14.json'
    root=a.out/'input'; basis=a.out/'basis'
    prepare(root,rule,nside=16)
    build(np.load(root/'data.npz')['slocs'],basis,k=16)
    r=recipe(basis,loading_prior=a.loading_prior,orbit_updates=a.orbits,draws=20,numerical_backend={'platform':'gpu'})
    if not a.orbits:
        r['method_selection']['experimental_components'].remove('loading_paint_orbits')
    if a.loading_prior == 'nugget_anchored':
        r['method_selection']['experimental_components'].append('nugget_anchored_prior')
    r['method_selection']['purpose']='Structured GPU plumbing and bit-identical signal/resume check; not mixing evidence'
    assert r['velocity']['torus_algebra']=='structured'
    recipe_path=a.out/'recipe.json'; recipe_path.write_text(json.dumps(r,indent=2)+'\n')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        VelocityFeatureRunner(root,a.out/'smoke',rule,171,r).run(stop_after=36)
    status=json.loads((a.out/'smoke/status.json').read_text())
    assert status['stage']=='production' and status['retained']>=1,status
    subprocess.run([sys.executable,str(source/'tests/velocity_gpu_resume_check.py'),
        '--checkpoint',str(a.out/'smoke/checkpoint.pkl'),'--root',str(root),'--rule',str(rule),
        '--recipe',str(recipe_path),'--out',str(a.out/'resume'),'--sweeps','4'],check=True)
    resume=json.loads((a.out/'resume/result.json').read_text())
    result=dict(scope=__doc__,production_reached=True,resume=resume,passed=bool(resume['bit_identical']))
    (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)
    assert result['passed'],'GPU resume was not bit-identical; do not certify'


if __name__=='__main__': main()
