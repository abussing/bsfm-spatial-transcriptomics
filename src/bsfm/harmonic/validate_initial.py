"""Integration checks for the optional flat-to-harmonic start, no truth needed."""
import argparse
import json
import pickle
from pathlib import Path
import numpy as np
from .initialize import STATE_KEYS,read_initial
from .run import Runner
from .prepare import json_write


def check(root,rule,initial,out):
    recipe=dict(provisional=4,settle=2,adaptation=4,draws=2,depth=3,
                window=25,cooldown=25,maximum_sweeps=30,audit_stages=True)
    expected=dict(np.load(initial))
    a=Runner(root,out/'uninterrupted',rule,'harmonic',171,recipe,initial)
    for key in STATE_KEYS:np.testing.assert_array_equal(a.state[key],expected[key])
    assert all(k is None for k in a.kernels)
    a.run(stop_after=36)
    b=Runner(root,out/'resumed',rule,'harmonic',171,recipe,initial);b.run(stop_after=17)
    b=Runner(root,out/'resumed',rule,'harmonic',171,recipe,initial);b.run(stop_after=19)
    x=pickle.loads((out/'uninterrupted/checkpoint.pkl').read_bytes())
    y=pickle.loads((out/'resumed/checkpoint.pkl').read_bytes())
    for key in STATE_KEYS:np.testing.assert_array_equal(x['state'][key],y['state'][key],err_msg=key)
    assert x['rng']==y['rng'] and x['gauge_rng']==y['gauge_rng']
    for akey,bkey in zip(x['numpy_rng'],y['numpy_rng']):np.testing.assert_array_equal(akey,bkey)
    # Verify observation/hash binding fails closed before importing state.
    wrong=dict(x['identity']['inputs']);wrong['data.npz']='wrong'
    try:read_initial(initial,wrong,'harmonic')
    except ValueError:pass
    else:raise AssertionError('Initializer accepted changed observations')
    result=dict(status='passed',initial_state_exact=True,old_tuning_discarded=True,
                continuation_state_and_rng_exact=True,changed_input_rejected=True,
                matched_transitions=36,truth_read=False)
    json_write(out/'validation.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('root','rule','initial','out'):p.add_argument('--'+key,type=Path,required=True)
    a=p.parse_args();check(a.root,a.rule,a.initial,a.out)
