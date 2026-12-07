"""Fork a trusted settled checkpoint for an explicit adaptation-start experiment.

This is a new experiment with recorded ancestry, NOT a source-drift resume.
The source checkpoint must be at the beginning of final adaptation, before any
of its kernels were created. Its provisional metrics come from its own events.
No truth files are read. Both arms keep the source model and settling unchanged.
"""
import argparse
import copy
import hashlib
import json
import pickle
import signal
from pathlib import Path
import numpy as np
from ..harmonic import run as hr
from .feature import VelocityFeatureRunner


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fork(root, out, rule, recipe, source, events):
    record = recipe['fork_initialization']
    for path, name in ((source, 'checkpoint_sha256'), (events, 'events_sha256')):
        if sha(path) != record[name]: raise ValueError('Source hash mismatch: ' + name)
    old = pickle.loads(source.read_bytes())  # trusted, hash-pinned self-created checkpoint only
    s = old['state']; ident = old['identity']
    if ident['model'] != 'velocity' or s['stage'] != 'final_adapt' or s['adapt_done'] != 0 or s['factor'] != 0:
        raise ValueError('Expected the untouched start of final adaptation')
    if any(k is not None for k in old['kernels']):
        raise ValueError('Source already has a final-adaptation kernel')
    original = copy.deepcopy(ident['recipe'])
    original['velocity'].setdefault('torus_algebra', 'features')
    allowed = {'adaptation_start', 'draws', 'maximum_sweeps', 'method_selection', 'fork_initialization'}
    if {k:v for k,v in recipe.items() if k not in allowed} != {k:v for k,v in original.items() if k not in allowed}:
        raise ValueError('Comparison changed more than adaptation start and declared run length')
    if (out / 'checkpoint.pkl').exists():
        return VelocityFeatureRunner(root, out, rule, ident['seed'], recipe)
    if out.exists() and any(out.iterdir()): raise ValueError('New arm requires an empty directory')
    runner = VelocityFeatureRunner(root, out, rule, ident['seed'], recipe)
    if runner.identity['inputs'] != ident['inputs']:
        raise ValueError('Input hashes differ from source checkpoint')
    runner.state = copy.deepcopy(s)
    runner.state['seconds'] = 0.; runner.state['checkpoints'] = 0
    runner.rng.bit_generator.state = old['rng']
    runner.gauge.bit_generator.state = old['gauge_rng']
    np.random.set_state(old['numpy_rng'])
    if recipe.get('adaptation_start', 'identity') == 'previous':
        finished = {}
        for line in events.read_text().splitlines():
            e = json.loads(line)
            if e['event'] == 'adaptation_complete' and e['stage'] == 'provisional':
                if e['factor'] in finished: raise ValueError('Ambiguous provisional metric')
                finished[e['factor']] = e
        if set(finished) != set(range(runner.k)): raise ValueError('Missing provisional metrics')
        runner.state['adaptation_initial'] = [dict(covariance=np.asarray(finished[j]['metric']),
                                                  step_size=float(finished[j]['step'])) for j in range(runner.k)]
    runner.emit('comparison_fork', ancestry=record, source_seconds=s['seconds'],
                source_sweep=s['sweeps'], adaptation_start=recipe.get('adaptation_start', 'identity'),
                same_state_and_rng=True, truth_access=False)
    runner.save_audit('comparison_start')
    runner.checkpoint('ready')
    return runner


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'out', 'rule', 'recipe', 'source', 'events'):
        p.add_argument('--' + key, type=Path, required=True)
    a = p.parse_args()
    signal.signal(signal.SIGTERM, hr.stop_handler); signal.signal(signal.SIGUSR1, hr.stop_handler)
    fork(a.root, a.out, a.rule, json.loads(a.recipe.read_text()), a.source, a.events).run()


if __name__ == '__main__': main()
