"""Real SIGTERM/resume check on a private copy of a retained-phase checkpoint.

The existing smoke run is read-only. Only a few production sweeps are repeated;
there is no second warmup. Run first normally, then in a new output directory
with deterministic GPU flags if equality fails. This is a command-line check,
not an automatically collected pytest test.
"""
import argparse
import dataclasses
import json
import os
import pickle
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def differences(a,b,path='state'):
    if isinstance(a,np.ndarray):
        if not isinstance(b,np.ndarray) or a.shape!=b.shape or not np.array_equal(a,b,equal_nan=True):
            return [path]
        return []
    if isinstance(a,np.random.Generator):return differences(a.bit_generator.state,b.bit_generator.state,path)
    if dataclasses.is_dataclass(a):return differences(dataclasses.asdict(a),dataclasses.asdict(b),path)
    if isinstance(a,dict):
        if set(a)!=set(b):return [path+':keys']
        return sum((differences(a[k],b[k],path+'.'+str(k)) for k in a),[])
    if isinstance(a,(tuple,list)):
        if len(a)!=len(b):return [path+':length']
        return sum((differences(x,y,path+'.'+str(i)) for i,(x,y) in enumerate(zip(a,b))),[])
    if hasattr(a,'__dict__'):return differences(vars(a),vars(b),path)
    try:
        if a==b or (isinstance(a,float) and np.isnan(a) and np.isnan(b)):return []
    except (ValueError,TypeError):pass
    return [path]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('checkpoint','root','rule','recipe','out'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--seed',type=int,default=171)
    p.add_argument('--sweeps',type=int,default=4)
    a=p.parse_args()
    before=pickle.loads(a.checkpoint.read_bytes())
    assert before['state']['stage']=='production','Choose a production checkpoint'
    a.out.mkdir(parents=True,exist_ok=False)
    base_sweep=before['state']['sweeps']
    count=a.sweeps
    # The strict receipt distinguishes a CLI class (__main__) from the same
    # class imported by a validation harness. Recreate the saved entry point;
    # never edit the receipt or relax source/input/recipe identity checks.
    implementation=before['identity']['method_selection']['implementation']
    if implementation=='__main__.VelocityFeatureRunner':
        entry=['-m','bsfm.velocity.feature']
    elif implementation=='bsfm.velocity.feature.VelocityFeatureRunner':
        entry=['-c','from bsfm.velocity.feature import main; main()']
    else:
        raise ValueError('Unsupported saved runner entry point: '+implementation)
    cmd=[sys.executable,*entry,'--root',str(a.root),
         '--rule',str(a.rule),'--seed',str(a.seed),'--recipe',str(a.recipe)]
    for branch in ('uninterrupted','interrupted'):
        d=a.out/branch;d.mkdir();shutil.copy2(a.checkpoint,d/'checkpoint.pkl')
    with (a.out/'control.log').open('w') as log:
        subprocess.run(cmd+['--out',str(a.out/'uninterrupted'),'--stop-after',str(count)],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    d=a.out/'interrupted'
    with (a.out/'interrupt.log').open('w') as log:
        child=subprocess.Popen(cmd+['--out',str(d)],stdout=log,stderr=subprocess.STDOUT)
        sent=False;deadline=time.monotonic()+1200
        while child.poll() is None:
            if time.monotonic()>deadline:
                child.send_signal(signal.SIGTERM);child.wait(timeout=180)
                raise TimeoutError('Bounded resume check timed out')
            status=d/'status.json'
            if status.exists():
                s=json.loads(status.read_text())
                if s['stage']=='production' and s['sweeps']>=base_sweep+1:
                    child.send_signal(signal.SIGTERM);sent=True;break
            time.sleep(.05)
        child.wait(timeout=180)
    assert sent,'Child ended before a production SIGTERM could be sent'
    cut=pickle.loads((d/'checkpoint.pkl').read_bytes())
    assert cut['state']['stage']=='production','Resume test encountered rewarm; report separately'
    done=cut['state']['sweeps']-base_sweep
    assert 1<=done<count,dict(completed=done,target=count)
    with (a.out/'resume.log').open('w') as log:
        subprocess.run(cmd+['--out',str(d),'--stop-after',str(count-done)],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    x=pickle.loads((a.out/'uninterrupted/checkpoint.pkl').read_bytes())
    y=pickle.loads((d/'checkpoint.pkl').read_bytes())
    for v in (x,y):
        for k in ('seconds','checkpoints'):v['state'].pop(k,None)
    diff=differences(x,y)
    report=dict(bit_identical=not diff,differing_paths=diff,starting_sweep=base_sweep,
                compared_sweeps=count,signal_sent='SIGTERM',sweeps_before_interruption=done,
                ignored_fields=['state.seconds','state.checkpoints'],
                XLA_FLAGS=os.environ.get('XLA_FLAGS'),CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    (a.out/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()
