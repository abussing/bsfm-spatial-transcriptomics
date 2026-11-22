"""Bounded, single-slot Slurm dispatch. Login-side code uses only stdlib.

The numerical worker imports the separately pinned sampler checkout only on a
compute node. An immutable external plan owns paths, resources and task order.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TERMINAL = {'COMPLETED','FAILED','CANCELLED','TIMEOUT','OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','PREEMPTED','DEADLINE','REVOKED'}

def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p, data):
    p=Path(p);tmp=p.with_suffix('.tmp')
    with open(tmp,'w') as f:
        json.dump(data,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def authenticate(path, expected):
    path=Path(path).resolve()
    if sha(path)!=expected: raise ValueError('Dispatch plan hash mismatch')
    plan=read(path)
    if plan['schema']!='bsfm.panel-dispatch.v1': raise ValueError('Dispatch schema')
    ids=[t['task_id'] for t in plan['tasks']]
    if not ids or len(set(ids))!=len(ids): raise ValueError('Task IDs')
    if plan['poll_seconds']<60: raise ValueError('Do not poll scheduler too frequently')
    if not 0<plan['max_allocations']<=plan['hard_allocation_limit']: raise ValueError('Budget')
    for rec in plan['files']:
        if sha(rec['path'])!=rec['sha256']: raise ValueError('File identity: '+rec['path'])
    for key in ('controller','sampler'):
        repo=plan[key+'_source']
        head=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip()
        dirty=subprocess.check_output(['git','-C',repo,'status','--porcelain'],text=True).strip()
        if head!=plan[key+'_commit'] or dirty: raise ValueError('Clean pinned '+key+' checkout required')
    return plan

def select_task(plan,state):
    if state['reserved_allocations']>=plan['max_allocations']: return None
    for task in plan['tasks']:
        rec=state['tasks'][task['task_id']]
        if rec['status']=='ready' and rec['allocations']<plan['max_allocations_per_task']:
            return task
    return None

def result_status(receipt, review):
    if review: return 'review_required'
    if receipt.get('status')=='complete': return 'complete'
    if receipt.get('status')!='yielded': return 'error'
    end,start=receipt.get('ending_sequence'),receipt.get('starting_sequence')
    if end is None or (start is not None and end<=start): return 'no_progress'
    return 'ready'

def finish(state,active,receipt,review):
    task=state['tasks'][active['task_id']]
    task['status']=result_status(receipt,review)
    task['last_receipt']=receipt
    if task['status'] in ('error','no_progress'): state['infrastructure_errors']+=1
    state['history'].append(dict(active,receipt=receipt,outcome=task['status']))
    state['active']=None

def job_state(job):
    p=subprocess.run(['sacct','-X','-n','-P','-j',str(job),'--format=JobIDRaw,State,ExitCode'],capture_output=True,text=True,timeout=30)
    if p.returncode: raise RuntimeError(p.stderr)
    rows=[r.split('|') for r in p.stdout.splitlines() if r.split('|')[0]==str(job)]
    return rows[-1][1].split()[0].rstrip('+') if rows else 'UNKNOWN'

def submit(plan,state,folder,save_state):
    task=select_task(plan,state)
    if task is None: return False
    taskid=task['task_id'];seq=state['reserved_allocations']+1
    active=dict(task_id=taskid,sequence=seq,status='submitting',job_id=None,
                receipt_pattern=str(folder/'receipts'/'allocation-{job}.json'),submitted=time.time())
    state['reserved_allocations']=seq
    state['tasks'][taskid]['allocations']+=1
    state['active']=active
    save_state()  # A crash or ambiguous sbatch response must NEVER resubmit blindly.
    args=['sbatch','--parsable','--account='+plan['account'],'--partition='+plan['partition'],
          '--nodes=1','--ntasks=1','--gpus=1','--cpus-per-task='+str(plan['cpus']),
          '--mem='+str(plan['memory_gib'])+'G','--time=01:00:00','--signal=B:USR1@180',
          '--job-name='+plan['job_prefix']+str(seq),
          '--output='+str(folder/'logs'/'slurm-%j.out'),'--error='+str(folder/'logs'/'slurm-%j.err'),
          plan['batch_script'],state['plan_sha256'],taskid]
    p=subprocess.run(args,text=True,capture_output=True,timeout=60)
    active.update(stdout=p.stdout,stderr=p.stderr,returncode=p.returncode)
    if p.returncode:
        active['status']='submission_failed';save_state();raise RuntimeError(p.stderr)
    job=p.stdout.strip().split(';')[0]
    if not job.isdigit():
        active['status']='ambiguous_submission';save_state();raise RuntimeError('Unrecognized sbatch response')
    active.update(job_id=int(job),status='submitted');save_state()
    return True

def dispatch(path,expected):
    import fcntl
    plan=authenticate(path,expected);folder=Path(path).resolve().parent
    (folder/'logs').mkdir(exist_ok=True);(folder/'receipts').mkdir(exist_ok=True)
    with open(folder/'controller.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pid=folder/'controller.pid';pid.write_text(str(os.getpid())+'\n')
        statefile=folder/'state.json'
        if statefile.exists():
            state=read(statefile)
            if state['plan_sha256']!=expected: raise ValueError('Dispatch state belongs to another plan')
        else:
            state=dict(plan_sha256=expected,reserved_allocations=0,infrastructure_errors=0,
                       tasks={t['task_id']:dict(status='ready',allocations=0) for t in plan['tasks']},
                       active=plan.get('adopt_active'),history=[],started=time.time())
        def checkpoint():
            state['updated']=time.time();save(statefile,state)
        checkpoint();unknown=0
        while True:
            if (folder/'STOP').exists(): state['status']='user_stop';checkpoint();return
            if time.time()-state['started']>plan['max_controller_days']*86400:
                state['status']='controller_deadline';checkpoint();return
            active=state['active']
            if active:
                if not active.get('job_id'):
                    state['status']='submission_needs_review';checkpoint();return
                status=job_state(active['job_id']);active['scheduler_status']=status
                unknown=unknown+1 if status=='UNKNOWN' else 0
                if unknown>=20: raise RuntimeError('Scheduler cannot locate tracked job')
                if status in TERMINAL:
                    receiptpath=Path(active['receipt_pattern'].format(job=active['job_id']))
                    if receiptpath.exists(): receipt=read(receiptpath)
                    else: receipt=dict(status='error',error='Missing allocation receipt',scheduler_status=status)
                    if receipt.get('task',active['task_id'])!=active['task_id']: raise ValueError('Receipt task mismatch')
                    if status!='COMPLETED': receipt=dict(receipt,status='error',scheduler_status=status)
                    task=next(t for t in plan['tasks'] if t['task_id']==active['task_id'])
                    review=(Path(task['panel'])/'tasks'/active['task_id']/'review-required.json').exists()
                    finish(state,active,receipt,review);checkpoint()
                else:
                    state['status']='waiting_for_job';checkpoint();time.sleep(plan['poll_seconds']);continue
            if state['infrastructure_errors']>=2:
                state['status']='repeated_infrastructure_error';checkpoint();return
            # Cheap metadata gates; no state decoding or numerical work on login.
            for task in plan['tasks']:
                rec=state['tasks'][task['task_id']]
                if rec['status']!='ready': continue
                root=Path(task['panel'])/'tasks'/task['task_id']
                if (root/'review-required.json').exists(): rec['status']='review_required'
                if rec['allocations']>=plan['max_allocations_per_task']: rec['status']='task_allocation_limit'
            if select_task(plan,state) is None:
                state['status']='budget_exhausted' if state['reserved_allocations']>=plan['max_allocations'] else 'no_ready_tasks'
                checkpoint();return
            if sum(p.stat().st_size for p in Path(plan['data_root']).glob('*/tasks/*/commits/*/state.bin'))>plan['max_checkpoint_bytes']:
                state['status']='storage_limit';checkpoint();return
            state['status']='dispatching';checkpoint()
            submit(plan,state,folder,checkpoint)
            time.sleep(plan['poll_seconds'])

def worker(path,expected,taskid):
    plan=authenticate(path,expected);folder=Path(path).resolve().parent
    task=next(t for t in plan['tasks'] if t['task_id']==taskid)
    os.environ.update(JAX_PLATFORMS='cuda,cpu',JAX_ENABLE_X64='true',BSFM_EXPERIMENTAL_CUDA='1',
                      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                      XLA_PYTHON_CLIENT_PREALLOCATE='false',JAX_COMPILATION_CACHE_DIR=plan['compile_cache'])
    sys.path.insert(0,str(Path(plan['sampler_source'])/'src'))
    from bsfm.sampler.panel_run import run
    started=time.monotonic();receipt={}
    try:
        receipt=run(task['panel'],taskid,seconds=plan['session_seconds'],reserve_seconds=plan['reserve_seconds'],
                    execution_commit=plan['sampler_commit'])
    except BaseException as exc:
        receipt=dict(status='error',error_type=type(exc).__name__,error=str(exc));raise
    finally:
        receipt.update(task=taskid,job_id=os.environ['SLURM_JOB_ID'],elapsed_total_seconds=time.monotonic()-started)
        save(folder/'receipts'/('allocation-'+os.environ['SLURM_JOB_ID']+'.json'),receipt)
        print(json.dumps(receipt),flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['dispatch','worker']);a.add_argument('plan');a.add_argument('sha256');a.add_argument('task',nargs='?');args=a.parse_args()
    if args.mode=='worker': worker(args.plan,args.sha256,args.task)
    else: dispatch(args.plan,args.sha256)

if __name__=='__main__': main()
