"""Resumable covariance assessment of immutable diagnostic checkpoints.

Read-only with respect to sampler state. No change to any sampler RNG or target.
"""
import json,os,tempfile,time
from pathlib import Path
import numpy as np
from .checkpoint_contract import digest
from .contracts import logical_hash
from .covariance_scoring import ConditionalCovariance,rademacher_probes,probe_recovery,interval_summary
from .run_storage import safe,writer,file_record,read_json,advisory


def load_bank(recipe, target):
    rec=recipe['bank']
    if file_record(rec['path'])!={k:rec[k] for k in ('bytes','sha256')}:
        raise ValueError('Scoring bank changed')
    with np.load(rec['path'],allow_pickle=False) as z:bank={k:z[k].copy() for k in z.files}
    if {k:logical_hash(v) for k,v in bank.items()}!=recipe['array_hashes']:
        raise ValueError('Scoring bank array mismatch')
    for a,b in [('cell_names','cell_names'),('gene_names','gene_names'),('cell_type','cell_id')]:
        if not np.array_equal(bank[a],target.inputs.arrays[b]):raise ValueError('Scoring order mismatch')
    if tuple(bank['shape'])!=(len(bank['cell_names']),len(bank['gene_names'])):
        raise ValueError('Scoring dimensions')
    return bank


def score_endpoint(target, endpoint, bank):
    """Use the canonical per-draw features; alpha is applied exactly once."""
    fs=tuple(np.asarray(target.features(p)[2]) for p in endpoint.positions)
    s=endpoint.state
    cov=ConditionalCovariance(s.loading,s.alpha,s.zeta,fs,target.inputs.arrays['cell_id'])
    z=rademacher_probes(tuple(bank['shape']),int(bank['probe_seed']),bank['probe_ids'])
    actions=cov.apply(z)
    blocks=cov.mean_cell_blocks();nq=int(bank['quadratic_count'])
    values=np.concatenate([cov.entries(bank['entries']),blocks[tuple(bank['block_indices'].T)],
                           np.sum(z[:,:,:nq]*actions[:,:,:nq],axis=(0,1))/np.prod(cov.shape)])
    if values.shape!=bank['truth_values'].shape:raise ValueError('Functional bank shape')
    return actions,values


class ScoreAccumulator:
    def __init__(self, identity, bank):
        self.identity=identity;self.bank=bank;self.records=[];self.values=[]
        self.sum_actions=np.zeros_like(bank['truth_actions']);self.seconds=0.
    def add(self, record, actions, values):
        required={'sequence','receipt_sha256','epoch','sweep','scope'}
        if (set(record)!=required or type(record['sequence']) is not int
                or (self.records and record['sequence']<=self.records[-1]['sequence'])):
            raise ValueError('Ordered unique draw receipts required')
        if (actions.shape!=self.sum_actions.shape or values.shape!=self.bank['truth_values'].shape
                or not np.isfinite(actions).all() or not np.isfinite(values).all()):
            raise ValueError('Finite matching scores required')
        self.sum_actions+=actions;self.records.append(dict(record));self.values.append(values.copy())
    def save(self,path):
        path=safe(path)
        arrays=dict(sum_actions=self.sum_actions,values=np.asarray(self.values).reshape(len(self.records),-1)
                    if self.records else np.empty((0,len(self.bank['truth_values']))))
        meta=dict(schema='bsfm.covariance-accumulator.v1',identity=self.identity,
                  records=self.records,seconds=self.seconds,arrays={k:logical_hash(v) for k,v in arrays.items()})
        meta['sha256']=digest(meta);arrays['metadata']=np.array(json.dumps(meta,sort_keys=True))
        fd,tmp=tempfile.mkstemp(prefix='.score-',dir=path.parent)
        with os.fdopen(fd,'wb') as f:
            np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    @classmethod
    def load(cls,path,identity,bank):
        with np.load(safe(path),allow_pickle=False) as z:
            meta=json.loads(str(z['metadata']));arrays={k:z[k].copy() for k in ('sum_actions','values')}
        sha=meta.pop('sha256')
        if (digest(meta)!=sha or meta['schema']!='bsfm.covariance-accumulator.v1' or meta['identity']!=identity
                or {k:logical_hash(v) for k,v in arrays.items()}!=meta['arrays']):
            raise ValueError('Scoring checkpoint identity/hash mismatch')
        out=cls(identity,bank);out.records=meta['records'];out.seconds=meta['seconds']
        out.sum_actions=arrays['sum_actions'];out.values=list(arrays['values'])
        if (out.sum_actions.shape!=bank['truth_actions'].shape
                or arrays['values'].shape!=(len(out.records),len(bank['truth_values']))
                or any(b['sequence']<=a['sequence'] for a,b in zip(out.records,out.records[1:]))):
            raise ValueError('Scoring checkpoint dimensions/order')
        return out
    def summary(self):
        if not self.records:return dict(status='no_evaluation_draws',draws=0)
        intervals=interval_summary(np.asarray(self.values),self.bank['truth_values'])
        mean=self.sum_actions/len(self.records)
        covariance=(dict(status='undefined_zero_covariance_on_probe_bank')
                    if np.sum(self.bank['truth_actions']**2)==0 or np.sum(mean**2)==0
                    else probe_recovery(self.bank['truth_actions'],mean))
        return dict(status='scored',draws=len(self.records),scoring_seconds=self.seconds,
            covariance=covariance,
            intervals=[{k:v for k,v in x.items() if k not in ('lower','upper')} for x in intervals],
            epochs=sorted({r['epoch'] for r in self.records}),
            interpretation='Adaptive algorithm output unless separately specified frozen segments; intervals are descriptive, not certified calibration.')


def score_task(panel,task_id,output,*,scoring_recipe,max_draws=None,relocations=None):
    """Snapshot immutable commits; resume by receipt, not a mutable CSV index."""
    from .experiment_sessions import TaskStore
    from .run_inputs import load_inputs,authenticate_files
    from .flat_control import FlatTarget
    from .panel_backend import PanelBackend
    if max_draws is not None and (type(max_draws) is not int or max_draws<1):raise ValueError('Positive draw batch required')
    store=TaskStore(panel,task_id);identity=store.spec['identity']
    recipe=read_json(scoring_recipe)
    if digest(recipe)!=identity['scoring_sha256']:raise ValueError('Scoring recipe differs from frozen panel')
    relocations={} if relocations is None else relocations
    def relocate(rec):return dict(rec,path=relocations.get(rec['path'],rec['path']))
    inp=relocate(identity['input_recipe']);authenticate_files({'input_recipe':inp})
    ir=read_json(inp['path'])
    target,loading,eta,_=load_inputs({k:relocate(v) for k,v in ir['files'].items()},ir['factor_ids'],dataset_recipe=ir['dataset_recipe'])
    if ir['model']=='flat':target=FlatTarget(target.inputs,target.geometry,target.rule,factor_ids=target.factor_ids,range_prior=ir['flat_range_prior'])
    backend=PanelBackend(target,loading,eta,store.task['recipe'],authenticate=lambda *_:None)
    backend.authenticate(store.spec,store.task);bank=load_bank(dict(recipe,bank=relocate(recipe['bank'])),target)
    bind=dict(panel=store.spec_hash,task=store.task_hash,scoring=digest(recipe),target=target.identity)
    head=store.latest();selected=[]
    for seq in range(0 if head is None else head['sequence']+1):
        folder=store.root/'commits'/f'{seq:012d}';metrics=read_json(folder/'metrics.json')
        if not metrics.get('retained'):continue
        row=read_json(folder/'receipt.json')
        record=dict(sequence=seq,receipt_sha256=row['sha256'],epoch=metrics.get('epoch',0),sweep=metrics['sweep'],
                    scope=metrics.get('sampling_scope','diagnostic_unspecified'))
        selected.append((row,record))
    output=safe(output)
    with writer(output):
        path=output/'scoring.npz';acc=ScoreAccumulator.load(path,bind,bank) if path.exists() else ScoreAccumulator(bind,bank)
        if acc.records!=[r for _,r in selected[:len(acc.records)]]:raise ValueError('Scored draws no longer match immutable input')
        pending=selected[len(acc.records):]
        if max_draws is not None:pending=pending[:max_draws]
        for offset,(row,record) in enumerate(pending,1):
            tick=time.monotonic();endpoint,_,_=store.load(row,backend.decode)
            actions,values=score_endpoint(target,endpoint,bank);acc.add(record,actions,values)
            acc.seconds+=time.monotonic()-tick
            if offset%10==0:acc.save(path)
        acc.save(path)
        report=acc.summary();report.update(identity=bind,checkpoint=file_record(path))
        advisory(output/'summary.json',report)
    return report


def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('panel');ap.add_argument('task');ap.add_argument('output');ap.add_argument('--scoring-recipe',required=True)
    ap.add_argument('--max-draws',type=int);ap.add_argument('--relocations')
    a=ap.parse_args()
    print(json.dumps(score_task(a.panel,a.task,a.output,scoring_recipe=a.scoring_recipe,max_draws=a.max_draws,
        relocations=None if a.relocations is None else read_json(a.relocations)),indent=2))

if __name__=='__main__':main()
