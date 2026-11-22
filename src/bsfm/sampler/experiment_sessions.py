"""Immutable, indexed diagnostic sessions; reuse canonical storage primitives.

This is a persistence/controller layer, not a statistical sampler. A scientific
backend must authenticate and encode ALL Gibbs, RNG, tuning and adaptation state.
"""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import csv
import json
import os
from pathlib import Path
import re
import signal
import tempfile
import time
import uuid

from .checkpoint_contract import digest
from .run_storage import (safe, writer, owns_publication, write_json, read_json,
                          file_record, publish, advisory)

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}\Z")
_PHASES = {"initialization", "provisional_adaptation", "final_adaptation",
           "settling", "evaluation", "recovery", "complete"}


def name(value):
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError("Unsafe experiment identifier")
    return value


def _sync(directory):
    if os.name == "posix":
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try: os.fsync(fd)
        finally: os.close(fd)


def validate_panel(spec):
    if set(spec) != {"schema", "panel_id", "identity", "tasks"}:
        raise ValueError("Explicit experiment specification required")
    if spec["schema"] != "bsfm.indexed-experiment.v1":
        raise ValueError("Unknown experiment schema")
    name(spec["panel_id"])
    identity = spec["identity"]
    for key, length in (("source_commit",40), ("environment_sha256",64),
                        ("inputs_sha256",64), ("scoring_sha256",64)):
        if not re.fullmatch("[0-9a-f]{%d}" % length, identity.get(key,"")):
            raise ValueError("Missing identity: " + key)
    if not isinstance(spec["tasks"], list) or not spec["tasks"]:
        raise ValueError("Explicit tasks required")
    ids=set(); pairs=set()
    for task in spec["tasks"]:
        if set(task) != {"task_id", "configuration_id", "chain_id", "recipe"}:
            raise ValueError("Task requires explicit configuration, chain and recipe")
        for key in ("task_id", "configuration_id", "chain_id"): name(task[key])
        if task["task_id"] in ids: raise ValueError("Duplicate task")
        ids.add(task["task_id"])
        pair=(task["configuration_id"],task["chain_id"])
        if pair in pairs: raise ValueError("Duplicate configuration/chain")
        pairs.add(pair)
        if not isinstance(task["recipe"], dict) or not task["recipe"]:
            raise ValueError("Empty recipe")
    digest(spec)  # rejects nonfinite or non-JSON data
    return spec


def initialize_panel(root, spec):
    spec=validate_panel(spec); root=safe(root)
    with writer(root):
        path=root/"experiment.json"
        if path.exists():
            if read_json(path) != spec: raise ValueError("Frozen experiment changed")
        else:
            tmp=root/(".spec-"+uuid.uuid4().hex)
            write_json(tmp,spec); publish(tmp,path); _sync(root)
        (root/"tasks").mkdir(exist_ok=True)
    return root


def progress(phase, *, epoch=0, sweep=0, factor=None, adaptation_step=0, block=None, subcycle=None):
    value=dict(phase=phase,epoch=epoch,sweep=sweep,factor=factor,
               adaptation_step=adaptation_step)
    if block is not None:value["block"]=block
    if subcycle is not None:value["subcycle"]=subcycle
    validate_progress(value)
    return value


def validate_progress(value):
    required={"phase","epoch","sweep","factor","adaptation_step"}
    if not required<=set(value) or set(value)-required-{"block","subcycle"}:
        raise ValueError("Incomplete progress cursor")
    if "block" in value:name(value["block"])
    if "subcycle" in value and (type(value["subcycle"]) is not int or value["subcycle"]<0):raise ValueError("Invalid subcycle")
    if value["phase"] not in _PHASES: raise ValueError("Unknown phase")
    for k in ("epoch","sweep","adaptation_step"):
        if type(value[k]) is not int or value[k]<0: raise ValueError("Invalid cursor")
    if value["factor"] is not None and (type(value["factor"]) is not int or value["factor"]<0):
        raise ValueError("Factor is zero-based or null")


class TaskStore:
    def __init__(self, panel_root, task_id):
        self.panel=safe(panel_root)
        self.spec=validate_panel(read_json(self.panel/"experiment.json"))
        self.spec_hash=digest(self.spec)
        tasks={x["task_id"]:x for x in self.spec["tasks"]}
        self.task=tasks[name(task_id)]
        self.task_hash=digest(self.task)
        self.root=safe(self.panel/"tasks"/task_id)
        self._head_ready=False
        self._head=None

    @contextmanager
    def lock(self):
        with writer(self.root):
            for sub in ("commits","attempts","sessions"):
                (self.root/sub).mkdir(exist_ok=True)
            self._head_ready=False
            try:
                yield self
            finally:
                self._head_ready=False
                self._head=None

    def _owned(self):
        if not owns_publication(self.root,self.root):
            raise RuntimeError("Task writer lock required")

    def latest(self, *, verify_payloads=True):
        """Scan immutable receipts; index.json is never continuation authority."""
        base=self.root/"commits"
        if not base.exists(): return None
        previous=None; head=None
        for seq,path in enumerate(sorted(base.iterdir())):
            safe(path)
            if path.name != f"{seq:012d}" or not path.is_dir():
                raise ValueError("Non-contiguous commit sequence")
            row=read_json(path/"receipt.json")
            unsigned={k:v for k,v in row.items() if k!="sha256"}
            if row.get("sha256") != digest(unsigned): raise ValueError("Receipt hash")
            if (row["sequence"]!=seq or row["previous_sha256"]!=previous
                    or row["experiment_sha256"]!=self.spec_hash
                    or row["task_sha256"]!=self.task_hash):
                raise ValueError("Commit identity/chronology mismatch")
            validate_progress(row["progress"])
            if verify_payloads:
                for filename in ("state.bin","metrics.json"):
                    if file_record(path/filename)!=row["files"][filename]:
                        raise ValueError("Checkpoint/metric hash mismatch")
            if head and (row["progress"]["sweep"]<head["progress"]["sweep"]
                         or row["progress"]["epoch"]<head["progress"]["epoch"]
                         or head["progress"]["phase"]=="complete"):
                raise ValueError("Progress regression")
            previous=row["sha256"]; head=row
        if verify_payloads and owns_publication(self.root,self.root):
            self._head=deepcopy(head)
            self._head_ready=True
        return head

    def _commit_head(self):
        """One full audit per writer lease, then constant-size predecessor checks.

        Published directories are immutable and this lease is the only writer.
        Historical damage is detected by the full audit at every resume, not by
        quadratic rescanning after each bounded numerical unit.
        """
        self._owned()
        if not self._head_ready:
            self.latest()
        head=self._head
        seq=0 if head is None else head['sequence']+1
        if head is not None:
            path=self.root/'commits'/f"{head['sequence']:012d}"/'receipt.json'
            if read_json(path)!=head:
                self._head_ready=False
                raise ValueError('Current receipt changed during writer lease')
        if safe(self.root/'commits'/f'{seq:012d}').exists():
            self._head_ready=False
            raise ValueError('Unexpected successor during writer lease')
        return deepcopy(head)

    def load(self, head, decode):
        path=self.root/"commits"/f'{head["sequence"]:012d}'/"state.bin"
        if file_record(path)!=head["files"]["state.bin"]: raise ValueError("State hash")
        return decode(path.read_bytes(),head["progress"])

    def commit(self, expected, payload, cursor, metrics, *, validate, session_id, fault=lambda _:None):
        """Publish state and metrics together, or neither; orphan attempts ignored."""
        self._owned(); name(session_id); validate_progress(cursor)
        if not isinstance(payload,bytes): raise TypeError("Serialized state bytes required")
        head=self._commit_head()
        actual=None if head is None else head["sha256"]
        if actual!=expected: raise ValueError("Stale predecessor")
        if head and (cursor["sweep"]<head["progress"]["sweep"]
                     or cursor["epoch"]<head["progress"]["epoch"]
                     or head["progress"]["phase"]=="complete"):
            raise ValueError("Progress regression")
        validate(payload,cursor)  # independent scientific decoder, before publication
        seq=0 if head is None else head["sequence"]+1
        # If publication is interrupted, the next attempt must re-audit disk.
        self._head_ready=False
        temp=Path(tempfile.mkdtemp(prefix="pending-",dir=self.root/"attempts"))
        with (temp/"state.bin").open("xb") as f:
            f.write(payload); f.flush(); os.fsync(f.fileno())
        write_json(temp/"metrics.json",metrics)
        fault("after_payload")
        row=dict(schema="bsfm.experiment-boundary.v1",sequence=seq,
                 experiment_sha256=self.spec_hash,task_sha256=self.task_hash,
                 previous_sha256=actual,progress=cursor,session_id=session_id,
                 files={n:file_record(temp/n) for n in ("state.bin","metrics.json")})
        row["sha256"]=digest(row)
        write_json(temp/"receipt.json",row); _sync(temp)
        fault("before_publish")
        publish(temp,self.root/"commits"/f"{seq:012d}"); _sync(self.root/"commits")
        fault("after_publish")
        advisory(self.root/"index.json",row)
        self._head=deepcopy(row)
        self._head_ready=True
        return row


@dataclass
class Boundary:
    payload: bytes
    cursor: dict
    metrics: dict


class SessionBudget:
    def __init__(self, seconds, reserve_seconds, *, clock=time.monotonic):
        if reserve_seconds<0 or (seconds is not None and not reserve_seconds<seconds):
            raise ValueError("Invalid session budget")
        self.clock=clock; self.started=clock()
        self.deadline=None if seconds is None else self.started+seconds
        self.reserve=reserve_seconds; self.stop_requested=False
    def request_stop(self,*_): self.stop_requested=True
    def can_start(self, predicted_seconds):
        if not isinstance(predicted_seconds,(int,float)) or not 0<predicted_seconds<float('inf'):
            raise ValueError("Positive conservative next-unit estimate required")
        return not self.stop_requested and (self.deadline is None or
            self.clock()+predicted_seconds+self.reserve<self.deadline)
    @contextmanager
    def signals(self):
        old={}
        try:
            for n in ("SIGUSR1","SIGTERM","SIGINT"):
                if hasattr(signal,n):
                    sig=getattr(signal,n);old[sig]=signal.signal(sig,self.request_stop)
            yield self
        finally:
            for sig,handler in old.items(): signal.signal(sig,handler)


def run_session(store, backend, *, seconds, reserve_seconds, session_id=None, clock=time.monotonic, execution_provenance=None):
    """Backend performs bounded scientific units, each ending at a safe cursor.

    authenticate(spec, task), initial(), decode(bytes,cursor), advance(state,cursor),
    estimate_seconds(state,cursor) are required. initial/advance return Boundary.
    Resume never calls initial. Checkpoint validation includes every required RNG.
    """
    sid=session_id or ("session-"+uuid.uuid4().hex)
    budget=SessionBudget(seconds,reserve_seconds,clock=clock)
    with store.lock(),budget.signals():
        backend.authenticate(store.spec,store.task)
        if (store.root/'review-required.json').exists():
            raise RuntimeError('Recorded numerical/backend failure requires explicit review; not a wall-time resume')
        tick=clock()
        head=store.latest(); state=None
        timings=dict(history_validation_seconds=clock()-tick,advance_seconds=0.,
                     publication_seconds=0.,restore_seconds=0.,final_audit_seconds=0.)
        start=head
        receipt=dict(session_id=sid,slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                     starting_sequence=None if start is None else start["sequence"],
                     status="running",seconds=seconds,reserve_seconds=reserve_seconds)
        receipt["execution_provenance"]=execution_provenance
        receipt["timings"]=timings
        path=store.root/"sessions"/(name(sid)+".json")
        if path.exists(): raise ValueError("Session id already used")
        advisory(path,receipt)
        try:
            if head is not None:
                tick=clock();state=store.load(head,backend.decode)
                timings["restore_seconds"]+=clock()-tick
            while head is None or head["progress"]["phase"]!="complete":
                cursor=None if head is None else head["progress"]
                estimate=backend.estimate_seconds(state,cursor)
                if not budget.can_start(estimate):
                    receipt["status"]="yielded";break
                tick=clock()
                bound=backend.initial() if head is None else backend.advance(state,cursor)
                metrics=dict(bound.metrics,session_unit_seconds=clock()-tick)
                timings["advance_seconds"]+=metrics["session_unit_seconds"]
                tick=clock()
                head=store.commit(None if head is None else head["sha256"],bound.payload,
                    bound.cursor,metrics,validate=backend.decode,session_id=sid)
                timings["publication_seconds"]+=clock()-tick
                # Continue from exactly the serialized state; flush accelerator work
                # before encoding, and include serialization cost in session timing.
                tick=clock();state=store.load(head,backend.decode)
                timings["restore_seconds"]+=clock()-tick
            else: receipt["status"]="complete"
        except BaseException as exc:
            receipt.update(status="error",error_type=type(exc).__name__,error=str(exc))
            advisory(store.root/'review-required.json',dict(receipt))
            raise
        finally:
            # Re-scan: publication may have succeeded before an interruption.
            tick=clock();end=store.latest(verify_payloads=False)
            timings["final_audit_seconds"]+=clock()-tick
            receipt.update(ending_sequence=None if end is None else end["sequence"],
                           elapsed_seconds=clock()-budget.started)
            advisory(path,receipt)
        return receipt


def rebuild_index(root):
    """Read-only view of each chain; shared CSV never decides what to resume."""
    root=safe(root);spec=validate_panel(read_json(root/"experiment.json"));rows=[]
    for task in spec["tasks"]:
        store=TaskStore(root,task["task_id"]);head=store.latest()
        row={k:task[k] for k in ("task_id","configuration_id","chain_id")}
        row.update(status="not_started" if head is None else head["progress"]["phase"],
                   sequence=None if head is None else head["sequence"],
                   checkpoint=None if head is None else str(store.root/"commits"/f'{head["sequence"]:012d}'/"state.bin"),
                   sha256=None if head is None else head["sha256"])
        if head: row.update(head["progress"])
        if (store.root/'review-required.json').exists():row['status']='review_required'
        rows.append(row)
    return rows


def main():
    import argparse
    parser=argparse.ArgumentParser(description="Inspect authenticated experiment progress; does not submit jobs")
    parser.add_argument("panel");parser.add_argument("--csv",action="store_true")
    args=parser.parse_args();rows=rebuild_index(args.panel)
    if args.csv:
        import sys
        keys=sorted({k for r in rows for k in r});w=csv.DictWriter(sys.stdout,fieldnames=keys)
        w.writeheader();w.writerows(rows)
    else: print(json.dumps(rows,indent=2))

if __name__=="__main__":main()
