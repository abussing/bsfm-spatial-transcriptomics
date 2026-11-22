"""Interruption, corruption, duplicate-writer and exact RNG replay tests."""
import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from bsfm.sampler.experiment_sessions import (
    initialize_panel,TaskStore,Boundary,progress,run_session,rebuild_index,SessionBudget)


def panel():
    return dict(schema='bsfm.indexed-experiment.v1',panel_id='toy',
                identity=dict(source_commit='0'*40,environment_sha256='1'*64,
                              inputs_sha256='2'*64,scoring_sha256='3'*64),
                tasks=[dict(task_id='config01-chain01',configuration_id='config01',
                            chain_id='chain01',recipe=dict(seed=17,steps=12))])


class Clock:
    def __init__(self):self.t=0.
    def __call__(self):return self.t


class Toy:
    # This fixture demonstrates complete-state transport, not BSFM correctness.
    def __init__(self,clock):self.clock=clock;self.initial_calls=0
    def authenticate(self,spec,task):
        assert task['recipe']==dict(seed=17,steps=12)
    def decode(self,payload,cursor):
        obj=json.loads(payload)
        if obj['step']!=cursor['sweep']:raise ValueError('State/cursor mismatch')
        rng=np.random.default_rng();rng.bit_generator.state=obj['rng']
        return obj
    def estimate_seconds(self,state,cursor):return 1.
    def bound(self,state):
        phase='complete' if state['step']==12 else 'evaluation'
        return Boundary(json.dumps(state,sort_keys=True).encode(),progress(phase,sweep=state['step']),dict(step=state['step'],value=state['value']))
    def initial(self):
        self.initial_calls+=1;self.clock.t+=1
        return self.bound(dict(step=0,value=0.,rng=np.random.default_rng(17).bit_generator.state))
    def advance(self,state,cursor):
        rng=np.random.default_rng();rng.bit_generator.state=state['rng']
        out=dict(step=state['step']+1,value=state['value']+float(rng.normal()),rng=rng.bit_generator.state)
        self.clock.t+=1
        return self.bound(out)


class SessionsTest(unittest.TestCase):
    def test_segmented_run_matches_uninterrupted_and_does_not_reinitialize(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            for root in (a,b):initialize_panel(root,panel())
            c=Clock();engine=Toy(c);store=TaskStore(a,'config01-chain01')
            result=run_session(store,engine,seconds=30,reserve_seconds=1,clock=c)
            self.assertEqual(result['status'],'complete')
            ca=store.latest();expected=store.load(ca,engine.decode)
            for i in range(10):
                clock=Clock();backend=Toy(clock);s=TaskStore(b,'config01-chain01')
                r=run_session(s,backend,seconds=5,reserve_seconds=1,clock=clock)
                self.assertEqual(backend.initial_calls,1 if i==0 else 0)
                if r['status']=='complete':break
            else:self.fail('did not finish')
            self.assertEqual(expected,s.load(s.latest(),backend.decode))
            self.assertEqual(ca['sequence'],s.latest()['sequence'])
            self.assertEqual(rebuild_index(b)[0]['status'],'complete')
            again=Toy(Clock());r=run_session(s,again,seconds=5,reserve_seconds=1,clock=again.clock)
            self.assertEqual(r['status'],'complete');self.assertEqual(again.initial_calls,0)

    def test_unpublished_attempt_is_ignored_and_published_commit_survives(self):
        for crash,committed in [('after_payload',False),('before_publish',False),('after_publish',True)]:
            with self.subTest(crash=crash),tempfile.TemporaryDirectory() as root:
                initialize_panel(root,panel());s=TaskStore(root,'config01-chain01');e=Toy(Clock());b=e.initial()
                def fault(event):
                    if event==crash:raise RuntimeError('simulated loss')
                with s.lock(),self.assertRaisesRegex(RuntimeError,'simulated loss'):
                    s.commit(None,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test',fault=fault)
                h=TaskStore(root,'config01-chain01').latest()
                self.assertEqual(h is not None,committed)
                if committed:self.assertEqual(h['sequence'],0)

    def test_tamper_and_identity_change_fail_closed(self):
        with tempfile.TemporaryDirectory() as root:
            initialize_panel(root,panel());s=TaskStore(root,'config01-chain01');e=Toy(Clock());b=e.initial()
            with s.lock():s.commit(None,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test')
            p=Path(root)/'tasks/config01-chain01/commits/000000000000/state.bin'
            p.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'hash'):s.latest()
            changed=panel();changed['tasks'][0]['recipe']['seed']=18
            with self.assertRaisesRegex(ValueError,'changed'):initialize_panel(root,changed)

    def test_two_writers_and_stale_predecessor_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            initialize_panel(root,panel());s=TaskStore(root,'config01-chain01');e=Toy(Clock());b=e.initial()
            with s.lock():
                with self.assertRaisesRegex(RuntimeError,'writer'):
                    with TaskStore(root,'config01-chain01').lock():pass
                s.commit(None,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test')
                with self.assertRaisesRegex(ValueError,'Stale'):
                    s.commit(None,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test')

    def test_budget_stops_before_unit_and_honors_signal(self):
        c=Clock();b=SessionBudget(60,10,clock=c)
        self.assertTrue(b.can_start(20));c.t=30
        self.assertFalse(b.can_start(20));b.request_stop();self.assertFalse(b.can_start(1))
        with self.assertRaises(ValueError):b.can_start(float('nan'))

    def test_until_complete_has_no_elapsed_cutoff_but_honors_stop(self):
        c=Clock();budget=SessionBudget(None,180,clock=c)
        c.t=1e12
        self.assertTrue(budget.can_start(1e9))
        budget.request_stop();self.assertFalse(budget.can_start(1))
        with tempfile.TemporaryDirectory() as root:
            initialize_panel(root,panel());s=TaskStore(root,'config01-chain01');c=Clock()
            result=run_session(s,Toy(c),seconds=None,reserve_seconds=180,clock=c)
            self.assertEqual(result['status'],'complete')
            self.assertIsNone(result['seconds'])
            self.assertEqual(s.latest()['progress']['sweep'],12)

    def test_index_is_not_restart_authority(self):
        with tempfile.TemporaryDirectory() as root:
            initialize_panel(root,panel());s=TaskStore(root,'config01-chain01');e=Toy(Clock());b=e.initial()
            with s.lock():s.commit(None,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test')
            (s.root/'index.json').write_text('{"fake":true}')
            self.assertEqual(s.latest()['sequence'],0)
            with s.lock():
                with self.assertRaisesRegex(ValueError,'cursor'):
                    s.commit(s.latest()['sha256'],b.payload,progress('evaluation',sweep=1),{},validate=e.decode,session_id='test')

    def test_backend_failure_is_not_a_walltime_restart(self):
        class Bad(Toy):
            def advance(self,state,cursor):raise FloatingPointError('bad target')
        with tempfile.TemporaryDirectory() as root:
            initialize_panel(root,panel());s=TaskStore(root,'config01-chain01')
            e=Bad(Clock())
            with self.assertRaisesRegex(FloatingPointError,'bad target'):
                run_session(s,e,seconds=10,reserve_seconds=1,clock=e.clock)
            self.assertEqual(s.latest()['sequence'],0)
            self.assertEqual(rebuild_index(root)[0]['status'],'review_required')
            good=Toy(Clock())
            with self.assertRaisesRegex(RuntimeError,'explicit review'):
                run_session(s,good,seconds=10,reserve_seconds=1,clock=good.clock)
            self.assertEqual(good.initial_calls,0)

    def test_history_scan_count_and_legacy_state_bytes(self):
        from unittest.mock import patch
        class RescanningStore(TaskStore):
            def _commit_head(self):
                return self.latest(verify_payloads=False)
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            for root in (a,b):initialize_panel(root,panel())
            fast=TaskStore(a,'config01-chain01')
            old=RescanningStore(b,'config01-chain01')
            c=Clock()
            with patch.object(fast,'latest',wraps=fast.latest) as scan:
                run_session(fast,Toy(c),seconds=30,reserve_seconds=1,clock=c)
                self.assertEqual(scan.call_count,2)  # entry + final audit, not 13 commits
            c=Clock();run_session(old,Toy(c),seconds=30,reserve_seconds=1,clock=c)
            for i in range(13):
                relative=Path('commits')/f'{i:012d}'/'state.bin'
                self.assertEqual((fast.root/relative).read_bytes(),(old.root/relative).read_bytes())

    def test_cache_is_not_shared_with_caller_and_head_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            initialize_panel(root,panel());s=TaskStore(root,'config01-chain01');e=Toy(Clock());b=e.initial()
            with s.lock():
                h=s.commit(None,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test')
                original=h['sha256'];h['progress']['sweep']=999
                self.assertEqual(s._commit_head()['progress']['sweep'],0)
                (s.root/'commits/000000000000/receipt.json').write_text('{}')
                with self.assertRaisesRegex(ValueError,'receipt changed'):
                    s.commit(original,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test')

    def test_after_publish_failure_can_retry_in_same_lease(self):
        with tempfile.TemporaryDirectory() as root:
            initialize_panel(root,panel());s=TaskStore(root,'config01-chain01');e=Toy(Clock());b=e.initial()
            def fault(event):
                if event=='after_publish':raise RuntimeError('loss')
            with s.lock():
                with self.assertRaisesRegex(RuntimeError,'loss'):
                    s.commit(None,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test',fault=fault)
                with self.assertRaisesRegex(ValueError,'Stale'):
                    s.commit(None,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test')
                h=s.latest();n=e.advance(e.decode(b.payload,b.cursor),b.cursor)
                h=s.commit(h['sha256'],n.payload,n.cursor,n.metrics,validate=e.decode,session_id='test')
                self.assertEqual(h['sequence'],1)

    def test_reentering_lease_audits_historical_payloads(self):
        with tempfile.TemporaryDirectory() as root:
            initialize_panel(root,panel());s=TaskStore(root,'config01-chain01');e=Toy(Clock());b=e.initial()
            with s.lock():
                h=s.commit(None,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test')
                n=e.advance(e.decode(b.payload,b.cursor),b.cursor)
                h=s.commit(h['sha256'],n.payload,n.cursor,n.metrics,validate=e.decode,session_id='test')
            (s.root/'commits/000000000000/state.bin').write_bytes(b'damaged')
            with s.lock(),self.assertRaisesRegex(ValueError,'hash mismatch'):
                s.commit(h['sha256'],n.payload,n.cursor,n.metrics,validate=e.decode,session_id='test')

    def test_unexpected_successor_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            initialize_panel(root,panel());s=TaskStore(root,'config01-chain01');e=Toy(Clock());b=e.initial()
            with s.lock():
                s.latest()
                (s.root/'commits/000000000000').mkdir()
                with self.assertRaisesRegex(ValueError,'Unexpected successor'):
                    s.commit(None,b.payload,b.cursor,b.metrics,validate=e.decode,session_id='test')

    def test_duplicate_configuration_chain_is_rejected(self):
        spec=panel();extra=copy.deepcopy(spec['tasks'][0]);extra['task_id']='alias'
        spec['tasks'].append(extra)
        with tempfile.TemporaryDirectory() as root,self.assertRaisesRegex(ValueError,'configuration/chain'):
            initialize_panel(root,spec)

if __name__=='__main__':unittest.main()
