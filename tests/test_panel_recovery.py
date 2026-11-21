import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from bsfm.sampler.panel_recovery import (initial_monitor, record_factor, finish_sweep,
    queue_recovery, clear_windows, validate_policy)
from bsfm.sampler.retained_diagnostics import encode


def measurement(i, bad=False, cap=False):
    return dict(stage='factor', factor=i, info=encode(dict(
        block_acceptance=np.array([.1 if bad else .95, .9]),
        block_divergent=np.array([False, False]),
        block_leapfrogs=np.array([1023 if cap else 7, 3]))))


class MonitorTests(unittest.TestCase):
    def sweep(self, m, bad=(), cap=False):
        for i in reversed(range(len(m['factor_rewarms']))):
            record_factor(m, measurement(i, i in bad, cap))
        return finish_sweep(m, dict(window=2, warmup_steps=20), active_blocks=('field',))

    def test_same_factor_must_fail_both_windows_depth_is_only_warning(self):
        m=initial_monitor(2)
        for bad in ((0,), (0,), (1,), (1,)):
            h=self.sweep(m,bad)
        self.assertEqual(h['flags'], [])
        m=initial_monitor(2)
        for _ in range(4):h=self.sweep(m,cap=True)
        self.assertEqual(h['flags'], [])
        self.assertEqual(h['windows'][0]['cap'], [1.,1.])

    def test_repeated_recovery_is_per_factor_not_three_total_and_resets_windows(self):
        m=initial_monitor(2)
        for r in range(5):
            for _ in range(4):h=self.sweep(m,bad=(r%2,))
            queue_recovery(m,h['flags'])
            self.assertEqual(m['pending'],[r%2])
            m['factor_rewarms'][m['pending'].pop(0)]+=1
            clear_windows(m)
            self.assertEqual(m['rows'],[])
        self.assertEqual(m['factor_rewarms'],[3,2])
        self.assertEqual(m['epoch'],5)
        self.assertEqual(m['block_triggers'][0],dict(field=3,hyper=0))

    def test_both_blocks_trigger_one_factor_rewarm_and_monitor_can_ignore_inactive_hyper(self):
        m=initial_monitor(2)
        for _ in range(4):
            for i in range(2):
                row=measurement(i)
                if i==1:
                    row['info']=encode(dict(block_acceptance=np.array([.2,.95]),
                        block_divergent=np.array([False,True]),block_leapfrogs=np.array([3,3])))
                record_factor(m,row)
            h=finish_sweep(m,dict(window=2,warmup_steps=20),active_blocks=('field','hyper'))
        self.assertEqual([(f['factor'],f['block']) for f in h['flags']],[(2,'field'),(2,'hyper')])
        queue_recovery(m,h['flags'])
        self.assertEqual(m['pending'],[1])
        self.assertEqual(m['block_triggers'][1],dict(field=1,hyper=1))

    def test_incomplete_duplicate_and_nonfinite_measurements_are_errors(self):
        m=initial_monitor(2);record_factor(m,measurement(0))
        with self.assertRaises(ValueError):record_factor(m,measurement(0))
        with self.assertRaises(ValueError):finish_sweep(m,dict(window=2),active_blocks=('field',))
        broken=measurement(1);broken['info']['block_acceptance']=encode(np.array([np.nan,.9]))
        with self.assertRaises(ValueError):record_factor(m,broken)
        for p in ({'window':0,'warmup_steps':100},{'window':25,'warmup_steps':19},
                  {'window':25,'warmup_steps':100,'max_rewarms':3}):
            with self.assertRaises(ValueError):validate_policy(p)


class RecoveryBackendTests(unittest.TestCase):
    def test_real_factor_rewarm_resumes_mid_window_without_retuning_other_factor(self):
        from test_flat_range import setup
        from test_panel_backend import recipe,panel
        from bsfm.sampler.panel_backend import PanelBackend
        from bsfm.sampler.gibbs_progress import GibbsProgress
        from bsfm.sampler.experiment_sessions import initialize_panel,TaskStore,run_session
        from test_experiment_sessions import Clock
        from bsfm.sampler.session_state import encode_state
        original=GibbsProgress.advance
        def controlled_health(layer,ep,cur):
            out,newcur,metrics=original(layer,ep,cur)
            if metrics['stage']=='factor':
                # Exercise controller decisions, without changing any numerical transition.
                metrics['info']=measurement(metrics['factor'],bad=metrics['factor']==0)['info']
            return out,newcur,metrics
        with tempfile.TemporaryDirectory() as tmp, patch.object(GibbsProgress,'advance',controlled_health):
            root=Path(tmp);c=setup(root/'fixture')
            program=recipe();program['phases']=[dict(phase='provisional_adaptation',length=20),dict(phase='evaluation',length=4)]
            program['recovery']=dict(window=1,warmup_steps=20)
            spec=panel(program);ends=[]
            for mode in ('whole','resumed'):
                path=root/mode;initialize_panel(path,spec);clock=Clock();events=[]
                backend=PanelBackend(c.target,c.loading,c.eta,program,authenticate=lambda *_:None)
                advance=backend.advance
                def tick(state,cursor):
                    value=advance(state,cursor);clock.t+=1
                    events.append((value.cursor,value.metrics))
                    if cursor['phase']=='recovery':
                        after=backend.decode(value.payload,value.cursor)
                        np.testing.assert_array_equal(state[0].tuning[1].inverse_mass_matrix,
                                                      after[0].tuning[1].inverse_mass_matrix)
                        self.assertEqual(state[0].tuning[1].step_size,after[0].tuning[1].step_size)
                    return value
                backend.advance=tick
                for _ in range(100):
                    store=TaskStore(path,'method-chain1')
                    out=run_session(store,backend,seconds=1000 if mode=='whole' else 2,
                                    reserve_seconds=.5,clock=clock)
                    if out['status']=='complete':break
                else:self.fail('Did not finish bounded program')
                end=store.load(store.latest(),backend.decode);ends.append(encode_state(*end,binding=backend.binding,target=c.target))
                self.assertEqual(end[1]['sweep'],4)
                self.assertEqual(end[1]['monitor']['factor_rewarms'],[1,0])
                self.assertTrue(any(cu['phase']=='recovery' and cu['adaptation_step']==10 for cu,_ in events))
                self.assertEqual([m['sweep'] for _,m in events if m.get('retained')],[1,2,3,4])
                self.assertTrue(any(m.get('recovery_action')=='end_of_budget' for _,m in events))
            self.assertEqual(ends[0],ends[1])

if __name__=='__main__':unittest.main()
