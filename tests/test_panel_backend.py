import tempfile,unittest,copy
from pathlib import Path
import numpy as np
from test_flat_range import setup
from bsfm.sampler.panel_backend import PanelBackend
from bsfm.sampler.experiment_sessions import initialize_panel,TaskStore,run_session
from test_experiment_sessions import Clock


def recipe(method='original_joint'):
    return dict(seed=491,method=method,reference=None,subcycles=1,warmup_chunk=10,
        unit_estimate_seconds=1.,phases=[dict(phase='provisional_adaptation',length=20),
        dict(phase='settling',length=1),dict(phase='final_adaptation',length=20),dict(phase='evaluation',length=2)])


def panel(program):
    return dict(schema='bsfm.indexed-experiment.v1',panel_id='test',identity=dict(
        source_commit='0'*40,environment_sha256='1'*64,inputs_sha256='2'*64,scoring_sha256='3'*64),
        tasks=[dict(task_id='method-chain1',configuration_id='method',chain_id='chain1',recipe=program)])

class PanelBackendTests(unittest.TestCase):
    def test_actual_flat_program_resumes_mid_warmup_and_mid_sweep(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=setup(root/'fixture')
            for method in ('original_joint','variance_joint','nugget_slice'):
                with self.subTest(method=method):
                    plan=panel(recipe(method));ends=[]
                    # Same numerical program, changing only allocation boundaries.
                    for mode in ('whole','resumed'):
                        path=root/method/mode;initialize_panel(path,plan);clock=Clock()
                        backend=PanelBackend(c.target,c.loading,c.eta,plan['tasks'][0]['recipe'],authenticate=lambda *_:None)
                        original=backend.advance
                        def tick(*args):
                            value=original(*args);clock.t+=1;return value
                        backend.advance=tick
                        for allocation in range(100):
                            store=TaskStore(path,'method-chain1')
                            out=run_session(store,backend,seconds=1000 if mode=='whole' else 4,
                                reserve_seconds=1,clock=clock)
                            if out['status']=='complete':break
                        else:self.fail('Did not finish')
                        head=store.latest();ends.append(store.load(head,backend.decode))
                    a,b=ends
                    from bsfm.sampler.session_state import encode_state
                    self.assertEqual(encode_state(*a,binding=backend.binding,target=c.target),
                                     encode_state(*b,binding=backend.binding,target=c.target))
                    self.assertEqual(a[1]['sweep'],3)

    def test_deep_slice_transport_program_roundtrips_every_boundary(self):
        from test_meeting_extensions import setup as deep_setup
        from bsfm.sampler.session_state import encode_state
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=deep_setup(root/'fixture','deep')
            program=recipe('nugget_slice');program['reference']=[-.4,.2]
            program['phases']=[dict(phase='provisional_adaptation',length=20),dict(phase='evaluation',length=1)]
            spec=panel(program);task=spec['tasks'][0]
            backend=PanelBackend(c.target,c.loading,c.eta,program,authenticate=lambda *_:None)
            backend.authenticate(spec,task)
            first=backend.initial();whole=backend.decode(first.payload,first.cursor)
            replay=backend.decode(first.payload,first.cursor);cursor=first.cursor
            while cursor['phase']!='complete':
                a=backend.advance(whole,cursor)
                b=backend.advance(replay,cursor)
                self.assertEqual(a.payload,b.payload)
                whole=backend.decode(a.payload,a.cursor)
                replay=backend.decode(b.payload,b.cursor);cursor=b.cursor
            self.assertEqual(replay[1]['sweep'],1)

if __name__=='__main__':unittest.main()
