import copy,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from test_flat_range import setup
from bsfm.sampler.run_initialization import initialize
from bsfm.sampler.panel_methods import make_transition
from bsfm.sampler.gibbs_progress import GibbsProgress
from bsfm.sampler.session_state import encode_state,decode_state
from bsfm.sampler.layer6 import GibbsSweep
from bsfm.sampler.layer4 import STATE_ARRAYS
from bsfm.sampler.checkpoint_rng import stream_audit

class GibbsProgressTests(unittest.TestCase):
    def test_every_boundary_resume_matches_canonical_at_all_subcycle_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=setup(Path(tmp)/'fixture');target=c.target
            ep,_=initialize(target,c.loading,c.eta,seed=491)
            tr=make_transition(target,method='original_joint')
            ep.tuning=tuple(tr.tuning(fid,step_size=.01,hyper_step_size=1.) for fid in target.factor_ids)
            for subcycles in (1,3,9):
                with self.subTest(subcycles=subcycles):
                    old=copy.deepcopy(ep);layer=GibbsSweep(target,b_sigma2=old.b_sigma2);layer.split=tr
                    np.random.set_state(old.numpy_global_state)
                    with patch('bsfm.sampler.layer6.N_INNER',subcycles):
                        expected=layer.sweep(old.state,old.positions,old.tuning,eta_rng=old.eta_rng,
                            gauge_rng=old.gauge_rng,master_key=old.master_key,state_factor_ids=target.factor_ids,label='oracle')
                    rng=stream_audit(old.eta_rng,old.gauge_rng,expected.master_key,np.random.get_state())
                    work=copy.deepcopy(ep);stepper=GibbsProgress(target,tr,b_sigma2=ep.b_sigma2,subcycles=subcycles)
                    cursor=stepper.begin(work);events=[]
                    while cursor['stage']!='done':
                        work,cursor,metrics=stepper.advance(work,cursor);events.append(metrics['stage'])
                        blob=encode_state(work,cursor,b'',binding={'test':1},target=target)
                        work,cursor,_=decode_state(blob,binding={'test':1},target=target,transition=tr)
                    self.assertEqual(events.count('loading'),subcycles)
                    self.assertEqual(events.count('factor'),len(ep.positions))
                    for name in STATE_ARRAYS:np.testing.assert_array_equal(getattr(work.state,name),getattr(expected.state,name))
                    for a,b in zip(work.positions,expected.positions):np.testing.assert_array_equal(a.values,b.values)
                    self.assertEqual(rng,stream_audit(work.eta_rng,work.gauge_rng,work.master_key,work.numpy_global_state))

if __name__=='__main__':unittest.main()
