import tempfile,unittest
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from test_meeting_extensions import setup
from test_flat_range import setup as flat_setup
from bsfm.sampler.panel_methods import make_transition
from bsfm.sampler.run_initialization import initialize
from bsfm.sampler.window_progress import save_window,load_window

class PanelMethodTests(unittest.TestCase):
    def test_combined_deep_charts_against_original_density_and_jacobian(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=setup(Path(tmp)/'fixture','deep');t=c.target
            ep,_=initialize(t,c.loading,c.eta,seed=491)
            q=jnp.asarray(ep.positions[0].values).at[2:4].set(jnp.array([-.3,.1]))
            context=t.context(ep.state,factor_id=t.factor_ids[0],state_factor_ids=t.factor_ids)[:3]
            for reference in (None,[-.4,.2]):
                for method in ('original_joint','variance_joint','nugget_slice'):
                    with self.subTest(method=method,reference=reference):
                        tr=make_transition(t,method=method,reference=reference);r=tr.encode(q)
                        np.testing.assert_allclose(tr.decode(r),q,rtol=1e-10,atol=1e-10)
                        def oracle(p):
                            jac=jax.jacfwd(tr.decode)(p)
                            return t._kernels['reference_value'](tr.decode(p),*context)+jnp.linalg.slogdet(jac)[1]
                        v,g=tr.chart_value_grad(r,*context);ov,og=jax.value_and_grad(oracle)(r)
                        np.testing.assert_allclose(v,ov,rtol=1e-8,atol=1e-8)
                        np.testing.assert_allclose(g,og,rtol=3e-7,atol=3e-7)

    def test_flat_slice_warmup_preserves_previous_tuning_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=flat_setup(Path(tmp)/'fixture');t=c.target;ep,_=initialize(t,c.loading,c.eta,seed=491)
            tr=make_transition(t,method='nugget_slice');key=jax.random.PRNGKey(811);p=ep.positions[0]
            expected,old_history=tr.fit_tuning(key,p,ep.state,steps=20,maximum_seconds=120)
            args,_=tr._inputs(key,p,ep.state,t.factor_ids);worker=tr._runner['progress'];template=worker.initial(args[0])
            carry=template;hist=[]
            for start in (0,10):
                carry,h=worker.advance(key,carry,args[1:],steps=20,completed=start,count=10);hist.append(h)
                blob=save_window(carry,key,steps=20,completed=start+10,binding={'test':'slice'})
                carry,key,done=load_window(blob,template,steps=20,binding={'test':'slice'})
                self.assertEqual(done,start+10)
            _,tuning=worker.final(carry,args[1:])
            np.testing.assert_array_equal(tuning['inverse_mass_matrix'],expected.inverse_mass_matrix)
            self.assertEqual(float(tuning['step_size']),expected.step_size)
            ac=np.concatenate([np.asarray(h.info.acceptance_rate) for h in hist])
            np.testing.assert_allclose(ac,[r['acceptance'] for r in old_history],rtol=1e-14,atol=1e-14)
            costs=np.concatenate([np.asarray(h.slice_cost['evaluations']) for h in hist])
            np.testing.assert_array_equal(costs,[r['evaluations'] for r in old_history])

    def test_deep_slice_window_restart_and_physical_invariance(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=setup(Path(tmp)/'fixture','deep');t=c.target;ep,_=initialize(t,c.loading,c.eta,seed=491)
            for reference in (None,[-.4,.2]):
                with self.subTest(reference=reference):
                    tr=make_transition(t,method='nugget_slice',reference=reference)
                    key=jax.random.PRNGKey(121);args,_=tr._inputs(key,ep.positions[0],ep.state,t.factor_ids)
                    worker=tr._runner['progress'];template=worker.initial(args[0]);carry=template
                    for start in (0,10):
                        carry,h=worker.advance(key,carry,args[1:],steps=20,completed=start,count=10)
                        self.assertLess(float(jnp.max(h.info.hyper_W_relative_error)),2e-8)
                        blob=save_window(carry,key,steps=20,completed=start+10,binding={'test':'deep'})
                        carry,key,_=load_window(blob,template,steps=20,binding={'test':'deep'})
                    whole,_=worker.advance(key,template,args[1:],steps=20,completed=0,count=20)
                    for a,b in zip(jax.tree.leaves(carry),jax.tree.leaves(whole)):np.testing.assert_array_equal(a,b)
                    state,raw=worker.final(carry,args[1:]);tuning=tr.tuning(t.factor_ids[0],**raw)
                    position=t.position(t.factor_ids[0],log_alpha=float(state.position[0]),
                        logit_zeta=float(state.position[1]),log_ell=float(state.position[2]),
                        log_r=float(state.position[3]),zW=np.asarray(state.position[4:]).reshape(-1,2))
                    ep.state.alpha[0]=np.exp(position.values[0]);ep.state.zeta[0]=float(jax.nn.sigmoid(position.values[1]))
                    result=tr.transition(key,position,ep.state,tuning,state_factor_ids=t.factor_ids)
                    self.assertTrue(np.isfinite(result.nuts_state.logdensity))
                    self.assertGreater(result.audit['slice_cost']['evaluations'],0)
                    ep,_=initialize(t,c.loading,c.eta,seed=491)

if __name__=='__main__':unittest.main()
