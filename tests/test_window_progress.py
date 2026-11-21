import io,json,tempfile,unittest
from pathlib import Path
import numpy as np
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from bsfm.sampler.split_kernels import build_split
from bsfm.sampler.window_progress import save_window,load_window
from bsfm.sampler.flat_control import FlatTransition
from bsfm.sampler.coordinate_transition import VarianceTransition
from bsfm.sampler.run_initialization import initialize
from test_flat_range import setup


class WindowProgressTest(unittest.TestCase):
    def compare(self,runner,p,context,key,steps):
        (old,ot),oh=runner['adapt'](key,p,*context,steps)
        worker=runner['progress'];template=worker.initial(p);carry=template
        histories=[];binding=dict(test='known-conditional',steps=steps)
        for start in range(0,steps,20):
            carry,h=worker.advance(key,carry,context,steps=steps,completed=start,count=min(20,steps-start))
            histories.append(np.asarray(h.state.position))
            blob=save_window(carry,key,steps=steps,completed=min(start+20,steps),binding=binding)
            carry,key,completed=load_window(blob,template,binding=binding,steps=steps)
            self.assertEqual(completed,min(start+20,steps))
        # The old scan closes over context; the resumable scan takes it as an
        # argument. XLA can round these differently. Exact restart parity is
        # tested separately below using the same executable and chunk schedule.
        new,nt=worker.final(carry,context)
        np.testing.assert_allclose(new.position,old.position,rtol=1e-8,atol=1e-8)
        for k in ot:np.testing.assert_allclose(nt[k],ot[k],rtol=1e-8,atol=1e-8)
        np.testing.assert_allclose(np.concatenate(histories),oh.state.position,rtol=1e-8,atol=1e-8)
        # Check strict bitwise restart parity against the SAME chunked program.
        plain=worker.initial(p)
        for start in range(0,steps,20):
            plain,_=worker.advance(key,plain,context,steps=steps,completed=start,count=min(20,steps-start))
        for a,b in zip(jax.tree_util.tree_leaves(plain),jax.tree_util.tree_leaves(carry)):
            np.testing.assert_array_equal(a,b)
        with self.assertRaisesRegex(ValueError,'identity'):
            load_window(blob,template,binding=dict(test='different'),steps=steps)
        with np.load(io.BytesIO(blob),allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
        arrays['leaf_0'].flat[0]+=1
        altered=io.BytesIO();np.savez(altered,**arrays)
        with self.assertRaisesRegex(ValueError,'hash'):
            load_window(altered.getvalue(),template,binding=binding,steps=steps)
        return new,nt,oh

    def test_deep_split_restart(self):
        ld=lambda p,u,ct,pen:-.5*jnp.sum(p*p)+.02*jnp.sum(p[:2])*jnp.sum(p[4:])
        maps=dict(physical=lambda xb,z:z,whiten=lambda xb,w:w,
                  logdensity=lambda xb,w:-.5*jnp.sum(xb*xb))
        runner=build_split(ld,maps,8,depth=4)
        self.compare(runner,jnp.linspace(-.1,.1,8),
                     (jnp.ones(2),jnp.ones(2),jnp.array(1.)),jax.random.PRNGKey(121),40)

    def test_original_and_variance_flat_actual_conditional(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=setup(Path(tmp)/'source');target=c.target
            ep,_=initialize(target,c.loading,c.eta,seed=491)
            for method in ['original','variance']:
                with self.subTest(method=method):
                    t=FlatTransition(target) if method=='original' else VarianceTransition(target,dict(name='flat_variances_v1'))
                    key=jax.random.PRNGKey(811)
                    args,_=t._inputs(key,ep.positions[0],ep.state,target.factor_ids,None)
                    self.compare(t._runner,args[0],args[1:],key,40)

if __name__=='__main__':unittest.main()