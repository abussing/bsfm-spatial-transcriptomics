import unittest
from types import SimpleNamespace
import numpy as np
import jax
from bsfm.harmonic.target import FactorTarget
from bsfm.harmonic.alternative_geometry import AlternativeTarget
from bsfm.harmonic.feature_target import AlternativeFeatureTarget


class BudgetTests(unittest.TestCase):
    def test_heldout_mean_matches_independent_dense_conditioning(self):
        from bsfm.sampler import gaussian_device as fb
        import jax.numpy as jnp
        rng=np.random.default_rng(390);F=rng.normal(size=(13,7));eta=rng.normal(size=9)
        vs,vn=1.3,.14;train,new=F[:9],F[9:]
        expected=(vs*new@train.T)@np.linalg.solve(vs*train@train.T+vn*np.eye(9),eta)
        L=fb.covariance_factor(jnp.asarray(train),np.log(vs),np.log(vn))
        a=fb.covariance_solve(jnp.asarray(train),np.log(vs),np.log(vn),L,jnp.asarray(eta))
        actual=vs*new@(train.T@np.asarray(a))
        np.testing.assert_allclose(actual,expected,atol=1e-11,rtol=1e-11)

    def test_flat_anchored_prior_is_original_plus_declared_change(self):
        rng=np.random.default_rng(419);p=SimpleNamespace(s=rng.normal(size=(8,2)))
        rule=(rng.normal(size=(5,2)),np.ones(5)/np.sqrt(5))
        for model in ('flat','harmonic'):
            if model=='harmonic':p.q=2
            o=FactorTarget(p,rule,7,2,model);a=AlternativeTarget(p,rule,7,2,model)
            for logn in (-10.,-.4,3.):
                q=np.array([-.3,np.log(.18)]) if model=='flat' else rng.normal(size=9)*.1
                for t in (o,a):t.set_context(np.ones(8)*4,rng.normal(size=8),1.7,logn)
                ov,og,on=o.prior(q,logn);av,ag,an=a.prior(q,logn);delta,dg=a.correction(q)
                np.testing.assert_allclose(av,ov+delta,atol=2e-12,rtol=1e-12)
                np.testing.assert_allclose(ag,og+dg,atol=2e-12,rtol=1e-12)
                for j in range(len(q)):
                    e=np.eye(len(q))[j]*1e-5
                    fd=(a.prior(q+e,logn)[0]-a.prior(q-e,logn)[0])/2e-5
                    np.testing.assert_allclose(fd,ag[j],atol=2e-7,rtol=2e-7)
                fd=(a.prior(q,logn+1e-5)[0]-a.prior(q,logn-1e-5)[0])/2e-5
                np.testing.assert_allclose(fd,an,atol=2e-7,rtol=2e-7)

    def test_flat_anchored_device_target_matches_dense(self):
        rng=np.random.default_rng(842);p=SimpleNamespace(s=rng.normal(size=(11,2)))
        rule=(rng.normal(size=(7,2)),np.sqrt(rng.dirichlet(np.ones(7))))
        old=AlternativeTarget(p,rule,5,2,'flat')
        for representation in ('dense','feature'):
            new=AlternativeFeatureTarget(p,rule,5,2,'flat',platform=jax.devices()[0].platform,representation=representation)
            for n in (-6.,1.):
                q=np.array([-.3,np.log(.13)]);u=np.exp(rng.normal(size=11));ct=rng.normal(size=11)
                for t in (old,new):t.set_context(u,ct,.8,n)
                va,ga=old.value_gradient(q);vb,gb=new.value_gradient(q)
                np.testing.assert_allclose(va,vb,atol=1e-9,rtol=1e-9)
                np.testing.assert_allclose(ga,gb,atol=1e-8,rtol=1e-8)
                np.testing.assert_allclose(old.last_nugget_gradient,new.last_nugget_gradient,atol=1e-8,rtol=1e-8)

if __name__=='__main__':unittest.main()
