"""Canonical reuse, independent Gaussian laws, and device adapter boundaries."""
import unittest
from unittest.mock import patch
import numpy as np
import jax
import jax.numpy as jnp
from threadpoolctl import threadpool_limits
from bsfm.sampler import canonical_fourier as cf
from bsfm.sampler import gaussian_device as gd
from bsfm.sampler import joint_eta_kernels as je
from bsfm.sampler.factor_statistics import sample_single_eta


class WhiteStream(np.random.Generator):
    def __init__(self, white):
        super().__init__(np.random.PCG64(0))
        self.white=np.asarray(white);self.offset=0
    def standard_normal(self,size=None,dtype=np.float64,out=None):
        shape=() if size is None else ((size,) if isinstance(size,int) else tuple(size))
        count=int(np.prod(shape)) if shape else 1
        result=self.white[self.offset:self.offset+count].reshape(shape).astype(dtype)
        self.offset+=count
        if out is not None:out[...] = result;return out
        return result


class CanonicalReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limit=threadpool_limits(limits=1);cls.limit.__enter__()
        cls.device=jax.devices()[0]
    @classmethod
    def tearDownClass(cls):cls.limit.__exit__(None,None,None)

    def test_calls_original_likelihood_factory_and_shares_it(self):
        cf._build.cache_clear()
        omega=np.array([[.12,.23],[.34,.45]])
        with patch.object(cf,'make_feature_kernel',wraps=cf.make_feature_kernel) as original:
            a=cf.canonical_fourier(omega,np.ones(2)/np.sqrt(2),self.device)
            b=cf.canonical_fourier(omega.copy(),np.ones(2)/np.sqrt(2),self.device)
            self.assertIs(a,b);self.assertEqual(original.call_count,1)

    def test_imports_original_precision_operator_and_solver(self):
        self.assertIs(gd._pcg,je._pcg)
        self.assertIs(gd._precision_matvec,je._precision_matvec)
        self.assertIs(gd._block_preconditioner_cholesky,je._block_preconditioner_cholesky)

    def test_explicit_variances_preserve_tiny_nugget(self):
        from bsfm.sampler.finite_features import make_feature_kernel
        rule=np.array([[.4,.2],[.1,.8]])
        _,parts,value=make_feature_kernel(rule,np.ones(2)/np.sqrt(2),
                                         parameterization='log_variances')
        z=jnp.asarray([[.1,.2],[.3,.7],[-.2,.1]])
        u=jnp.asarray([2.,3.,5.]);ct=jnp.asarray([.3,-.2,.4])
        for logn in (-45.,-25.,5.):
            p=parts(z,0.,logn,np.log(.14),u,ct)
            np.testing.assert_allclose(p[5],np.exp(logn),rtol=1e-14,atol=0)
            self.assertTrue(np.isfinite(p[7]))
            d=jax.grad(lambda n:value(z,0.,n,np.log(.14),u,ct))(logn)
            np.testing.assert_allclose(d,p[5]*p[7],rtol=1e-11,atol=1e-30)

    def test_flat_geometry_and_changed_context_against_dense(self):
        from types import SimpleNamespace
        from bsfm.harmonic.target import FactorTarget
        from bsfm.harmonic.feature_target import FeatureTarget
        rng=np.random.default_rng(821)
        pde=SimpleNamespace(s=rng.uniform(-.4,.4,(7,2)))
        rule=(rng.normal(size=(5,2)),np.sqrt(np.ones(5)/5))
        old=FactorTarget(pde,rule,4,2,'flat')
        for mode in ('feature','dense'):
            new=FeatureTarget(pde,rule,4,2,'flat',platform=self.device.platform,representation=mode)
            q=np.array([-.3,np.log(.16)])
            for u,ct,penalty,nugget in ((np.ones(7)*2,rng.normal(size=7),.5,-4.),
                                       (np.arange(7)+10,rng.normal(size=7),2.,-1.)):
                old.set_context(u,ct,penalty,nugget);new.set_context(u,ct,penalty,nugget)
                a,ga=old.value_gradient(q);b,gb=new.value_gradient(q)
                np.testing.assert_allclose(b,a,rtol=1e-10,atol=1e-10)
                np.testing.assert_allclose(gb,ga,rtol=1e-9,atol=1e-9)
                np.testing.assert_allclose(new.last_nugget_gradient,old.last_nugget_gradient,
                                           rtol=1e-9,atol=1e-9)

    def test_likelihood_and_derivatives_against_independent_dense(self):
        rng=np.random.default_rng(321)
        omega=rng.normal(size=(5,2));weights=np.sqrt(rng.dirichlet(np.ones(5)))
        features,value,gradient=cf.canonical_fourier(omega,weights,self.device)
        for vs,vn,u0 in ((.7,.005,100),(.3,1.,2),(1.3,1e-6,200),(1e-5,.7,20)):
            z=rng.normal(size=(9,2));u=np.exp(rng.normal(size=9)*.2)*u0
            ct=rng.normal(size=9)*.3*u
            q=np.r_[np.log(vs),np.log(vn),z.ravel()]
            def dense(x):
                phase=x[2:].reshape(9,2)@jnp.asarray(omega).T
                phi=jnp.concatenate((jnp.cos(phase)*weights,jnp.sin(phase)*weights),axis=1)
                cov=jnp.exp(x[0])*(phi@phi.T)+jnp.diag(jnp.exp(x[1])+1/u)
                y=jnp.asarray(ct/u)
                return -.5*jnp.linalg.slogdet(cov)[1]-.5*y@jnp.linalg.solve(cov,y)
            expected,eg=jax.value_and_grad(dense)(jnp.asarray(q))
            v,gz,gs,gn=gradient(z,q[0],q[1],u,ct)
            np.testing.assert_allclose(v,expected,rtol=2e-10,atol=2e-8)
            np.testing.assert_allclose(value(z,q[0],q[1],u,ct),expected,rtol=2e-10,atol=2e-8)
            np.testing.assert_allclose(np.r_[gs,gn,np.asarray(gz).ravel()],eg,rtol=2e-6,atol=2e-8)
            phi=np.asarray(features(z))
            self.assertLess(np.max(abs(np.sum(phi**2,axis=1)-1)),1e-14)

    def test_single_draw_uses_same_conditional_and_innovations(self):
        rng=np.random.default_rng(31);phi=rng.normal(size=(8,6))*.3
        u=np.linspace(2,30,8);ct=rng.normal(size=8)*u
        for alpha,zeta in ((.7,.2),(2.1,.999),(1.2,.0001)):
            r1=np.random.default_rng(88);r2=np.random.default_rng(88)
            expected=sample_single_eta(r1,features=phi,alpha=alpha,zeta=zeta,u=u,ct=ct)
            actual=gd.single_paint(phi,np.log(alpha**2*zeta),np.log(alpha**2*(1-zeta)),u,ct,
                r2.standard_normal(6),r2.standard_normal(8))
            np.testing.assert_allclose(actual,expected,rtol=2e-10,atol=2e-11)
            self.assertEqual(r1.bit_generator.state,r2.bit_generator.state)

    def test_joint_conditional_mean_covariance_matches_canonical_draw(self):
        rng=np.random.default_rng(112);K,N,M,G,C=2,5,4,3,3
        features=rng.normal(size=(K,N,M))*.4
        kw=dict(y=rng.normal(size=(G,N)),loading=rng.normal(size=(C,G,K)),
            alpha=np.array([.7,1.8]),sigma2=np.array([.3,.7,.2]),
            cell_id=np.array([2,0,1,0,2]),zeta=np.array([.9,.17]),features=features)
        vs=kw['alpha']**2*kw['zeta'];vn=kw['alpha']**2*(1-kw['zeta'])
        dim=K*M+2*N*K
        def canonical(w):
            return je.sample_joint_eta_pcg(WhiteStream(w),**kw,tolerance=1e-11,maximum_iterations=80)[0].ravel()
        def device(w):
            return gd.draw_joint(WhiteStream(w),y=kw['y'],loading=kw['loading'],sigma2=kw['sigma2'],
                ids=kw['cell_id'],features_=jax.device_put(features,self.device),logvs=np.log(vs),
                logvn=np.log(vn),device=self.device,tolerance=1e-11,maximum_iterations=80)[0].ravel()
        a,b=canonical(np.zeros(dim)),device(np.zeros(dim))
        A=np.column_stack([canonical(e)-a for e in np.eye(dim)])
        B=np.column_stack([device(e)-b for e in np.eye(dim)])
        np.testing.assert_allclose(b,a,rtol=2e-10,atol=2e-10)
        np.testing.assert_allclose(B@B.T,A@A.T,rtol=2e-9,atol=2e-10)

    def test_joint_failed_solve_is_not_returned(self):
        phi=jnp.ones((2,5,4))*.2
        with self.assertRaises(FloatingPointError):
            gd.draw_joint(np.random.default_rng(1),y=np.ones((3,5)),loading=np.ones((1,3,2)),
                sigma2=np.ones(3),ids=np.zeros(5,dtype=int),features_=phi,
                logvs=np.zeros(2),logvn=np.zeros(2),device=self.device,maximum_iterations=0)


if __name__=='__main__':unittest.main(verbosity=2)
