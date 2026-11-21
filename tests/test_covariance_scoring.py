import unittest
import numpy as np
from numpy.testing import assert_allclose
from bsfm.sampler.covariance_scoring import (
    ConditionalCovariance, finite_features, rademacher_probes,
    probe_recovery, interval_summary)


class CovarianceScoringTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(24)
        self.cid = np.array([1,0,1,0,2,1])  # deliberately unordered; singleton type
        self.lam = self.rng.normal(size=(3,3,2))
        self.al = np.array([.7,1.4]); self.ze = np.array([.2,.93])
        self.fs = (self.rng.normal(size=(6,4)), self.rng.normal(size=(6,5)))
        self.cov = ConditionalCovariance(self.lam,self.al,self.ze,self.fs,self.cid)

    def dense_oracle(self, lam, al, ze, fs):
        # Independent cell-pair construction before applying a dense projector.
        n,g = len(self.cid),lam.shape[1]
        raw = np.zeros((n*g,n*g))
        for i in range(n):
            for j in range(n):
                block = np.zeros((g,g))
                for k, f in enumerate(fs):
                    kernel = ze[k]*np.dot(f[i],f[j]) + (1-ze[k])*(i==j)
                    block += al[k]**2 * kernel * np.outer(lam[self.cid[i],:,k],lam[self.cid[j],:,k])
                raw[i*g:(i+1)*g,j*g:(j+1)*g] = block
        p = np.eye(n)
        for c in np.unique(self.cid):
            ix = np.flatnonzero(self.cid==c)
            p[np.ix_(ix,ix)] -= 1/len(ix)
        pg = np.kron(p,np.eye(g))
        return pg @ raw @ pg

    def test_operator_entries_blocks_and_inner_against_dense(self):
        dense = self.dense_oracle(self.lam,self.al,self.ze,self.fs)
        z = self.rng.normal(size=(6,3,7))
        assert_allclose(self.cov.apply(z).reshape(18,7),dense @ z.reshape(18,7),atol=2e-13)
        assert_allclose(self.cov.apply(z[...,0]).ravel(),dense @ z[...,0].ravel(),atol=2e-13)
        idx = np.array([(i,g,j,h) for i in range(6) for g in range(3) for j in range(6) for h in range(3)])
        assert_allclose(self.cov.entries(idx),dense.ravel(),atol=2e-13)
        for c, ix in enumerate(self.cov.groups):
            avg = sum(dense[i*3:(i+1)*3,i*3:(i+1)*3] for i in ix)/len(ix)
            assert_allclose(self.cov.mean_cell_blocks()[c],avg,atol=2e-13)
        # A second model can have a different number of factors and features.
        l2 = self.rng.normal(size=(3,3,1)); f2 = (self.rng.normal(size=(6,7)),)
        other = ConditionalCovariance(l2,[1.3],[.65],f2,self.cid)
        d2 = self.dense_oracle(l2,[1.3],[.65],f2)
        assert_allclose(self.cov.exact_inner(other),np.sum(dense*d2),rtol=1e-13)
        assert_allclose(self.cov.exact_inner(self.cov),np.sum(dense**2),rtol=1e-13)

    def test_centered_nugget_and_gauge_invariance(self):
        nug = ConditionalCovariance(self.lam,self.al,[0,0],self.fs,self.cid)
        ix = np.array([[0,0,2,1],[0,0,1,1],[4,0,4,0]])
        got = nug.entries(ix)
        assert_allclose(got,[-nug.nugget[1,0,1]/3,0,0],atol=1e-14)
        scale = np.array([4.,.3]); sign = np.array([-1.,1.])
        changed = ConditionalCovariance(self.lam*scale*sign,self.al/scale,self.ze,self.fs,self.cid)
        probe = self.rng.normal(size=(6,3,3))
        assert_allclose(changed.apply(probe),self.cov.apply(probe),atol=2e-13)
        changed = ConditionalCovariance(self.lam[:,:,::-1],self.al[::-1],self.ze[::-1],self.fs[::-1],self.cid)
        assert_allclose(changed.apply(probe),self.cov.apply(probe),atol=2e-13)

    def test_explicit_feature_rule_and_canonical_kernel(self):
        from bsfm.sampler.finite_features import make_feature_kernel
        om = self.rng.normal(size=(4,2)); sw = np.sqrt([.1,.2,.3,.4])
        w = self.rng.normal(size=(2,6,2)); ell = np.array([.12,.9])
        fs = finite_features(w,ell,om,sw,reference_range=.14)
        canonical = make_feature_kernel(om,sw)[0]
        for k in range(2):
            assert_allclose(fs[k],np.asarray(canonical(w[k],np.log(ell[k]))[4]),atol=1e-14)
            assert_allclose(np.sum(fs[k]**2,axis=1),1,atol=1e-14)
        # Same actual frequencies expressed at another reference range.
        other = finite_features(w,ell,om*.14,sw,reference_range=1.)
        for a,b in zip(fs,other): assert_allclose(a,b,atol=1e-14)

    def test_probe_scores_and_resume_stable_bank(self):
        bank = rademacher_probes((6,3),19,range(20))
        chunks = np.concatenate([rademacher_probes((6,3),19,range(7)),
                                 rademacher_probes((6,3),19,range(7,20))],axis=2)
        self.assertTrue(np.array_equal(bank,chunks))
        truth = self.cov.apply(bank)
        same = probe_recovery(truth,truth)
        self.assertEqual(same['relative_frobenius'],0.)
        assert_allclose(same['rb_pc_cov'],1.)
        # Shape score cannot detect a 2x scale error; Frobenius must detect it.
        scaled = probe_recovery(truth,2*truth)
        assert_allclose(scaled['relative_frobenius'],1.)
        assert_allclose(scaled['rb_pc_cov'],1.)
        # Average covariance first, not the per-draw recovery score.
        averaged = probe_recovery(truth,(.5*truth+1.5*truth)/2)
        assert_allclose(averaged['relative_frobenius'],0.,atol=1e-15)
        for seed,ids in [(1,[1,1]),(1,[-1]),(-1,[0])]:
            with self.assertRaises(ValueError): rademacher_probes((6,3),seed,ids)

    def test_complete_probe_bank_matches_nontrivial_dense_scores(self):
        import itertools
        # Every sign vector gives E[zz^T]=I exactly, so no random tolerance needed.
        z = np.array(list(itertools.product((-1.,1.),repeat=3))).T.reshape(3,1,8)
        cid = np.zeros(3,dtype=int)
        a = ConditionalCovariance(np.ones((1,1,1)),[1.],[.7],
                                  [np.array([[1.,0.],[0.,1.],[-1.,.2]])],cid)
        b = ConditionalCovariance(np.ones((1,1,1)),[1.4],[.3],
                                  [np.array([[.5,1.],[1.,0.],[.2,-.8]])],cid)
        eye = np.eye(3).reshape(3,1,3)
        da = a.apply(eye).reshape(3,3); db = b.apply(eye).reshape(3,3)
        result = probe_recovery(a.apply(z),b.apply(z))
        assert_allclose(result['relative_frobenius'],np.linalg.norm(db-da)/np.linalg.norm(da),rtol=1e-14)
        assert_allclose(result['rb_pc_cov'],np.sum(da*db)**2/(np.sum(da**2)*np.sum(db**2)),rtol=1e-14)

    def test_intervals_and_bad_inputs(self):
        result = interval_summary(np.array([[0.,1.],[1.,2.],[2.,3.]]),[1.,8.],levels=[.5])[0]
        self.assertEqual(result['coverage'],.5)
        self.assertEqual(result['median_width'],1.)
        assert_allclose(result['lower'],[.5,1.5])
        with self.assertRaises(ValueError): self.cov.entries([[0.,0.,1.,1.]])
        with self.assertRaises(ValueError): self.cov.entries([[6,0,1,1]])
        with self.assertRaises(ValueError): self.cov.apply(np.zeros((3,6)))
        with self.assertRaises(ValueError): probe_recovery(np.zeros((6,3,2)),np.zeros((6,3,2)))
        with self.assertRaises(ValueError): ConditionalCovariance(self.lam,self.al,[1.1,.2],self.fs,self.cid)


if __name__ == '__main__': unittest.main()
