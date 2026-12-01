import numpy as np
from bsfm.harmonic.target import FactorTarget
from bsfm.harmonic.alternative_geometry import AlternativeTarget


def test_prior_replacement_identity_and_gradient():
    rng=np.random.default_rng(827192)
    old=FactorTarget.__new__(FactorTarget)
    old.loading_dimension=80;old.penalty=9.3;old.model='harmonic';old.nugget=-3.2
    alt=AlternativeTarget.__new__(AlternativeTarget);alt.__dict__=old.__dict__.copy()
    for logvs in (-18.,-4.,0.,5.):
        q=rng.normal(0,.2,25);q[0]=logvs
        ov,og,_=old.prior(q,old.nugget);v,g,gn=alt.prior(q,alt.nugget);delta,dg=alt.correction(q)
        np.testing.assert_allclose(v,ov+delta,atol=1e-10,rtol=0)
        np.testing.assert_allclose(g,og+dg,atol=1e-10,rtol=0)
        for j in range(25):
            e=np.eye(25)[j]*1e-5
            fd=(alt.prior(q+e,alt.nugget)[0]-alt.prior(q-e,alt.nugget)[0])/2e-5
            np.testing.assert_allclose(fd,g[j],rtol=1e-6,atol=1e-8)
        fd=(alt.prior(q,alt.nugget+1e-5)[0]-alt.prior(q,alt.nugget-1e-5)[0])/2e-5
        np.testing.assert_allclose(fd,gn,rtol=1e-7,atol=1e-8)
    q[0]=500.
    v,g,_=alt.prior(q,alt.nugget)
    assert np.isfinite(v) and np.isfinite(g).all()


if __name__=='__main__':
    test_prior_replacement_identity_and_gradient();print('ALTERNATIVE_PRIOR_UNIT_PASS')
