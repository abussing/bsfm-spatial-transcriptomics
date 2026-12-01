"""Small independent numerical checks for saved-geometry scalar integration."""
import numpy as np
from types import SimpleNamespace
from scipy.linalg import cho_factor, cho_solve
from scipy.integrate import quad
from bsfm.harmonic.geometry_reweight import ScalarConditional, integrate, independent_loading_check


def example():
    rng=np.random.default_rng(2984); phi=rng.normal(size=(9,16))/4
    loading=rng.normal(size=(2,3,1)); rates=np.array([.8,1.3,2.])
    H=.8*np.eye(2)+.2*np.ones((2,2));Hi=np.linalg.inv(H)
    Q=float(np.sum(rates*np.einsum('cg,cd,dg->g',loading[:,:,0],Hi,loading[:,:,0])))
    target=SimpleNamespace(nugget=-2.,loading_dimension=6,penalty=Q,u=np.linspace(1,3,9),ct=rng.normal(size=9))
    context={'endpoint':dict(loading=loading,tau=np.ones(1),phi=rates[:,None]),'spec':dict(raw_factor=0,sharing=.2)}
    return target,phi,context


def test_spectral_likelihood_and_hierarchy_ratio():
    t,phi,c=example();sc=ScalarConditional(t,phi,.5);R=phi@phi.T;y=t.ct/t.u
    for u in [-9,-2,1,5,12]:
        V=np.exp(u)*R+np.diag(np.exp(t.nugget)+1/t.u);cf=cho_factor(V,lower=True)
        ll=-.5*y@cho_solve(cf,y)-np.log(np.diag(cf[0])).sum()
        np.testing.assert_allclose(sc.likelihood([u])[0],ll,rtol=1e-12,atol=1e-10)
        check=independent_loading_check(t,c,u,.5)
        assert check['error']<1e-8
        np.testing.assert_allclose(np.diff(sc.scale_prior([u])[0])[0],check['formula'],rtol=1e-12,atol=1e-10)


def test_positive_quadrature_against_adaptive_scalar_integrals():
    t,phi,c=example();sc=ScalarConditional(t,phi,.5)
    r=integrate(sc,[1.,-.2,2.,3.]);fine=integrate(sc,[1.,-.2,2.,3.],order=24,tol=2e-10,initial=(-16,16))
    np.testing.assert_allclose(r['logZ'],fine['logZ'],atol=1e-9,rtol=0)
    for j in range(2):
        z=r['logZ'][j]
        val,err=quad(lambda u:np.exp(sc.logs([u])[0,j]-z),-np.inf,np.inf,epsabs=1e-10,epsrel=1e-10)
        moment,err=quad(lambda u:np.exp(sc.logs([u])[0,j]+u-z),-np.inf,np.inf,epsabs=1e-10,epsrel=1e-10)
        assert abs(val-1)<1e-8
        np.testing.assert_allclose(r['mean_vs'][j],moment,rtol=1e-8)
