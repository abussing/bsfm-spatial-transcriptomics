"""Costs use actual callback evaluations; physical covariance retains joint draws."""
import numpy as np
from bsfm.velocity.adaptation_report import transition_summary
from bsfm.harmonic.score import covariance


def test_costs_are_actual_evaluations_and_tuning_cap_is_detected():
    e=dict(leapfrogs=7,evaluations=9,acceptance=.9,divergence=False,depth=3,
           seconds=.4,step_size=.1,step_size_bar=.15,depth_cap=False)
    s=transition_summary([e,e],3)
    assert s['target_gradient_evaluations']==18 and s['leapfrogs_total']==14
    assert s['reached_depth_limit']==2


def test_covariance_is_full_expression_covariance_not_factor_kernel():
    loading=np.array([[[2.,-1.]],[[3.,.5]]])
    alpha=np.array([1.5,.8]); zeta=np.array([.6,.9]); noise=np.array([.25])
    R=np.array([[[1.,.4],[.4,1.]],[[1.,.1],[.1,1.]]])
    C,_=covariance(loading,alpha,zeta,noise,R,np.array([0,1]),np.array([0,1]),np.array([0]))
    B=loading[:,0,:]*alpha
    expected=sum(np.outer(B[:,k],B[:,k])*(zeta[k]*R[k]+(1-zeta[k])*np.eye(2)) for k in range(2))+.25*np.eye(2)
    np.testing.assert_allclose(C,expected)
