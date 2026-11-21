"""Bounded diagnostic Gibbs units, preserving the canonical sweep chronology.

No new numerical kernels. The independent GibbsSweep remains the replay oracle.
"""
import copy
import time
import jax
import jax.numpy as jnp
import numpy as np
from . import contracts
from .conjugate import compute_Yhat, sample_Lambda_twostage, sample_sigma2_twostage
from .shrinkage import compute_qgk, sample_phi, sample_delta_tau
from .px import refresh_alpha_gauge
from .field_target import FieldPosition
from .chart import validate_chart_state
from .layer6 import GibbsSweep, SIGMA2_PRIOR_SHAPE
from .retained_diagnostics import encode


class GibbsProgress:
    def __init__(self, target, transition, *, b_sigma2, subcycles):
        if type(subcycles) is not int or subcycles not in (1,3,9):
            raise ValueError('Explicit diagnostic subcycles: 1, 3 or 9')
        self.layer=GibbsSweep(target,b_sigma2=b_sigma2)
        self.layer.split=transition
        self.target=target;self.transition=transition;self.subcycles=subcycles

    def begin(self, ep):
        self.layer._validate(ep.state,ep.positions,ep.tuning,ep.eta_rng,ep.gauge_rng,
            ep.master_key,self.target.factor_ids,'indexed diagnostic')
        return dict(stage='loading',inner=0,order=[],factor_offset=0)

    def advance(self, endpoint, cursor):
        ep=copy.deepcopy(endpoint);cur=copy.deepcopy(cursor);work=ep.state
        np.random.set_state(ep.numpy_global_state)
        ps=list(ep.positions);target=self.target;k=len(target.factor_ids)
        y=target.inputs.arrays['Y'];c=len(target.inputs.arrays['cell_type_names']);g=y.shape[0]
        slices=work.validate(target.inputs,factors=k);v=np.ones_like(y)
        sharing=np.full(k,contracts.SHARING);stage=cur['stage'];tick=time.monotonic()
        metrics=dict(stage=stage,inner=cur['inner'])
        if stage=='loading':
            work.loading=sample_Lambda_twostage(y,work.eta,work.sigma2,v,work.alpha,
                work.phi,work.tau,sharing,slices)
            cur['stage']='joint_eta'
        elif stage=='joint_eta':
            work.eta,pcg=self.layer._joint_eta(tuple(ps),work,ep.eta_rng)
            metrics['pcg']=encode(pcg);cur['stage']='noise'
        elif stage=='noise':
            work.sigma2=sample_sigma2_twostage(y,compute_Yhat(work.loading,work.eta,slices),
                v,SIGMA2_PRIOR_SHAPE,self.layer._b_sigma2)
            cur['inner']+=1;cur['stage']='loading' if cur['inner']<self.subcycles else 'phi'
        elif stage=='phi':
            q=compute_qgk(work.loading,sharing,c)
            work.phi=sample_phi(q,work.alpha,work.tau,c,g,k,a_phi=contracts.A_PHI,b_phi=contracts.B_PHI)
            cur['stage']='delta'
        elif stage=='delta':
            q=compute_qgk(work.loading,sharing,c)
            work.delta,work.tau=sample_delta_tau(q,work.alpha,work.phi,work.delta,k,c,g,
                a_delta1=contracts.A_DELTA1,a_delta_gt1=contracts.A_DELTA_LATER)
            cur['stage']='px'
        elif stage=='px':
            work.loading,work.eta,work.alpha,audit=refresh_alpha_gauge(work.loading,
                work.eta,work.alpha,ep.gauge_rng,sharing,'indexed diagnostic')
            ps=[FieldPosition(np.array(p.values,copy=True),p.factor_id,p.target_identity) for p in ps]
            for i,p in enumerate(ps):p.values[0]=np.log(work.alpha[i])
            metrics['px']=encode(audit);cur['stage']='order'
        elif stage=='order':
            cur['order']=[int(i) for i in np.random.permutation(k)];cur['stage']='factor'
            metrics['factor_order']=cur['order']
        elif stage=='factor':
            if sorted(cur['order'])!=list(range(k)):raise ValueError('Factor permutation')
            i=cur['order'][cur['factor_offset']]
            prepared=self.transition.prepare_context(ps[i],work,state_factor_ids=target.factor_ids)
            old=ps[i];ep.master_key,key=jax.random.split(ep.master_key)
            result=self.transition.transition(key,ps[i],work,ep.tuning[i],
                state_factor_ids=target.factor_ids,prepared_context=prepared)
            ps[i]=result.position;p=ps[i].values
            work.alpha[i]=float(np.exp(p[0]));work.zeta[i]=float(jax.nn.sigmoid(jnp.asarray(p[1])))
            work.eta[i],audit=target.draw_eta(ps[i],work,ep.eta_rng,state_factor_ids=target.factor_ids)
            for name in ('u_sha256','ct_sha256'):
                if audit[name]!=result.audit['context'][name]:raise RuntimeError('Eta conditional changed')
            metrics.update(factor=i,info=encode(result.info),transition_audit=encode(result.audit),
                eta_audit=encode(audit),position_before=encode(old.values),position_after=encode(p),
                u=encode(prepared.u),ct=encode(prepared.ct),penalty=float(prepared.penalty))
            cur['factor_offset']+=1
            if cur['factor_offset']==k:cur['stage']='done'
        else:raise ValueError('Unknown or completed Gibbs stage')
        ep.positions=tuple(ps);ep.numpy_global_state=np.random.get_state()
        work.validate(target.inputs,factors=k)
        for i,p in enumerate(ps):validate_chart_state(target,p,work,i)
        metrics['block_seconds']=time.monotonic()-tick
        return ep,cur,metrics
