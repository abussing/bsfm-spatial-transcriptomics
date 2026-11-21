"""Explicit diagnostic methods; no automatic promotion to production policies."""
from collections import namedtuple
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import blackjax
from blackjax.adaptation.window_adaptation import base,build_schedule
from .flat_control import FlatTarget,FlatTransition
from .layer5 import SplitTransition
from .coordinate_transition import VarianceTransition,_original_boundaries
from .diagnostic_nugget_slice import DiagnosticNuggetSlice
from .reference_coordinates import build_reference_coordinates
from .variance_coordinates import to_variances,to_original,wrap_value_grad
from .split_kernels import build_split,make_logdensity,History,AdaptView,Info
from .flat_method_audit import slice_one

SliceHistory=namedtuple('SliceHistory','state info adaptation_state slice_cost')


def _stack(histories):
    return jax.tree.map(lambda *xs:jnp.stack(xs),*histories)


def _bounds(steps,completed,count):
    if any(type(x) is not int for x in (steps,completed,count)) or steps<20 or completed<0 or count<1 or completed+count>steps:
        raise ValueError('Invalid slice window progress')


class FlatSliceProgress:
    """Identical sequential RNG and adaptation equations to fit_tuning."""
    def __init__(self,tr):
        self.tr=tr;self.ai,self.au,self.af=base(True,.9)
        self.au=jax.jit(self.au);self.af=jax.jit(self.af);self.idx=jnp.array([0,2])
    def initial(self,p):
        p=to_variances(p);return p,self.ai(p[self.idx],.03)
    def advance(self,key,carry,context,*,steps,completed,count):
        _bounds(steps,completed,count)
        for _ in range(completed):key,_=jax.random.split(key)
        schedule=build_schedule(steps);p,ads=carry;history=[]
        for t in range(completed,completed+count):
            key,sub=jax.random.split(key)
            p,ni,cost=self.tr.step(sub,p,context,ads.step_size,ads.inverse_mass_matrix)
            ac=float(ni.acceptance_rate)
            if not np.isfinite(ac):raise FloatingPointError('Nonfinite acceptance')
            ads=self.au(ads,schedule[t],p[self.idx],min(1.,ac))
            ac=jnp.asarray(min(1.,ac));mass=jnp.ones(3).at[self.idx].set(ads.inverse_mass_matrix)
            info=Info(ac,ni.is_divergent,ni.num_integration_steps,ni.energy,
                jnp.zeros(3).at[self.idx].set(ni.momentum),jnp.array([ac,0.]),
                jnp.array([ni.is_divergent,False]),jnp.array([ni.num_integration_steps,0]),
                jnp.array([ni.energy,0.]),jnp.array(0.))
            history.append(SliceHistory(self.tr.original_state(p,*context),info,
                AdaptView(ads.step_size,mass),cost))
        return (p,ads),_stack(history)
    def final(self,carry,context):
        p,ads=carry;step,mass=self.af(ads)
        return self.tr.original_state(p,*context),dict(step_size=step,hyper_step_size=1.,
            inverse_mass_matrix=jnp.ones(3).at[self.idx].set(mass))


class DeepPanelTransition(SplitTransition):
    def __init__(self,target,*,method,reference=None):
        if isinstance(target,FlatTarget):raise ValueError('Deep target required')
        if method not in ('original_joint','variance_joint','nugget_slice'):raise ValueError('Unknown deep method')
        super().__init__(target);self.method=method;self.reference=reference
        kernels=target._kernels;maps=self.centered._kernels
        encode=lambda p:p;decode=lambda p:p
        if reference is not None:
            chart=build_reference_coordinates(kernels,maps,self.dimension,reference)
            kernels=chart;maps=chart['maps'];encode=chart['to_reference'];decode=chart['to_original']
        if method!='original_joint':
            old_encode,old_decode=encode,decode
            encode=lambda p:to_variances(old_encode(p))
            decode=lambda p:old_decode(to_original(p))
            kernels=dict(kernels,value_grad=wrap_value_grad(kernels['value_grad']))
        self.encode=encode;self.decode=decode
        self.chart_value_grad=jax.jit(kernels["value_grad"])
        raw=build_split(make_logdensity(kernels),maps,self.dimension,slice_nugget=method=='nugget_slice')
        self.raw=raw
        original_ld=make_logdensity(target._kernels)
        self.original_state=jax.jit(lambda p,u,ct,pen:blackjax.nuts.init(decode(p),lambda q:original_ld(q,u,ct,pen)))
        if method!='nugget_slice':
            self._runner=_original_boundaries(raw,target,encode,decode)
        else:
            self.value=jax.jit(make_logdensity(kernels))
            self._runner=dict(progress=DeepSliceProgress(self))

    def slice(self,key,p,context):
        seed=int(np.asarray(jax.random.bits(key,shape=(),dtype=jnp.uint32)))
        val,cost=slice_one(lambda n:self.value(p.at[1].set(n),*context),float(p[1]),
            np.random.default_rng(seed),width=1.,max_steps=16,max_shrink=256)
        return p.at[1].set(val),cost

    def transition(self,key,position,state,tuning,*,state_factor_ids,prepared_context=None):
        if self.method!='nugget_slice':
            return super().transition(key,position,state,tuning,state_factor_ids=state_factor_ids,prepared_context=prepared_context)
        args,audit=self._inputs(key,position,state,state_factor_ids,prepared_context)
        sk,nk=jax.random.split(key);p,cost=self.slice(sk,self.encode(args[0]),args[1:])
        out,info=self.raw['transition'](nk,p,*args[1:],self._tuning(tuning,position.factor_id))
        audit.update(diagnostic_method='deep_nugget_slice',slice_cost=cost,reference=self.reference)
        return self._result(self.original_state(out.position,*args[1:]),info,position,audit)

    def adapt(self,*args,**kwargs):
        if self.method=='nugget_slice':raise ValueError('Use explicit incremental slice warmup')
        return super().adapt(*args,**kwargs)


class DeepSliceProgress:
    def __init__(self,tr):self.tr=tr;self.inner=tr.raw['progress']
    def initial(self,p):return self.inner.initial(self.tr.encode(p))
    def advance(self,key,carry,context,*,steps,completed,count):
        _bounds(steps,completed,count)
        keys=jax.random.split(key,steps);schedule=build_schedule(steps);history=[]
        for t in range(completed,completed+count):
            sk,nk=jax.random.split(keys[t]);p,cost=self.tr.slice(sk,carry[0],context)
            carry,h=self.inner.step((p,carry[1]),(nk,schedule[t]),context)
            jax.block_until_ready(carry)
            self.inner.validate_history(h)
            state=self.tr.original_state(h.state.position,*context)
            history.append(SliceHistory(state,h.info,h.adaptation_state,cost))
        return carry,_stack(history)
    def final(self,carry,context):
        state,tuning=self.inner.final(carry,context)
        return self.tr.original_state(state.position,*context),tuning


def make_transition(target,*,method,reference=None):
    if isinstance(target,FlatTarget):
        if reference is not None:raise ValueError('Flat has no warp transport')
        if method=='original_joint':return FlatTransition(target)
        if method=='variance_joint':return VarianceTransition(target,dict(name='flat_variances_v1'))
        if method=='nugget_slice':
            tr=DiagnosticNuggetSlice(target,depth=10)
            tr._runner['progress']=FlatSliceProgress(tr);return tr
        raise ValueError('Unknown flat method')
    return DeepPanelTransition(target,method=method,reference=reference)
