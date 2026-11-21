"""Restartable BlackJAX window chunks with the original full-window RNG schedule.

No changes to targets, schedule, adaptation equations or transition kernels.
The scientific caller binds the context, code, chart and initial key in binding.
"""
import io
import json
import numpy as np
import jax
from blackjax.adaptation.window_adaptation import build_schedule
from .checkpoint_contract import digest
from .checkpoint_rng import json_text,parse_json
from .retained_records import descriptor


class WindowProgress:
    def __init__(self,initial,step,final,validate_history=None):
        self.initial=initial;self.final=final
        self.validate_history=validate_history
        self.step=jax.jit(step)
        self._scan=jax.jit(lambda carry,keys,stages,context:jax.lax.scan(
            lambda c,item:step(c,item,context),carry,(keys,stages)))

    def advance(self,key,carry,context,*,steps,completed,count):
        if (type(steps) is not int or steps<20 or type(completed) is not int
            or type(count) is not int or completed<0 or count<1 or completed+count>steps):
            raise ValueError('Invalid full-window progress')
        # Keep the original split(key,total_steps), not a new split per allocation.
        keys=jax.random.split(key,steps)[completed:completed+count]
        stages=build_schedule(steps)[completed:completed+count]
        result=self._scan(carry,keys,stages,context)
        jax.block_until_ready(result)
        if self.validate_history is not None:self.validate_history(result[1])
        return result


def save_window(carry,key,*,steps,completed,binding):
    if not isinstance(binding,dict) or not binding:raise ValueError('Context identity required')
    if type(steps) is not int or steps<20 or type(completed) is not int or not 0<=completed<=steps:
        raise ValueError('Invalid progress')
    leaves,tree=jax.tree_util.tree_flatten(carry)
    arrays={f'leaf_{i}':np.asarray(x) for i,x in enumerate(leaves)}
    # Canonical sampler uses legacy uint32[2] keys. Typed keys require an explicit codec.
    arrays['root_key']=np.asarray(key)
    if arrays['root_key'].shape!=(2,) or arrays['root_key'].dtype!=np.dtype('uint32'):
        raise ValueError('Explicit legacy scalar JAX key required')
    if any(x.dtype.hasobject for x in arrays.values()):raise ValueError('Object arrays forbidden')
    meta=dict(schema='bsfm.window-progress.v1',binding_sha256=digest(binding),
              steps=steps,completed=completed,tree=str(tree),
              arrays={n:descriptor(a) for n,a in arrays.items()})
    meta['sha256']=digest(meta)
    arrays['metadata']=np.array(json_text(meta))
    out=io.BytesIO();np.savez(out,**arrays)
    return out.getvalue()


def load_window(payload,template,*,binding,steps):
    with np.load(io.BytesIO(payload),allow_pickle=False) as z:
        arrays={k:z[k].copy() for k in z.files}
    meta=parse_json(str(arrays.pop('metadata')))
    signature=meta.pop('sha256')
    if signature!=digest(meta):raise ValueError('Warmup metadata hash')
    leaves,tree=jax.tree_util.tree_flatten(template)
    if (meta['schema']!='bsfm.window-progress.v1' or meta['binding_sha256']!=digest(binding)
        or meta['steps']!=steps or meta['tree']!=str(tree)):
        raise ValueError('Warmup identity or structure mismatch')
    if type(meta['completed']) is not int or not 0<=meta['completed']<=steps:
        raise ValueError('Warmup progress mismatch')
    if {k:descriptor(v) for k,v in arrays.items()}!=meta['arrays']:
        raise ValueError('Warmup array hash')
    expected={f'leaf_{i}' for i in range(len(leaves))}|{'root_key'}
    if set(arrays)!=expected:raise ValueError('Warmup leaves mismatch')
    key=arrays.pop('root_key')
    if key.shape!=(2,) or key.dtype!=np.dtype('uint32'):raise ValueError('Warmup key')
    for i,t in enumerate(leaves):
        a=arrays[f'leaf_{i}'];t=np.asarray(t)
        if a.shape!=t.shape or a.dtype!=t.dtype:raise ValueError('Warmup leaf type mismatch')
    carry=jax.tree_util.tree_unflatten(tree,[jax.numpy.asarray(arrays[f'leaf_{i}']) for i in range(len(leaves))])
    return carry,jax.numpy.asarray(key),meta['completed']