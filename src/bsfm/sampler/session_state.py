"""Complete diagnostic endpoint plus in-progress controller state, without pickle."""
import io
import numpy as np
from .checkpoint_rng import (generator_record,restore_generator,global_record,
    restore_global,key_record,restore_key,json_text,parse_json)
from .checkpoint_contract import digest
from .contracts import GaussianState
from .field_target import FieldPosition
from .layer4 import STATE_ARRAYS
from .chart import validate_chart_state
from .retained_records import descriptor
from .run_initialization import Endpoint


def encode_state(ep,aux,window,*,binding,target):
    arrays={n:np.array(getattr(ep.state,n),copy=True) for n in STATE_ARRAYS}
    kr,kd=key_record(ep.master_key)
    arrays.update(positions=np.stack([p.values for p in ep.positions]),
        steps=np.asarray([[t.step_size,t.hyper_step_size] for t in ep.tuning],dtype=float).reshape(-1,2),
        masses=np.asarray([t.inverse_mass_matrix for t in ep.tuning],dtype=float).reshape(-1,target.position_dimension),
        b_sigma2=ep.b_sigma2,master_key=kd,global_keys=ep.numpy_global_state[1],
        window=np.frombuffer(window or b'',dtype=np.uint8))
    meta=dict(schema='bsfm.diagnostic-session-state.v1',binding=digest(binding),target=target.identity,
        factors=list(target.factor_ids),aux=aux,evidence=ep.evidence,
        rng=dict(eta=generator_record(ep.eta_rng),gauge=generator_record(ep.gauge_rng),
            numpy=global_record(ep.numpy_global_state),jax=kr),
        arrays={n:descriptor(a) for n,a in arrays.items()})
    meta['sha256']=digest(meta);arrays['metadata']=np.array(json_text(meta))
    out=io.BytesIO();np.savez(out,**arrays);return out.getvalue()


def decode_state(payload,*,binding,target,transition):
    with np.load(io.BytesIO(payload),allow_pickle=False) as z:
        if len(set(z.files))!=len(z.files):raise ValueError('Duplicate state arrays')
        arrays={n:z[n].copy() for n in z.files}
    meta=parse_json(str(arrays.pop('metadata')));signature=meta.pop('sha256')
    if signature!=digest(meta):raise ValueError('Session metadata hash')
    if (meta['schema']!='bsfm.diagnostic-session-state.v1' or meta['binding']!=digest(binding)
        or meta['target']!=target.identity or meta['factors']!=list(target.factor_ids)):
        raise ValueError('Session identity mismatch')
    if {n:descriptor(a) for n,a in arrays.items()}!=meta['arrays']:raise ValueError('Session array hash')
    state=GaussianState(**{n:arrays[n] for n in STATE_ARRAYS},input_identity_json=target.inputs.identity_json)
    state.validate(target.inputs,factors=len(target.factor_ids))
    ps=tuple(FieldPosition(arrays['positions'][i],fid,target.identity) for i,fid in enumerate(target.factor_ids))
    for i,p in enumerate(ps):validate_chart_state(target,p,state,i)
    if len(arrays['steps'])>len(ps) or len(arrays['steps'])!=len(arrays['masses']):raise ValueError('Tuning count')
    ts=tuple(transition.tuning(target.factor_ids[i],step_size=float(step[0]),hyper_step_size=float(step[1]),
        inverse_mass_matrix=arrays['masses'][i]) for i,step in enumerate(arrays['steps']))
    r=meta['rng']
    ep=Endpoint(state,ps,ts,restore_generator(r['eta']),restore_generator(r['gauge']),
        restore_key(r['jax'],arrays['master_key']),restore_global(r['numpy'],arrays['global_keys']),
        arrays['b_sigma2'],meta['evidence'])
    return ep,meta['aux'],arrays['window'].tobytes()
