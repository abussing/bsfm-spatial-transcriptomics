"""Resumable diagnostic program: bounded factor warmup and Gibbs updates.

Programs are explicit. No implicit rewarming, convergence claims or run budgets.
"""
import copy
import time
import jax
import jax.numpy as jnp
import numpy as np
from .checkpoint_contract import digest
from .contracts import logical_hash
from .field_target import FieldPosition
from .run_initialization import initialize
from .session_state import encode_state,decode_state
from .gibbs_progress import GibbsProgress
from .panel_methods import make_transition
from .window_progress import save_window,load_window
from .retained_records import descriptor
from .retained_diagnostics import encode
from .experiment_sessions import Boundary,progress


def validate_program(recipe):
    required={'seed','method','reference','subcycles','phases','warmup_chunk','unit_estimate_seconds'}
    if set(recipe)!=required:raise ValueError('Explicit diagnostic program required')
    if type(recipe['seed']) is not int:raise ValueError('Explicit seed')
    if recipe['method'] not in ('original_joint','variance_joint','nugget_slice'):raise ValueError('Method')
    if recipe['reference'] is not None and (len(recipe['reference'])!=2 or not np.isfinite(recipe['reference']).all()):raise ValueError('Reference')
    if type(recipe['subcycles']) is not int or recipe['subcycles'] not in (1,3,9):raise ValueError('Subcycles')
    if type(recipe['warmup_chunk']) is not int or not 1<=recipe['warmup_chunk']<=20:raise ValueError('Warmup chunk')
    if not 0<recipe['unit_estimate_seconds']<3600:raise ValueError('Unit budget')
    phases=recipe['phases']
    if not phases or phases[0]['phase']!='provisional_adaptation':raise ValueError('Start with provisional warmup')
    seen=set()
    for row in phases:
        if set(row)!={'phase','length'}:raise ValueError('Phase fields')
        phase=row['phase']
        if phase not in ('provisional_adaptation','final_adaptation','settling','evaluation'):raise ValueError('Phase')
        if phase in seen:raise ValueError('Duplicate phase')
        seen.add(phase)
        if type(row['length']) is not int or row['length']<(20 if 'adaptation' in phase else 1):raise ValueError('Phase length')
    if phases[-1]['phase']!='evaluation':raise ValueError('Evaluation must be last')
    return recipe


class PanelBackend:
    def __init__(self,target,loading,eta,recipe,*,authenticate):
        self.target=target;self.loading=loading;self.eta=eta
        self.recipe=validate_program(copy.deepcopy(recipe));self.authenticator=authenticate
        self.tr=make_transition(target,method=recipe['method'],reference=recipe['reference'])
        self.binding=None;self.layer=None
    def authenticate(self,spec,task):
        if task['recipe']!=self.recipe:raise ValueError('Program mismatch')
        self.authenticator(spec,task)
        self.target._validate_identities()
        self.binding=dict(panel=digest(spec),task=digest(task),target=self.target.identity)
    def estimate_seconds(self,state,cursor):return float(self.recipe['unit_estimate_seconds'])
    def _cursor(self,aux):
        if aux['pc']==len(self.recipe['phases']):return progress('complete',sweep=aux['sweep'])
        phase=self.recipe['phases'][aux['pc']]['phase']
        factor=aux['warm_factor'] if 'adaptation' in phase else None
        if aux['gibbs'] is not None and aux['gibbs']['stage']=='factor':
            factor=aux['gibbs']['order'][aux['gibbs']['factor_offset']]
        block=None if aux['gibbs'] is None else aux['gibbs']['stage']
        subcycle=None if aux['gibbs'] is None else aux['gibbs']['inner']
        return progress(phase,sweep=aux['sweep'],factor=factor,adaptation_step=aux['warm_completed'],block=block,subcycle=subcycle)
    def _bound(self,ep,aux,window,metrics):
        return Boundary(encode_state(ep,aux,window,binding=self.binding,target=self.target),self._cursor(aux),metrics)
    def decode(self,payload,cursor):
        ep,aux,window=decode_state(payload,binding=self.binding,target=self.target,transition=self.tr)
        if self._cursor(aux)!=cursor:raise ValueError('Controller cursor mismatch')
        if self.layer is None:
            self.layer=GibbsProgress(self.target,self.tr,b_sigma2=ep.b_sigma2,subcycles=self.recipe['subcycles'])
        return ep,aux,window
    def initial(self):
        ep,keys=initialize(self.target,self.loading,self.eta,seed=self.recipe['seed'])
        aux=dict(pc=0,phase_done=0,sweep=0,warm_factor=0,warm_completed=0,
                 warm_keys=[np.asarray(k).tolist() for k in keys],gibbs=None)
        return self._bound(ep,aux,b'',dict(event='initialized',retained=False))
    def _next_phase(self,aux):
        aux.update(pc=aux['pc']+1,phase_done=0,warm_factor=0,warm_completed=0,warm_keys=None,gibbs=None)
    def advance(self,state,cursor):
        ep,aux,window=copy.deepcopy(state);phase=self.recipe['phases'][aux['pc']]
        if 'adaptation' not in phase['phase']:
            if aux['gibbs'] is None:aux['gibbs']=self.layer.begin(ep)
            ep,aux['gibbs'],metrics=self.layer.advance(ep,aux['gibbs'])
            metrics.update(phase=phase['phase'],sweep=aux['sweep']+1,retained=False)
            if aux['gibbs']['stage']=='done':
                aux['sweep']+=1;aux['phase_done']+=1;aux['gibbs']=None
                metrics.update(event='sweep_complete',retained=phase['phase']=='evaluation')
                if aux['phase_done']==phase['length']:self._next_phase(aux)
            return self._bound(ep,aux,b'',metrics)
        if aux['warm_keys'] is None:
            keys=jax.random.split(ep.master_key,len(ep.positions)+1);ep.master_key=keys[0]
            aux['warm_keys']=[np.asarray(k).tolist() for k in keys[1:]]
        i=aux['warm_factor'];key=jnp.asarray(aux['warm_keys'][i],dtype=jnp.uint32)
        args,audit=self.tr._inputs(key,ep.positions[i],ep.state,self.target.factor_ids)
        worker=self.tr._runner['progress'];template=worker.initial(args[0])
        binding=dict(program=self.binding,phase=aux['pc'],factor=i,
            position=descriptor(np.asarray(args[0])),context=[descriptor(np.asarray(a)) for a in args[1:]],
            key=descriptor(np.asarray(key)))
        if window:
            carry,saved_key,completed=load_window(window,template,binding=binding,steps=phase['length'])
            if completed!=aux['warm_completed'] or not np.array_equal(saved_key,key):raise ValueError('Window cursor/key')
        else:carry=template
        count=min(self.recipe['warmup_chunk'],phase['length']-aux['warm_completed'])
        carry,history=worker.advance(key,carry,args[1:],steps=phase['length'],
            completed=aux['warm_completed'],count=count)
        self.tr._validate_info(history.info)
        aux['warm_completed']+=count
        metrics=dict(event='warmup_chunk',phase=phase['phase'],factor=i,
            completed=aux['warm_completed'],history=encode(history),retained=False)
        if aux['warm_completed']<phase['length']:
            window=save_window(carry,key,steps=phase['length'],completed=aux['warm_completed'],binding=binding)
        else:
            ns,raw=worker.final(carry,args[1:])
            info=jax.tree.map(lambda x:x[-1],history.info)
            result=self.tr._result(ns,info,ep.positions[i],audit)
            tuning=self.tr.tuning(ep.positions[i].factor_id,step_size=float(raw['step_size']),
                hyper_step_size=float(raw['hyper_step_size']),inverse_mass_matrix=np.asarray(raw['inverse_mass_matrix']))
            ps=list(ep.positions);ps[i]=result.position;ep.positions=tuple(ps)
            ts=list(ep.tuning)
            if len(ts)==i:ts.append(tuning)
            else:ts[i]=tuning
            ep.tuning=tuple(ts);p=ps[i].values
            ep.state.alpha[i]=float(np.exp(p[0]));ep.state.zeta[i]=float(jax.nn.sigmoid(jnp.asarray(p[1])))
            ep.state.eta[i],ea=self.target.draw_eta(ps[i],ep.state,ep.eta_rng,state_factor_ids=self.target.factor_ids)
            for name in ('u_sha256','ct_sha256'):
                if ea[name]!=audit['context'][name]:raise RuntimeError('Warmup eta context changed')
            metrics.update(event='warmup_factor_complete',eta_audit=encode(ea),tuning=encode(tuning))
            aux['warm_factor']+=1;aux['warm_completed']=0;window=b''
            if aux['warm_factor']==len(ep.positions):self._next_phase(aux)
        return self._bound(ep,aux,window,metrics)
