"""Resumable diagnostic program: bounded factor warmup and Gibbs updates.

Programs and optional per-factor recovery are explicit. No convergence claims.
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
from .flat_control import FlatTarget
from .panel_recovery import (validate_policy, initial_monitor, record_factor,
    finish_sweep, queue_recovery, clear_windows)


def validate_program(recipe):
    required={'seed','method','reference','subcycles','phases','warmup_chunk','unit_estimate_seconds'}
    if set(recipe) not in (required,required|{'recovery'}):raise ValueError('Explicit diagnostic program required')
    if 'recovery' in recipe:validate_policy(recipe['recovery'])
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
        monitor=aux.get('monitor');epoch=0 if monitor is None else monitor['epoch']
        if monitor is not None and monitor['pending']:
            return progress('recovery',epoch=epoch,sweep=aux['sweep'],factor=monitor['pending'][0],
                            adaptation_step=aux['warm_completed'])
        if aux['pc']==len(self.recipe['phases']):return progress('complete',epoch=epoch,sweep=aux['sweep'])
        phase=self.recipe['phases'][aux['pc']]['phase']
        factor=aux['warm_factor'] if 'adaptation' in phase else None
        if aux['gibbs'] is not None and aux['gibbs']['stage']=='factor':
            factor=aux['gibbs']['order'][aux['gibbs']['factor_offset']]
        block=None if aux['gibbs'] is None else aux['gibbs']['stage']
        subcycle=None if aux['gibbs'] is None else aux['gibbs']['inner']
        return progress(phase,epoch=epoch,sweep=aux['sweep'],factor=factor,adaptation_step=aux['warm_completed'],block=block,subcycle=subcycle)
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
        if 'recovery' in self.recipe:aux['monitor']=initial_monitor(len(ep.positions))
        return self._bound(ep,aux,b'',dict(event='initialized',retained=False))
    def _next_phase(self,aux):
        aux.update(pc=aux['pc']+1,phase_done=0,warm_factor=0,warm_completed=0,warm_keys=None,gibbs=None)
    def advance(self,state,cursor):
        tick=time.monotonic()
        ep,aux,window=copy.deepcopy(state);phase=self.recipe['phases'][aux['pc']]
        monitor=aux.get('monitor');recovering=monitor is not None and bool(monitor['pending'])
        if recovering:phase=dict(phase='recovery',length=self.recipe['recovery']['warmup_steps'])
        if not recovering and 'adaptation' not in phase['phase']:
            if aux['gibbs'] is None:aux['gibbs']=self.layer.begin(ep)
            ep,aux['gibbs'],metrics=self.layer.advance(ep,aux['gibbs'])
            metrics.update(phase=phase['phase'],sweep=aux['sweep']+1,retained=False)
            if monitor is not None:
                metrics.update(epoch=monitor['epoch'],sampling_scope='adaptive_diagnostic_not_certified_posterior')
                record_factor(monitor,metrics)
            if aux['gibbs']['stage']=='done':
                aux['sweep']+=1;aux['phase_done']+=1;aux['gibbs']=None
                metrics.update(event='sweep_complete',retained=phase['phase']=='evaluation')
                if monitor is not None:
                    health=finish_sweep(monitor,self.recipe['recovery'],
                        active_blocks=('field',) if isinstance(self.target,FlatTarget) else ('field','hyper'))
                    metrics['health']=health
                    at_end=aux['phase_done']==phase['length']
                    following=None if aux['pc']+1==len(self.recipe['phases']) else self.recipe['phases'][aux['pc']+1]['phase']
                    if health['flags']:
                        if at_end and (following is None or 'adaptation' in following):
                            metrics['recovery_action']='end_of_budget' if following is None else 'scheduled_adaptation_next'
                        else:
                            queue_recovery(monitor,health['flags'])
                            aux.update(warm_keys=None,warm_completed=0)
                            metrics.update(recovery_action='queued_flagged_factors',
                                recovery_factors=list(monitor['pending']),next_epoch=monitor['epoch'])
                    metrics['factor_rewarms']=list(monitor['factor_rewarms'])
                if aux['phase_done']==phase['length']:self._next_phase(aux)
            return self._bound(ep,aux,b'',metrics)
        if aux['warm_keys'] is None:
            keys=jax.random.split(ep.master_key,len(ep.positions)+1);ep.master_key=keys[0]
            aux['warm_keys']=[np.asarray(k).tolist() for k in keys[1:]]
        i=monitor['pending'][0] if recovering else aux['warm_factor'];key=jnp.asarray(aux['warm_keys'][i],dtype=jnp.uint32)
        args,audit=self.tr._inputs(key,ep.positions[i],ep.state,self.target.factor_ids)
        worker=self.tr._runner['progress'];template=worker.initial(args[0])
        binding=dict(program=self.binding,phase=aux['pc'],factor=i,
            position=descriptor(np.asarray(args[0])),context=[descriptor(np.asarray(a)) for a in args[1:]],
            key=descriptor(np.asarray(key)))
        if monitor is not None:binding.update(epoch=monitor['epoch'],recovering=recovering)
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
        if monitor is not None:metrics.update(epoch=monitor['epoch'],recovery=recovering)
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
            aux['warm_completed']=0;window=b''
            if recovering:
                monitor['factor_rewarms'][i]+=1;monitor['pending'].pop(0)
                metrics.update(event='recovery_factor_complete',factor_rewarms=list(monitor['factor_rewarms']))
                if not monitor['pending']:
                    clear_windows(monitor);aux['warm_keys']=None
                    metrics['recovery_batch_complete']=True
            else:
                aux['warm_factor']+=1
                if aux['warm_factor']==len(ep.positions):
                    if monitor is not None:
                        clear_windows(monitor)
                        if phase['phase']=='final_adaptation':monitor['epoch']+=1
                    self._next_phase(aux)
        metrics['block_seconds']=time.monotonic()-tick
        return self._bound(ep,aux,window,metrics)
