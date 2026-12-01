"""Fixed-conditional harmonic NUTS start-by-tuning diagnostic.

Uses the original production target and Kernel. It never calls a Gibbs block,
slice transition, optimizer, recovery controller or truth-evaluation function.
"""
import argparse, copy, hashlib, json, os, pickle, signal, time, traceback
from pathlib import Path
import numpy as np
from scipy.special import expit
from .geometry import PDE, PaddedBasis
from .target import FactorTarget, load_rule, features, WIDTHS
from .native_audit import prior_parts
from .mixing_audit import prediction
from .scale_audit import load, dump
from ..sampler.factor_statistics import factor_context

STOP=False
def stop(signum,frame):
    global STOP
    STOP=True


def authenticated_pde(s,path):
    """Read the actual basis; never reconstruct a numerical spline eigenspace."""
    saved=load(path);bs=PaddedBasis.__new__(PaddedBasis)
    for name in ('kn','A','aff','lin','norm'):setattr(bs,name,saved['bs_'+name])
    bs.q=saved['B'].shape[1]
    p=PDE(s,bs=bs)
    for name in ('p','tri','G','area','cent','B'):
        np.testing.assert_allclose(getattr(p,name),saved[name],rtol=0,atol=1e-12)
    return p


def prepare(root):
    spec=json.loads((root/'run-spec.json').read_text())
    for name,h in {**spec['input_hashes'],**spec['code_hashes']}.items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
    a=load(root/'inputs/endpoint.npz');data=load(root/'inputs/data.npz')
    init=load(root/'inputs/initializations.npz');bank=load(root/'inputs/bank.npz')
    p=authenticated_pde(data['slocs'],root/'inputs/basis.npz')
    t=FactorTarget(p,load_rule(root/'inputs/rule.json'),data['Y'].shape[0],len(a['loading']),'harmonic')
    k=spec['raw_factor']
    u,ct,penalty=factor_context(data['Y'],prediction(a['loading'],a['eta'],data['cell_id']),a['loading'],a['eta'],a['sigma2'],a['phi'],a['tau'],np.full(len(a['q']),spec['sharing']),k,data['cell_id'])
    t.set_context(u,ct,penalty,a['logn'][k])
    np.testing.assert_array_equal(init['learned'],a['q'][k]);assert len(init['learned'])==25
    Rs=[]
    for label in ('learned','laml'):
        q=init[label];z,_,R,_=t.geometry(q);Rs.append(R.copy())
        np.testing.assert_allclose(z,init[label+'_warped'],rtol=0,atol=1e-9)
        value,gradient=t.value_gradient(q);expected=spec['initial_target_values'][label]
        assert abs(value-expected)<1e-7,(label,value,expected)
        assert np.isfinite(gradient).all()
    context=dict(endpoint=a,data=data,initializations=init,bank=bank,references=Rs,
        norm=float(np.sum(a['loading'][:,:,k]**2)),spec=spec)
    return t,context


def tuning(ker):
    s=ker.step;M=s.potential._cov.copy()
    return dict(metric_class=type(s.potential).__name__,inverse_mass=M,
        inverse_mass_eigenvalues=np.linalg.eigvalsh(M),step_size=float(s.step_size),
        frozen_step=float(s.step_adapt.current(False)),tune=bool(s.tune),
        target_accept=float(s.target_accept),Emax=float(s.Emax),depth=int(s.max_treedepth),
        early_depth=int(s.early_max_treedepth),integrator=type(s.integrator).__name__,
        metric_meaning='velocity = inverse_mass @ momentum; momentum covariance = inverse(inverse_mass)')


def make_kernel(root,target,q,task,spec):
    from .backend import Kernel
    seed=task['seed'];fresh=task['policy']=='fresh'
    if fresh:
        ker=Kernel(target,q,seed,spec['initial_transitions'],depth=spec['depth'])
    else:
        saved=pickle.loads((root/'inputs/inherited-kernel.pkl').read_bytes())
        # PyMC checks frozen constructor metadata on restore. Reconstruct the
        # original kernel, restore its metric, then supply the diagnostic q to
        # transition(). Constructor q is NOT the diagnostic chain start.
        ker=Kernel(target,saved['initial_q'],saved['seed'],saved['tune'],depth=spec['depth'])
        ker.restore(copy.deepcopy(saved));M=ker.step.potential._cov.copy();eps=ker.step.step_adapt.current(False)
        ker.step.setup_chain(np.random.default_rng(seed),0,spec['initial_transitions']+spec['retained_transitions'])
        np.testing.assert_array_equal(M,ker.step.potential._cov)
        assert eps==ker.step.step_adapt.current(False) and not ker.step.tune
        rec=json.loads((root/'inputs/inherited-receipt.json').read_text())
        np.testing.assert_array_equal(M,np.array(rec['inverse_mass']));assert eps==rec['frozen_step']
    # Same published Kernel.transition, with read-only capture of extra PyMC stats.
    original=ker.step.step;raw={}
    def record(point):
        result=original(point);raw.clear();raw.update(result[1][0]);return result
    ker.step.step=record
    ker.ev.clear()
    return ker,raw


def diagnostics(t,c,q,prior_fn=prior_parts):
    value,g=t.value_gradient(q);prior=prior_fn(t,q,t.nugget)
    z,_,R,aux=t.geometry(q);R0,R1=c['references'];diff=R1-R0
    s=q[0];vs=np.exp(s);vn=np.exp(t.nugget);norm=c['norm']
    row=dict(log_likelihood=value-sum(prior.values()),total_target=value,
        S=norm*vs,N=norm*vn,zeta=float(expit(s-t.nugget)),smoothing=float(np.exp(q[1])),
        h=float(np.sum((R-R0)*diff)/np.sum(diff*diff)),
        distance_learned=float(np.linalg.norm(R-R0)/np.linalg.norm(R0)),
        distance_laml=float(np.linalg.norm(R-R1)/np.linalg.norm(R1)),
        gradient_norm=float(np.linalg.norm(g)),beta_norm=float(np.linalg.norm(q[5:])),
        mean_offdiagonal_correlation=float((R.sum()-np.trace(R))/(len(R)*(len(R)-1))))
    row.update({'prior_'+k:v for k,v in prior.items()})
    row.update({'R_entry_'+str(j):float(R[i,k]) for j,(i,k) in enumerate(c['spec']['correlation_entries'])})
    geom=t.pde.geom(aux[0]);row.update(min_det=geom['min_det'],folded_triangles=geom['flips'])
    cells=c['bank']['cells'];rb=R[np.ix_(cells,cells)]
    return row,rb


def validate(root):
    t,c=prepare(root);s=c['spec'];records=[]
    for task in [s['tasks'][0],s['tasks'][2],s['tasks'][4],s['tasks'][6]]:
        q=c['initializations'][task['start']].copy();ker,raw=make_kernel(root,t,q,task,s)
        cfg=tuning(ker);assert cfg['metric_class']=='QuadPotentialFullAdapt'
        assert cfg['target_accept']==.9 and cfg['Emax']==1000 and cfg['depth']==8 and cfg['early_depth']==8
        value,g=t.value_gradient(q);probes=[]
        for index in [0,1,2,5,16,24]:
            e=np.eye(25)[index];h=1e-5
            fd=(t.value_gradient(q+h*e,gradient=False)-t.value_gradient(q-h*e,gradient=False))/(2*h)
            probes.append(abs(fd-g[index])/max(1,abs(fd),abs(g[index])))
        assert max(probes)<1e-5
        row,R=diagnostics(t,c,q);np.testing.assert_allclose(row['h'],0 if task['start']=='learned' else 1,atol=1e-12)
        records.append(dict(task=task,value=value,gradient=g,derivative_relative_errors=probes,tuning=cfg,
                            initial_hash=hashlib.sha256(q.tobytes()).hexdigest(),S=row['S'],h=row['h']))
    dump(root/'validation.json',dict(passed=True,records=records,transitions_run=0,truth_read=False))
    print('FROZEN_GATE_PASSED',flush=True)


def run(root,task_id,*,prepare_fn=prepare,diagnostics_fn=diagnostics):
    t,c=prepare_fn(root);s=c['spec'];task=s['tasks'][task_id];out=root/'chains'/f'chain-{task_id}';out.mkdir(parents=True,exist_ok=True)
    if (out/'draws.npz').exists():raise RuntimeError('Existing chain outputs; no automatic restart/extension')
    gate=json.loads((root/'validation.json').read_text());assert gate['passed']
    q=c['initializations'][task['start']].copy();ker,raw=make_kernel(root,t,q,task,s);started=time.perf_counter()
    initial_tuning=tuning(ker);dump(out/'initial-tuning.json',initial_tuning)
    np.savez_compressed(out/'initial-state.npz',q=q,gradient=t.value_gradient(q)[1])
    with (out/'initial-kernel.pkl').open('wb') as f:pickle.dump(ker.save(),f,protocol=5)
    data=[];qs=[];banks=[];bank_iters=[];events=[];frozen=None
    row,rb=diagnostics_fn(t,c,q);row.update(iteration=0,elapsed=0.,phase=0);data.append(row);qs.append(q.copy())
    fields=list(row);numeric_fields=fields
    dump(out/'configuration.json',dict(task=task,source_commit=s['source_commit'],basis_sha256=s['input_hashes']['inputs/basis.npz'],
        initial_hash=hashlib.sha256(q.tobytes()).hexdigest(),context_hash=s['input_hashes']['inputs/endpoint.npz'],
        kernel_constructor_seed=ker.seed,fresh_kernel_setup_seed=task['seed']+1,inherited_setup_seed=task['seed'],
        initial_transitions=s['initial_transitions'],retained_transitions=s['retained_transitions'],truth_read=False))
    def checkpoint(status,error=None):
        tmp=out/'draws.tmp.npz'
        np.savez_compressed(tmp,q=np.asarray(qs),metrics=np.array([[v[k] for k in numeric_fields] for v in data]),
                            metric_names=numeric_fields,correlation_bank=np.asarray(banks),bank_iterations=np.asarray(bank_iters))
        os.replace(tmp,out/'draws.npz')
        with (out/'kernel.tmp.pkl').open('wb') as f:pickle.dump(dict(q=q,kernel=ker.save(),completed=len(qs)-1),f,protocol=5)
        os.replace(out/'kernel.tmp.pkl',out/'kernel.pkl')
        dump(out/'status.json',dict(status=status,completed=len(qs)-1,retained=len(banks),seconds=time.perf_counter()-started,
            task=task,error=error,source_commit=s['source_commit'],automatic_extension=False))
    logfile=(out/'transitions.jsonl').open('a',buffering=1)
    try:
        total=s['initial_transitions']+s['retained_transitions']
        for it in range(1,total+1):
            if STOP or time.perf_counter()-started>s['wall_seconds']-120:
                checkpoint('stopped_at_finite_wall_budget');return
            if it==s['initial_transitions']+1:
                ker.freeze();frozen=tuning(ker);dump(out/'frozen-tuning.json',frozen)
                with (out/'frozen-kernel.pkl').open('wb') as f:pickle.dump(ker.save(),f,protocol=5)
            q,stats=ker.transition(q)
            extra={}
            for key in ['energy','model_logp','index_in_trajectory','perf_counter_diff','process_time_diff','divergences']:
                if key in raw and np.ndim(raw[key])==0:extra[key]=float(raw[key])
            if 'warning' in raw and raw['warning'] is not None:extra['warning']=str(raw['warning'])[:2000]
            rec=dict(iteration=it,retained=it>s['initial_transitions'],**stats,**extra)
            logfile.write(json.dumps(rec)+'\n');events.append(rec)
            row,rb=diagnostics_fn(t,c,q);row.update(iteration=it,elapsed=time.perf_counter()-started,phase=int(it>s['initial_transitions']))
            data.append(row);qs.append(q.copy())
            if it>s['initial_transitions']:banks.append(rb.copy());bank_iters.append(it)
            if task['policy']=='inherited':
                assert not ker.step.tune
                np.testing.assert_array_equal(ker.step.potential._cov,np.array(initial_tuning['inverse_mass']))
                assert ker.step.step_adapt.current(False)==initial_tuning['frozen_step']
            if frozen is not None:
                assert not ker.step.tune
                np.testing.assert_array_equal(ker.step.potential._cov,np.array(frozen['inverse_mass']))
                assert ker.step.step_adapt.current(False)==frozen['frozen_step']
            if it%50==0 and it<=s['initial_transitions']:dump(out/f'tuning-{it:04d}.json',tuning(ker))
            if it%25==0:
                checkpoint('running');print('FROZEN_CHAIN',task_id,it,'of',total,'seconds',round(time.perf_counter()-started,1),flush=True)
        dump(out/'final-tuning.json',tuning(ker));checkpoint('complete')
        print('FROZEN_COMPLETE',task_id,time.perf_counter()-started,flush=True)
    except Exception:
        checkpoint('numerical_or_implementation_failure',traceback.format_exc());raise
    finally:logfile.close()


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('mode');args=ap.parse_args()
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGUSR1,stop)
    if args.mode=='validate':validate(args.root)
    else:run(args.root,int(args.mode))
