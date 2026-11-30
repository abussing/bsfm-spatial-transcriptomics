"""Matched single-paint LAML diagnostics with fixed declared nuisance settings.

Port of the authenticated collapsed_laml_study dense objective and bounded
LAML profile. Uses the canonical harmonic PDE; no generating warp or covariance
is passed to optimization. Input paint is never standardized.
"""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from .geometry import PDE
from .scale_audit import dump,load,components,recovery

SCALE=13.
BOUNDS=[(-1.5,1.5),(-2.5,2.5),(-1.5,1.5)]


class Objective:
    def __init__(self,p,y,zeta):
        self.p,self.y,self.zeta=p,np.asarray(y),float(zeta);self.calls=0;self.seconds=0.
    def full(self,x):
        p=self.p;a,c,d=x[:3];A=np.array([[np.exp(a),0.],[c,np.exp(d)]])
        H,aux=p.tensors(x[3:],True);W,lu,_=p.solveH(H);w=p.P@W;z=w@A.T*SCALE
        R=np.exp(-.5*cdist(z,z,'sqeuclidean'));C=self.zeta*R+(1-self.zeta)*np.eye(len(z))
        return W,w,z,A,R,C,lu,aux
    def __call__(self,x):
        start=time.perf_counter();W,w,z,A,R,C,lu,aux=self.full(x)
        cf=cho_factor(C,lower=True,check_finite=False);a=cho_solve(cf,self.y,check_finite=False)
        value=.5*self.y@a+np.log(np.diag(cf[0])).sum()
        inv=cho_solve(cf,np.eye(len(z)),check_finite=False)
        M=(inv-np.outer(a,a))*(self.zeta*R)
        gz=-(M.sum(1)[:,None]*z-M@z)
        grad=np.r_[SCALE*np.sum(gz[:,0]*w[:,0])*A[0,0],SCALE*np.sum(gz[:,1]*w[:,0]),SCALE*np.sum(gz[:,1]*w[:,1])*A[1,1],
            self.p.pullback(W,lu,self.p.P.T@(gz@A)*SCALE,aux)]
        if not np.isfinite(value) or not np.isfinite(grad).all():raise FloatingPointError('Nonfinite dense LAML objective')
        self.calls+=1;self.seconds+=time.perf_counter()-start
        return float(value),grad


def hessian(fun,x,h=2e-5):
    H=np.column_stack([(fun(x+h*e)[1]-fun(x-h*e)[1])/(2*h) for e in np.eye(len(x))])
    return (H+H.T)/2,float(np.max(abs(H-H.T)))


def fit(root,task):
    start=time.perf_counter();out=root/'fits'/f'task-{task:02d}';out.mkdir(parents=True,exist_ok=True)
    if (out/'selected.json').exists():return
    protocol=json.loads((root/'run-spec.json').read_text());meta=protocol['tasks'][task]
    input_path=root/'inputs'/f'task-{task:02d}.npz'
    if hashlib.sha256(input_path.read_bytes()).hexdigest()!=meta['input_sha256']:raise ValueError('Paint input hash drift')
    data=load(input_path);p=PDE(data['slocs'],k=11);obj=Objective(p,data['paint'],float(data['zeta']))
    q=2*p.q;dim=q+3;pen=np.r_[np.zeros(3),np.ones(q)];x=np.zeros(dim);affine_start=x.copy()
    # Targeted check of the adapted nuisance-scale objective on this actual paint.
    checks=[];probe=np.r_[.03,-.02,.04,np.random.default_rng(91).normal(0,.03,q)]
    value,g=obj(probe)
    for v in np.random.default_rng(9).normal(size=(3,dim)):
        v/=np.linalg.norm(v);h=1e-5;fd=(obj(probe+h*v)[0]-obj(probe-h*v)[0])/(2*h);analytic=g@v
        checks.append(abs(fd-analytic)/max(1.,abs(fd),abs(analytic)))
    if max(checks)>3e-5:raise AssertionError(('paint objective derivative',checks))
    rows=[];attempts=[];xs=[]
    def affine(a):
        val,grad=obj(np.r_[a,np.zeros(q)]);return val,grad[:3]
    def optimize(lam,initial,label):
        tick=time.perf_counter();retry=label!='original'
        if np.isinf(lam):
            opt=minimize(affine,initial[:3],jac=True,method='L-BFGS-B',bounds=BOUNDS,
                options=dict(maxiter=300 if retry else 100,ftol=1e-12 if retry else 1e-10,gtol=1e-6 if retry else 1e-5))
            xx=np.r_[opt.x,np.zeros(q)];H,asym=hessian(affine,opt.x);value,gradient=affine(opt.x)
        else:
            sc=1/np.sqrt(np.r_[np.full(3,len(obj.y)),np.full(q,len(obj.y)/q)+lam])
            bounds=[(lo/a,hi/a) for (lo,hi),a in zip(BOUNDS,sc[:3])]+[(None,None)]*q
            def fun(v):
                xx=v*sc;val,grad=obj(xx);return val+.5*lam*(xx[3:]@xx[3:]),(grad+lam*pen*xx)*sc
            opt=minimize(fun,initial/sc,jac=True,method='L-BFGS-B',bounds=bounds,
                options=dict(maxiter=300 if retry else 100,ftol=1e-12 if retry else 1e-9,gtol=1e-6 if retry else 1e-5,maxcor=20,maxls=20))
            xx=opt.x*sc;H,asym=hessian(obj,xx);H+=np.diag(lam*pen);value,gradient=obj(xx);gradient+=lam*pen*xx
        ev=np.linalg.eigvalsh(H);dec=float(gradient@np.linalg.solve(H,gradient)) if ev[0]>0 else np.inf
        W,w,z,A,R,C,*_=obj.full(xx);geom=p.geom(W);interior=all(lo+1e-4<a<hi-1e-4 for (lo,hi),a in zip(BOUNDS,xx[:3]))
        valid=bool(opt.success and np.max(abs(gradient))<.12 and ev[0]>0 and interior and geom['flips']==0 and dec<=1e-3)
        rough=float(xx[3:]@xx[3:]);laml=-value-.5*np.log(ev).sum() if valid else -np.inf
        if valid and not np.isinf(lam):laml+=-.5*lam*rough+.5*q*np.log(lam)
        row=dict(lambda_=None if np.isinf(lam) else lam,laml=laml,valid=valid,nll=value,gradient_max=float(np.max(abs(gradient))),
            min_hessian=float(ev[0]),hessian_asymmetry=asym,newton_decrement2=dec,roughness=rough,optimizer_success=bool(opt.success),
            message=str(opt.message),iterations=int(opt.nit),attempt=label,seconds=time.perf_counter()-tick,geometry=geom)
        attempts.append(row);dump(out/'attempts.json',attempts);return xx,row,H
    for i,val in enumerate(protocol['smoothing_grid']):
        lam=np.inf if val is None else float(val);x,row,H=optimize(lam,x,'original')
        if not row['valid']:x,row,H=optimize(lam,x,'polish_invalid')
        if not row['valid']:x,row,H=optimize(lam,affine_start,'restart_invalid')
        if i==0:affine_start=x.copy()
        rows.append(row);xs.append(x.copy());dump(out/'candidates.json',rows)
        dump(out/'status.json',dict(status='running',completed_candidates=len(rows),seconds=time.perf_counter()-start,task=meta))
    valid=[i for i,r in enumerate(rows) if r['valid']]
    if not valid:
        dump(out/'failure.json',dict(status='no_valid_candidate',task=meta,seconds=time.perf_counter()-start,checks=checks));return
    selected=max(valid,key=lambda i:rows[i]['laml']);x=xs[selected];W,w,z,A,R,C,*_=obj.full(x)
    np.savez_compressed(out/'fit.npz',x=x,W=W,z=z,R=R,Omega=C,slocs=data['slocs'],input_paint=data['paint'],known_zeta=data['zeta'])
    dump(out/'selected.json',dict(task=meta,selected_index=selected,selected=rows[selected],seconds=time.perf_counter()-start,
        likelihood_calls=obj.calls,likelihood_seconds=obj.seconds,derivative_errors=checks,paint_standardized=False,
        truth_in_optimizer=False,nuisance='Declared oracle zeta; unit physical GP marginal variance; no additional observation noise; identical for all matched paints'))
    print('LAML_PAINT_COMPLETE',task,rows[selected]['lambda_'],flush=True)


def prepare(spec):
    root=Path(spec['output_root']);out=root/'laml';(out/'inputs').mkdir(parents=True,exist_ok=True)
    data=load(Path(spec['inputs'])/'data.npz');truth=load(Path(spec['inputs'])/'truth.npz');tasks=[]
    for k in range(4):
        task=len(tasks);tasks.append(dict(task=task,kind='true_paint',factor=k,endpoint=None))
        np.savez_compressed(out/'inputs'/f'task-{task:02d}.npz',slocs=data['slocs'],paint=truth['eta'][k]/truth['alpha'][k],zeta=truth['zeta'][k])
    for j in range(4):
        ep=load(root/'chains/orbits'/f'chain-{j}'/'endpoint.npz')
        for k in range(4):
            task=len(tasks);tasks.append(dict(task=task,kind='estimated_paint',factor=k,endpoint=j,source_sweep=spec['milestone']))
            np.savez_compressed(out/'inputs'/f'task-{task:02d}.npz',slocs=data['slocs'],paint=ep['F'][k],zeta=truth['zeta'][k])
    for task in tasks:task['input_sha256']=hashlib.sha256((out/'inputs'/f"task-{task['task']:02d}.npz").read_bytes()).hexdigest()
    p=dict(source_commit=spec['source_commit'],tasks=tasks,smoothing_grid=[None,30.,3.,.3,.03],stage='initial 20 fits only',
        parent_spec=spec,known_nuisance='physical F marginal variance 1, true zeta per matched factor, no extra observation variance',
        alignment='Sign/permutation from saved physical B, same as saved-state audit; no rescaling F, no truth warps/starts',
        reference='Authenticated collapsed_laml_study grid, bounded numerical retries, and mode precision criterion; canonical identical 20-ring radius-1.5 PDE')
    dump(out/'run-spec.json',p);print('LAML_INPUTS_PREPARED',len(tasks))


def summarize(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import html
    protocol=json.loads((root/'run-spec.json').read_text());spec=protocol['parent_spec'];audit=Path(spec['output_root'])
    truth=load(Path(spec['inputs'])/'truth.npz');data=load(Path(spec['inputs'])/'data.npz');bank=load(Path(spec['inputs'])/'bank.npz')
    cells,genes=bank['cells'],bank['genes'];ids=data['cell_id'];trueB=truth['loading']*truth['alpha'];trueR=truth['kernels'][:,cells][:,:,cells]
    TS,_,_=components(trueB,truth['zeta'],trueR,ids,cells,genes);TN=np.diag(np.tile(truth['sigma2'][genes],len(cells)));T=TS.sum(0)+TN
    fits={};records=[];failures=[]
    for task in protocol['tasks']:
        j=task['task'];out=root/'fits'/f'task-{j:02d}'
        if not (out/'selected.json').exists():
            failures.append(dict(task=task,diagnostic=json.loads((out/'failure.json').read_text()) if (out/'failure.json').exists() else 'No committed selected fit'));continue
        fitrec=json.loads((out/'selected.json').read_text());d=load(out/'fit.npz');k=task['factor'];fits[j]=d
        trueO=truth['zeta'][k]*truth['kernels'][k]+(1-truth['zeta'][k])*np.eye(len(ids))
        records.append(dict(task=task,selected_lambda=fitrec['selected']['lambda_'],omega_recovery=recovery(d['Omega'],trueO),
            paint_norm=float(np.linalg.norm(d['input_paint'])),true_paint_norm=float(np.linalg.norm(truth['eta'][k]/truth['alpha'][k])),
            seconds=fitrec['seconds'],precision=fitrec['selected']['newton_decrement2'],folds=fitrec['selected']['geometry']['flips']))
    comparisons=[]
    if all(k in fits for k in range(4)):
        R=np.array([fits[k]['R'][np.ix_(cells,cells)] for k in range(4)])
        C=components(trueB,truth['zeta'],R,ids,cells,genes)[0].sum(0)+TN
        comparisons.append(dict(label='True paints, fresh LAML kernels, true B/zeta/noise',recovery=recovery(C,T)))
    for j in range(4):
        if not all(4+4*j+k in fits for k in range(4)):continue
        e=load(audit/'chains/orbits'/f'chain-{j}'/'endpoint.npz');R=np.array([fits[4+4*j+k]['R'][np.ix_(cells,cells)] for k in range(4)])
        from .scale_audit import norm_substitute
        bn=norm_substitute(e['B'],trueB)
        for label,b,z,rr in [('Original endpoint',e['B'],e['zeta'],e['R']),
            ('Estimated-paint LAML shapes; endpoint B/zeta',e['B'],e['zeta'],R),
            ('Estimated-paint LAML shapes; endpoint B, oracle zeta',e['B'],truth['zeta'],R),
            ('Estimated-paint LAML shapes; true B norms and zeta',bn,truth['zeta'],R)]:
            C=components(b,z,rr,ids,cells,genes)[0].sum(0)+e['noise']
            comparisons.append(dict(chain=j,label=label,recovery=recovery(C,T)))
    result=dict(fits=records,failures=failures,recompositions=comparisons,
        caveat='Fresh plug-in LAML diagnostics, not Bayesian posterior intervals. True zeta and unit physical variance are fixed oracle nuisance controls shared across true and estimated paints. No standardization, no generating warp or truth-based fit selection.',
        scoring='Per-fit Omega on all 400 cells; recomposed expression covariance on the original 40-cell/6-gene bank. Endpoint recompositions use that endpoint fitted noise once. True-paint benchmark uses true noise.',
        stage='20 fits; no additional control-endpoint stage submitted')
    dump(root/'results.json',result)
    fig,axes=plt.subplots(1,4,figsize=(13,3.8),sharey=True)
    for k,ax in enumerate(axes):
        rows=[v for v in records if v['task']['factor']==k]
        labels=['True' if v['task']['kind']=='true_paint' else 'E'+str(v['task']['endpoint']) for v in rows]
        ax.bar(labels,[v['omega_recovery']['relative_frobenius'] for v in rows],color=['#426b9e' if x=='True' else '#d96333' for x in labels]);ax.set_title(f'Factor {k+1}');ax.tick_params(axis='x',rotation=30)
    axes[0].set_ylabel('Unit-variance factor covariance error');fig.suptitle('Fresh LAML: true paint versus four estimated endpoint paints');fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(root/f'laml-recovery.{ext}',dpi=160)
    plt.close(fig)
    doc='<!doctype html><meta charset="utf-8"><title>Matched paint LAML diagnostics</title><style>body{font:16px/1.5 system-ui;max-width:1200px;margin:32px auto}img{width:100%}pre{white-space:pre-wrap}</style><h1>Matched true/estimated paint LAML</h1><p>'+html.escape(result['caveat'])+'</p><img src="laml-recovery.png"><pre>'+html.escape(json.dumps(result,indent=2))+'</pre>'
    (root/'report.html').write_text(doc,encoding='utf-8');print('LAML_COMPARISON_COMPLETE',len(records),len(failures))


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path);p.add_argument('--root',type=Path);p.add_argument('--task',type=int);p.add_argument('--prepare',action='store_true');p.add_argument('--summarize',action='store_true');a=p.parse_args()
    if a.prepare:prepare(json.loads(a.spec.read_text()))
    elif a.summarize:summarize(a.root)
    else:fit(a.root,a.task)


if __name__=='__main__':main()
