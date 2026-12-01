"""Projection, fixed-coordinate lifecycle and exact restart validation."""
import argparse,json,pickle
from pathlib import Path
import numpy as np
from .fixed_smoothing import RestrictedTarget,make_runner
from .full_prior import verified_spec
from .prepare import json_write


def gate(root):
    spec=verified_spec(root);out=root/'validation';out.mkdir(exist_ok=True)
    rows=[]
    for index in (0,1,2,3,4,5,6,7):
        task=spec['tasks'][index];r=make_runner(root,task,out/f'initial-{index}')
        initial=dict(np.load(root/task['initial']))
        for key in initial:
            if key=='q':
                np.testing.assert_array_equal(r.state[key][:,np.arange(25)!=1],initial[key][:,np.arange(25)!=1])
            else:np.testing.assert_array_equal(r.state[key],initial[key])
        errors=[];density_errors=[];covariance_errors=[]
        for j in range(r.k):
            r.context(j);t=r.targets[j];q=r.state['q'][j];n=r.state['logn'][j]
            reduced=RestrictedTarget(t,q[1]);x=reduced.reduce(q)
            v,g=reduced.value_gradient(x);fv,fg=t.value_gradient(q)
            assert v==fv;np.testing.assert_array_equal(g,fg[reduced.keep])
            for k in (0,1,3,4,23):
                h=np.eye(24)[k]*1e-5
                fd=(t.value_gradient(reduced.expand(x+h),gradient=False)-t.value_gradient(reduced.expand(x-h),gradient=False))/2e-5
                errors.append(abs(fd-g[k])/max(1,abs(fd),abs(g[k])))
            old=q.copy();old[1]=initial['q'][j,1]
            expected=.5*len(q[5:])*(q[1]-old[1])-.5*(np.exp(q[1])-np.exp(old[1]))*(q[5:]@q[5:])-(q[1]**2-old[1]**2)/8
            actual=t.value_gradient(q,gradient=False)-t.value_gradient(old,gradient=False)
            density_errors.append(abs(actual-expected))
            covariance_errors.append(float(np.max(abs(t.covariance(q,n)-t.covariance(old,n)))))
        assert max(errors)<3e-5
        assert max(density_errors)<1e-8 and max(covariance_errors)==0
        rows.append(dict(task=index,dimension=24,max_scaled_gradient_error=max(errors),
                         max_density_difference_error=max(density_errors),covariance_change=max(covariance_errors)))
        r.log.close()
    short=dict(spec['recipe'],provisional=4,settle=2,adaptation=4,draws=2,
               maximum_sweeps=30,depth=3,audit_stages=False,archive_checkpoint_every=0)
    restarts=[]
    keys=('loading','eta','alpha','zeta','sigma2','phi','delta','tau','q','logn')
    for index in (0,4):
        task=spec['tasks'][index];arm=task['arm']
        direct=make_runner(root,task,out/f'{arm}-direct',short);direct.run(stop_after=36)
        resumed=make_runner(root,task,out/f'{arm}-restart',short);resumed.run(stop_after=7)
        resumed=make_runner(root,task,out/f'{arm}-restart',short);resumed.run(stop_after=28)
        resumed=make_runner(root,task,out/f'{arm}-restart',short);resumed.run(stop_after=1)
        for key in keys:np.testing.assert_array_equal(direct.state[key],resumed.state[key])
        d=pickle.loads((direct.out/'checkpoint.pkl').read_bytes())
        s=pickle.loads((resumed.out/'checkpoint.pkl').read_bytes())
        assert d['rng']==s['rng'] and d['gauge_rng']==s['gauge_rng']
        for a,b in zip(d['numpy_rng'],s['numpy_rng']):np.testing.assert_array_equal(a,b)
        for folder in (direct.out,resumed.out):
            for f in (folder/'draws').glob('*.npz'):
                np.testing.assert_array_equal(np.load(f)['q'][:,1],task['fixed_log_precision'])
        for k in direct.kernels:
            assert k.step.potential._cov.shape==(24,24)
            assert len(k.save()['inner']['initial_q'])==24
        # Exercise the same kernel constructor used by health-triggered rewarm.
        check=make_runner(root,task,out/f'{arm}-restart',short)
        check.state.update(stage='rewarm',factor=1,adapt_done=0)
        check.kernels[1]=None;check.warm_step();check.assert_fixed()
        assert check.kernels[1].step.potential._cov.shape==(24,24)
        check.log.close()
        restarts.append(dict(arm=arm,exact=True,initial_and_production_resumes=True,
                             rewarm_dimension=24,fixed_coordinates=True))
    result=dict(status='passed',actual_states=rows,restarts=restarts,
                truth_read=False,scope='Numerical target restriction and restart mechanics, not statistical adequacy')
    json_write(out/'validation.json',result)
    print('FIXED_SMOOTHING_GATE_PASSED',json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);gate(p.parse_args().root)
