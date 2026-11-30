"""Exercise the real composite kernels and independent checkpoint/restart."""
import argparse,dataclasses,json,pickle
from pathlib import Path
import numpy as np
from .continue_run import Continuation,PHYSICAL


def equal(a,b,path=''):
    if dataclasses.is_dataclass(a):
        for f in dataclasses.fields(a):equal(getattr(a,f.name),getattr(b,f.name),path+'/'+f.name)
    elif isinstance(a,dict):
        assert set(a)==set(b),path
        for k in a:equal(a[k],b[k],path+'/'+str(k))
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b),path
        for j,(x,y) in enumerate(zip(a,b)):equal(x,y,path+'/'+str(j))
    else:np.testing.assert_equal(a,b,err_msg=path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--spec',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();s=json.loads(a.spec.read_text());a.out.mkdir(parents=True,exist_ok=True)
    assert json.loads((a.out/'analytic-validation.json').read_text())['status']=='passed'
    results=[]
    for arm in ('control','orbits'):
        recipe=json.loads(Path(s['recipes'][arm]).read_text());seed=28001
        def make(name):return Continuation(Path(s['inputs']),a.out/(arm+'-'+name),Path(s['rule']),seed,recipe,Path(s['parents'][0]))
        direct=make('direct');direct.run(stop_after=2)
        resumed=make('restart');resumed.run(stop_after=1)
        resumed=make('restart');resumed.run(stop_after=1)
        x=pickle.loads((a.out/(arm+'-direct')/'checkpoint.pkl').read_bytes())
        y=pickle.loads((a.out/(arm+'-restart')/'checkpoint.pkl').read_bytes())
        for key in PHYSICAL:equal(x['state'][key],y['state'][key],key)
        for key in ('rng','gauge_rng','numpy_rng','kernels'):equal(x[key],y[key],key)
        for f in sorted((a.out/(arm+'-direct')/'draws').glob('*.npz')):
            with np.load(f) as d,np.load(a.out/(arm+'-restart')/'draws'/f.name) as e:
                for key in d.files:equal(d[key],e[key],key)
        events=[json.loads(v) for v in (a.out/(arm+'-direct')/'events.jsonl').read_text().splitlines()]
        updates=[v for v in events if v['event']=='orbit_update']
        assert len(updates)==(2 if arm=='orbits' else 0)
        results.append(dict(arm=arm,matched_complete_sweeps=2,physical_state_exact=True,
            rng_and_kernel_state_exact=True,saved_covariances_exact=True,orbit_blocks=len(updates)))
        print('COMPOSITE_RESTART_PASSED',arm,flush=True)
    (a.out/'validation.json').write_text(json.dumps(dict(status='passed',results=results,truth_read=False),indent=2)+'\n')


if __name__=='__main__':main()
