"""Held-out conditional-mean prediction from existing draws; no fitted updates."""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
from .full_prior import verified_spec
from .frozen_geometry import authenticated_pde
from .feature_target import FeatureTarget
from .target import load_rule
from . import feature_backend as fb
from .prepare import json_write


def predict(root,index):
    spec=verified_spec(root);task=spec['tasks'][index];folder=root/task['output']
    status=json.loads((folder/'status.json').read_text());paths=[]
    for f in sorted((folder/'draws').glob('sweep-*.npz')):
        with np.load(f) as d:
            if int(d['epoch'])==status['epoch']:paths.append(f)
    if not paths:return
    chosen=np.unique(np.linspace(0,len(paths)-1,min(spec['prediction_draws'],len(paths)),dtype=int))
    inputs=root/task['inputs'];data=dict(np.load(inputs/'data.npz'));testpath=inputs/'evaluation/prediction.npz'
    rec=json.loads((inputs/'prepared.json').read_text())
    if hashlib.sha256(testpath.read_bytes()).hexdigest()!=rec['hashes']['evaluation/prediction.npz']:raise ValueError('Heldout identity changed')
    test=dict(np.load(testpath));n=data['Y'].shape[1];p=authenticated_pde(np.r_[data['slocs'],test['slocs']],root/spec['basis'])
    t=FeatureTarget(p,load_rule(root/task['rule']),data['Y'].shape[0],len(data['cell_type_names']),task['model'],**spec['numerical_backend'])
    means=[];began=time.perf_counter()
    for ii in chosen:
        with np.load(paths[ii]) as d:
            paints=[]
            for k,q in enumerate(d['q']):
                z,F,aux=t.feature_geometry(q);train=F[:n];new=F[n:]
                ss,nn=t.put(q[0]),t.put(d['logn'][k]);L=fb.covariance_factor(train,ss,nn)
                a=fb.covariance_solve(train,ss,nn,L,t.put(d['eta'][k]))
                paints.append(np.asarray(np.exp(q[0])*(new@(train.T@a))))
            means.append(np.einsum('igk,ki->gi',d['loading'][test['cell_id']],np.asarray(paints)))
    mean=np.mean(means,axis=0);np.savez_compressed(folder/'prediction.npz',mean=mean,draw_conditional_means=means,source_draw_indices=chosen)
    json_write(folder/'prediction.json',dict(draws=len(chosen),epoch=status['epoch'],
        observed_expression_rmse=float(np.sqrt(np.mean((mean-test['Y'])**2))),
        smooth_signal_rmse=float(np.sqrt(np.mean((mean-test['smooth_signal'])**2))),
        prediction_seconds=time.perf_counter()-began,
        definition='Mean of joint-state conditional smooth-factor means; independent heldout factor nugget and gene noise have zero conditional mean.',
        uncertainty='Conditional means only; no claim that their spread is full predictive uncertainty.'))
    print('PREDICTED',index,len(chosen),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('root',type=Path);a.add_argument('task',type=int);v=a.parse_args();predict(v.root,v.task)
