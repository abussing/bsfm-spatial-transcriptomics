"""Read-only factor-basis audit of authenticated saved BSFM states.

No sampler transitions, restarts, posterior retuning, or truth-based fitting.
Orthogonal B -> B R, f -> R.T f preserves B f and has unit Jacobian.
Density profiles condition on saved kernels/noise/tau; phi is either fixed or
integrated analytically. A second likelihood integrates ALL factor paints.
Truth appears only in recovery evaluation and explicitly labeled oracle controls.
"""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve
from scipy.optimize import linear_sum_assignment


def write_json(path, value):
    def default(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, default=default, indent=2)+'\n')
    tmp.replace(path)


def rotation(k, i, j, degrees):
    t = np.deg2rad(degrees); c, s = np.cos(t), np.sin(t)
    R = np.eye(k)
    R[i, i] = R[j, j] = c; R[i, j] = -s; R[j, i] = s
    return R


def prediction(B, F, ids):
    return np.einsum('ngk,kn->gn', B[ids], F)


def loading_quadratic(B, sharing=.2):
    c = len(B)
    return (np.sum(B*B, axis=0)-sharing/(1-sharing+c*sharing)*np.sum(B, axis=0)**2)/(1-sharing)


def loading_logp(B, phi, tau, collapse_phi=False):
    q = loading_quadratic(B)
    if collapse_phi:
        return float(-(1.5+len(B)/2)*np.log(1.5+.5*tau*q).sum())
    return float(-.5*np.sum(phi*tau*q))


class MarginalPaints:
    """Exact Gaussian Y likelihood with all standardized factors integrated out.

    Uses the n*K precision system, not a dense n*G observation covariance.
    Constants independent of B are retained except -n*G*log(2*pi)/2.
    """
    def __init__(self, Y, ids, sigma, kernels):
        self.Y, self.ids, self.sigma = Y, ids, sigma
        self.k, self.n = len(kernels), Y.shape[1]
        self.inverse = []; self.logdet = 0.
        for Q in kernels:
            cf = cho_factor(Q, lower=True, check_finite=False)
            self.inverse.append(cho_solve(cf, np.eye(self.n), check_finite=False))
            self.logdet += 2*np.log(np.diag(cf[0])).sum()
        self.base = block_diag(*self.inverse)
        self.constant = self.n*np.log(sigma).sum()+np.sum(Y*Y/sigma[:, None])+self.logdet

    def value(self, B):
        P = self.base.copy(); rhs = np.zeros((self.k, self.n))
        for c in range(len(B)):
            ix = np.flatnonzero(self.ids == c)
            U = B[c].T@(B[c]/self.sigma[:, None])
            rhs[:, ix] = B[c].T@(self.Y[:, ix]/self.sigma[:, None])
            for j in range(self.k):
                for l in range(self.k): P[j*self.n+ix, l*self.n+ix] += U[j, l]
        cf = cho_factor(P, lower=True, check_finite=False)
        rhs = rhs.ravel()
        return float(-.5*(self.constant+2*np.log(np.diag(cf[0])).sum()-rhs@cho_solve(cf, rhs, check_finite=False)))


def bank_covariance(B, kernels, sigma, ids, cells, genes):
    ci = np.repeat(np.arange(len(cells)), len(genes)); gg = np.tile(genes, len(cells))
    load = B[ids[cells[ci]], gg, :]
    C = np.zeros((len(ci), len(ci)))
    for j in range(B.shape[-1]): C += np.outer(load[:, j], load[:, j])*kernels[j][ci[:, None], ci[None, :]]
    C.flat[::len(C)+1] += sigma[gg]
    return C


def recovery(C, T):
    return dict(frob=float(np.linalg.norm(C-T)/np.linalg.norm(T)),
                cosine=float(np.sum(C*T)/(np.linalg.norm(C)*np.linalg.norm(T))))


def basis_metrics(B, F, trueB, trueF, initB):
    k = B.shape[-1]; b = B.reshape(-1, k); tb = trueB.reshape(-1, k)
    cosine = tb.T@b/(np.linalg.norm(tb, axis=0)[:, None]*np.linalg.norm(b, axis=0)[None, :])
    _, order = linear_sum_assignment(-abs(cosine)); sign = np.sign(cosine[np.arange(k), order])
    b = b[:, order]*sign; f = F[order]*sign[:, None]
    bn = b/np.linalg.norm(b, axis=0); tn = tb/np.linalg.norm(tb, axis=0)
    m = np.linalg.lstsq(bn, tn, rcond=None)[0]
    init = initB.reshape(-1, k); init = init/np.linalg.norm(init, axis=0)
    cinit = init.T@bn; ii, jj = linear_sum_assignment(-abs(cinit))
    return dict(order=order, loading_cosines=np.diag(tn.T@bn),
        norm_ratio=np.linalg.norm(b, axis=0)/np.linalg.norm(tb, axis=0),
        mixing_map=m, span_residual=float(np.linalg.norm(b@np.linalg.lstsq(b, tb, rcond=None)[0]-tb)/np.linalg.norm(tb)),
        init_cosines=abs(cinit[ii, jj]), paint_correlations=[float(np.corrcoef(f[j], trueF[j])[0, 1]) for j in range(k)],
        paint_correlation_matrix=np.corrcoef(f))


def self_test():
    rng = np.random.default_rng(713); c, g, k, n = 2, 3, 2, 5
    B = rng.normal(size=(c,g,k)); F = rng.normal(size=(k,n)); ids = np.arange(n)%c
    Y = rng.normal(size=(g,n)); sigma = np.exp(rng.normal(size=g)); Q=[]
    for j in range(k):
        A=rng.normal(size=(n,n)); Q.append(A@A.T+.5*np.eye(n))
    m = MarginalPaints(Y,ids,sigma,Q)
    A=np.zeros((g*n,k*n))
    for i in range(n):
        for gene in range(g):
            for j in range(k): A[gene*n+i,j*n+i]=B[ids[i],gene,j]
    C=A@block_diag(*Q)@A.T+np.diag(np.repeat(sigma,n))
    cf=cho_factor(C,lower=True); y=Y.ravel()
    direct=float(-np.log(np.diag(cf[0])).sum()-.5*y@cho_solve(cf,y))
    err=abs(direct-m.value(B)); assert err<1e-10,err
    R=rotation(k,0,1,23); Br=B@R; Fr=R.T@F
    product=float(np.max(abs(prediction(B,F,ids)-prediction(Br,Fr,ids))))
    assert product<1e-12
    grams=np.array([F@I@F.T for I in m.inverse])
    gram_value=-.5*sum(R[:,j]@grams[j]@R[:,j] for j in range(k))
    direct_value=-.5*sum(Fr[j]@m.inverse[j]@Fr[j] for j in range(k))
    assert abs(gram_value-direct_value)<1e-10
    O=.8*np.eye(c)+.2*np.ones((c,c))
    q=np.einsum('cgk,cd,dgk->gk',B,np.linalg.inv(O),B)
    assert np.max(abs(q-loading_quadratic(B)))<1e-12
    print(json.dumps(dict(status='passed',marginal_dense_error=err,rotation_product_error=product)),flush=True)


def main(spec_path, chain):
    started=time.perf_counter(); spec=json.loads(spec_path.read_text())
    from .target import load_rule, features
    root=Path(spec['inputs']); runs=Path(spec['runs']); out=Path(spec['out'])/f'chain-{chain}'
    out.mkdir(parents=True,exist_ok=True)
    for path, expected in spec['input_hashes'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,path
    index_path=Path(spec['snapshot_index'])
    assert hashlib.sha256(index_path.read_bytes()).hexdigest()==spec['snapshot_index_sha256']
    snapshot_index=json.loads(index_path.read_text())
    data=dict(np.load(root/'data.npz')); truth=dict(np.load(root/'truth.npz'))
    bank=dict(np.load(root/'bank.npz')); init=dict(np.load(root/'gpinit.npz'))
    ids=data['cell_id']; Y=data['Y']; cells=bank['cells']; genes=bank['genes']; n=Y.shape[1]
    k=len(truth['alpha']); trueB=truth['loading']*truth['alpha']; trueF=truth['eta']/truth['alpha'][:,None]
    Qt=np.array([truth['zeta'][j]*truth['kernels'][j]+(1-truth['zeta'][j])*np.eye(n) for j in range(k)])
    T=bank_covariance(trueB,Qt[:,cells][:,:,cells],truth['sigma2'],ids,cells,genes)
    rule=load_rule(Path(spec['rule'])); profiles=[]; traces=[]; validations=[]
    for model in spec['models']:
        folder=runs/f'{model}-{chain}'; status=json.loads((folder/'status.json').read_text())
        assert status['status']=='complete'
        paths=sorted((folder/'draws').glob('sweep-*.npz'))
        chosen={min(paths,key=lambda p:abs(int(p.stem.split('-')[-1])-s)) for s in spec['profile_sweeps']}
        for ix,path in enumerate(paths):
            if ix%spec['trace_stride'] and path not in chosen and path!=paths[-1]:continue
            assert hashlib.sha256(path.read_bytes()).hexdigest()==snapshot_index[str(path)],str(path)
            d=dict(np.load(path)); B=d['loading']*d['alpha']; F=d['eta']/d['alpha'][:,None]
            Qbank=np.array([d['zeta'][j]*d['kernels'][j]+(1-d['zeta'][j])*np.eye(len(cells)) for j in range(k)])
            cov=bank_covariance(B,Qbank,d['sigma2'],ids,cells,genes)
            metrics=basis_metrics(B,F,trueB,trueF,init['Lam_seed'])
            tr=dict(model=model,chain=chain,sweep=int(d['sweep']),**metrics,**recovery(cov,T),
                sigma_ratio=float(np.median(d['sigma2']/truth['sigma2'])),tau=d['tau'])
            traces.append(tr)
            if path not in chosen:continue
            Rfull=np.array([features(z,*rule)@features(z,*rule).T for z in d['warped']])
            full_error=float(np.max(abs(Rfull[:,cells][:,:,cells]-d['kernels'])))
            assert full_error<1e-10,full_error
            Q=np.array([d['zeta'][j]*Rfull[j]+(1-d['zeta'][j])*np.eye(n) for j in range(k)])
            marginal=MarginalPaints(Y,ids,d['sigma2'],Q)
            grams=np.array([F@I@F.T for I in marginal.inverse])
            basepaint=-.5*sum(grams[j,j,j] for j in range(k))
            baseload=loading_logp(B,d['phi'],d['tau']); baseloadcollapsed=loading_logp(B,d['phi'],d['tau'],True)
            basepred=prediction(B,F,ids); basell=-.5*np.sum((Y-basepred)**2/d['sigma2'][:,None])
            marginal_base=marginal.value(B)
            oracle=None; oracle_base=None
            if path==paths[-1]:
                # Oracle kernels are matched by loading cosine, used only as an evaluator control.
                qmatch=np.empty_like(Qt)
                for truthj,fitj in enumerate(metrics['order']):qmatch[fitj]=Qt[truthj]
                oracle=MarginalPaints(Y,ids,d['sigma2'],qmatch);oracle_base=oracle.value(B)
            validators=dict(model=model,chain=chain,sweep=int(d['sweep']),feature_bank_max_error=full_error,product_max_error=0.)
            for i,j in itertools.combinations(range(k),2):
                rows=[]
                for angle in spec['angles']:
                    rot=rotation(k,i,j,angle); br=B@rot; fr=rot.T@F
                    dp=-.5*sum(rot[:,l]@grams[l]@rot[:,l] for l in range(k))-basepaint
                    dl=loading_logp(br,d['phi'],d['tau'])-baseload
                    dlc=loading_logp(br,d['phi'],d['tau'],True)-baseloadcollapsed
                    pred=prediction(br,fr,ids)
                    validators['product_max_error']=max(validators['product_max_error'],float(np.max(abs(pred-basepred))))
                    lone=prediction(br,F,ids); fone=prediction(B,fr,ids)
                    row=dict(degrees=float(angle),paint_prior_delta=float(dp),loading_prior_delta=float(dl),
                        loading_prior_phi_marginal_delta=float(dlc),joint_delta=float(dp+dl),joint_phi_marginal_delta=float(dp+dlc),
                        loading_only_data_delta=float(-.5*np.sum((Y-lone)**2/d['sigma2'][:,None])-basell),
                        paint_only_data_delta=float(-.5*np.sum((Y-fone)**2/d['sigma2'][:,None])-basell),
                        **recovery(bank_covariance(br,Qbank,d['sigma2'],ids,cells,genes),T))
                    if path==paths[-1]:
                        ml=marginal.value(br)-marginal_base
                        ol=oracle.value(br)-oracle_base
                        row.update(marginal_data_delta=ml,marginal_posterior_delta=ml+dl,
                            marginal_posterior_phi_marginal_delta=ml+dlc,oracle_kernel_marginal_data_delta=ol,
                            oracle_kernel_posterior_phi_marginal_delta=ol+dlc)
                    rows.append(row)
                zero=next(x for x in rows if x['degrees']==0)
                for key in ['joint_delta','joint_phi_marginal_delta','loading_only_data_delta','paint_only_data_delta']:
                    assert abs(zero[key])<1e-8,(key,zero[key])
                criteria=['joint_delta','joint_phi_marginal_delta']
                if path==paths[-1]:criteria+=['marginal_data_delta','marginal_posterior_delta','marginal_posterior_phi_marginal_delta','oracle_kernel_marginal_data_delta','oracle_kernel_posterior_phi_marginal_delta']
                best={key:max(rows,key=lambda x:x[key]) for key in criteria}
                profiles.append(dict(model=model,chain=chain,sweep=int(d['sweep']),pair=[i,j],base_recovery=recovery(cov,T),best=best,rows=rows))
            assert validators['product_max_error']<1e-10,validators
            validations.append(validators)
            write_json(out/'partial.json',dict(traces=traces,profiles=profiles,validation=validations))
            print('PROFILE_COMPLETE',model,chain,int(d['sweep']),round(time.perf_counter()-started,1),flush=True)
    result=dict(status='complete',chain=chain,seconds=time.perf_counter()-started,
        interpretation='Profiles at fixed saved covariance parameters and noise. Joint rotations preserve fitted expression. Conditional density improvements are not posterior mass or a convergence proof. Oracle kernels and recovery use truth only for evaluation; no fits are modified.',
        traces=traces,profiles=profiles,validation=validations)
    write_json(out/'results.json',result);print('AUDIT_COMPLETE',chain,round(result['seconds'],1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--spec',type=Path);parser.add_argument('--chain',type=int)
    args=parser.parse_args()
    if args.self_test:self_test()
    else:main(args.spec,args.chain)
