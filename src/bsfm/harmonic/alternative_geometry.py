"""Bounded direct sampling of the audited nugget-anchored loading conditional.

This is diagnostic code. Production FactorTarget and Kernel are unchanged.
"""
import argparse, hashlib, json, signal
from pathlib import Path
import numpy as np
from scipy.special import expit
from .target import FactorTarget
from ..sampler.contracts import MU_LOG_ALPHA, VAR_LOG_ALPHA


class AlternativeTarget(FactorTarget):
    """Replace loading density and Jacobian algebraically, without cancellation."""
    c0 = .5

    def prior(self, q, n):
        parts = self.parts(q, n)
        s, rho, beta = q[0], q[1], q[5:]
        loga = .5*np.logaddexp(s, n)
        zeta = expit(s-n)
        g = np.zeros_like(q)
        ga = -(loga-MU_LOG_ALPHA)/VAR_LOG_ALPHA
        gb = 2.-4*zeta
        g[0] = .5*zeta*ga+gb
        # Not sampled here, but retain the correct derivative for auditing.
        gn = (.5*self.loading_dimension-.5*np.exp(n)/self.c0*self.penalty
              +.5*(1-zeta)*ga-gb)
        if self.model == 'flat':
            g[1] = -(q[1]-np.log(.18))/.25**2
        else:
            precision = np.exp(rho)
            g[1] = .5*len(beta)-.5*precision*(beta@beta)-rho/4
            g[5:] = -precision*beta
            g[2:5] = -2*np.tanh(q[2:5])
        return float(sum(parts.values())), g, float(gn)

    def parts(self, q, n):
        s, rho, beta, v = q[0], q[1], q[5:], q[2:5]
        loga = .5*np.logaddexp(s, n)
        if self.model == 'flat':
            return dict(
                loading_normalization=float(.5*self.loading_dimension*(n-np.log(self.c0))),
                loading_quadratic=float(-.5*np.exp(n)/self.c0*self.penalty),
                logalpha_prior=float(-.5*(loga-MU_LOG_ALPHA)**2/VAR_LOG_ALPHA),
                zeta_prior_and_scale_jacobian=float(-2*np.logaddexp(0,n-s)-2*np.logaddexp(0,s-n)-np.log(2)),
                range_prior=float(-.5*((q[1]-np.log(.18))/.25)**2))
        return dict(
            loading_normalization=float(.5*self.loading_dimension*(n-np.log(self.c0))),
            loading_quadratic=float(-.5*np.exp(n)/self.c0*self.penalty),
            logalpha_prior=float(-.5*(loga-MU_LOG_ALPHA)**2/VAR_LOG_ALPHA),
            zeta_prior_and_scale_jacobian=float(-2*np.logaddexp(0,n-s)-2*np.logaddexp(0,s-n)-np.log(2)),
            coefficient_normalization=float(.5*len(beta)*rho),
            coefficient_penalty=float(-.5*np.exp(rho)*(beta@beta)),
            smoothing_hyperprior=float(-rho*rho/8),
            affine_jacobian=float(np.sum(2*(np.log(2)-abs(v)-np.log1p(np.exp(-2*abs(v)))))))

    def correction(self, q):
        total = np.exp(q[0])+np.exp(self.nugget)
        loga = self.nugget-np.log(self.c0)-np.logaddexp(q[0],self.nugget)
        delta = .5*self.loading_dimension*loga-.5*(np.exp(self.nugget)/self.c0-total)*self.penalty
        g = np.zeros_like(q)
        g[0] = .5*expit(q[0]-self.nugget)*(total*self.penalty-self.loading_dimension)
        return float(delta), g


def prepare(root):
    from . import frozen_geometry as fg
    original, c = fg.prepare(root)
    assert c['spec']['alternative_c0'] == .5
    assert original.loading_dimension == c['spec']['loading_dimension']
    target = AlternativeTarget.__new__(AlternativeTarget)
    target.__dict__ = original.__dict__.copy()
    c['original_target'] = original
    return target, c


def diagnostics(t,c,q):
    from . import frozen_geometry as fg
    from .native_audit import prior_parts
    row, rb = fg.diagnostics(t,c,q,prior_fn=lambda target,q,n:target.parts(q,n))
    delta,_ = t.correction(q)
    parts = prior_parts(c['original_target'],q,t.nugget)
    row.update(original_total_target=row['total_target']-delta,loading_prior_change=delta,
               original_loading_prior=parts['loading_normalization']+parts['loading_quadratic'],
               alternative_loading_prior=row['prior_loading_normalization']+row['prior_loading_quadratic'])
    return row, rb


def validate(root):
    from . import frozen_geometry as fg
    from .geometry_reweight import independent_loading_check
    from .scale_audit import dump
    t,c=prepare(root);o=c['original_target'];records=[];s=c['spec']
    assert s['initial_transitions']==500 and s['retained_transitions']==500
    assert len(s['tasks'])==4 and all(x['policy']=='fresh' for x in s['tasks'])
    for label in ('learned','laml'):
        initial=c['initializations'][label]
        assert hashlib.sha256(initial.tobytes()).hexdigest()==s['initial_vector_sha256'][label]
        for shift in (0.,-8.,4.):
            q=initial.copy();q[0]+=shift
            value,g=t.value_gradient(q);old,og=o.value_gradient(q);delta,dg=t.correction(q)
            np.testing.assert_allclose(value,old+delta,rtol=0,atol=2e-8)
            np.testing.assert_allclose(g,og+dg,rtol=1e-10,atol=2e-8)
            errors=[]
            for j in (0,1,2,4,5,16,24):
                e=np.eye(len(q))[j]*1e-5
                fd=(t.value_gradient(q+e,gradient=False)-t.value_gradient(q-e,gradient=False))/2e-5
                errors.append(abs(fd-g[j])/max(1,abs(fd),abs(g[j])))
            assert max(errors)<2e-5,(label,shift,errors)
            check=independent_loading_check(o,c,q[0],.5);assert check['error']<2e-8
            records.append(dict(start=label,logvs_shift=shift,value_error=abs(value-old-delta),
                gradient_error=float(np.max(abs(g-og-dg))),fd_relative_errors=errors,density_check=check))
    # Extended prior-only checks evaluate original+Delta in high precision.
    # No extreme likelihood factorization, clipping or support change is used.
    from decimal import Decimal,localcontext
    extended=[]
    with localcontext() as dc:
        dc.prec=300
        D=lambda x:Decimal(str(float(x)))
        for ss in (-100.,20.,40.,100.,500.):
            q=initial.copy();q[0]=ss;n=D(t.nugget);vs=D(ss).exp();vn=n.exp()
            m=D(t.loading_dimension);Q=D(t.penalty);total=vs+vn;aa=vn/(D(.5)*total)
            old=m/2*total.ln()-total*Q/2
            delta=m/2*aa.ln()-(aa-1)*total*Q/2
            parts=t.parts(q,t.nugget);stable=parts['loading_normalization']+parts['loading_quadratic']
            err=abs(stable-float(old+delta));assert err<1e-10
            assert np.isfinite(t.prior(q,t.nugget)[0])
            extended.append(dict(logvs=ss,loading_sum_error=err))
    policies=[]
    for task in s['tasks']:
        q=c['initializations'][task['start']].copy();ker,_=fg.make_kernel(root,t,q,task,s);cfg=fg.tuning(ker)
        assert cfg['metric_class']=='QuadPotentialFullAdapt'
        assert cfg['target_accept']==.9 and cfg['Emax']==1000 and cfg['depth']==8 and cfg['early_depth']==8
        policies.append(dict(task=task,tuning=cfg))
    dump(root/'validation.json',dict(passed=True,records=records,extended_prior_checks=extended,
         policies=policies,transitions_run=0,truth_read=False,nugget_power=c['norm']*np.exp(t.nugget)))
    print('ALTERNATIVE_GATE_PASSED',flush=True)


if __name__=='__main__':
    from . import frozen_geometry as fg
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('mode');args=ap.parse_args()
    signal.signal(signal.SIGTERM,fg.stop);signal.signal(signal.SIGUSR1,fg.stop)
    if args.mode=='validate':validate(args.root)
    else:fg.run(args.root,int(args.mode),prepare_fn=prepare,diagnostics_fn=diagnostics)
