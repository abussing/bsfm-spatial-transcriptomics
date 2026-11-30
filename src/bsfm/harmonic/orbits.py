"""Exact Gaussian orbit draws at a fully uncollapsed factor-model boundary.

Physical B=Lambda*alpha and F=eta/alpha. All hyperparameters stay fixed within
this block. No optimizer, truth, integration of local precisions, or new prior.
"""
import itertools
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import geninvgauss


def rotate(B, F, j, k, theta):
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    bb, ff = B.copy(), F.copy()
    bb[:, :, [j, k]] = B[:, :, [j, k]] @ R
    ff[[j, k]] = R.T @ F[[j, k]]
    return bb, ff


def scale(B, F, k, log_scale):
    c = np.exp(log_scale)
    if not np.isfinite(c) or c <= 0:
        raise FloatingPointError('Nonfinite orbit scale; no clamping')
    bb, ff = B.copy(), F.copy()
    bb[:, :, k] *= c
    ff[k] /= c
    if not np.isfinite(bb).all() or not np.isfinite(ff).all():
        raise FloatingPointError('Nonfinite scaled state')
    return bb, ff


def draw_angle(rng, a, b, size=None):
    kappa = float(np.hypot(a, b))
    if not np.isfinite(kappa):
        raise FloatingPointError('Nonfinite von Mises concentration')
    if kappa == 0:
        return rng.uniform(0., 2*np.pi, size=size)
    phi = rng.vonmises(np.arctan2(b, a), kappa, size=size)
    branch = rng.integers(0, 2, size=size)
    return (phi/2 + np.pi*branch) % (2*np.pi)


def draw_log_scale(rng, A, D, m, n, size=None):
    if not (np.isfinite(A) and np.isfinite(D) and A > 0 and D > 0):
        raise ValueError('Degenerate/nonpositive Gaussian scale quadratic; analytic GIG prerequisites fail')
    logA, logD = np.log(A), np.log(D)
    b = np.exp((logA+logD)/2)
    if not np.isfinite(b) or b <= 0:
        raise FloatingPointError('GIG parameter outside finite positive range')
    x = geninvgauss.rvs(p=(m-n)/2, b=b, size=size, random_state=rng)
    if not np.all(np.isfinite(x)) or not np.all(x > 0):
        raise FloatingPointError('GIG generator returned a nonpositive/nonfinite draw')
    return .25*(logD-logA)+.5*np.log(x)


class GaussianOrbits:
    def __init__(self, covariances, phi, tau, sharing):
        self.phi, self.tau = np.asarray(phi), np.asarray(tau)
        self.k, self.n = len(covariances), len(covariances[0])
        self.sharing = np.broadcast_to(sharing, (self.k,)).copy()
        if self.phi.shape[1] != self.k or self.tau.shape != (self.k,):
            raise ValueError('Loading-prior dimensions do not match factors')
        if not np.all(self.phi > 0) or not np.all(self.tau > 0):
            raise ValueError('Local/global precisions must remain explicit and positive')
        self.cholesky = [cho_factor(v, lower=True, check_finite=True) for v in covariances]

    def loading_inner(self, x, y, k):
        C = x.shape[0];s = self.sharing[k]
        if not (-1/max(1, C-1) < s < 1):
            raise ValueError('Invalid cell-type correlation')
        cross = (np.sum(x*y, axis=0)-s/(1-s+C*s)*x.sum(axis=0)*y.sum(axis=0))/(1-s)
        return float(np.sum(cross*self.phi[:, k])*self.tau[k])

    def paint_inner(self, x, y, k):
        return float(x @ cho_solve(self.cholesky[k], y, check_finite=False))

    def coefficients(self, B, F, j, k):
        bj, bk, fj, fk = B[:, :, j], B[:, :, k], F[j], F[k]
        U = (self.loading_inner(bj,bj,j)+self.loading_inner(bk,bk,k)
             +self.paint_inner(fj,fj,j)+self.paint_inner(fk,fk,k))
        V = (self.loading_inner(bk,bk,j)+self.loading_inner(bj,bj,k)
             +self.paint_inner(fk,fk,j)+self.paint_inner(fj,fj,k))
        C = (self.loading_inner(bj,bk,j)-self.loading_inner(bj,bk,k)
             +self.paint_inner(fj,fk,j)-self.paint_inner(fj,fk,k))
        return (V-U)/4, -C/2

    def scale_parameters(self, B, F, k):
        return (self.loading_inner(B[:, :, k],B[:, :, k],k),
                self.paint_inner(F[k],F[k],k), B.shape[0]*B.shape[1], F.shape[1])

    def logp_variable_part(self, B, F):
        return -.5*sum(self.loading_inner(B[:,:,k],B[:,:,k],k)
                        +self.paint_inner(F[k],F[k],k) for k in range(self.k))

    def update(self, loading, eta, alpha, rng):
        started = time.perf_counter()
        B, F = loading*alpha, eta/alpha[:, None]
        if F.shape != (self.k,self.n) or not np.all(alpha > 0):
            raise ValueError('Expected full, unconstrained cell paint and positive alpha')
        before = np.einsum('cgk,kn->cgn', B, F)
        records = []
        for j,k in itertools.combinations(range(self.k),2):
            a,b = self.coefficients(B,F,j,k)
            theta = float(draw_angle(rng,a,b))
            B,F = rotate(B,F,j,k,theta)
            records.append(dict(kind='rotation',factors=[j,k],theta=theta,
                a=a,b=b,kappa=float(np.hypot(a,b)),log_density_change=float(a*(np.cos(2*theta)-1)+b*np.sin(2*theta))))
        for k in range(self.k):
            A,D,m,n = self.scale_parameters(B,F,k)
            s = float(draw_log_scale(rng,A,D,m,n))
            B,F = scale(B,F,k,s)
            records.append(dict(kind='scale',factor=k,A=A,D=D,m=m,n=n,log_scale=s,
                log_jacobian=(m-n)*s,log_density_change=float(-.5*(A*np.expm1(2*s)+D*np.expm1(-2*s)))))
        loading1, eta1 = B/alpha, F*alpha[:, None]
        after = np.einsum('cgk,kn->cgn',loading1,eta1)
        relative = float(np.max(abs(after-before))/max(1.,np.max(abs(before))))
        if relative > 5e-12:
            raise FloatingPointError('Orbit update failed expression preservation')
        return loading1,eta1,dict(moves=records,seconds=time.perf_counter()-started,
            expression_relative_error=relative,loading_norms=np.linalg.norm(B.reshape(-1,self.k),axis=0).tolist(),
            paint_rms=np.sqrt(np.mean(F*F,axis=1)).tolist(),direct_draws=True)
