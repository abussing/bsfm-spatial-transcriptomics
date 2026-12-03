"""Float64 finite-feature Gaussian algebra for the harmonic sampler.

The FEM and PyMC integrator stay on the host. Large Gaussian arrays stay on
the explicitly selected JAX device. No change to the finite-feature model.
"""
from functools import partial
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import jax.scipy.linalg as sla
from ..sampler.joint_eta_kernels import (
    _pcg, _precision_matvec, _block_preconditioner_cholesky)


def device_for(platform):
    if platform not in ('cpu', 'gpu'):
        raise ValueError('Explicit cpu or gpu platform required')
    devices = jax.devices(platform)
    if not devices or devices[0].platform != platform:
        raise RuntimeError('Requested device unavailable; no CPU fallback')
    return devices[0]


@jax.jit
def features(z, omega, weights):
    phase = z @ omega.T
    return jnp.concatenate((jnp.cos(phase)*weights, jnp.sin(phase)*weights), axis=1)


@jax.jit
def feature_system(phi, logvs, logvn, u, ct):
    vs, vn = jnp.exp(logvs), jnp.exp(logvn)
    weight = 1/(vn+1/u)
    F = jnp.sqrt(vs)*phi
    L = jnp.linalg.cholesky(jnp.eye(phi.shape[1])+F.T@(weight[:, None]*F))
    y = ct/u
    mean = sla.cho_solve((L, True), F.T@(weight*y))
    residual = y-F@mean
    # At the coefficient posterior mean this equals y' V^{-1} y, without
    # subtracting two large nearly equal quadratics.
    value = -.5*(jnp.sum(weight*residual**2)+jnp.dot(mean, mean))
    value += .5*jnp.sum(jnp.log(weight))-jnp.sum(jnp.log(jnp.diag(L)))
    return value, L, weight, residual


@jax.jit
def feature_value(phi, logvs, logvn, u, ct):
    return feature_system(phi, logvs, logvn, u, ct)[0]


@jax.jit
def feature_gradient(phi, logvs, logvn, u, ct):
    value, L, w, residual = feature_system(phi, logvs, logvn, u, ct)
    vs, vn = jnp.exp(logvs), jnp.exp(logvn)
    b = w*residual
    Ai = sla.cho_solve((L, True), jnp.eye(phi.shape[1]))
    PA = phi@Ai
    pb = phi.T@b
    gphi = vs*(b[:, None]*pb[None, :]-w[:, None]*PA)
    gs = .5*vs*(jnp.dot(pb, pb)-jnp.sum(w[:, None]*phi*PA))
    inverse_diagonal = w-vs*w*w*jnp.sum(PA*phi, axis=1)
    gn = .5*vn*(jnp.dot(b,b)-jnp.sum(inverse_diagonal))
    return value, gphi, gs, gn


@jax.jit
def dense_value(phi, logvs, logvn, u, ct):
    V = jnp.exp(logvs)*(phi@phi.T)+jnp.diag(jnp.exp(logvn)+1/u)
    L = jnp.linalg.cholesky(V)
    b = sla.cho_solve((L, True), ct/u)
    return -.5*jnp.dot(ct/u,b)-jnp.sum(jnp.log(jnp.diag(L)))


@jax.jit
def dense_gradient(phi, logvs, logvn, u, ct):
    vs, vn = jnp.exp(logvs), jnp.exp(logvn)
    R = phi@phi.T
    L = jnp.linalg.cholesky(vs*R+jnp.diag(vn+1/u))
    b = sla.cho_solve((L, True), ct/u)
    Mi = jnp.outer(b,b)-sla.cho_solve((L, True),jnp.eye(len(u)))
    value = -.5*jnp.dot(ct/u,b)-jnp.sum(jnp.log(jnp.diag(L)))
    return value, vs*(Mi@phi), .5*vs*jnp.sum(Mi*R), .5*vn*jnp.trace(Mi)


@jax.jit
def coordinate_gradient(phi, gphi, omega):
    m = omega.shape[0]
    return (-gphi[:, :m]*phi[:, m:]+gphi[:, m:]*phi[:, :m])@omega


@jax.jit
def single_paint(phi, logvs, logvn, u, ct, feature_white, cell_white):
    _, L, w, _ = feature_system(phi, logvs, logvn, u, ct)
    F = jnp.exp(.5*logvs)*phi
    mean = sla.cho_solve((L, True), F.T@(w*ct/u))
    beta = mean+sla.solve_triangular(L.T,feature_white,lower=False)
    smooth = F@beta
    vn = jnp.exp(logvn)
    # The cell nugget conditional is independent after drawing beta.
    return smooth+vn*w*(ct/u-smooth)+jnp.sqrt(vn/(1+vn*u))*cell_white


@jax.jit
def covariance_factor(phi, logvs, logvn):
    ratio = jnp.exp(logvs-logvn)
    return jnp.linalg.cholesky(jnp.eye(phi.shape[1])+ratio*(phi.T@phi))


@jax.jit
def covariance_solve(phi, logvs, logvn, L, rhs):
    return (rhs-jnp.exp(logvs-logvn)*phi@sla.cho_solve((L,True),phi.T@rhs))*jnp.exp(-logvn)


@partial(jax.jit, static_argnames=('maximum_iterations',))
def joint_paint(y, loading, sigma2, ids, F, nugget_sd, feature_white,
                cell_white, nugget_white, tolerance, maximum_iterations):
    """Canonical joint feature-PCG algebra, batched by cell type on device."""
    K, N, M = F.shape
    U = jnp.einsum('cgk,g,cgl->ckl',loading,1/sigma2,loading)
    P = jnp.eye(K)[None]+nugget_sd[None,:,None]*U*nugget_sd[None,None,:]
    LP = jnp.linalg.cholesky(P)
    invP = jax.vmap(lambda l:sla.cho_solve((l,True),jnp.eye(K)))(LP)
    DPiD = nugget_sd[None,:,None]*invP*nugget_sd[None,None,:]
    T = jnp.eye(K)[None]+U*nugget_sd[None,None,:]**2
    H = jnp.linalg.solve(T,U)
    H = .5*(H+jnp.swapaxes(H,1,2))
    r = jnp.einsum('ngk,gn,g->nk',loading[ids],y,1/sigma2)
    invT = jnp.linalg.solve(T,jnp.broadcast_to(jnp.eye(K),T.shape))
    s = jnp.einsum('nkl,nl->nk',invT[ids],r)
    ev, vec = jnp.linalg.eigh(H)
    # Same roundoff-only PSD convention as the canonical kernel; the caller
    # rejects materially negative eigenvalues, rather than silently changing H.
    hnoise = jnp.einsum('nkl,nl->nk',vec[ids],jnp.sqrt(jnp.maximum(ev[ids],0))*cell_white)
    rhs = jnp.einsum('knm,nk->km',F,s+hnoise)+feature_white
    h = H[ids]
    preconditioner = _block_preconditioner_cholesky(F,h)
    count,beta,_,_,_,_ = _pcg(F,h,preconditioner,rhs,tolerance*.1,maximum_iterations)
    residual = rhs-_precision_matvec(F,h,beta)
    bound = jnp.linalg.norm(residual)/jnp.sqrt(rhs.size)
    smooth = jnp.einsum('knm,km->kn',F,beta)
    xi_rhs = nugget_sd[None,:]*(r-jnp.einsum('nkl,ln->nk',U[ids],smooth))
    xi_mean = jnp.einsum('nkl,nl->nk',invP[ids],xi_rhs)
    # One KxK factor per TYPE, not a separate factorization per cell.
    whiten = jax.vmap(lambda l:sla.solve_triangular(l.T,jnp.eye(K),lower=False))(LP)
    xi = xi_mean+jnp.einsum('nkl,nl->nk',whiten[ids],nugget_white)
    eta = smooth+(xi*nugget_sd).T
    return eta, count, bound, jnp.min(ev)


def draw_joint(rng, *, y, loading, sigma2, ids, features_, logvs, logvn,
               device, tolerance=1e-10, maximum_iterations=500):
    K,N,M = features_.shape
    put = lambda x:jax.device_put(x,device)
    F = features_*put(np.exp(.5*np.asarray(logvs)))[:,None,None]
    eta,it,bound,mineig = joint_paint(put(y),put(loading),put(sigma2),put(ids),F,
        put(np.exp(.5*np.asarray(logvn))),put(rng.standard_normal((K,M))),
        put(rng.standard_normal((N,K))),put(rng.standard_normal((N,K))),
        put(float(tolerance)),maximum_iterations=int(maximum_iterations))
    it,bound,mineig = int(it),float(bound),float(mineig)
    if not np.isfinite(bound) or bound>tolerance or mineig < -2e-10:
        raise FloatingPointError(f'Joint feature solve failed: iterations={it}, actual residual bound={bound}, minimum H eigenvalue={mineig}')
    result=np.asarray(eta)
    if not np.isfinite(result).all():raise FloatingPointError('Nonfinite joint paint')
    return result,dict(iterations=it,posterior_mahalanobis_RMS_bound=bound,
        tolerance=tolerance,minimum_H_eigenvalue=mineig,dimension=K*M,
        dense_cell_matrix_constructed=False)
