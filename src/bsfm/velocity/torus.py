"""Torus Fourier features for the velocity-warp factor likelihood (experimental engine).

The paint is approximated by a stationary unit-range squared-exponential GP on a periodic box
(a torus) that is larger than the warped tissue. On a torus the kernel is an exact Fourier series
over the lattice of frequencies that fit the box; we keep a FIXED elliptical index set, so the
number of features never changes. Two properties keep the approximation clean while the warp moves:

  * the box follows the tissue: its periods are recomputed at every evaluation from a smooth
    soft-max extent of the pre-affine coordinates plus a pad of PAD correlation lengths;
  * the affine map A (global scale/anisotropy = effective range) enters only the spectral
    weights analytically: features cos(nu.w), sin(nu.w) depend on w, weights on |A^{-T} nu|.

So wrap-around images stay >= PAD correlation lengths away (error ~ exp(-PAD^2/2)), and the only
remaining error is frequency truncation, reported per state by `certificates` (reach).
A fixed feature set is accurate only up to a bounded extent (features ~ (reach * extent / 2 pi)^2),
so the runner sizes the set once, from the extent explored during provisional warmup, and freezes
it. Beyond that extent accuracy degrades smoothly (the kernel becomes a band-limited SE), which
the per-state reach certificate reports. Features only pay off when there are fewer of them than
cells; otherwise the exact dense kernel is used for that factor.
The likelihood is exact for the feature covariance vs Phi Phi^T + diag(vn + 1/u): Woodbury in
feature space when there are fewer features than cells, an n x n Cholesky otherwise.
"""
import numpy as np
import jax
import jax.numpy as jnp
from .geometry import SCALE

jax.config.update('jax_enable_x64', True)
MARGIN, PAD, REACH, TAU = .10, 4., 4.5, .5


def soft_extent(w, tau=TAU):
    return tau * jax.scipy.special.logsumexp(w / tau, axis=0) + tau * jax.scipy.special.logsumexp(-w / tau, axis=0)


def periods(wz, Ai):
    return soft_extent(wz) * (1 + MARGIN) + PAD * jnp.sqrt(jnp.sum(Ai ** 2))


def extent_scale(wz, A):
    """P_max * sigma_max(A): the box size in correlation lengths along its widest direction,
    which (times reach / 2 pi) is the lattice radius needed at this state."""
    A = np.asarray(A); P = np.asarray(periods(jnp.asarray(wz), jnp.linalg.inv(jnp.asarray(A))))
    return float(P.max() * np.linalg.svd(A, compute_uv=False)[0])


def lattice_radius(wz0, A0, reach=REACH):
    """Radius n of the index set needed for `reach` at a reference state."""
    return int(np.ceil(reach * extent_scale(wz0, A0) / (2 * np.pi)))


def feature_count(n):
    """Upper bound on 2 * |index set| + 1 for lattice radius n (half disc of radius n)."""
    return int(np.pi * (n + 1) ** 2 + 1)


def index_from_radius(n):
    """Half-plane disc of integer frequencies of radius n (isotropic: the tissue may turn or bend)."""
    I, J = np.meshgrid(np.arange(0, n + 1), np.arange(-n, n + 1), indexing='ij'); I, J = I.ravel(), J.ravel()
    keep = ((I > 0) | ((I == 0) & (J > 0))) & ((I / n) ** 2 + (J / n) ** 2 <= 1)
    return np.c_[I[keep], J[keep]].astype(float)


def index_set(wz0, A0, reach=REACH):
    """Fixed index set sized at a reference state."""
    return index_from_radius(lattice_radius(wz0, A0, reach))


def features(wz, A, idx):
    """Torus features Phi (n x R) for pre-affine warped coordinates wz (z = wz A^T)."""
    Ai = jnp.linalg.inv(A); P = periods(wz, Ai)
    nu = 2 * jnp.pi * idx / P; om = nu @ Ai
    area = jnp.abs(jnp.linalg.det(A)) * P[0] * P[1]
    wt = 2 * jnp.pi * jnp.exp(-.5 * jnp.sum(om ** 2, 1)) / area
    ang = wz @ nu.T
    return jnp.c_[jnp.full((wz.shape[0], 1), jnp.sqrt(2 * jnp.pi / area)), jnp.cos(ang) * jnp.sqrt(2 * wt), jnp.sin(ang) * jnp.sqrt(2 * wt)]


def woodbury_loglik(Phi, logvs, logvn, u, obs):
    """log N(obs; 0, vs Phi Phi^T + diag(vn + 1/u)) up to the constant -n/2 log 2pi."""
    D = jnp.exp(logvn) + 1. / u; Di = 1. / D; vs = jnp.exp(logvs); R = Phi.shape[1]
    M = jnp.eye(R) / vs + Phi.T @ (Di[:, None] * Phi)
    L = jnp.linalg.cholesky(M)
    c = jax.scipy.linalg.solve_triangular(L, Phi.T @ (Di * obs), lower=True)
    quad = obs @ (Di * obs) - c @ c
    logdet = jnp.sum(jnp.log(D)) + 2 * jnp.sum(jnp.log(jnp.diag(L))) + R * logvs
    return -.5 * (quad + logdet)


@jax.custom_vjp
def woodbury_loglik_fast(Phi, logvs, logvn, u, obs):
    """woodbury_loglik with a hand-derived reverse pass (same value; ~2 nR^2 instead of ~4.5).

    With D = vn + 1/u, M = I/vs + Phi^T D^-1 Phi, s = M^-1 Phi^T D^-1 y (y = obs):
      d/dPhi      = D^-1 [ (y - Phi s) s^T - Phi M^-1 ]
      d/dlog vs   = (s^T s + tr M^-1) / (2 vs) - R/2
      d/dlog vn   = vn sum_i [ ((y_i - (Phi s)_i)^2 + phi_i^T M^-1 phi_i) / (2 D_i^2) - 1 / (2 D_i) ]
    u and obs are data of the factor conditional (not differentiated: zero cotangents).
    The only O(n R^2) work is Phi M^-1 (the TQFF hand-gradient structure)."""
    return woodbury_loglik(Phi, logvs, logvn, u, obs)


def _woodbury_fwd(Phi, logvs, logvn, u, obs):
    D = jnp.exp(logvn) + 1. / u; Di = 1. / D; vs = jnp.exp(logvs); R = Phi.shape[1]
    DPhi = Di[:, None] * Phi
    M = jnp.eye(R) / vs + Phi.T @ DPhi
    L = jnp.linalg.cholesky(M)
    b = Phi.T @ (Di * obs)
    s = jax.scipy.linalg.cho_solve((L, True), b)
    quad = obs @ (Di * obs) - b @ s
    logdet = jnp.sum(jnp.log(D)) + 2 * jnp.sum(jnp.log(jnp.diag(L))) + R * logvs
    return -.5 * (quad + logdet), (Phi, D, L, s, vs, jnp.exp(logvn), obs, u)


def _woodbury_bwd(res, g):
    Phi, D, L, s, vs, vn, obs, u = res; R = Phi.shape[1]
    Minv = jax.scipy.linalg.cho_solve((L, True), jnp.eye(R))
    PhiMinv = Phi @ Minv                                          # the one O(n R^2) product
    resid = obs - Phi @ s
    gPhi = (resid[:, None] * s[None, :] - PhiMinv) / D[:, None]
    row = jnp.sum(PhiMinv * Phi, axis=1)
    glogvs = (s @ s + jnp.trace(Minv)) / (2 * vs) - R / 2
    glogvn = vn * jnp.sum((resid ** 2 + row) / (2 * D ** 2) - 1 / (2 * D))
    return g * gPhi, g * glogvs, g * glogvn, jnp.zeros_like(u), jnp.zeros_like(obs)


woodbury_loglik_fast.defvjp(_woodbury_fwd, _woodbury_bwd)


def observation_loglik(Phi, logvs, logvn, u, obs):
    """Same density as woodbury_loglik, via the n x n covariance (cheaper when R > n)."""
    V = jnp.exp(logvs) * Phi @ Phi.T + jnp.diag(jnp.exp(logvn) + 1. / u)
    L = jnp.linalg.cholesky(V)
    c = jax.scipy.linalg.solve_triangular(L, obs, lower=True)
    return -.5 * (c @ c) - jnp.sum(jnp.log(jnp.diag(L)))


def feature_loglik(Phi, logvs, logvn, u, obs):
    """Exact log density for the feature covariance, choosing the cheaper factorization.
    The choice depends only on array shapes, so it is fixed at trace time."""
    if Phi.shape[1] < Phi.shape[0]:
        return woodbury_loglik_fast(Phi, logvs, logvn, u, obs)
    return observation_loglik(Phi, logvs, logvn, u, obs)


def certificates(z, wz, A, idx):
    """coverage: min distance between any cell pair and a wrap-around image (corr. lengths);
    reach: smallest frequency magnitude on the index-set boundary (corr. lengths^-1)."""
    A = np.asarray(A); Ai = np.linalg.inv(A); P = np.asarray(periods(jnp.asarray(wz), jnp.asarray(Ai)))
    cover = np.inf
    for m in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        Lm = A @ (P * np.array(m)); d = z[:, None, :] - z[None, :, :] + Lm
        cover = min(cover, float(np.sqrt((d ** 2).sum(-1)).min()))
    n = idx[:, 0].max()
    edge = idx[((idx[:, 0] + 1) / n) ** 2 + (idx[:, 1] / n) ** 2 > 1]
    edge = np.r_[edge, idx[(idx[:, 0] / n) ** 2 + ((np.abs(idx[:, 1]) + 1) / n) ** 2 > 1]]
    reach = float(np.sqrt((((2 * np.pi * edge / P) @ Ai) ** 2).sum(1)).min())
    return dict(coverage=cover, reach=reach, features=2 * len(idx) + 1)
