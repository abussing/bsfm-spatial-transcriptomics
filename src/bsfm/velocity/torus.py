"""Torus Fourier features for the velocity-warp factor likelihood (experimental engine).

The paint is approximated by a stationary unit-range squared-exponential GP on a periodic box
(a torus) that is larger than the warped tissue. On a torus the kernel is an exact Fourier series
over the lattice of frequencies that fit the box; we keep a FIXED index set, so the number of
features never changes. Two properties keep the approximation clean while the warp moves:

  * the box follows the tissue: its periods are recomputed at every evaluation from a smooth
    soft-max extent of the pre-affine coordinates plus a pad of PAD correlation lengths;
  * the affine map A (global scale/anisotropy = effective range) enters only the spectral
    weights analytically: features cos(nu.w), sin(nu.w) depend on w, weights on |A^{-T} nu|.

So wrap-around images stay >= PAD correlation lengths away (error ~ exp(-PAD^2/2)), and the only
remaining error is frequency truncation. The number of features is chosen once, generously, by
the user (recipe "features"); `index_from_count` turns it into the lowest physical frequencies
of the box around the unwarped tissue. Nothing is re-sized during the run. Truncation is reported
per state by `certificates`: captured_variance = Phi_i . Phi_i (the fraction of the kernel's unit
variance the features represent, the same for every cell) and reach (the smallest frequency left
out, in inverse correlation lengths; captured ~ 1 - exp(-reach^2 / 2)). Both fall when the
outer range becomes fine relative to the tissue (A grows) or the warp spreads the tissue out.
Below CAPTURED_ALERT the runner logs an alert; nothing in the chain reacts to it.
The likelihood is exact for the feature covariance vs Phi Phi^T + diag(vn + 1/u): Woodbury in
feature space when there are fewer features than cells, an n x n Cholesky otherwise.
"""
import numpy as np
import jax
import jax.numpy as jnp
from .geometry import SCALE

jax.config.update('jax_enable_x64', True)
MARGIN, PAD, TAU = .10, 4., .5
# Alert below 99.9% of the kernel variance (reach about 3.7). On a 600-cell test state 201 features
# captured 99.85% yet gave gradient errors of 0.5; 401 features (99.9995%) gave 0.02.
CAPTURED_ALERT = .999


def soft_extent(w, tau=TAU):
    return tau * jax.scipy.special.logsumexp(w / tau, axis=0) + tau * jax.scipy.special.logsumexp(-w / tau, axis=0)


def periods(wz, Ai):
    return soft_extent(wz) * (1 + MARGIN) + PAD * jnp.sqrt(jnp.sum(Ai ** 2))


def index_from_count(extent, count):
    """Fixed index set for `count` features (2 m + 1 with m = (count - 1) // 2), from the tissue's shape
    alone. Box frequencies 2 pi k / P are isotropic when the periods P are proportional to the tissue
    extent E, so this is the half-plane of integer k with the m smallest (k_x / E_x)^2 + (k_y / E_y)^2:
    the lowest physical frequencies of the box around the unwarped tissue (ties broken by k)."""
    m = (int(count) - 1) // 2
    if m < 1:
        raise ValueError('torus features must be at least 3')
    E = np.asarray(extent, float); E = E / E.max()
    r = np.sqrt(2 * m / (np.pi * E[0] * E[1])) + 2                    # ellipse radius holding > m points
    ext = np.ceil(r * E).astype(int)
    I, J = np.meshgrid(np.arange(0, ext[0] + 1), np.arange(-ext[1], ext[1] + 1), indexing='ij')
    k = np.c_[I.ravel(), J.ravel()]
    k = k[(k[:, 0] > 0) | ((k[:, 0] == 0) & (k[:, 1] > 0))]
    key = (k[:, 0] / E[0]) ** 2 + (k[:, 1] / E[1]) ** 2
    order = np.lexsort((k[:, 1], k[:, 0], key))
    assert len(order) >= m
    return k[order[:m]].astype(float)


def captured_variance(wz, A, idx):
    """Phi_i . Phi_i for the features below (identical for every cell): the share of the unit kernel
    variance represented by the index set at this state (1 up to aliasing, exp(-PAD^2 / 2))."""
    Ai = jnp.linalg.inv(A); P = periods(wz, Ai)
    om = (2 * jnp.pi * idx / P) @ Ai
    area = jnp.abs(jnp.linalg.det(A)) * P[0] * P[1]
    return 2 * jnp.pi / area * (1 + 2 * jnp.sum(jnp.exp(-.5 * jnp.sum(om ** 2, 1))))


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


# ---- structured algebra: the same likelihood without forming Phi -------------------------
#
# Phi = B diag(a) with B = [1, cos(k.x), sin(k.x)] for integer k and phases x = 2 pi w / P, and
# a = [sqrt(2 pi / area), sqrt(2 wt), sqrt(2 wt)]. Every entry of B^T diag(d) B is a weighted sum at a
# difference or sum of two lattice frequencies:
#     cos_k cos_l = (Re T(k-l) + Re T(k+l)) / 2      sin_k sin_l = (Re T(k-l) - Re T(k+l)) / 2
#     cos_k sin_l = (Im T(k+l) - Im T(k-l)) / 2      T(D) = sum_i d_i exp(i D.x_i)
# and k +- l fills a small grid ((3 K_x + 1) x (4 K_y + 1): about 58 x 77 for 1,199 features on a
# square tissue). exp(i D.x) = exp(i D_x x) exp(i D_y y), so the whole grid is one product
# T = E_x^T diag(d) E_y costing n x 58 x 77 instead of n R^2. This is the Toeplitz-plus-Hankel
# structure used by equispaced Fourier GPs (Greengard et al. 2023, arXiv:2210.10210); with a grid this
# small the sums are evaluated exactly, without NUFFT. The R x R Cholesky and its exact log-determinant
# are unchanged. Reverse mode runs through the same small product and an index gather, so the
# gradient has no n R^2 term either.

def structure(idx):
    """Integer bookkeeping for structured_loglik, built once per index set (numpy)."""
    k = np.rint(np.asarray(idx, float)).astype(int)
    if not np.all(k[:, 0] >= 0):
        raise ValueError('structured algebra expects the half-plane index set of index_from_count')
    Kx, Ky = int(k[:, 0].max()), int(np.abs(k[:, 1]).max())
    ax, ay = np.arange(-Kx, 2 * Kx + 1), np.arange(-2 * Ky, 2 * Ky + 1)
    flat = lambda D: (D[..., 0] + Kx) * len(ay) + (D[..., 1] + 2 * Ky)
    return dict(ax=ax.astype(float), ay=ay.astype(float), zero=int(flat(np.zeros(2, int))),
                single=flat(k).astype(np.int32), minus=flat(k[:, None] - k[None]).astype(np.int32),
                plus=flat(k[:, None] + k[None]).astype(np.int32))


@jax.custom_vjp
def gaussian_core(M, b):
    """b^T M^-1 b / 2 - log det M / 2 for symmetric positive definite M."""
    L = jnp.linalg.cholesky(M)
    return .5 * b @ jax.scipy.linalg.cho_solve((L, True), b) - jnp.sum(jnp.log(jnp.diag(L)))


def _core_fwd(M, b):
    L = jnp.linalg.cholesky(M)
    s = jax.scipy.linalg.cho_solve((L, True), b)
    return .5 * b @ s - jnp.sum(jnp.log(jnp.diag(L))), (L, s)


def _core_bwd(res, g):
    L, s = res
    Minv = jax.scipy.linalg.cho_solve((L, True), jnp.eye(L.shape[0]))
    return -.5 * g * (jnp.outer(s, s) + Minv), g * s          # d/dM, d/db


gaussian_core.defvjp(_core_fwd, _core_bwd)


def structured_gram(wz, A, idx, st, d, strengths):
    """(a, B^T diag(d) B, B^T strengths) without forming B: the column scales a, the unscaled Gram
    matrix and the unscaled projection of a vector, from the difference-grid sums."""
    Ai = jnp.linalg.inv(A); P = periods(wz, Ai)
    nu = 2 * jnp.pi * idx / P; om = nu @ Ai
    area = jnp.abs(jnp.linalg.det(A)) * P[0] * P[1]
    wt = 2 * jnp.pi * jnp.exp(-.5 * jnp.sum(om ** 2, 1)) / area
    a = jnp.r_[jnp.sqrt(2 * jnp.pi / area)[None], jnp.sqrt(2 * wt), jnp.sqrt(2 * wt)]
    x = 2 * jnp.pi * wz / P
    Ex = jnp.exp(1j * x[:, :1] * jnp.asarray(st['ax'])[None])
    Ey = jnp.exp(1j * x[:, 1:] * jnp.asarray(st['ay'])[None])
    T = ((Ex * d[:, None]).T @ Ey).ravel()
    U = ((Ex * strengths[:, None]).T @ Ey).ravel()
    Tm, Tp, Tk = T[st['minus']], T[st['plus']], T[st['single']]
    cc = .5 * (Tm.real + Tp.real); ss = .5 * (Tm.real - Tp.real); cs = .5 * (Tp.imag - Tm.imag)
    G = jnp.block([[T[st['zero']].real[None, None], Tk.real[None], Tk.imag[None]],
                   [Tk.real[:, None], cc, cs],
                   [Tk.imag[:, None], cs.T, ss]])
    Uk = U[st['single']]
    return a, G, jnp.r_[U[st['zero']].real[None], Uk.real, Uk.imag]


def structured_loglik(wz, A, idx, st, logvs, logvn, u, obs):
    """woodbury_loglik(features(wz, A, idx), ...) computed in O(n K_x K_y + R^3) without Phi."""
    D = jnp.exp(logvn) + 1. / u; Di = 1. / D; vs = jnp.exp(logvs)
    a, G, Bd = structured_gram(wz, A, idx, st, Di, Di * obs)
    R = a.shape[0]
    M = jnp.eye(R) / vs + a[:, None] * G * a[None]
    return gaussian_core(M, a * Bd) - .5 * (obs @ (Di * obs) + jnp.sum(jnp.log(D)) + R * logvs)


def certificates(z, wz, A, idx):
    """coverage: min distance between any cell pair and a wrap-around image (corr. lengths);
    reach: smallest frequency magnitude just outside the index set (corr. lengths^-1);
    captured_variance: share of the unit kernel variance the features represent."""
    A = np.asarray(A); Ai = np.linalg.inv(A); P = np.asarray(periods(jnp.asarray(wz), jnp.asarray(Ai)))
    # nearest wrap-around image of any cell: k-d tree, O(n log n) (no n x n distance array)
    from scipy.spatial import cKDTree
    z = np.asarray(z, float); tree = cKDTree(z); cover = np.inf
    for m in [(1, 0), (0, 1), (1, 1), (1, -1)]:
        cover = min(cover, float(tree.query(z + A @ (P * np.array(m)), k=1)[0].min()))
    # reach: the smallest frequency magnitude among lattice points just outside the index set
    # (8-neighbours of the full symmetric set {0} u idx u -idx that are not in it), any set shape.
    full = np.r_[np.zeros((1, 2)), idx, -idx].astype(int); have = set(map(tuple, full))
    steps = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)])
    out = {tuple(p) for p in (full[:, None, :] + steps[None]).reshape(-1, 2)} - have
    out = np.array(sorted(out), float)
    reach = float(np.sqrt((((2 * np.pi * out / P) @ Ai) ** 2).sum(1)).min())
    captured = float(captured_variance(jnp.asarray(wz), jnp.asarray(A), jnp.asarray(idx)))
    return dict(coverage=cover, reach=reach, captured_variance=captured, features=2 * len(idx) + 1)
