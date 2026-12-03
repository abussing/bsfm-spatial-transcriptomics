"""Collapsed BSFM factor conditional with harmonic geometry and registered TQFF.

Only the warp prior is new. Loading/PX, Beta(2,2) zeta and log-alpha priors
match the canonical sampler. Density is with respect to log spatial/nugget
variance (Jacobian 1/2), unconstrained bounded affine coordinates, beta, rho.
"""
import json
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from ..sampler.contracts import MU_LOG_ALPHA, VAR_LOG_ALPHA

WIDTHS = np.array([1.5, 2.5, 1.5])
SCALE = 13.0


def load_rule(path):
    # The external run specification authenticates the file. Reuse the
    # canonical loader for dimensions, ordering, positivity and logical hashes.
    import hashlib
    from ..sampler.registry_rule import load_registry_rule
    raw = path.read_bytes()
    meta = json.loads(raw)
    a = load_registry_rule(path, expected_sha256=hashlib.sha256(raw).hexdigest(),
                           order=meta['order']).arrays
    # The canonical registry at nominal ell=.14 has spectral variance 4/.14^2,
    # i.e. SE length .07. The harmonic reference uses UNIT-SE coordinates z.
    # Convert that convention explicitly; never double the physical frequency.
    return a['omega']*.07, a['sqrt_weights']


def features(z, omega, weights):
    phase = z @ omega.T
    return np.concatenate([np.cos(phase)*weights, np.sin(phase)*weights], axis=1)


def scales(s, n):
    loga = .5*np.logaddexp(s, n)
    return np.exp(loga), expit(s-n)


class FactorTarget:
    def __init__(self, pde, rule, genes, types, model):
        self.pde, self.omega, self.weights = pde, *rule
        self.loading_dimension = genes*types
        self.model = model
        # NUTS q excludes log nugget variance; slice updates it separately.
        self.dimension = 2 if model == 'flat' else 2+3+2*pde.q
        self.nugget = np.log(.5)
        self.u = self.ct = self.penalty = None
        self.geometry_key = None
        self.cache = None
        self.calls = 0
        self.seconds = 0.

    def set_context(self, u, ct, penalty, nugget):
        self.u, self.ct = np.asarray(u).copy(), np.asarray(ct).copy()
        self.penalty, self.nugget = float(penalty), float(nugget)
        assert self.u.min() > 0 and np.isfinite(self.ct).all()

    def geometry(self, q):
        key = np.asarray(q[1:])
        if self.geometry_key is not None and np.array_equal(key, self.geometry_key):
            return self.cache
        if self.model == 'flat':
            # Preserve the legacy flat ell prior and its actual covariance.
            z = 2*self.pde.s/np.exp(q[1])
            aux = None
        else:
            # Fixed coefficients, not rho-dependent whitening: rho changes the
            # physical coefficient prior, never the coordinate map used by NUTS.
            a, c, d = WIDTHS*np.tanh(q[2:5])
            A = np.array([[np.exp(a), 0.], [c, np.exp(d)]])
            H, tensor_aux = self.pde.tensors(q[5:], True)
            W, lu, _ = self.pde.solveH(H)
            w = self.pde.P @ W
            z = w @ A.T*SCALE
            aux = (W, w, A, lu, tensor_aux)
        phi = features(z, self.omega, self.weights)
        R = phi @ phi.T
        self.geometry_key = key.copy()
        self.cache = (z, phi, R, aux)
        return self.cache

    def prior(self, q, n):
        s = q[0]
        loga = .5*np.logaddexp(s, n)
        zeta = expit(s-n)
        a2 = np.exp(2*loga)
        value = (self.loading_dimension*loga-.5*a2*self.penalty
                 -.5*(loga-MU_LOG_ALPHA)**2/VAR_LOG_ALPHA
                 -2*np.logaddexp(0., n-s)-2*np.logaddexp(0., s-n)-np.log(2.))
        ga = self.loading_dimension-a2*self.penalty-(loga-MU_LOG_ALPHA)/VAR_LOG_ALPHA
        gb = 2.-4*zeta
        g = np.zeros_like(q)
        g[0] = .5*zeta*ga+gb
        gn = .5*(1-zeta)*ga-gb
        if self.model == 'flat':
            # Same declared range prior as the factorial flat control.
            value -= .5*((q[1]-np.log(.18))/.25)**2
            g[1] = -(q[1]-np.log(.18))/.25**2
        else:
            rho, beta = q[1], q[5:]
            precision = np.exp(rho)
            value += .5*len(beta)*rho-.5*precision*(beta@beta)-.5*rho*rho/4
            g[1] = .5*len(beta)-.5*precision*(beta@beta)-rho/4
            g[5:] = -precision*beta
            v = q[2:5]
            # Uniform physical affine prior and its tanh Jacobian; constants
            # may be omitted for MCMC, derivatives are retained in full.
            value += np.sum(2*(np.log(2)-abs(v)-np.log1p(np.exp(-2*abs(v)))))
            g[2:5] = -2*np.tanh(v)
        return float(value), g, float(gn)

    def value_gradient(self, q, *, nugget=None, gradient=True):
        started = time.perf_counter()
        self.calls += 1
        q = np.asarray(q, float)
        n = self.nugget if nugget is None else float(nugget)
        z, phi, R, aux = self.geometry(q)
        vs, vn = np.exp(q[0]), np.exp(n)
        V = vs*R + np.diag(vn+1/self.u)
        cf = cho_factor(V, lower=True, check_finite=False)
        observation = self.ct/self.u
        b = cho_solve(cf, observation, check_finite=False)
        ll = -.5*observation@b - np.log(np.diag(cf[0])).sum()
        prior, gp, gn = self.prior(q, n)
        value = float(ll+prior)
        if not gradient:
            self.seconds += time.perf_counter()-started
            return value
        inverse = cho_solve(cf, np.eye(len(z)), check_finite=False)
        M = .5*(np.outer(b, b)-inverse)
        gp[0] += vs*np.sum(M*R)
        gn += vn*np.trace(M)
        gphi = 2*vs*(M@phi)
        m = len(self.weights)
        # phi already includes sqrt weights: derivative is cross sin/cos.
        gz = (-gphi[:, :m]*phi[:, m:]+gphi[:, m:]*phi[:, :m])@self.omega
        if self.model == 'flat':
            gp[1] -= np.sum(gz*z)
        else:
            W, w, A, lu, tensor_aux = aux
            gaff = SCALE*np.array([np.sum(gz[:, 0]*w[:, 0])*A[0, 0],
                                  np.sum(gz[:, 1]*w[:, 0]),
                                  np.sum(gz[:, 1]*w[:, 1])*A[1, 1]])
            gp[2:5] += gaff*WIDTHS*(1-np.tanh(q[2:5])**2)
            gW = self.pde.P.T@(gz@A)*SCALE
            gp[5:] += self.pde.pullback(W, lu, gW, tensor_aux)
        if not np.isfinite(value) or not np.isfinite(gp).all():
            raise FloatingPointError('Nonfinite harmonic conditional; no silent fallback')
        self.last_nugget_gradient = float(gn)
        self.seconds += time.perf_counter()-started
        return value, gp

    def covariance(self, q, n, *, normalized=False):
        R = self.geometry(q)[2]
        C = np.exp(q[0])*R + np.exp(n)*np.eye(len(R))
        return C/np.exp(np.logaddexp(q[0], n)) if normalized else C


def draw_single_eta(rng, covariance, u, ct):
    """Gaussian conditional simulation, observation-space dual of finite features."""
    C = covariance
    prior = np.linalg.cholesky(C)@rng.standard_normal(len(u))
    pseudo = prior+rng.standard_normal(len(u))/np.sqrt(u)
    cf = cho_factor(C+np.diag(1/u), lower=True, check_finite=False)
    return prior+C@cho_solve(cf, ct/u-pseudo, check_finite=False)


def joint_eta_system(y, loading, alpha, sigma2, cell_id, covariances):
    """Exact cell-space dual of canonical joint-eta Gaussian conditional.

    Solve for eta/alpha. This is the same Gaussian distribution, with a small
    direct Cholesky used for this pilot rather than feature-space PCG.
    """
    k, n = len(alpha), y.shape[1]
    Q = np.zeros((k*n, k*n))
    rhs = np.zeros((k, n))
    for j in range(k):
        cf = cho_factor(covariances[j]/alpha[j]**2, lower=True, check_finite=False)
        Q[j*n:(j+1)*n, j*n:(j+1)*n] = cho_solve(cf, np.eye(n), check_finite=False)
    for c in range(len(loading)):
        ix = np.flatnonzero(cell_id == c)
        B = loading[c]*alpha
        U = B.T@(B/sigma2[:, None])
        rhs[:, ix] = B.T@(y[:, ix]/sigma2[:, None])
        for j in range(k):
            for l in range(k):
                Q[j*n+ix, l*n+ix] += U[j, l]
    return Q, rhs.ravel()


def draw_joint_eta(rng, y, loading, alpha, sigma2, cell_id, covariances):
    from scipy.linalg import solve_triangular
    Q, rhs = joint_eta_system(y, loading, alpha, sigma2, cell_id, covariances)
    L = np.linalg.cholesky(Q)
    f = cho_solve((L, True), rhs, check_finite=False)
    f += solve_triangular(L.T, rng.standard_normal(len(rhs)), lower=False, check_finite=False)
    return alpha[:, None]*f.reshape(len(alpha), y.shape[1])
