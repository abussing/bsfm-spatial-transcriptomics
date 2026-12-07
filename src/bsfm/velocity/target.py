"""Collapsed BSFM factor conditional with the velocity-field warp (experimental).

Same collapsed structure, PX, Beta(2,2) zeta and log-alpha prior as the harmonic
targets. Loading prior is explicitly original O or nugget-anchored A; the
velocity geometry and its prior are independent of that choice.

NUTS position q = [log spatial variance s, rho = log lambda, 3 bounded affine coordinates,
                   u (2*q non-centered velocity coefficients)].
Velocity coefficients (per component):  penalized modes  beta_j = u_j / sqrt(lambda * p_j), with p_j
the true thin-plate bending energy of mode j; bending (quadratic, m = 3 null-space) fields, in the
isotropic coordinates (x^2, sqrt2 xy, y^2),  beta = quad_sd * u  (see QUAD_SD).  Prior: u ~ N(0, I)
(non-centered, so lambda enters only through this map); rho has the prior `rho_prior` (default:
the PC prior on the wind scale, bsfm.velocity.rho_prior); affine as in harmonic.
Kernel: unit-range squared exponential on z = SCALE * A * phi(s); engine 'dense' is exact.
"""
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpotri
from scipy.special import expit
from scipy.spatial.distance import cdist
from ..sampler.contracts import MU_LOG_ALPHA, VAR_LOG_ALPHA
from ..harmonic.alternative_geometry import AlternativeTarget
from ..method_status import velocity_loading_prior
from .geometry import SCALE
from . import torus as _torus
from .rho_prior import default_rho_prior
import jax
import jax.numpy as jnp

WIDTHS = np.array([1.5, 2.5, 1.5])
# Prior sd of the bending (quadratic) fields in isotropic units: coefficients of (x^2, sqrt2 xy, y^2)
# about the tissue centre, coordinates normalized so the longest side is 1. Quadratic winds blow up
# in finite time, so the width is chosen so prior draws are defined warps of tissue scale. With the
# penalized part at RHO_MEAN (k16 fixture, 400 prior draws, exact flow): sd 0.25 -> 0% blowups,
# largest cell displacement median 0.25 / 99% 0.69 tissue widths; sd 0.5 -> 1.7% blowups, median
# 0.64; the earlier mgcv-unit setting (0.1, i.e. ~0.83 here) -> 24% blowups. Research fits had
# bending coordinates of RMS 0.43 (largest 1.07), reachable when the data demand them.
QUAD_SD = 0.25


# Centre of the earlier normal rho prior (kept for NormalRhoPrior comparisons), in true thin-plate
# bending-energy units (scale.penalty = FALSE, tissue's longest side = 1). Single-factor LAML fits
# (m = 3, 1,600 cells) selected log10(lambda) = 2, 2.5, 3 and 5 (grid edge) on mgcv's default-scaled
# penalty; that design's recorded factor 2161.5 converts them to -1.33 ... 1.67; centre 10^0.17.
RHO_MEAN = 0.17 * np.log(10.)


def cholesky_inverse(lower):
    """V^{-1} from V's lower Cholesky factor via LAPACK potri: same matrix as solving against the
    identity, about half the time (1,600 cells: 93 ms instead of 186 ms)."""
    inverse, info = dpotri(lower, lower=1)
    if info != 0:
        raise np.linalg.LinAlgError(f'potri failed (info {info})')
    inverse = np.tril(inverse)
    return inverse + np.tril(inverse, -1).T


# Torus likelihood algebra (same density): 'features' forms Phi and uses Woodbury with the hand
# gradient, O(n R^2); 'structured' builds Phi^T D^-1 Phi from difference-grid sums without forming Phi,
# O(n K_x K_y + R^3) (bsfm.velocity.torus.structured_loglik).
TORUS_ALGEBRAS = ('features', 'structured')

class VelocityFactorTarget:
    def __init__(self, geometry, genes, types, rho_prior=None, engine='dense', quad_sd=QUAD_SD, torus_algebra='features',
                 loading_prior='original'):
        self.g = geometry
        self.q_coef = geometry.q
        self.loading_dimension = genes * types
        self.loading_prior = velocity_loading_prior({'loading_prior': loading_prior})
        self.rho_prior = default_rho_prior() if rho_prior is None else rho_prior
        if engine not in ('dense', 'torus'):
            raise ValueError(f'Unknown likelihood engine {engine!r}')
        self.engine = engine
        if torus_algebra not in TORUS_ALGEBRAS:
            raise ValueError(f'Unknown torus algebra {torus_algebra!r}')
        self.torus_algebra = torus_algebra
        self.idx = None
        self.torus_active = None                                      # set by use_features
        b = geometry.basis
        self.p = np.r_[b.penalty, np.ones(b.n_quadratic)]           # per-mode penalty (quadratic: unused)
        self.pen_mask = np.r_[np.ones(b.n_penalized, bool), np.zeros(b.n_quadratic, bool)]
        self.dimension = 2 + 3 + 2 * self.q_coef
        self.quad_sd = float(quad_sd)
        self.invalid = 0                                              # states rejected as non-finite flows
        self.nugget = np.log(.5)
        self.u = self.ct = self.penalty = None
        self.geometry_key = None
        self.cache = None
        self.calls = 0
        self.seconds = 0.

    # ---- parameter maps -------------------------------------------------------------
    def coefficients(self, q):
        """beta (2*q) and d beta / d u (diagonal) and d beta / d rho from the NUTS position."""
        rho, u = q[1], np.asarray(q[5:]).reshape(2, self.q_coef)
        lam = np.exp(rho)
        scale = np.where(self.pen_mask, 1. / np.sqrt(lam * self.p), self.quad_sd)
        beta = u * scale[None]
        dbeta_drho = np.where(self.pen_mask[None], -.5 * beta, 0.)
        return beta.ravel(), np.tile(scale, 2), dbeta_drho.ravel()

    @staticmethod
    def affine(q):
        a, c, d = WIDTHS * np.tanh(q[2:5])
        return np.array([[np.exp(a), 0.], [c, np.exp(d)]])

    # ---- torus engine -----------------------------------------------------------------
    def use_features(self, count):
        """Fix the torus index set to `count` features from the tissue's shape (torus.index_from_count).
        If that is at least as many features as cells the low-rank form has no advantage and this
        factor uses the exact dense kernel instead."""
        if int(count) >= len(self.g.s):
            return self.use_index(None)
        return self.use_index(_torus.index_from_count(np.ptp(self.g.s, axis=0), count))

    def use_index(self, idx):
        """Fix the torus index set. None means the low-rank form has no advantage (at least as many
        features as cells): this factor then uses the exact dense kernel (`self.torus_active` is False)."""
        self.geometry_key = None
        if idx is None or 2 * len(idx) + 1 >= len(self.g.s):
            self.torus_active = False; self.idx = None
            return
        self.torus_active = True
        self.idx = np.asarray(idx, float)
        idx = jnp.asarray(self.idx); positions = self.g.positions
        mask = jnp.asarray(self.pen_mask); pvec = jnp.asarray(self.p); qc = self.q_coef
        widths = jnp.asarray(WIDTHS); quad_sd = self.quad_sd

        def warped(q):
            lam = jnp.exp(q[1])
            scale = jnp.where(mask, 1. / jnp.sqrt(lam * pvec), quad_sd)
            beta = (q[5:].reshape(2, qc) * scale[None]).ravel()
            a, c, d = widths * jnp.tanh(q[2:5])
            A = jnp.array([[jnp.exp(a), 0.], [c, jnp.exp(d)]])
            return SCALE * positions(beta), A

        if self.torus_algebra == 'structured':
            st = _torus.structure(self.idx)

            def loglik(q, n, u, obs):
                wz, A = warped(q)
                return _torus.structured_loglik(wz, A, idx, st, q[0], n, u, obs)
        else:
            def loglik(q, n, u, obs):
                wz, A = warped(q)
                return _torus.feature_loglik(_torus.features(wz, A, idx), q[0], n, u, obs)

        self._torus_warped = jax.jit(warped)
        self._torus_vg = jax.jit(jax.value_and_grad(loglik, argnums=(0, 1)))
        self._torus_value = jax.jit(loglik)
        self.geometry_key = None

    def torus_certificates(self, q):
        if not self.torus_active:
            return dict(coverage=float('inf'), reach=float('inf'), captured_variance=1., features=0, exact_dense=True)
        wz, A = self._torus_warped(jnp.asarray(q, float))
        wz, A = np.asarray(wz), np.asarray(A)
        return _torus.certificates(wz @ A.T, wz, A, self.idx)

    # ---- Gibbs context (identical contract to the harmonic target) -------------------
    def set_context(self, u, ct, penalty, nugget):
        self.u, self.ct = np.asarray(u).copy(), np.asarray(ct).copy()
        self.penalty, self.nugget = float(penalty), float(nugget)
        assert self.u.min() > 0 and np.isfinite(self.ct).all()

    def geometry(self, q):
        key = np.asarray(q[1:])
        if self.geometry_key is not None and np.array_equal(key, self.geometry_key):
            return self.cache
        beta, _, _ = self.coefficients(q)
        A = self.affine(q)
        w = self.g.cells(beta)
        z = SCALE * w @ A.T
        if self.engine == 'torus' and self.torus_active:
            phi = np.asarray(_torus.features(jnp.asarray(SCALE * w), jnp.asarray(A), jnp.asarray(self.idx)))
            R = phi @ phi.T
        else:
            phi = None
            R = np.exp(-.5 * cdist(z, z, 'sqeuclidean'))
        self.geometry_key = key.copy()
        self.cache = (z, phi, R, (beta, w, A))
        return self.cache

    # ---- prior --------------------------------------------------------------------------
    def prior(self, q, n):
        s = q[0]
        loga = .5 * np.logaddexp(s, n)
        zeta = expit(s - n)
        a2 = np.exp(2 * loga)
        if self.loading_prior == 'nugget_anchored':
            # Same loading density as AlternativeTarget. Evaluate directly rather
            # than subtracting large original-prior terms near zeta = 1.
            c0 = AlternativeTarget.c0
            value = (.5 * self.loading_dimension * (n - np.log(c0)) - .5 * np.exp(n) / c0 * self.penalty
                     - .5 * (loga - MU_LOG_ALPHA) ** 2 / VAR_LOG_ALPHA
                     - 2 * np.logaddexp(0., n - s) - 2 * np.logaddexp(0., s - n) - np.log(2.))
            ga = -(loga - MU_LOG_ALPHA) / VAR_LOG_ALPHA
            loading_gn = .5 * self.loading_dimension - .5 * np.exp(n) / c0 * self.penalty
        else:
            value = (self.loading_dimension * loga - .5 * a2 * self.penalty
                     - .5 * (loga - MU_LOG_ALPHA) ** 2 / VAR_LOG_ALPHA
                     - 2 * np.logaddexp(0., n - s) - 2 * np.logaddexp(0., s - n) - np.log(2.))
            ga = self.loading_dimension - a2 * self.penalty - (loga - MU_LOG_ALPHA) / VAR_LOG_ALPHA
            loading_gn = 0.
        gb = 2. - 4 * zeta
        g = np.zeros_like(q, dtype=float)
        g[0] = .5 * zeta * ga + gb
        gn = loading_gn + .5 * (1 - zeta) * ga - gb
        rho, u = q[1], q[5:]
        value += -.5 * u @ u + self.rho_prior.logpdf(rho)
        g[5:] = -u
        g[1] = self.rho_prior.grad(rho)
        v = q[2:5]
        value += np.sum(2 * (np.log(2) - abs(v) - np.log1p(np.exp(-2 * abs(v)))))
        g[2:5] = -2 * np.tanh(v)
        return float(value), g, float(gn)

    # ---- collapsed conditional ------------------------------------------------------
    def value_gradient(self, q, *, nugget=None, gradient=True):
        started = time.perf_counter()
        self.calls += 1
        q = np.asarray(q, float)
        n = self.nugget if nugget is None else float(nugget)
        if self.engine == 'torus':
            if self.torus_active is None:
                raise RuntimeError('use_features(count) must be called before using the torus engine')
        if self.engine == 'torus' and self.torus_active:
            obs = self.ct / self.u
            prior, gp, gn = self.prior(q, n)
            if not gradient:
                ll = float(self._torus_value(jnp.asarray(q), n, jnp.asarray(self.u), jnp.asarray(obs)))
                if not np.isfinite(ll + prior):
                    return self._reject(q, gradient, started)
                self.seconds += time.perf_counter() - started
                return ll + prior
            ll, (gq, gnl) = self._torus_vg(jnp.asarray(q), jnp.asarray(n), jnp.asarray(self.u), jnp.asarray(obs))
            value = float(ll) + prior; gp = gp + np.asarray(gq); gn = gn + float(gnl)
            if not np.isfinite(value) or not np.isfinite(gp).all():
                return self._reject(q, gradient, started)
            self.last_nugget_gradient = float(gn)
            self.seconds += time.perf_counter() - started
            return value, gp
        z, _, R, (beta, w, A) = self.geometry(q)
        vs, vn = np.exp(q[0]), np.exp(n)
        V = vs * R + np.diag(vn + 1 / self.u)
        try:
            if not np.isfinite(z).all():
                raise np.linalg.LinAlgError('non-finite flow')
            cf = cho_factor(V, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            return self._reject(q, gradient, started)
        observation = self.ct / self.u
        b = cho_solve(cf, observation, check_finite=False)
        ll = -.5 * observation @ b - np.log(np.diag(cf[0])).sum()
        prior, gp, gn = self.prior(q, n)
        value = float(ll + prior)
        if not gradient:
            self.seconds += time.perf_counter() - started
            return value
        inverse = cholesky_inverse(cf[0])
        M = .5 * (np.outer(b, b) - inverse)
        gp[0] += vs * np.sum(M * R)
        gn += vn * np.trace(M)
        MR = M * R
        gz = -2 * vs * (MR.sum(1)[:, None] * z - MR @ z)          # d ll / d z
        gaff = SCALE * np.array([np.sum(gz[:, 0] * w[:, 0]) * A[0, 0],
                                 np.sum(gz[:, 1] * w[:, 0]),
                                 np.sum(gz[:, 1] * w[:, 1]) * A[1, 1]])
        gp[2:5] += gaff * WIDTHS * (1 - np.tanh(q[2:5]) ** 2)
        gbeta = self.g.cells_vjp(beta, SCALE * gz @ A)
        _, dbu, dbr = self.coefficients(q)
        gp[5:] += gbeta * dbu
        gp[1] += gbeta @ dbr
        if not np.isfinite(value) or not np.isfinite(gp).all():
            return self._reject(q, gradient, started)
        self.last_nugget_gradient = float(gn)
        self.seconds += time.perf_counter() - started
        return value, gp

    def _reject(self, q, gradient, started):
        """A state whose flow is non-finite (e.g. a quadratic field driven past its blow-up time)
        or whose covariance is numerically singular has zero density: -inf is returned so NUTS
        records a divergence and rejects it. Counted in self.invalid for the runner to log."""
        self.invalid += 1
        self.last_nugget_gradient = 0.
        self.seconds += time.perf_counter() - started
        return -np.inf if not gradient else (-np.inf, np.zeros(len(q)))

    def covariance(self, q, n, *, normalized=False):
        R = self.geometry(q)[2]
        C = np.exp(q[0]) * R + np.exp(n) * np.eye(len(R))
        return C / np.exp(np.logaddexp(q[0], n)) if normalized else C
