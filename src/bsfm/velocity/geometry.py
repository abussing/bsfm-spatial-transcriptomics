"""Velocity-field (flow) warp: mgcv thin-plate velocity basis, RK4 flow, JAX derivatives.

Model (one factor):  z(s) = SCALE * A * phi(s),   phi = time-one flow of  dx/dt = v(x),
                     v(x) = sum_j c_j b_j(x)  per component, b_j = mgcv bs="tp" basis functions.

Basis handling (thin plate of order m, here m = 3):
  * penalized columns are diagonalized by the thin-plate penalty S (eigenvalues `penalty`);
  * the polynomial null space is split by degree: constant and linear velocity fields are
    DROPPED (translation is invisible to an isotropic kernel; linear maps are carried by A),
    quadratic fields (m = 3) are KEPT as the last columns (they are the bending fields);
    they carry no thin-plate penalty and receive their own proper prior in the target.
    They are re-expressed as the monomials (x^2, sqrt2 xy, y^2) about mgcv's centre, replacing
    mgcv's null-space columns (same span), whose scaling is internal and design-dependent. In
    these coordinates an iid normal prior is the isotropic Gaussian on symmetric matrices
    (x' M x with Frobenius coordinates (M11, sqrt2 M12, M22)), so the prior on quadratic velocity
    fields is rotation invariant and its scale means the same on every tissue.
Evaluation reproduces mgcv's PredictMat (validated in tests); the radial function for
d = 2 is  eta(r) = c_m r^(2m-2) log r.

The flow is integrated for the mesh nodes (a regular grid over the cells' bounding box);
cells are read off by fixed barycentric weights. The flow of a smooth velocity field is a
diffeomorphism; the piecewise-linear mesh map is checked for folds (`geom`).
"""
import json
import math
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

SCALE = 13.0
# mgcv's polynomial null-space term order for d = 2 (validated against PredictMat in tests)
POWERS = {2: np.array([[0, 0], [1, 0], [0, 1]]),
          3: np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [0, 2]])}


def _read(path):
    return np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)


class ThinPlateBasis:
    """mgcv thin-plate basis exported by export_basis.R, reorganized for the velocity prior."""

    def __init__(self, directory):
        d = Path(directory)
        self.meta = json.loads((d / 'meta.json').read_text())
        if self.meta.get('scale_penalty') is not False:
            raise ValueError('Basis must be exported with scale.penalty = FALSE (true thin-plate energy); '
                             're-run export_basis.R / prepare_basis')
        self.m = int(self.meta['m'])
        self.knots = _read(d / 'Xu.csv')
        self.UZ = _read(d / 'UZ.csv')
        self.S = _read(d / 'S.csv')
        self.shift = np.loadtxt(d / 'shift.txt')
        self.powers = POWERS[self.m]
        self.eta_c = (-1) ** (self.m + 2) / (2 ** (2 * self.m - 1) * math.pi * math.factorial(self.m - 1) ** 2)
        diag = np.diag(self.S)
        pc = np.flatnonzero(diag > 1e-10 * diag.max())
        nc = np.setdiff1d(np.arange(self.S.shape[0]), pc)
        dd, V = np.linalg.eigh(self.S[np.ix_(pc, pc)])
        if dd.min() <= 0:
            raise ValueError('Thin-plate penalty is not positive definite on its penalized columns')
        nk = len(self.knots)
        poly = self.UZ[nk:, nc]                       # polynomial rows of the null columns
        degree = self.powers.sum(axis=1)
        quad = [j for j in range(len(nc)) if np.all(np.abs(poly[degree < 2, j]) < 1e-8)]
        if len(quad) != (3 if self.m == 3 else 0):
            raise ValueError(f'Unexpected null-space structure for m={self.m}: {len(quad)} quadratic columns')
        modes_quad = np.zeros((self.UZ.shape[0], len(quad)))
        if len(quad):
            rows = [int(np.flatnonzero((self.powers == p).all(1))[0]) for p in ([2, 0], [1, 1], [0, 2])]
            if abs(np.linalg.det(poly[np.ix_(rows, quad)])) < 1e-8:
                raise ValueError('mgcv quadratic null columns do not span the quadratic fields')
            for col, (row, weight) in enumerate(zip(rows, (1., np.sqrt(2.), 1.))):
                modes_quad[nk + row, col] = weight
        self.modes = np.c_[self.UZ[:, pc] @ V, modes_quad]
        self.penalty = dd                              # thin-plate penalty of each penalized mode
        self.n_penalized = len(pc)
        self.n_quadratic = len(quad)
        self.q = self.modes.shape[1]                   # coefficients per velocity component
        self._knots = jnp.array(self.knots)            # mgcv stores Xu already shifted
        self._shift = jnp.array(self.shift)
        self._powers = jnp.array(self.powers)
        self._modes = jnp.array(self.modes)

    def raw(self, x):
        """[radial | polynomial] design exactly as mgcv (columns before UZ)."""
        xs = x - self._shift
        d2 = jnp.sum((xs[:, None, :] - self._knots[None]) ** 2, -1)
        eta = self.eta_c * d2 ** (self.m - 1) * .5 * jnp.log(d2 + 1e-300)
        poly = jnp.prod(xs[:, None, :] ** self._powers[None], -1)
        return jnp.c_[eta, poly]

    def __call__(self, x):
        return self.raw(x) @ self._modes


def square_mesh(lo, hi, n):
    t0 = np.linspace(lo[0], hi[0], n); t1 = np.linspace(lo[1], hi[1], n)
    X, Y = np.meshgrid(t0, t1); nodes = np.c_[X.ravel(), Y.ravel()]
    tri = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j; b = a + 1; c = a + n; d = c + 1
            tri += [[a, b, d], [a, d, c]]
    return nodes, np.array(tri)


def barycentric(nodes, tri, pts):
    v = nodes[tri]; T = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]], -1); Ti = np.linalg.inv(T)
    P = np.zeros((len(pts), len(nodes)))
    for k, p in enumerate(pts):
        lam = np.einsum('tij,tj->ti', Ti, p - v[:, 0]); w = np.c_[1 - lam.sum(1), lam]
        hit = np.flatnonzero(np.all(w >= -1e-12, axis=1))
        if len(hit) == 0:
            raise ValueError('Cell outside the velocity mesh')
        P[k, tri[hit[0]]] = w[hit[0]]
    return P


class VelocityGeometry:
    """Cells s -> warped coordinates z for coefficient vector beta (2*q) and affine A."""

    def __init__(self, s, basis, mesh_n=21, steps=4, margin=1e-9):
        self.s = np.asarray(s, float)
        self.basis = basis
        self.q = basis.q
        self.steps = int(steps)
        lo = self.s.min(0) - margin; hi = self.s.max(0) + margin
        self.nodes, self.tri = square_mesh(lo, hi, mesh_n)
        self.P = barycentric(self.nodes, self.tri, self.s)
        self._P = jnp.array(self.P); self._nodes = jnp.array(self.nodes)
        self._flow_nodes = jax.jit(self._flow)
        self._cells = jax.jit(lambda beta: self._P @ self._flow(beta, self._nodes))
        self._cells_vjp = jax.jit(lambda beta, ct: jax.vjp(lambda b: self._P @ self._flow(b, self._nodes), beta)[1](ct)[0])

    def velocity(self, beta, x):
        G = beta.reshape(2, self.q); B = self.basis(x)
        return jnp.c_[B @ G[0], B @ G[1]]

    def _flow(self, beta, x, steps=None):
        h = 1. / (self.steps if steps is None else steps)
        for _ in range(self.steps if steps is None else steps):
            k1 = self.velocity(beta, x); k2 = self.velocity(beta, x + .5 * h * k1)
            k3 = self.velocity(beta, x + .5 * h * k2); k4 = self.velocity(beta, x + h * k3)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    def flow(self, beta, x, steps=None):
        return np.asarray(self._flow(jnp.asarray(beta), jnp.asarray(x), steps))

    def cells(self, beta):
        """phi(s) for the cells (pre-affine, tissue units)."""
        return np.asarray(self._cells(jnp.asarray(beta)))

    def cells_vjp(self, beta, cotangent):
        return np.asarray(self._cells_vjp(jnp.asarray(beta), jnp.asarray(cotangent)))

    def warped(self, beta, A):
        return SCALE * self.cells(beta) @ np.asarray(A).T

    def node_map(self, beta):
        return np.asarray(self._flow_nodes(jnp.asarray(beta), self._nodes))

    def geom(self, beta):
        """Fold check of the piecewise-linear mesh map plus area-change summary (tissue units)."""
        W = self.node_map(beta); v0 = self.nodes[self.tri]; v1 = W[self.tri]
        J0 = np.stack([v0[:, 1] - v0[:, 0], v0[:, 2] - v0[:, 0]], -1)
        J1 = np.stack([v1[:, 1] - v1[:, 0], v1[:, 2] - v1[:, 0]], -1)
        ratio = np.linalg.det(J1) / np.linalg.det(J0)
        return dict(flips=int(np.sum(ratio <= 0)), min_area_ratio=float(ratio.min()),
                    max_area_ratio=float(ratio.max()),
                    mean_log_area=float(np.mean(np.log(np.maximum(ratio, 1e-300)))))
