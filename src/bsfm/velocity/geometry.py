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

How cells are moved (`flow`), all with the same RK4 integration of the same wind:
  * 'cells': every cell follows the exact thin-plate wind. Exact up to RK4; cost per wind
    lookup is one radial evaluation per knot.
  * 'grid': the thin-plate wind is tabulated on a large fixed grid and read back by cubic
    B-spline interpolation; every cell follows that wind. Because the wind is steady, the table
    is a fixed linear map of the coefficients, M beta (basis at the grid nodes with the B-spline
    prefilter folded in, built once), so each lookup touches 16 grid values. The interpolated
    wind is C^2 in x, so paths crossing grid cells cause no gradient jumps, and cells still follow
    a smooth wind, so the flow is fold-free whatever the interpolation error. A path whose
    stencil leaves the grid makes that state non-finite (rejected by the target).
  * 'mesh': the flow is integrated for the nodes of a regular mesh over the cells' bounding
    box and cells are read off by fixed barycentric weights (piecewise-linear map, fold-checked
    by triangle orientation).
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


def cubic_weights(t):
    """Uniform cubic B-spline weights for nodes i-1, i, i+1, i+2 at fractional position t in [0, 1)."""
    t2 = t * t; t3 = t2 * t
    return jnp.stack([(1 - t) ** 3, 3 * t3 - 6 * t2 + 4, -3 * t3 + 3 * t2 + 3 * t + 1, t3], -1) / 6.


class WindGrid:
    """Fixed grid for the tabulated wind: nodes, spacing, and the precomputed coefficient map M."""

    def __init__(self, basis, lo, hi, spacing, margin, chunk=4096):
        from scipy.ndimage import spline_filter
        extent = float(np.max(hi - lo))
        self.h = float(spacing) * extent
        self.origin = np.asarray(lo, float) - margin * extent
        top = np.asarray(hi, float) + margin * extent
        self.shape = tuple(int(n) for n in np.ceil((top - self.origin) / self.h).astype(int) + 1)
        gx = self.origin[0] + self.h * np.arange(self.shape[0])
        gy = self.origin[1] + self.h * np.arange(self.shape[1])
        nodes = np.stack(np.meshgrid(gx, gy, indexing='ij'), -1).reshape(-1, 2)
        B = np.concatenate([np.asarray(basis(jnp.asarray(nodes[i:i + chunk]))) for i in range(0, len(nodes), chunk)])
        B = B.reshape(*self.shape, basis.q)
        # Exact cubic B-spline interpolation of every basis column (mirror boundary; lookups never
        # use the boundary rows, see `inside`). Linear, so it folds into one fixed matrix.
        M = np.stack([spline_filter(B[..., j], order=3, mode='mirror') for j in range(basis.q)], -1)
        self.M = jnp.asarray(M.reshape(-1, basis.q))
        self.nodes = nodes

    def wind(self, coef, x):
        """Interpolated wind at points x (N x 2) from grid coefficients coef (G x 2); and in-grid mask."""
        n0, n1 = self.shape
        u = (x - self.origin) / self.h
        i = jnp.floor(u).astype(jnp.int32); t = u - i
        wx, wy = cubic_weights(t[:, 0]), cubic_weights(t[:, 1])
        inside = (i[:, 0] >= 1) & (i[:, 0] <= n0 - 3) & (i[:, 1] >= 1) & (i[:, 1] <= n1 - 3)
        off = jnp.arange(-1, 3)
        ix = jnp.clip(i[:, :1] + off, 0, n0 - 1); iy = jnp.clip(i[:, 1:] + off, 0, n1 - 1)
        vals = coef[ix[:, :, None] * n1 + iy[:, None, :]]                       # N x 4 x 4 x 2
        return jnp.einsum('na,nb,nabc->nc', wx, wy, vals), inside


class VelocityGeometry:
    """Cells s -> warped coordinates z for coefficient vector beta (2*q) and affine A."""

    def __init__(self, s, basis, flow='mesh', steps=4, mesh_n=21, grid_spacing=1 / 30, grid_margin=1.5,
                 margin=1e-9, check_cells=256):
        self.s = np.asarray(s, float)
        self.basis = basis
        self.q = basis.q
        self.steps = int(steps)
        self.mode = flow
        self._s = jnp.array(self.s)
        lo, hi = self.s.min(0), self.s.max(0)
        if flow == 'mesh':
            self.nodes, self.tri = square_mesh(lo - margin, hi + margin, mesh_n)
            self.P = barycentric(self.nodes, self.tri, self.s)
            self._P = jnp.array(self.P); self._nodes = jnp.array(self.nodes)
            self._flow_nodes = jax.jit(self._flow)
            self.positions = lambda beta: self._P @ self._flow(beta, self._nodes)
        elif flow == 'cells':
            self.positions = lambda beta: self._flow(beta, self._s)
        elif flow == 'grid':
            self.grid = WindGrid(basis, lo, hi, grid_spacing, grid_margin)
            self.positions = lambda beta: self._grid_flow(self.grid_coef(beta), self._s)
        else:
            raise ValueError('flow must be mesh, cells or grid')
        self._cells = jax.jit(self.positions)
        self._cells_vjp = jax.jit(lambda beta, ct: jax.vjp(self.positions, beta)[1](ct)[0])
        self.check = np.sort(np.random.default_rng(0).choice(len(self.s), min(check_cells, len(self.s)), replace=False))
        self._exact_check = jax.jit(lambda beta: self._flow(beta, self._s[self.check]))
        self._fine_check = jax.jit(lambda beta: self._flow(beta, self._s[self.check], 2 * self.steps))
        self._jacobians = jax.jit(jax.vmap(jax.jacfwd(self._point_map, argnums=1), in_axes=(None, 0)))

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

    def grid_coef(self, beta):
        return self.grid.M @ beta.reshape(2, self.q).T                          # G x 2

    def _grid_flow(self, coef, x):
        h = 1. / self.steps; ok = jnp.ones(x.shape[0], bool)
        for _ in range(self.steps):
            k1, a = self.grid.wind(coef, x); k2, b = self.grid.wind(coef, x + .5 * h * k1)
            k3, c = self.grid.wind(coef, x + .5 * h * k2); k4, d = self.grid.wind(coef, x + h * k3)
            ok = ok & a & b & c & d
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return jnp.where(ok[:, None], x, jnp.nan)

    def _point_map(self, beta, x):
        """The flow map of one point, as used by this mode (for Jacobian diagnostics)."""
        if self.mode == 'grid':
            return self._grid_flow(self.grid_coef(beta), x[None])[0]
        return self._flow(beta, x[None])[0]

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

    def geom(self, beta, A=None):
        """Fold and accuracy diagnostics for one state.

        flips: cells (or triangles) whose finite Jacobian determinant is <= 0; nonfinite: cells whose
        map is undefined (blowup, or off the grid). area ratios: triangle orientation and area change ('mesh'), or the determinant of
        the per-cell Jacobian of the discrete flow map ('cells', 'grid'). approx_error (mesh,
        grid): largest gap, over a fixed subset of cells, between this mode's cell positions and
        the exact flow with the same RK4 steps, in tissue units and (if A is given) in
        correlation lengths of the warped space. rk_error: estimated RK4 step error of the exact
        wind on the same subset (step halving), same units."""
        beta = jnp.asarray(beta)
        if self.mode == 'mesh':
            W = self.node_map(beta); v0 = self.nodes[self.tri]; v1 = W[self.tri]
            J0 = np.stack([v0[:, 1] - v0[:, 0], v0[:, 2] - v0[:, 0]], -1)
            J1 = np.stack([v1[:, 1] - v1[:, 0], v1[:, 2] - v1[:, 0]], -1)
            ratio = np.linalg.det(J1) / np.linalg.det(J0)
        else:
            ratio = np.linalg.det(np.asarray(self._jacobians(beta, self._s)))
            ratio[~np.isfinite(self.cells(beta)).all(1)] = np.nan       # undefined map (masked: zero Jacobian)
        finite = np.isfinite(ratio)
        out = dict(flips=int(np.sum(finite & (ratio <= 0))), nonfinite=int(np.sum(~finite)),
                   min_area_ratio=float(ratio[finite].min()) if finite.any() else float('nan'),
                   max_area_ratio=float(ratio[finite].max()) if finite.any() else float('nan'),
                   mean_log_area=float(np.mean(np.log(np.maximum(ratio[finite], 1e-300)))) if finite.any() else float('nan'))
        if self.mode == 'grid':
            out['out_of_grid'] = int(np.sum(~np.isfinite(self.cells(beta)).all(1)))
        # RK4 step error of the exact wind on the check subset, by step halving (Richardson: the
        # error of `steps` steps is ~16/15 of the difference from 2 * steps).
        coarse, fine = np.asarray(self._exact_check(beta)), np.asarray(self._fine_check(beta))
        rk = (coarse - fine) * 16 / 15; ok_rk = np.isfinite(rk).all(1)
        out['rk_error'] = float(np.max(np.linalg.norm(rk[ok_rk], axis=1))) if ok_rk.any() else float('nan')
        if A is not None:
            out['rk_error_corr'] = (float(np.max(np.linalg.norm(SCALE * rk[ok_rk] @ np.asarray(A).T, axis=1)))
                                    if ok_rk.any() else float('nan'))
        if self.mode != 'cells':
            gap = self.cells(beta)[self.check] - np.asarray(self._exact_check(beta))
            ok = np.isfinite(gap).all(1)
            out['approx_error'] = float(np.max(np.linalg.norm(gap[ok], axis=1))) if ok.any() else float('nan')
            if A is not None:
                out['approx_error_corr'] = (float(np.max(np.linalg.norm(SCALE * gap[ok] @ np.asarray(A).T, axis=1)))
                                            if ok.any() else float('nan'))
        return out
