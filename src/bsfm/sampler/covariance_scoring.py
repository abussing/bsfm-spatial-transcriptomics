"""Conditional gene covariance scoring, without a dense (cells*genes)^2 matrix.

The estimand is P [smooth covariance + factor nugget] P, where P centers
within each cell type separately for each gene. Gene observation noise is
excluded. Warps enter through supplied features, not a warp-generating prior.
No posterior draws, kernels, burn-in or probe budgets are chosen here.
"""
import numpy as np


def finite_features(warp, ranges, omega, sqrt_weights, *, reference_range):
    """Explicit feature rule for truth OR fit; never silently reuse the other rule."""
    w = np.asarray(warp, dtype=float)
    ell = np.asarray(ranges, dtype=float)
    om = np.asarray(omega, dtype=float)
    sw = np.asarray(sqrt_weights, dtype=float)
    if (w.ndim != 3 or ell.shape != (len(w),) or om.ndim != 2
            or om.shape[1] != w.shape[2] or sw.shape != (len(om),)
            or min(w.shape) == 0 or len(om) == 0):
        raise ValueError('Incompatible warp/range/feature dimensions')
    if (not all(np.isfinite(x).all() for x in (w, ell, om, sw))
            or np.any(ell <= 0) or np.any(sw < 0)
            or not np.isfinite(reference_range) or reference_range <= 0):
        raise ValueError('Finite inputs, positive ranges, nonnegative weights required')
    return tuple(np.concatenate((np.cos(a), np.sin(a)), axis=1) * np.tile(sw, 2)
                 for a in (wk @ (om * (reference_range / e)).T for wk, e in zip(w, ell)))


class ConditionalCovariance:
    """Type-specific loadings and factor-specific finite features.

    Input features have unit-amplitude kernel scale; alpha and zeta are applied
    exactly once here. Ordering is cell-major, gene-minor. Cell types need not
    be contiguous. Callers must authenticate cell/gene identities across draws.
    """
    def __init__(self, loading, alpha, zeta, features, cell_type):
        lam, al, ze = (np.array(x, dtype=float, copy=True) for x in (loading, alpha, zeta))
        cid = np.asarray(cell_type)
        fs = tuple(np.array(f, dtype=float, copy=True) for f in features)
        if lam.ndim != 3 or min(lam.shape) == 0:
            raise ValueError('Loadings must be type x gene x factor')
        c, g, k = lam.shape
        if (al.shape != (k,) or ze.shape != (k,) or len(fs) != k
                or cid.ndim != 1 or not np.issubdtype(cid.dtype, np.integer)
                or len(cid) == 0 or not np.array_equal(np.unique(cid), np.arange(c))
                or any(f.ndim != 2 or f.shape[0] != len(cid) or f.shape[1] == 0 for f in fs)):
            raise ValueError('Factor, cell or type dimensions/order invalid')
        if (not all(np.isfinite(x).all() for x in (lam, al, ze, *fs))
                or np.any(al <= 0) or np.any((ze < 0) | (ze > 1))):
            raise ValueError('Invalid finite parameters, amplitude or spatial fraction')
        self.cid = cid.astype(np.int64, copy=True)
        self.groups = tuple(np.flatnonzero(cid == j) for j in range(c))
        self.counts = np.array([len(ix) for ix in self.groups])
        self.shape = (len(cid), g)
        self.b = lam * al[None, None, :]
        self.nugget = np.einsum('cgk,chk,k->cgh', self.b, self.b, 1-ze)
        for j, f in enumerate(fs):
            for ix in self.groups:
                f[ix] -= f[ix].mean(axis=0)
            f *= np.sqrt(ze[j])
        self.features = fs
        for x in (self.cid, self.counts, self.b, self.nugget, *self.groups, *fs):
            x.flags.writeable = False

    def center(self, values):
        v = np.array(values, dtype=float, copy=True)
        if v.ndim < 2 or v.shape[:2] != self.shape or not np.isfinite(v).all():
            raise ValueError('Expected finite cell x gene [x probe] values')
        for ix in self.groups:
            v[ix] -= v[ix].mean(axis=0)
        return v

    def apply(self, values):
        """Apply the covariance to one or several vectors, without expanded loadings."""
        v = np.asarray(values, dtype=float)
        single = v.ndim == 2
        if single:
            v = v[..., None]
        if v.ndim != 3 or v.shape[:2] != self.shape or not np.isfinite(v).all():
            raise ValueError('Expected finite cell x gene x probe values')
        out = np.zeros_like(v)
        for k, f in enumerate(self.features):
            b = self.b[self.cid, :, k]
            h = np.einsum('ng,ngp->np', b, v)
            field = f @ (f.T @ h)
            out += b[..., None] * field[:, None, :]
        cv = self.center(v)
        nug = np.empty_like(v)
        for c, ix in enumerate(self.groups):
            nug[ix] = np.einsum('gh,nhp->ngp', self.nugget[c], cv[ix])
        out += self.center(nug)
        return out[..., 0] if single else out

    def entries(self, indices):
        """Exact C[(cell_i,gene_i),(cell_j,gene_j)] including centered nugget."""
        ix = np.asarray(indices)
        if (ix.ndim != 2 or ix.shape[1] != 4 or not np.issubdtype(ix.dtype, np.integer)
                or np.any(ix < 0) or np.any(ix >= np.array([*self.shape, *self.shape]))):
            raise ValueError('Expected valid integer (cell,gene,cell,gene) rows')
        i, g, j, h = ix.T
        ci, cj = self.cid[i], self.cid[j]
        value = np.zeros(len(ix))
        for k, f in enumerate(self.features):
            value += self.b[ci, g, k] * self.b[cj, h, k] * np.einsum('nm,nm->n', f[i], f[j])
        value += (ci == cj) * ((i == j).astype(float) - 1/self.counts[ci]) * self.nugget[ci, g, h]
        return value

    def mean_cell_blocks(self):
        """Mean same-cell gene covariance within each type, using the same estimand."""
        out = self.nugget * (1-1/self.counts)[:, None, None]
        for c, ix in enumerate(self.groups):
            for k, f in enumerate(self.features):
                out[c] += np.outer(self.b[c, :, k], self.b[c, :, k]) * np.mean(np.sum(f[ix]**2, axis=1))
        return out

    def exact_inner(self, other):
        """Exact Frobenius inner product; factor-pair Gram matrices, not full covariance.

        Useful as an oracle. Work scales quadratically with feature counts and
        factor counts; do not request this every Gibbs sweep without benchmarking.
        """
        if self.shape != other.shape or not np.array_equal(self.cid, other.cid):
            raise ValueError('Covariance ordering/shape differs')
        result = 0.
        for k, f in enumerate(self.features):
            for l, h in enumerate(other.features):
                gram = np.zeros((f.shape[1], h.shape[1]))
                for c, ix in enumerate(self.groups):
                    gram += np.dot(self.b[c, :, k], other.b[c, :, l]) * (f[ix].T @ h[ix])
                result += np.sum(gram**2)
        for c, ix in enumerate(self.groups):
            for k, f in enumerate(self.features):
                b = self.b[c, :, k]
                result += (b @ other.nugget[c] @ b) * np.sum(f[ix]**2)
            for k, f in enumerate(other.features):
                b = other.b[c, :, k]
                result += (b @ self.nugget[c] @ b) * np.sum(f[ix]**2)
            result += (len(ix)-1) * np.sum(self.nugget[c] * other.nugget[c])
        return float(result)


def rademacher_probes(shape, seed, probe_ids):
    """Stable per-ID probes: batching/restart cannot change the probe bank.

    Save seed, IDs and schema with results. This uses NumPy PCG64, not the
    historical scorer's JAX key; the random estimand is the same, bits are not.
    """
    ids = list(probe_ids)
    if (len(shape) != 2 or any(int(x) != x or x <= 0 for x in shape)
            or isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0
            or not ids or len(set(ids)) != len(ids)
            or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in ids)):
        raise ValueError('Positive dimensions, nonnegative seed and unique integer probe IDs required')
    return np.stack([2*np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, int(i)])))
                     .integers(0, 2, size=shape).astype(float)-1 for i in ids], axis=-1)


def probe_recovery(truth_actions, mean_actions):
    """Common-probe estimates for posterior-MEAN covariance, not mean draw error.

    Inputs C_true Z and mean_d(C_d Z). Probe jackknife SE measures only random
    numerical integration error, never MCMC error or posterior uncertainty.
    """
    t, a = np.asarray(truth_actions, float), np.asarray(mean_actions, float)
    if t.ndim != 3 or t.shape != a.shape or t.shape[-1] < 2 or (not np.isfinite(t).all() or not np.isfinite(a).all()):
        raise ValueError('Matching finite action banks with at least two probes required')
    tt = np.sum(t*t, axis=(0,1)); aa = np.sum(a*a, axis=(0,1))
    ta = np.sum(t*a, axis=(0,1)); ee = np.sum((a-t)**2, axis=(0,1))
    if np.sum(tt) <= 0 or np.sum(aa) <= 0:
        raise ValueError('Degenerate covariance/probe bank; relative scores undefined')
    def scores(v):
        st, sa, cross, err = v
        return np.array([np.sqrt(err/st), cross**2/(st*sa)])
    table = np.stack((tt, aa, ta, ee))
    mean = table.mean(axis=1); point = scores(mean)
    leave = np.array([(table.sum(axis=1)-v)/(len(tt)-1) for v in table.T])
    valid_jack = bool(np.all(leave[:, :2] > 0))
    if valid_jack:
        jack = np.array([scores(v) for v in leave])
        se = np.sqrt((len(tt)-1)/len(tt) * np.sum((jack-jack.mean(axis=0))**2,axis=0))
    else:se = [None, None]
    return dict(relative_frobenius=float(point[0]), rb_pc_cov=float(point[1]),
                probe_jackknife_se=dict(relative_frobenius=None if se[0] is None else float(se[0]),
                                        rb_pc_cov=None if se[1] is None else float(se[1])),
                probe_jackknife_status='computed' if valid_jack else 'undefined_degenerate_leave_one_out',
                probe_count=len(tt), truth_norm_squared_estimate=float(mean[0]),
                mean_norm_squared_estimate=float(mean[1]),
                inner_product_estimate=float(mean[2]))


def interval_summary(draw_values, truth_values, *, levels=(.5,.8,.9,.95)):
    """Pointwise equal-tail credible intervals across retained posterior draws.

    Coverage is the fraction of supplied functionals covering their truth in
    this one dataset, NOT repeated-data coverage or simultaneous bands.
    Keep input draws by chain separately for MCMC diagnostics.
    """
    d, t = np.asarray(draw_values, float), np.asarray(truth_values, float)
    if d.ndim != 2 or t.shape != d.shape[1:] or min(d.shape) < 1 or not np.isfinite(d).all() or not np.isfinite(t).all():
        raise ValueError('Expected finite draw x functional samples and matching truths')
    result = []
    for level in levels:
        if not np.isfinite(level) or not 0 < level < 1:
            raise ValueError('Interval levels must be between zero and one')
        low, high = np.quantile(d, [(1-level)/2, (1+level)/2], axis=0)
        width = high-low
        result.append(dict(level=float(level), coverage=float(np.mean((low<=t)&(t<=high))),
                           median_width=float(np.median(width)), mean_width=float(np.mean(width)),
                           lower=low, upper=high))
    return result
