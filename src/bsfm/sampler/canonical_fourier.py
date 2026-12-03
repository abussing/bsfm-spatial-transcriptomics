"""Coordinate adapter to the shared canonical Fourier likelihood.

Geometry providers pass coordinates in the registered rule's units.  The
canonical range is fixed at its reference (.14); range/affine dependence is
already in those coordinates. No harmonic model or prior is defined here.
"""
from functools import lru_cache
import numpy as np
import jax
import jax.numpy as jnp
from .finite_features import make_feature_kernel


@lru_cache(maxsize=16)
def _build(shape, omega_bytes, weights_bytes, platform, device_id):
    device = next(d for d in jax.devices(platform) if d.id == device_id)
    with jax.default_device(device):
        omega = jax.device_put(np.frombuffer(omega_bytes, dtype=np.float64).reshape(shape), device)
        weights = jax.device_put(np.frombuffer(weights_bytes, dtype=np.float64), device)
        features_at, parts, value_only = make_feature_kernel(omega, weights, parameterization="log_variances")
        reference = jnp.log(jnp.asarray(.14, jnp.float64))

        def density_constant(u, ct):
            # Canonical likelihood omits this term, constant for the current
            # factor conditional. Include it to match the harmonic dense reference.
            return .5*jnp.sum(jnp.log(u)-ct*ct/u)

        @jax.jit
        def features(z):
            return features_at(z, reference)[4]

        @jax.jit
        def value(z, logvs, logvn, u, ct):
            return value_only(z, logvs, logvn, reference, u, ct)+density_constant(u, ct)

        @jax.jit
        def gradient(z, logvs, logvn, u, ct):
            p = parts(z, logvs, logvn, reference, u, ct)
            # Canonical p[7],p[8] are derivatives w.r.t. the two variances.
            return (p[0]+density_constant(u, ct), p[1],
                    p[6]*p[8], p[5]*p[7])

        return features, value, gradient


def canonical_fourier(omega, weights, device):
    """Share compiled canonical kernels across factors with the same rule."""
    omega=np.ascontiguousarray(omega,dtype=np.float64)
    weights=np.ascontiguousarray(weights,dtype=np.float64)
    return _build(omega.shape,omega.tobytes(),weights.tobytes(),device.platform,device.id)
