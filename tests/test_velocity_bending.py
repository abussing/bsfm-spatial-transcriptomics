"""Bending (quadratic) velocity fields: isotropic monomial coordinates and a rotation-invariant prior."""
from pathlib import Path
import numpy as np
import jax.numpy as jnp
from bsfm.velocity.geometry import ThinPlateBasis

FIX = Path(__file__).parent / 'fixtures' / 'velocity_basis'


def load():
    return ThinPlateBasis(FIX / 'k16_m3'), np.loadtxt(FIX / 'cells.csv', delimiter=',', skiprows=1)


def test_bending_fields_are_isotropic_monomials():
    basis, s = load()
    c = basis.shift; x = s - c
    Bq = np.asarray(basis(jnp.asarray(s)))[:, basis.n_penalized:]
    np.testing.assert_allclose(Bq, np.c_[x[:, 0] ** 2, np.sqrt(2) * x[:, 0] * x[:, 1], x[:, 1] ** 2], atol=1e-12)
    # Rotating the frame maps these coordinates by an orthogonal matrix, so iid normal coefficients
    # (for each component, and mixed across components by the same rotation) are rotation invariant.
    th = .7; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    frob = lambda M: np.array([M[0, 0], np.sqrt(2) * M[0, 1], M[1, 1]])
    E = [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [1, 0]]) / np.sqrt(2), np.array([[0, 0], [0, 1]])]
    T = np.column_stack([frob(R @ e @ R.T) for e in E])
    np.testing.assert_allclose(T @ T.T, np.eye(3), atol=1e-12)
