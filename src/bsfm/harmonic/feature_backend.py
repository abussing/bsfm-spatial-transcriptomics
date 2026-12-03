"""Compatibility imports; Gaussian device algebra lives with the sampler kernels."""
from ..sampler.gaussian_device import (
    device_for, dense_value, dense_gradient, coordinate_gradient,
    single_paint, covariance_factor, covariance_solve, joint_paint, draw_joint)
