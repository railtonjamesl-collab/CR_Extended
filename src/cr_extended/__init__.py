"""Utilities for 2D/3D confidence-region simulations."""

from .bootstrap import bowring_bootstrap, hausdorff_bootstrap
from .boundaries import compute_boundary, contour_interpolation
from .experiments import run_3d_coverage_experiment
from .metrics import directed_hausdorff_distance, symmetric_hausdorff
from .noise import fwhm_to_sigma, gaussian_noise_field, simulate_instances
from .signals import ball_signal, gradient_signal

__all__ = [
    "ball_signal",
    "gradient_signal",
    "fwhm_to_sigma",
    "gaussian_noise_field",
    "simulate_instances",
    "compute_boundary",
    "contour_interpolation",
    "directed_hausdorff_distance",
    "symmetric_hausdorff",
    "bowring_bootstrap",
    "hausdorff_bootstrap",
    "run_3d_coverage_experiment",
]
