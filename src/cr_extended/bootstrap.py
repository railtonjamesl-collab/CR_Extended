"""Bootstrap methods for confidence-region experiments."""

from __future__ import annotations

import numpy as np

from .boundaries import contour_interpolation
from .metrics import directed_hausdorff_distance


def rademacher(n: int) -> np.ndarray:
    """Generate ``n`` independent Rademacher random variables."""
    return np.random.choice([-1, 1], size=n, replace=True)


def _safe_standardise(x: np.ndarray, axis: int = 0) -> np.ndarray:
    """Standardise an array while avoiding division by zero."""
    sd = x.std(axis=axis, ddof=1, keepdims=True)
    sd = np.where(sd == 0, 1, sd)
    return x / sd


def bowring_bootstrap(
    instances: np.ndarray,
    coefficient: np.ndarray,
    boot_rep: int,
    threshold: float,
) -> np.ndarray:
    """Bootstrap the supremum statistic over the estimated boundary."""
    result = contour_interpolation(coefficient, threshold)
    s0 = result["s0"]
    s1 = result["s1"]
    m1 = result["m1"]
    m2 = result["m2"]

    if s0.size == 0 or s1.size == 0:
        return np.full(boot_rep, np.inf)

    s0_coord = tuple(s0.T)
    s1_coord = tuple(s1.T)

    n_subject = instances.shape[0]
    epsilons = instances - coefficient
    epsilons = _safe_standardise(epsilons, axis=0)

    rademacher_shape = (n_subject,) + (1,) * (epsilons.ndim - 1)
    supremum_values = []

    for _ in range(boot_rep):
        rad = rademacher(n_subject).reshape(rademacher_shape)
        boot_residual = _safe_standardise(rad * epsilons, axis=0)
        boot_variable = np.sum(boot_residual, axis=0) / np.sqrt(n_subject)
        boot_boundary = m1 * boot_variable[s0_coord] + m2 * boot_variable[s1_coord]
        supremum_values.append(np.max(np.abs(boot_boundary)))

    return np.asarray(supremum_values, dtype=float)


def hausdorff_bootstrap(
    instances: np.ndarray,
    coefficient: np.ndarray,
    boot_rep: int,
    threshold: float,
) -> np.ndarray:
    """Bootstrap directed Hausdorff distances between estimated boundaries."""
    n_subject = instances.shape[0]
    epsilons = instances - coefficient

    result = contour_interpolation(coefficient, threshold)
    boundary_points = result["points"]

    if len(boundary_points) == 0:
        return np.full(boot_rep, np.inf)

    rademacher_shape = (n_subject,) + (1,) * (epsilons.ndim - 1)
    boot_stats = []

    for _ in range(boot_rep):
        rad = rademacher(n_subject).reshape(rademacher_shape)
        boot_residual = rad * epsilons
        boot_variable = np.sum(boot_residual, axis=0) / n_subject
        coefficient_star = coefficient + boot_variable
        boot_boundary_points = contour_interpolation(coefficient_star, threshold)["points"]
        boot_stats.append(directed_hausdorff_distance(boundary_points, boot_boundary_points))

    return np.asarray(boot_stats, dtype=float)


# Backwards-compatible aliases for old scripts.
Bowring_bootstrap = bowring_bootstrap
Hausdorff_bootstrap = hausdorff_bootstrap
