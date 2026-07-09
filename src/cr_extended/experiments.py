"""Experiment runners for empirical coverage simulations."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage

from .bootstrap import bowring_bootstrap, hausdorff_bootstrap
from .boundaries import contour_interpolation
from .metrics import directed_hausdorff_distance
from .noise import fwhm_to_sigma, gaussian_noise_field
from .signals import ball_signal, gradient_signal


def run_3d_coverage_experiment(
    field_shape: tuple[int, int, int],
    n_subject: int | list[int] | tuple[int, ...] | np.ndarray,
    threshold: float,
    boot_rep: int,
    signal_type: str,
    alpha: float,
    repeat: int,
    *,
    signal_fwhm: float = 3,
    noise_fwhm: float = 3,
    noise_scale: float = 1,
    radius: float = 15,
    magnitude: float = 3,
    min_sig: float = 0,
    max_sig: float = 3,
    random_seed: int | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Run the 3D empirical coverage experiment.

    Parameters are intentionally explicit so the script layer can stay small.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    n_subjects = np.atleast_1d(n_subject).astype(int)

    if signal_type == "circle":
        signal_field = ball_signal(field_shape, radius, magnitude)
    elif signal_type == "gradient":
        signal_field = gradient_signal(field_shape, min_sig, max_sig)
    else:
        raise ValueError("signal_type must be 'circle' or 'gradient'.")

    signal_sigma = fwhm_to_sigma(signal_fwhm)
    signal_field = ndimage.gaussian_filter(signal_field, signal_sigma)

    true_result = contour_interpolation(signal_field, threshold)
    true_boundary = true_result["points"]
    true_s0 = true_result["s0"]
    true_s1 = true_result["s1"]
    true_m1 = true_result["m1"]
    true_m2 = true_result["m2"]

    if len(true_boundary) == 0:
        raise ValueError("The true signal has no threshold boundary. Check threshold or signal parameters.")

    true_s0_coord = tuple(true_s0.T)
    true_s1_coord = tuple(true_s1.T)

    results = []

    for n in n_subjects:
        if verbose:
            print(f"\nSample size n = {n}")

        bowring_successes = 0
        hausdorff_successes = 0
        completed_repeats = 0

        for rep in range(repeat):
            if verbose:
                print(f"rep {rep + 1}/{repeat}")

            noise_fields = gaussian_noise_field(field_shape, n, noise_fwhm, noise_scale)
            instances = signal_field + noise_fields
            coefficient = np.mean(instances, axis=0)
            se = np.std(instances, axis=0, ddof=1) / np.sqrt(n)

            estimated_boundary = contour_interpolation(coefficient, threshold)["points"]
            observed_distance = directed_hausdorff_distance(true_boundary, estimated_boundary)

            supremum_values = bowring_bootstrap(instances, coefficient, boot_rep, threshold)
            hausdorff_values = hausdorff_bootstrap(instances, coefficient, boot_rep, threshold)

            supremum_values = supremum_values[np.isfinite(supremum_values)]
            hausdorff_values = hausdorff_values[np.isfinite(hausdorff_values)]

            if len(supremum_values) == 0 or len(hausdorff_values) == 0:
                continue

            k_bowring = np.quantile(supremum_values, 1 - alpha)
            lower_field = coefficient - k_bowring * se
            upper_field = coefficient + k_bowring * se

            lower_on_true_boundary = (
                true_m1 * lower_field[true_s0_coord]
                + true_m2 * lower_field[true_s1_coord]
            )
            upper_on_true_boundary = (
                true_m1 * upper_field[true_s0_coord]
                + true_m2 * upper_field[true_s1_coord]
            )

            lower_violation = np.any(lower_on_true_boundary >= threshold)
            upper_violation = np.any(upper_on_true_boundary <= threshold)
            bowring_successes += not (lower_violation or upper_violation)

            k_hausdorff = np.quantile(hausdorff_values, 1 - alpha)
            hausdorff_successes += observed_distance <= k_hausdorff
            completed_repeats += 1

        denominator = completed_repeats if completed_repeats > 0 else repeat
        bowring_coverage = bowring_successes / denominator
        hausdorff_coverage = hausdorff_successes / denominator

        results.append(
            {
                "n_subject": int(n),
                "alpha": alpha,
                "nominal_coverage": 1 - alpha,
                "bowring_coverage": bowring_coverage,
                "hausdorff_coverage": hausdorff_coverage,
                "completed_repeats": completed_repeats,
            }
        )

    return pd.DataFrame(results)
