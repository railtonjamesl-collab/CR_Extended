

import utility as util
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
import pandas as pd

def run_3d_coverage_experiment(
    field_shape,
    n_subject,
    threshold,
    boot_rep,
    signal_type,
    alpha,
    repeat
):

    signal_fwhm = 3
    noise_fwhm = 3
    noise_scale = 1

    radius = 15
    magnitude = 3

    minsig = 0
    maxsig = 3

    n_subjects = np.atleast_1d(n_subject)

    if signal_type == "circle":
        signal_field = util.ball_signal(field_shape, radius, magnitude)

    elif signal_type == "gradient":
        signal_field = util.gradient_signal(field_shape, minsig, maxsig)

    else:
        raise ValueError("signal_type must be 'circle' or 'gradient'.")

    signal_sigma = util.fwhm_to_sigma(signal_fwhm)
    signal_field = ndimage.gaussian_filter(signal_field, signal_sigma)

    true_result = util.contour_interpolation(signal_field, threshold)

    true_boundary = true_result["points"]

    true_s0 = true_result["s0"]
    true_s1 = true_result["s1"]
    true_m1 = true_result["m1"]
    true_m2 = true_result["m2"]

    true_s0_coord = tuple(true_s0.T)
    true_s1_coord = tuple(true_s1.T)

    bowring_cover = np.zeros(len(n_subjects))
    hausdorff_cover = np.zeros(len(n_subjects))

    results = []

    for i, n in enumerate(n_subjects):

        print(f"\nSample size n = {n}")

        for rep in range(repeat):

            print(f"rep {rep + 1}/{repeat}")

            noise_fields = util.gaussian_noise_field(
                field_shape,
                n,
                noise_fwhm,
                noise_scale
            )

            instances = signal_field + noise_fields

            coefficient = np.mean(instances, axis=0)
            se = np.std(instances, axis=0, ddof=1) / np.sqrt(n)

            estimated_boundary = util.contour_interpolation(
                coefficient,
                threshold
            )["points"]

            observed_distance = util.directed_hausdorff_distance(
                true_boundary,
                estimated_boundary
            )

            supremum_values = util.Bowring_bootstrap(
                instances,
                coefficient,
                boot_rep,
                threshold
            )

            hausdorff_values = util.Hausdorff_bootstrap(
                instances,
                coefficient,
                boot_rep,
                threshold
            )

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

            bowring_success = not (lower_violation or upper_violation)
            bowring_cover[i] += bowring_success

            k_hausdorff = np.quantile(hausdorff_values, 1 - alpha)

            hausdorff_success = observed_distance <= k_hausdorff
            hausdorff_cover[i] += hausdorff_success

        bowring_coverage_i = bowring_cover[i] / repeat
        hausdorff_coverage_i = hausdorff_cover[i] / repeat

        results.append({
            "n_subject": n,
            "alpha": alpha,
            "nominal_coverage": 1 - alpha,
            "bowring_coverage": bowring_coverage_i,
            "hausdorff_coverage": hausdorff_coverage_i,
        })

    bowring_coverage = bowring_cover / repeat
    hausdorff_coverage = hausdorff_cover / repeat
    nominal_coverage = 1 - alpha

    print("sample sizes:", n_subjects)
    print("alpha:", alpha)
    print("nominal coverage:", nominal_coverage)
    print("Bowring coverage:", bowring_coverage)
    print("Hausdorff coverage:", hausdorff_coverage)

    return pd.DataFrame(results)

df = run_3d_coverage_experiment(
    field_shape=(100, 100,100),
    n_subject=50,
    threshold=2,
    boot_rep=500,
    signal_type="circle",
    alpha=0.1,
    repeat = 100
)
