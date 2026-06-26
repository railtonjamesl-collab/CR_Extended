

import utility as util
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt


field_shape = (100, 100, 100)

n_subjects = np.array([20, 50, 100])

threshold = 2
boot_rep = 500
repeat = 100

alpha = 0.10

signal_fwhm = 3
noise_fwhm = 3
noise_scale = 1

radius = 15
magnitude = 3


signal_field = util.ball_signal(field_shape, radius, magnitude)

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


for i, n_subject in enumerate(n_subjects):

    print(f"\nSample size n = {n_subject}")

    for rep in range(repeat):

        print(f"rep {rep + 1}/{repeat}")

        noise_fields = util.gaussian_noise_field(
            field_shape,
            n_subject,
            noise_fwhm,
            noise_scale
        )

        instances = signal_field + noise_fields

        coefficient = np.mean(instances, axis=0)
        se = np.std(instances, axis=0, ddof=1) / np.sqrt(n_subject)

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


bowring_coverage = bowring_cover / repeat
hausdorff_coverage = hausdorff_cover / repeat
nominal_coverage = 1 - alpha


print("sample sizes:", n_subjects)
print("alpha:", alpha)
print("nominal coverage:", nominal_coverage)
print("Bowring coverage:", bowring_coverage)
print("Hausdorff coverage:", hausdorff_coverage)


plt.figure(figsize=(7, 5))

plt.axhline(
    nominal_coverage,
    linestyle="--",
    label="Nominal"
)

plt.plot(
    n_subjects,
    bowring_coverage,
    marker="o",
    label="Bowring"
)

plt.plot(
    n_subjects,
    hausdorff_coverage,
    marker="o",
    label="Hausdorff"
)

plt.xlabel("number of subjects")
plt.ylabel("empirical coverage")
plt.title(f"3D coverage experiment, alpha = {alpha}")
plt.legend()
plt.grid(True)

plt.show()