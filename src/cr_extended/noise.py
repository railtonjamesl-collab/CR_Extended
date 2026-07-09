"""Noise and smoothing utilities."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def fwhm_to_sigma(fwhm: float) -> float:
    """Convert full width at half maximum to Gaussian standard deviation."""
    if fwhm <= 0:
        return 0.0
    return fwhm / (2 * np.sqrt(2 * np.log(2)))


def gaussian_noise_field(
    field_shape: tuple[int, ...],
    n_subject: int,
    noise_fwhm: float,
    noise_scale: float,
) -> np.ndarray:
    """Generate smoothed Gaussian noise fields for multiple subjects.

    Returns
    -------
    np.ndarray
        Array with shape ``(n_subject, *field_shape)``.
    """
    sigma = fwhm_to_sigma(noise_fwhm)
    instances = []

    for _ in range(n_subject):
        epsilon = np.random.randn(*field_shape)

        if sigma > 0:
            epsilon = ndimage.gaussian_filter(epsilon, sigma)

        sd = epsilon.std(ddof=1)
        if sd > 0:
            epsilon = epsilon / sd

        instances.append(epsilon * noise_scale)

    return np.stack(instances)


def simulate_instances(
    signal: np.ndarray,
    n_subject: int,
    noise_fwhm: float,
    noise_scale: float,
) -> np.ndarray:
    """Generate subject-level observations by adding noise to a true signal."""
    noise = gaussian_noise_field(signal.shape, n_subject, noise_fwhm, noise_scale)
    return signal[None, ...] + noise
