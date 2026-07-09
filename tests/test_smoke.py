"""Small smoke tests for the refactored package."""

from __future__ import annotations

import numpy as np

from cr_extended.boundaries import contour_interpolation
from cr_extended.noise import gaussian_noise_field
from cr_extended.signals import ball_signal


def test_ball_signal_shape() -> None:
    signal = ball_signal((10, 10, 10), radius=3, magnitude=2)
    assert signal.shape == (10, 10, 10)
    assert np.max(signal) == 2


def test_noise_shape() -> None:
    noise = gaussian_noise_field((8, 8), n_subject=3, noise_fwhm=1, noise_scale=1)
    assert noise.shape == (3, 8, 8)


def test_contour_interpolation_returns_dict() -> None:
    signal = ball_signal((20, 20), radius=5, magnitude=3)
    result = contour_interpolation(signal, threshold=2)
    assert "points" in result
    assert result["points"].shape[1] == 2
