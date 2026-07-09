"""Signal-generation functions for synthetic spatial fields."""

from __future__ import annotations

import numpy as np


def ball_signal(field_shape: tuple[int, ...], radius: float, magnitude: float) -> np.ndarray:
    """Generate a constant-magnitude ball/circle signal centred on the grid.

    For a 2D field this is a filled circle. For a 3D field this is a filled ball.
    The function also works for higher-dimensional arrays.
    """
    dim = len(field_shape)
    coordinates = np.indices(field_shape)
    centre = (np.array(field_shape) - 1) / 2

    distance_squared = np.zeros(field_shape, dtype=float)
    for axis in range(dim):
        distance_squared += (coordinates[axis] - centre[axis]) ** 2

    signal = np.zeros(field_shape, dtype=float)
    signal[distance_squared <= radius**2] = magnitude
    return signal


def gradient_signal(
    field_shape: tuple[int, ...],
    min_sig: float,
    max_sig: float,
) -> np.ndarray:
    """Generate a signal with a linear gradient along the final axis."""
    dim = len(field_shape)
    gradient = np.linspace(min_sig, max_sig, field_shape[-1])

    broadcast_shape = [1] * dim
    broadcast_shape[-1] = field_shape[-1]

    return np.zeros(field_shape, dtype=float) + gradient.reshape(broadcast_shape)
