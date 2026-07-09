"""Boundary and contour interpolation utilities."""

from __future__ import annotations

import numpy as np


def compute_boundary(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute neighbouring inside/outside pairs for a boolean mask.

    Parameters
    ----------
    mask:
        Boolean array. ``True`` represents the inside/excursion set.

    Returns
    -------
    boundary:
        Boolean array marking inside grid cells adjacent to the outside.
    s1:
        Integer coordinates of inside points.
    s0:
        Integer coordinates of outside points.
    """
    if mask.ndim < 1:
        raise ValueError("mask must have at least one dimension")

    mask = np.asarray(mask, dtype=bool)
    boundary = np.zeros_like(mask, dtype=bool)
    inside_points: list[np.ndarray] = []
    outside_points: list[np.ndarray] = []

    for axis in range(mask.ndim):
        lower_slice = [slice(None)] * mask.ndim
        upper_slice = [slice(None)] * mask.ndim
        lower_slice[axis] = slice(0, -1)
        upper_slice[axis] = slice(1, None)
        lower_slice = tuple(lower_slice)
        upper_slice = tuple(upper_slice)

        lower_mask = mask[lower_slice]
        upper_mask = mask[upper_slice]

        # lower outside, upper inside
        crossing = ~lower_mask & upper_mask
        coords = np.argwhere(crossing)
        if coords.size:
            lower_coords = coords.copy()
            upper_coords = coords.copy()
            upper_coords[:, axis] += 1
            outside_points.append(lower_coords)
            inside_points.append(upper_coords)
            boundary[tuple(upper_coords.T)] = True

        # lower inside, upper outside
        crossing = lower_mask & ~upper_mask
        coords = np.argwhere(crossing)
        if coords.size:
            lower_coords = coords.copy()
            upper_coords = coords.copy()
            upper_coords[:, axis] += 1
            inside_points.append(lower_coords)
            outside_points.append(upper_coords)
            boundary[tuple(lower_coords.T)] = True

    if not inside_points:
        empty = np.empty((0, mask.ndim), dtype=int)
        return boundary, empty, empty

    s1 = np.vstack(inside_points).astype(int)
    s0 = np.vstack(outside_points).astype(int)
    return boundary, s1, s0


def contour_interpolation(field: np.ndarray, threshold: float) -> dict[str, np.ndarray]:
    """Linearly interpolate contour points along inside/outside grid edges.

    The returned point cloud approximates the contour ``field == threshold``.
    """
    field = np.asarray(field)
    mask = field > threshold
    boundary, s1, s0 = compute_boundary(mask)
    dim = field.ndim

    if s0.size == 0 or s1.size == 0:
        return {
            "points": np.empty((0, dim), dtype=float),
            "boundary": boundary,
            "s0": np.empty((0, dim), dtype=int),
            "s1": np.empty((0, dim), dtype=int),
            "m1": np.empty((0,), dtype=float),
            "m2": np.empty((0,), dtype=float),
        }

    s0_coord = tuple(s0.T)
    s1_coord = tuple(s1.T)
    b0 = field[s0_coord]
    b1 = field[s1_coord]

    denominator = b1 - b0
    if np.any(denominator == 0):
        raise ValueError("Cannot interpolate boundary where neighbouring values are equal.")

    m1 = (b1 - threshold) / denominator
    m2 = 1 - m1
    points = m1[:, None] * s0 + m2[:, None] * s1

    return {
        "points": points,
        "boundary": boundary,
        "s0": s0,
        "s1": s1,
        "m1": m1,
        "m2": m2,
    }
