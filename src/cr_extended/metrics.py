"""Distance metrics for point clouds."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import directed_hausdorff


def directed_hausdorff_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute the directed Hausdorff distance from point cloud ``a`` to ``b``."""
    if len(a) == 0 or len(b) == 0:
        return np.inf
    return float(directed_hausdorff(a, b)[0])


def symmetric_hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    """Compute the symmetric Hausdorff distance between two point clouds."""
    if len(a) == 0 or len(b) == 0:
        return np.inf
    return max(directed_hausdorff_distance(a, b), directed_hausdorff_distance(b, a))
