"""Local evaluation protocol. No assumptions about the competition scorer."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def match_distances(
    truth: np.ndarray, predicted: np.ndarray, radius: float
) -> np.ndarray:
    """Maximize the number of pairs within radius, then minimize total error."""
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Expected a non-negative finite radius")
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError("Expected finite coordinates")
    distances = cdist(truth, predicted)
    # One invalid match must cost more than all possible valid matches together.
    penalty = (min(distances.shape) + 1) * (radius + 1)
    rows, cols = linear_sum_assignment(
        np.where(distances <= radius, distances, penalty)
    )
    matched = distances[rows, cols]
    return matched[matched <= radius]
