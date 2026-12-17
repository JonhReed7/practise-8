"""Local evaluation protocol. No assumptions about the competition scorer."""

from dataclasses import dataclass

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


@dataclass(frozen=True)
class Result:
    label: str
    frames: int
    threshold: float
    radius: float
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    median_error: float | None


def measure(
    label: str,
    records: list[tuple[np.ndarray, np.ndarray]],
    threshold: float,
    radius: float,
) -> Result:
    """Match within each frame, then pool counts and distances across frames."""
    errors = []
    actual = predicted = 0
    for truth, candidates in records:
        if not np.isfinite(candidates).all():
            raise ValueError("Expected finite candidate coordinates and scores")
        selected = candidates[candidates[:, 2] >= threshold, :2]
        actual += len(truth)
        predicted += len(selected)
        errors.extend(match_distances(truth, selected, radius))
    tp = len(errors)
    return Result(
        label=label,
        frames=len(records),
        threshold=threshold,
        radius=radius,
        tp=tp,
        fp=predicted - tp,
        fn=actual - tp,
        precision=tp / predicted if predicted else None,
        recall=tp / actual if actual else None,
        f1=2 * tp / (actual + predicted) if actual + predicted else None,
        median_error=float(np.median(errors)) if errors else None,
    )
