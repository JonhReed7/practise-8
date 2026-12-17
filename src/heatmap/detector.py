"""Predict points in original pixel coordinates for one frame or a stack."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.ndimage import label, maximum_filter

from ..points import suppress
from .model import STRIDE, build_model, inputs, response

WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "heatmap.safetensors"
DEFAULT_THRESHOLD = 0.35


def decode(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Return one (x, y, score) row per peak, ordered by decreasing score."""
    if not 0 < threshold <= 1:
        raise ValueError("Expected 0 < threshold <= 1")
    maxima = (scores >= threshold) & (scores == maximum_filter(scores, size=3))
    y, x = np.nonzero(maxima)
    # A flat maximum is one peak even when its diameter exceeds the NMS radius.
    # Adjacent 3x3 maxima necessarily have equal scores.
    if len(y) > 1 and len(np.unique(scores[y, x])) < len(y):
        labels, count = label(maxima, structure=np.ones((3, 3)))
        if count < len(y):
            ids = labels[y, x]
            sizes = np.bincount(ids)[1:]
            cx = np.bincount(ids, weights=x)[1:] / sizes
            cy = np.bincount(ids, weights=y)[1:] / sizes
            distance = (x - cx[ids - 1]) ** 2 + (y - cy[ids - 1]) ** 2
            nearest = np.lexsort((distance, ids))[np.cumsum(sizes) - sizes]
            y, x = y[nearest], x[nearest]
    output = []
    for row, col in zip(y, x):
        # Refine the position by the centroid of the local response.
        top, left = max(0, row - 1), max(0, col - 1)
        patch = scores[top : row + 2, left : col + 2].astype(float)
        yy, xx = np.indices(patch.shape)
        px = STRIDE * (left + (patch * xx).sum() / patch.sum())
        py = STRIDE * (top + (patch * yy).sum() / patch.sum())
        output.append((px, py, scores[row, col]))
    return suppress(np.asarray(output, dtype=float).reshape(-1, 3))


class Detector:
    def __init__(
        self,
        weights: Path = WEIGHTS,
        threshold: float = DEFAULT_THRESHOLD,
        *,
        rotate: bool = True,
    ):
        if not 0 < threshold <= 1:
            raise ValueError("Expected 0 < threshold <= 1")
        state = load_file(str(weights))
        self.channels = state["0.weight"].shape[1]
        self.model = build_model(self.channels)
        self.model.load_state_dict(state)
        self.model.to(memory_format=torch.channels_last).eval()
        self.threshold = threshold
        self.rotate = rotate

    def score_map(self, window: np.ndarray) -> np.ndarray:
        primary = response(self.model, window)
        if not self.rotate:
            return primary
        # Undo each rotation on the output grid before averaging, without interpolation.
        views = []
        for k in (1, 2, 3):
            scores = response(self.model, np.rot90(window, k, axes=(1, 2)))
            views.append(np.rot90(scores, -k))
        return np.mean([*views, primary], axis=0)

    def sequence(self, images: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        for window in inputs(images, self.channels):
            yield decode(self.score_map(window), self.threshold)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return next(self.sequence([image]))
