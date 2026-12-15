"""Inference on one frame. Coordinates always refer to the unscaled input."""

from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model
from scipy.ndimage import maximum_filter

from .model import STRIDE, build_model, preprocess, response

WEIGHTS = Path(__file__).with_name("detector.safetensors")
DEFAULT_THRESHOLD = 0.65


def decode(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Return one (x, y, score) row per peak, ordered by decreasing score."""
    if not 0 < threshold <= 1:
        raise ValueError("Expected 0 < threshold <= 1")
    y, x = np.where((scores >= threshold) & (scores == maximum_filter(scores, size=3)))
    output = []
    for i in np.argsort(-scores[y, x], kind="stable"):
        row, col = y[i], x[i]
        # Refine the position by the centroid of the local response.
        top, left = max(0, row - 1), max(0, col - 1)
        patch = scores[top : row + 2, left : col + 2].astype(float)
        yy, xx = np.indices(patch.shape)
        px = STRIDE * (left + (patch * xx).sum() / patch.sum())
        py = STRIDE * (top + (patch * yy).sum() / patch.sum())
        if all((px - a) ** 2 + (py - b) ** 2 > 3.0**2 for a, b, _ in output):
            output.append((px, py, scores[row, col]))
    return np.asarray(output, dtype=float).reshape(-1, 3)


class Detector:
    def __init__(self, weights: Path = WEIGHTS, threshold: float = DEFAULT_THRESHOLD):
        self.model = build_model()
        load_model(self.model, str(weights))
        self.model.to(memory_format=torch.channels_last).eval()
        self.threshold = threshold

    def score_map(self, image: np.ndarray) -> np.ndarray:
        return response(self.model, preprocess(image))

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return decode(self.score_map(image), self.threshold)
