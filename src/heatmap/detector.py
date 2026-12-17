"""Predict points in original pixel coordinates for one frame or a stack."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from scipy.ndimage import label, maximum_filter

from ..points import suppress
from .model import (
    MARGIN,
    STRIDE,
    batch_response,
    build_model,
    inputs,
    patch_view,
    response,
)

WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "heatmap.safetensors"
DEFAULT_THRESHOLD = 0.35
PROPOSAL_THRESHOLD = 0.05
LOCAL_RADIUS = 3  # cells on either side of a proposed peak


def decode(
    scores: np.ndarray, threshold: float, *, centroid_radius: int = 1
) -> np.ndarray:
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
        top, left = max(0, row - centroid_radius), max(0, col - centroid_radius)
        bottom, right = row + centroid_radius + 1, col + centroid_radius + 1
        patch = scores[top:bottom, left:right].astype(float)
        yy, xx = np.indices(patch.shape)
        mass = patch.sum()
        px = STRIDE * (left + (patch * xx).sum() / mass)
        py = STRIDE * (top + (patch * yy).sum() / mass)
        output.append((px, py, scores[row, col]))
    return suppress(np.asarray(output, dtype=float).reshape(-1, 3))


def local_average(
    model: torch.nn.Module, window: np.ndarray, primary: np.ndarray
) -> np.ndarray | None:
    """Recompute rotations near weak peaks. Return None if dense scoring is cheaper."""
    y, x = np.nonzero(
        (primary >= PROPOSAL_THRESHOLD) & (primary == maximum_filter(primary, size=3))
    )
    if not len(y):
        return np.zeros_like(primary)
    border = MARGIN + LOCAL_RADIUS
    size = 2 * border + 1
    if len(y) * size**2 >= primary.size:
        return None

    patches = patch_view(window, border)
    side = 2 * LOCAL_RADIUS + 1
    base = np.pad(primary, LOCAL_RADIUS)
    centers = np.lib.stride_tricks.sliding_window_view(base, (side, side))
    result = np.zeros_like(base)
    turns = (1, 2, 3)
    # Bound the temporary batch even for large TIFFs with many candidates.
    for start in range(0, len(y), 32):
        rows, cols = y[start : start + 32], x[start : start + 32]
        crops = patches[rows, cols]
        batch = np.concatenate([np.rot90(crops, k, axes=(2, 3)) for k in turns])
        scores = np.split(batch_response(model, batch), len(turns))
        aligned = [np.rot90(s, -k, axes=(1, 2)) for s, k in zip(scores, turns)]
        refined = np.mean([*aligned, centers[rows, cols]], axis=0)
        # Overlapping cores see identical context, including at the frame border.
        for row, col, patch in zip(rows, cols, refined):
            result[row : row + side, col : col + side] = patch
    return result[LOCAL_RADIUS:-LOCAL_RADIUS, LOCAL_RADIUS:-LOCAL_RADIUS]


class Detector:
    def __init__(
        self,
        weights: Path = WEIGHTS,
        threshold: float = DEFAULT_THRESHOLD,
        *,
        rotate: bool = True,
        local: bool = False,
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
        self.local = local

    def score_map(self, window: np.ndarray) -> np.ndarray:
        primary = response(self.model, window)
        if not self.rotate:
            return primary
        if self.local and self.threshold >= PROPOSAL_THRESHOLD:
            local = local_average(self.model, window, primary)
            if local is not None:
                return local
        # Undo each rotation on the output grid before averaging, without interpolation.
        views = []
        for k in (1, 2, 3):
            scores = response(self.model, np.rot90(window, k, axes=(1, 2)))
            views.append(np.rot90(scores, -k))
        return np.mean([*views, primary], axis=0)

    def detect_window(self, window: np.ndarray) -> np.ndarray:
        return decode(
            self.score_map(window),
            self.threshold,
            centroid_radius=2 if self.local else 1,
        )

    def sequence(self, images: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        for window in inputs(images, self.channels):
            yield self.detect_window(window)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return next(self.sequence([image]))
