"""Re-score proposed crossings using a five-frame neighborhood."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model
from torch import nn

from .detector import PROPOSAL_THRESHOLD, WEIGHTS, Detector
from .model import STRIDE, inputs, patch_view

VERIFIER_WEIGHTS = WEIGHTS.with_name("verifier.safetensors")
VERIFIED_THRESHOLD = 0.40


def build_verifier() -> nn.Sequential:
    """Reduce a 17 x 17 patch to a single logit using valid convolutions."""
    layers = []
    for i in range(6):
        layers.extend(
            [
                nn.Conv2d(5 if i == 0 else 16, 16, 3, bias=False),
                nn.BatchNorm2d(16),
                nn.SiLU(),
            ]
        )
    layers.append(nn.Conv2d(16, 1, 5))
    return nn.Sequential(*layers).to(memory_format=torch.channels_last)


def proposals(
    detector: Detector, images: Iterable[np.ndarray]
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Use exactly the same candidates and patch centers for training and inference."""
    offset = (5 - detector.channels) // 2
    for window in inputs(images, 5):
        points = detector.detect_window(window[offset : offset + detector.channels])
        rows, cols = np.rint(points[:, 1::-1].T / STRIDE).astype(int)
        crops = patch_view(window, radius=8)[rows, cols]
        yield points, crops


class VerifiedDetector:
    def __init__(
        self,
        weights: Path = WEIGHTS,
        verifier_weights: Path = VERIFIER_WEIGHTS,
        threshold: float = VERIFIED_THRESHOLD,
        *,
        rotate: bool = True,
    ):
        if not 0 < threshold <= 1:
            raise ValueError("Expected 0 < threshold <= 1")
        self.base = Detector(weights, PROPOSAL_THRESHOLD, rotate=rotate, local=True)
        self.model = build_verifier()
        load_model(self.model, str(verifier_weights))
        self.model.eval()
        self.threshold = threshold

    @torch.inference_mode()
    def verify(self, points: np.ndarray, crops: np.ndarray) -> np.ndarray:
        if not len(points):
            return points
        x = torch.from_numpy(crops)
        scores = []
        for k in range(4 if self.base.rotate else 1):
            batches = x.rot90(k, (2, 3)).split(128)
            scores.append(torch.cat([self.model(b).ravel().sigmoid() for b in batches]))
        support = torch.stack(scores).mean(dim=0).numpy()
        result = points.copy()
        result[:, 2] = (2 * points[:, 2] + support) / 3
        keep = result[result[:, 2] >= self.threshold]
        return keep[np.argsort(-keep[:, 2], kind="stable")]

    def sequence(self, images: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        for points, crops in proposals(self.base, images):
            yield self.verify(points, crops)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return next(self.sequence([image]))
