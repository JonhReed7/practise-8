"""A fully convolutional detector on a half-resolution pixel grid."""

from collections.abc import Iterable, Iterator

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch import nn

STRIDE = 2
MARGIN = 7  # receptive field radius, in output cells


def preprocess(image: np.ndarray) -> np.ndarray:
    """Reduce sensor noise, then normalize contrast independently for each frame."""
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("Expected a non-empty, finite grayscale image")
    smooth = gaussian_filter(image.astype(np.float32), sigma=1.0)[::STRIDE, ::STRIDE]
    low, background, bright = np.percentile(smooth, (16, 50, 99.5))
    scale = max(bright - background, 4 * (background - low), 1e-6)
    return np.clip((smooth - background) / scale, -0.5, 3.0)


def inputs(images: Iterable[np.ndarray], channels: int) -> Iterator[np.ndarray]:
    """Slide over a single record, repeating its first/last frame at the edges."""
    def normalized():
        shape = None
        for frame in images:
            if shape is not None and frame.shape != shape:
                raise ValueError("Frames in one stack must have the same size")
            shape = frame.shape
            yield preprocess(frame)

    stream = normalized()
    if channels == 1:
        for image in stream:
            yield image[None]
        return
    if channels != 3:
        raise ValueError(f"Expected 1 or 3 input channels, got {channels}")
    current = next(stream, None)
    if current is None:
        return
    previous = current
    for following in stream:
        yield np.stack((previous, current, following))
        previous, current = current, following
    yield np.stack((previous, current, current))


def build_model(channels: int = 1) -> nn.Sequential:
    layers = []
    for i in range(MARGIN):
        layers.extend(
            [
                nn.Conv2d(channels if i == 0 else 16, 16, 3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.SiLU(),
            ]
        )
    head = nn.Conv2d(16, 1, 1)
    nn.init.constant_(head.bias, -4.0)
    return nn.Sequential(*layers, head)


@torch.inference_mode()
def response(model: nn.Module, image: np.ndarray) -> np.ndarray:
    """Score a normalized frame with the same border context as training crops."""
    border = (MARGIN, MARGIN)
    x = torch.from_numpy(np.pad(image, ((0, 0), border, border)))[None]
    return model(x)[0, 0, MARGIN:-MARGIN, MARGIN:-MARGIN].sigmoid().numpy()
