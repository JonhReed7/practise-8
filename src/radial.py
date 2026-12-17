"""Crossings from intensity peaks supported by two pairs of opposite rays."""

from collections.abc import Iterable, Iterator

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

from .points import suppress

DEFAULT_THRESHOLD = 0.35
# Sample both halves of each of 24 axes at four distances in original pixels.
_AXES = 24
_ANGLES = np.arange(2 * _AXES) * (np.pi / _AXES)
_OFFSETS = np.stack((np.sin(_ANGLES), np.cos(_ANGLES)))[:, :, None] * [7, 9, 11, 13]


def prepare(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Smooth the raw image and estimate the noise scale in camera units."""
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("Expected a non-empty, finite grayscale image")
    smooth = gaussian_filter(image.astype(np.float32), 1.1)
    # Estimate sensor noise independently of camera offset and gain.
    residual = image[::2, ::2] - smooth[::2, ::2]
    noise = float(np.median(np.abs(residual))) / 0.6745
    return smooth, noise


def candidates(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Suppress background and refine local maxima by a 1D parabola per axis."""
    smooth, noise = prepare(image)
    low, background, bright = np.percentile(smooth[::2, ::2], (16, 50, 99.5))
    floor = background + max(
        3 * (background - low), 1.5 * noise, 0.2 * (bright - background)
    )
    mask = (smooth > floor) & (smooth == maximum_filter(smooth, 5))
    y, x = np.nonzero(mask)
    center = smooth[y, x]

    def offset(a, b):
        curvature = 2 * center - a - b
        return np.divide(
            0.5 * (b - a), curvature, out=np.zeros_like(center), where=curvature > 0
        )

    dx = offset(
        smooth[y, np.maximum(x - 1, 0)], smooth[y, np.minimum(x + 1, image.shape[1] - 1)]
    )
    dy = offset(
        smooth[np.maximum(y - 1, 0), x], smooth[np.minimum(y + 1, image.shape[0] - 1), x]
    )
    dx[(x == 0) | (x == image.shape[1] - 1)] = 0
    dy[(y == 0) | (y == image.shape[0] - 1)] = 0
    return smooth, np.column_stack((x + dx, y + dy)), noise


def support(smooth: np.ndarray, xy: np.ndarray, noise: float) -> np.ndarray:
    """Combine through-line evidence with contrast and side-branch checks."""
    if not len(xy):
        return np.empty(0)
    background, bright = np.percentile(smooth[::2, ::2], (50, 99.5))
    scale = max(bright - background, noise, 1e-6)
    # Bound peak memory on highly textured frames.
    scores = np.empty(len(xy))
    for start in range(0, len(xy), 512):
        chunk = slice(start, start + 512)
        scores[chunk] = _score(smooth, xy[chunk], noise, background, scale)
    return scores


def _score(smooth, xy, noise, background, intensity_scale):
    coords = xy[:, ::-1].T
    # Shrink all rays equally near edges. Truncating individual rays can
    # split a single line into two apparent directions.
    border = np.minimum(
        coords, np.array(smooth.shape)[:, None] - 1 - coords
    ).min(axis=0)
    scale = np.clip(border / 13, 0, 1)
    rays = map_coordinates(
        smooth,
        coords[:, :, None, None] + scale[None, :, None, None] * _OFFSETS[:, None],
        order=1,
        mode="nearest",
    ).mean(axis=2)
    center = map_coordinates(smooth, coords, order=1, mode="nearest")
    # Give a direction its full weight only if both rays are bright.
    profile = np.minimum(rays[:, :_AXES], rays[:, _AXES:])
    # Require valleys between peaks. A single broad ridge should count once.
    left = np.minimum.reduce([np.roll(profile, k, axis=1) for k in range(1, 6)])
    right = np.minimum.reduce([np.roll(profile, -k, axis=1) for k in range(1, 6)])
    prominence = profile - np.maximum(left, right)
    strongest = np.argmax(prominence, axis=1)
    delta = np.abs(np.arange(_AXES) - strongest[:, None])
    separated = np.minimum(delta, _AXES - delta) >= 4
    second = np.max(np.where(separated, prominence, 0), axis=1)
    contrast = center - np.min(rays, axis=1)
    valid = (border >= 4) & (contrast > max(noise, 1e-6))
    scores = np.divide(
        2 * second - noise, contrast, out=np.zeros_like(second), where=valid
    )
    # Some real branches terminate or bend inside the annulus. Allow weaker
    # directional support when the center outshines the strongest ray.
    peak = np.maximum(0, (center - background) / intensity_scale)
    strongest_ray = rays.max(axis=1)
    # A bright speck on a single filament can also produce a large excess.
    # Require at least one branch away from the dominant line.
    delta = np.abs(np.arange(_AXES) - np.argmax(rays, axis=1)[:, None] % _AXES)
    away = np.minimum(delta, _AXES - delta) >= 5
    lateral = np.where(away, np.maximum(rays[:, :_AXES], rays[:, _AXES:]), -np.inf)
    excess = np.maximum(0, (center - strongest_ray) / intensity_scale)
    evidence = peak * np.sqrt(excess * (0.05 + np.clip(scores, 0, 1)))
    valid &= lateral.max(axis=1) > background + max(noise, 0.15 * intensity_scale)
    return np.where(valid, np.minimum(evidence, 1), 0)


class RadialDetector:
    def __init__(self, threshold: float = DEFAULT_THRESHOLD):
        if not 0 < threshold <= 1:
            raise ValueError("Expected 0 < threshold <= 1")
        self.threshold = threshold

    def __call__(self, image: np.ndarray) -> np.ndarray:
        smooth, centers, noise = candidates(image)
        scores = support(smooth, centers, noise)
        keep = np.flatnonzero(scores >= self.threshold)
        return suppress(np.column_stack((centers[keep], scores[keep])))

    def sequence(self, images: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        return map(self, images)
