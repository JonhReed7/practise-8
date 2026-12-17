"""Measure target sparsity and test a simple intensity baseline on training data."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from .data import frames
from .metrics import match_distances
from .reference import references, split_sequences


def brightest(image: np.ndarray, count: int) -> np.ndarray:
    if count < 0:
        raise ValueError("Expected a non-negative count")
    if count == 0:
        return np.empty((0, 2), dtype=int)
    smooth = gaussian_filter(image.astype(np.float32), sigma=1.5)
    y, x = np.where(smooth == maximum_filter(smooth, size=9))
    top = np.argsort(smooth[y, x])[-count:]
    return np.column_stack((x[top], y[top]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    counts = []
    range99 = []
    hits = 0
    for sequence in split_sequences(args.data)["train"]:
        path = args.data / f"{sequence}.zip"
        truth = references(path)
        for i, image in enumerate(frames(path)):
            points = truth.get(i, np.empty((0, 2)))
            counts.append(len(points))
            range99.append(np.percentile(image, 99.5))
            if len(points):
                # Give the baseline the exact count, isolating localization errors.
                guesses = brightest(image, len(points))
                hits += len(match_distances(points, guesses, 3.0))
    print(f"Frames: {len(counts)}, empty: {counts.count(0)}, points: {sum(counts)}")
    print(f"Points/frame: {np.mean(counts):.3f}, maximum: {max(counts)}")
    print(f"Frame p99.5 range: {min(range99):.1f} to {max(range99):.1f}")
    ratio = hits / sum(counts) if sum(counts) else np.nan
    print(f"Brightest K, oracle count, 3 px: {hits}/{sum(counts)} = {ratio:.4f}")


if __name__ == "__main__":
    main()
