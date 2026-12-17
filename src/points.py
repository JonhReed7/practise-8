"""Common point representation and non-maximum suppression."""

from collections.abc import Iterable, Iterator
from typing import Protocol

import numpy as np


class PointDetector(Protocol):
    threshold: float

    def sequence(self, images: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        """One float array of (x, y, score) per input frame, including empty frames."""
        ...


def suppress(points: np.ndarray, radius: float = 3.0) -> np.ndarray:
    """Greedy, stable score order. Check only neighbors in adjacent grid cells."""
    cells = {}
    keep = []
    for i in np.argsort(-points[:, 2], kind="stable"):
        x, y = points[i, :2]
        col, row = int(x // radius), int(y // radius)
        if any(
            (x - a) ** 2 + (y - b) ** 2 <= radius**2
            for u in range(col - 1, col + 2)
            for v in range(row - 1, row + 2)
            for a, b in cells.get((u, v), ())
        ):
            continue
        cells.setdefault((col, row), []).append((x, y))
        keep.append(i)
    return points[keep]
