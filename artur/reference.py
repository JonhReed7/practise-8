"""Synthetic data only. Convert annotated polylines to intersection points."""

import csv
import random
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import shapely

from .data import read_member


def split_sequences(root: Path) -> dict[str, list[str]]:
    """Assign six train, one development and one validation record per cell."""
    cells = defaultdict(list)
    with (root / "index.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            cells[int(row["cell_density"]), int(row["cell_snr"])].append(row["id"])
    rng = random.Random(2026)
    splits = {"train": [], "dev": [], "val": []}
    for cell, records in sorted(cells.items()):
        if len(records) != 8:
            raise ValueError(f"Expected 8 sequences in {cell}")
        records.sort()
        rng.shuffle(records)
        splits["train"].extend(records[:6])
        splits["dev"].append(records[6])
        splits["val"].append(records[7])
    ids = [sequence for group in splits.values() for sequence in group]
    if len(set(ids)) != 72 or len(ids) != 72:
        raise ValueError("Expected 72 distinct sequences in the published index")
    return splits


def intersections(tracks: np.ndarray) -> np.ndarray:
    """Return unique (x, y) points for one frame; columns: track, index, x, y."""
    if not len(tracks):
        return np.empty((0, 2))
    ordered = tracks[np.lexsort((tracks[:, 1], tracks[:, 0]))]
    _, groups, sizes = np.unique(ordered[:, 0], return_inverse=True, return_counts=True)
    if np.any(sizes < 2):
        raise ValueError("A polyline needs at least two vertices")
    lines = shapely.linestrings(ordered[:, 2:4], indices=groups)
    i, j = shapely.STRtree(lines).query(lines)
    # Each pair of distinct tracks once, even if a line crosses itself.
    keep = i < j
    hits = shapely.intersection(lines[i[keep]], lines[j[keep]])
    # Keep isolated points, including several crossings of the same two lines.
    # A collinear overlap has no unique location.
    parts = shapely.get_parts(hits)
    points = shapely.get_coordinates(parts[shapely.get_type_id(parts) == 0])
    return np.unique(points.round(6), axis=0)


def references(path: Path) -> dict[int, np.ndarray]:
    """Map annotated frame numbers to (N, 2) arrays; absent frames are empty."""
    with ZipFile(path) as archive:
        table = BytesIO(read_member(archive, "tracks.csv"))
    # tracks.csv uses y,x. Convert to x,y once at the boundary.
    rows = np.loadtxt(
        table, delimiter=",", skiprows=1, usecols=(1, 0, 2, 4, 3), ndmin=2
    )
    return {
        int(frame): intersections(rows[rows[:, 0] == frame, 1:])
        for frame in np.unique(rows[:, 0])
    }
