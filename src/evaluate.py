"""Reproduce the local benchmark or select a threshold on development data."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .data import frames
from .heatmap.detector import DEFAULT_THRESHOLD, WEIGHTS, Detector
from .metrics import match_distances
from .reference import references, split_sequences


def report(label: str, records: list, threshold: float, radius: float) -> None:
    errors = []
    actual = predicted = 0
    for truth, candidates in records:
        selected = candidates[candidates[:, 2] >= threshold, :2]
        actual += len(truth)
        predicted += len(selected)
        errors.extend(match_distances(truth, selected, radius))
    tp = len(errors)
    precision = tp / predicted if predicted else np.nan
    recall = tp / actual if actual else np.nan
    f1 = 2 * tp / (actual + predicted) if actual + predicted else np.nan
    median = np.median(errors) if errors else float("nan")
    print(
        f"{label:>6} {len(records):4d} {threshold:5.2f} {radius:5.1f} "
        f"{tp:5d} {predicted - tp:5d} {actual - tp:5d} "
        f"{precision:.4f} {recall:.4f} {f1:.4f} {median:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--split", choices=("dev", "val"), default="dev")
    parser.add_argument("--sweep", action="store_true", help="Sweep thresholds on dev")
    parser.add_argument(
        "--single-pass", action="store_true", help="Disable rotation averaging"
    )
    args = parser.parse_args()
    if args.sweep and args.split != "dev":
        parser.error("Use --split dev for threshold selection")
    torch.set_num_threads(4)
    detector = Detector(
        args.weights,
        0.1 if args.sweep else DEFAULT_THRESHOLD,
        rotate=not args.single_pass,
    )
    records = []
    print("   set    n   thr    px    TP    FP    FN      P      R     F1   med")
    for sequence in split_sequences(args.data)[args.split]:
        path = args.data / f"{sequence}.zip"
        truth = references(path)
        batch = [
            (truth.get(i, np.empty((0, 2))), points)
            for i, points in enumerate(detector.sequence(frames(path)))
        ]
        if not args.sweep:
            report(sequence, batch, DEFAULT_THRESHOLD, 3.0)
        records.extend(batch)
    if args.sweep:
        for i in range(10, 91, 5):
            report(args.split, records, i / 100, 3.0)
    else:
        for radius in (2.0, 3.0, 5.0):
            report(args.split, records, DEFAULT_THRESHOLD, radius)


if __name__ == "__main__":
    main()
