"""Reproduce the local benchmark or select a threshold on development data."""

import argparse
from pathlib import Path

import numpy as np

from .data import frames
from .detectors import add_arguments, build_detector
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
    add_arguments(parser)
    parser.add_argument("--split", choices=("dev", "val"), default="dev")
    parser.add_argument(
        "--sequences", nargs="+", help="Explicit subset of sequence IDs in this split"
    )
    parser.add_argument("--sweep", action="store_true", help="Sweep thresholds on dev")
    args = parser.parse_args()
    if args.sweep and args.split != "dev":
        parser.error("Use --split dev for threshold selection")
    sequences = split_sequences(args.data)[args.split]
    label = args.split
    if args.sequences:
        subset = set(args.sequences)
        if len(subset) != len(args.sequences) or not subset.issubset(sequences):
            parser.error(f"Choose distinct IDs from {args.split}: {sequences}")
        sequences = [seq for seq in sequences if seq in subset]
        label += "*"
        print("Explicit subset:", ", ".join(sequences))
    detector = build_detector(parser, args, 0.1 if args.sweep else None)
    records = []
    print("   set    n   thr    px    TP    FP    FN      P      R     F1   med")
    for sequence in sequences:
        path = args.data / f"{sequence}.zip"
        truth = references(path)
        batch = [
            (truth.get(i, np.empty((0, 2))), points)
            for i, points in enumerate(detector.sequence(frames(path)))
        ]
        if len(batch) != 30 or any(i < 0 or i >= len(batch) for i in truth):
            raise ValueError(f"{sequence}: expected 30 frames numbered 0 to 29")
        if not args.sweep:
            report(sequence, batch, detector.threshold, 3.0)
        records.extend(batch)
    if args.sweep:
        for i in range(10, 91, 5):
            report(label, records, i / 100, 3.0)
    else:
        for radius in (2.0, 3.0, 5.0):
            report(label, records, detector.threshold, radius)


if __name__ == "__main__":
    main()
