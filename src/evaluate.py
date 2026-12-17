"""Reproduce the local benchmark or select a threshold on development data."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from .data import frames
from .detectors import add_arguments, build_detector
from .metrics import Result, measure
from .reference import references, split_sequences


def report(label: str, records: list, threshold: float, radius: float) -> Result:
    row = measure(label, records, threshold, radius)
    values = (row.precision, row.recall, row.f1, row.median_error)
    precision, recall, f1, median = (np.nan if v is None else v for v in values)
    print(
        f"{label:>6} {len(records):4d} {threshold:5.2f} {radius:5.1f} "
        f"{row.tp:5d} {row.fp:5d} {row.fn:5d} "
        f"{precision:.4f} {recall:.4f} {f1:.4f} {median:.3f}"
    )
    return row


def weight_hashes(args: argparse.Namespace) -> dict[str, str]:
    if args.detector == "radial":
        return {}
    from .heatmap.detector import WEIGHTS
    from .heatmap.verifier import VERIFIER_WEIGHTS

    files = {"heatmap": args.weights or WEIGHTS}
    if args.detector == "heatmap-verified":
        files["verifier"] = args.verifier_weights or VERIFIER_WEIGHTS
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in files.items()
    }


def parse_arguments() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    add_arguments(parser)
    parser.add_argument("--split", choices=("dev", "val"), default="dev")
    parser.add_argument(
        "--sequences", nargs="+", help="Explicit subset of sequence IDs in this split"
    )
    thresholds = parser.add_mutually_exclusive_group()
    thresholds.add_argument(
        "--sweep", action="store_true", help="Sweep thresholds on dev"
    )
    thresholds.add_argument("--threshold", type=float, help="Fixed detection threshold")
    parser.add_argument("--json", type=Path, help="Save metrics and runtime as JSON")
    parser.add_argument(
        "--min-f1", type=float, help="Fail if overall F1 at 3 px is lower or undefined"
    )
    args = parser.parse_args()
    if args.sweep and args.split != "dev":
        parser.error("Use --split dev for threshold selection")
    if args.min_f1 is not None and (args.sweep or not 0 <= args.min_f1 <= 1):
        parser.error("--min-f1 requires a value in [0, 1] and a fixed threshold")
    if args.threshold is not None and not 0 < args.threshold <= 1:
        parser.error("--threshold must be in (0, 1]")
    return parser, args


def main() -> None:
    parser, args = parse_arguments()
    sequences = split_sequences(args.data)[args.split]
    label = args.split
    if args.sequences:
        subset = set(args.sequences)
        if len(subset) != len(args.sequences) or not subset.issubset(sequences):
            parser.error(f"Choose distinct IDs from {args.split}: {sequences}")
        sequences = [seq for seq in sequences if seq in subset]
        label += "*"
        print("Explicit subset:", ", ".join(sequences))
    detector = build_detector(parser, args, 0.1 if args.sweep else args.threshold)
    hashes = weight_hashes(args) if args.json else {}
    records = []
    per_sequence = []
    elapsed = 0.0
    print("   set    n   thr    px    TP    FP    FN      P      R     F1   med")
    for sequence in sequences:
        path = args.data / f"{sequence}.zip"
        truth = references(path)
        start = perf_counter()
        batch = [
            (truth.get(i, np.empty((0, 2))), points)
            for i, points in enumerate(detector.sequence(frames(path)))
        ]
        elapsed += perf_counter() - start
        if len(batch) != 30 or any(i < 0 or i >= len(batch) for i in truth):
            raise ValueError(f"{sequence}: expected 30 frames numbered 0 to 29")
        if not args.sweep:
            per_sequence.append(report(sequence, batch, detector.threshold, 3.0))
        records.extend(batch)
    if args.sweep:
        overall = [report(label, records, i / 100, 3.0) for i in range(10, 91, 5)]
        best = max(
            (row for row in overall if row.f1 is not None),
            key=lambda row: row.f1,
            default=None,
        )
        if best is not None:
            print(f"Best dev F1: {best.f1:.4f} at threshold {best.threshold:.2f}")
    else:
        overall = [
            report(label, records, detector.threshold, r) for r in (2.0, 3.0, 5.0)
        ]

    ms_per_frame = 1000 * elapsed / len(records)
    print(f"Read + detect: {ms_per_frame:.2f} ms/frame")
    if args.json:
        result = {
            "detector": args.detector,
            "weights_sha256": hashes,
            "single_pass": args.single_pass,
            "split": args.split,
            "sequences": sequences,
            "sweep": args.sweep,
            "ms_per_frame": ms_per_frame,
            "per_sequence": [asdict(row) for row in per_sequence],
            "overall": [asdict(row) for row in overall],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if args.min_f1 is not None:
        f1 = next(row.f1 for row in overall if row.radius == 3)
        if f1 is None or f1 < args.min_f1:
            raise SystemExit(f"Overall F1 at 3 px is below {args.min_f1} or undefined")


if __name__ == "__main__":
    main()
