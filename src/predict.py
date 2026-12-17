"""Locate filament crossings in a TIFF stack, synthetic ZIP or directory."""

import argparse
import csv
import json
from pathlib import Path

from .data import frames
from .detectors import add_arguments, build_detector
from .points import PointDetector


def is_source(file: Path) -> bool:
    return file.is_file() and (
        file.suffix.lower() == ".zip"
        or (
            file.suffix.lower() in {".tif", ".tiff"}
            and file.stem.lower() not in {"mask", "centerline"}
        )
    )


def sources(path: Path) -> dict[str, Path]:
    if path.is_file():
        files = [path] if is_source(path) else []
    elif path.is_dir():
        files = sorted(p for p in path.iterdir() if is_source(p))
        files.extend(sorted(p for p in path.glob("*/stack.tif") if p.is_file()))
    else:
        raise FileNotFoundError(path)
    if not files:
        raise ValueError(f"No TIFF stacks or ZIPs in {path}")
    result = {}
    seen = {}
    for file in files:
        is_stack = file.name.lower() in {"stack.tif", "stack.tiff"}
        name = file.resolve().parent.name if is_stack else file.stem
        key = name.casefold()
        if key in seen:
            raise ValueError(f"Duplicate sequence {name}: {file} and {seen[key]}")
        seen[key] = file
        result[name] = file
    return result


def predict(
    detector: PointDetector, source: Path, name: str, output: Path, *, csv_export=False
) -> None:
    records = []
    for i, detections in enumerate(detector.sequence(frames(source))):
        points = [
            {
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "score": round(float(score), 6),
            }
            for x, y, score in detections
        ]
        records.append({"frame": i, "points": points})
    result = {"sequence_id": name, "frames": records}
    output.mkdir(exist_ok=True, parents=True)
    path = output / f"{name}.json"
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    if csv_export:
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, ["sequence_id", "frame", "x", "y", "score"])
            writer.writeheader()
            for record in records:
                # Preserve frames without a detection using blank coordinate cells.
                for point in record["points"] or [{}]:
                    writer.writerow(
                        {"sequence_id": name, "frame": record["frame"], **point}
                    )
    count = sum(len(record["points"]) for record in records)
    print(f"{path}: {len(records)} frames, {count} points")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    add_arguments(parser)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--csv", action="store_true", help="Also write a CSV per record")
    args = parser.parse_args()
    paths = sources(args.input)
    detector = build_detector(parser, args, args.threshold)
    for name, path in paths.items():
        predict(detector, path, name, args.output, csv_export=args.csv)


if __name__ == "__main__":
    main()
