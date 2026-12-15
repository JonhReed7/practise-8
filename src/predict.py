"""Locate filament crossings in a TIFF stack, synthetic ZIP or directory."""

import argparse
import json
from pathlib import Path

import torch

from .data import frames
from .heatmap.detector import DEFAULT_THRESHOLD, WEIGHTS, Detector


def sources(path: Path) -> dict[str, Path]:
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(
            p
            for p in path.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".tif", ".tiff", ".zip"}
            and p.stem.lower() not in {"mask", "centerline"}
        )
        files.extend(sorted(path.glob("*/stack.tif")))
    else:
        raise FileNotFoundError(path)
    if not files:
        raise ValueError(f"No TIFF stacks or ZIPs in {path}")
    result = {}
    for file in files:
        name = file.resolve().parent.name if file.stem == "stack" else file.stem
        if name in result:
            raise ValueError(f"Duplicate sequence {name}: {file} and {result[name]}")
        result[name] = file
    return result


def predict(detector: Detector, source: Path, name: str, output: Path) -> None:
    records = []
    for i, detections in enumerate(detector.sequence(frames(source))):
        points = [
            {"x": round(x, 4), "y": round(y, 4), "score": round(score, 6)}
            for x, y, score in detections
        ]
        records.append({"frame": i, "points": points})
    result = {"sequence_id": name, "frames": records}
    output.mkdir(exist_ok=True, parents=True)
    path = output / f"{name}.json"
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    count = sum(len(record["points"]) for record in records)
    print(f"{path}: {len(records)} frames, {count} points")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--single-pass", action="store_true", help="Disable rotation averaging"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    detector = Detector(args.weights, args.threshold, rotate=not args.single_pass)
    for name, path in sources(args.input).items():
        predict(detector, path, name, args.output)


if __name__ == "__main__":
    main()
