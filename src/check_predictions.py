"""Check internal JSON predictions against unlabeled inputs without changing them."""

import argparse
import json
from pathlib import Path

from .data import frames
from .predict import sources


def check_record(name: str, source: Path, result: Path) -> tuple[int, int]:
    data = json.loads(result.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("sequence_id") != name:
        raise ValueError(f"{result}: wrong sequence_id")
    records = data.get("frames")
    if not isinstance(records, list) or not records:
        raise ValueError(f"{result}: expected a nonempty frames list")
    count = 0
    length = 0
    for i, image in enumerate(frames(source)):
        length += 1
        if i >= len(records):
            raise ValueError(f"{name}: missing frame {i}")
        record = records[i]
        if (
            not isinstance(record, dict)
            or type(record.get("frame")) is not int
            or record["frame"] != i
            or not isinstance(record.get("points"), list)
        ):
            raise ValueError(f"{name}: invalid frame {i}")
        height, width = image.shape
        for point in record["points"]:
            if (
                not isinstance(point, dict)
                or any(
                    type(point.get(k)) not in (int, float) for k in ("x", "y", "score")
                )
                or not 0 <= point["x"] < width
                or not 0 <= point["y"] < height
                or not 0 <= point["score"] <= 1
            ):
                raise ValueError(f"{name}: invalid point at frame {i}: {point}")
        count += len(record["points"])
    if len(records) != length:
        raise ValueError(f"{name}: extra frames")
    return len(records), count


def check_predictions(source: Path, output: Path) -> None:
    paths = sources(source)
    expected = {f"{name}.json" for name in paths}
    actual = {file.name for file in output.iterdir()}
    if expected != actual:
        raise ValueError(
            f"Missing: {sorted(expected - actual)}, extra: {sorted(actual - expected)}"
        )
    for name, path in paths.items():
        length, count = check_record(name, path, output / f"{name}.json")
        print(f"{name}: {length} frames, {count} points")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    check_predictions(args.input, args.output)
