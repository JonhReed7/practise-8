"""Plot prediction files over selected images, without changing detections."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data import frames
from .predict import sources
from .reference import references


def plot(image, points, truth):
    """Display intensities between P1 and P99.9, with pixel-centered markers."""
    low, high = np.percentile(image, (1, 99.9))
    gray = (image.astype(float) - low) * 255 / max(high - low, 1e-6)
    canvas = Image.fromarray(gray.clip(0, 255).astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for x, y in truth:
        x, y = round(x), round(y)
        draw.line((x - 5, y, x + 5, y), fill="#ffb400", width=2)
        draw.line((x, y - 5, x, y + 5), fill="#ffb400", width=2)
    for point in points:
        x, y = round(point["x"]), round(point["y"])
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline="#00eee8", width=2)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frame", required=True, type=int)
    parser.add_argument("--truth", action="store_true", help="Overlay tracks from ZIP")
    args = parser.parse_args()
    if not args.source.is_file() or args.output.suffix.lower() != ".png":
        parser.error("Choose one input file and a PNG output")
    if args.truth and args.source.suffix.lower() != ".zip":
        parser.error("--truth requires a labelled synthetic ZIP")
    result = json.loads(args.predictions.read_text(encoding="utf-8"))
    if result["sequence_id"] not in sources(args.source):
        parser.error("Prediction file belongs to a different sequence")
    index = args.frame
    if not 0 <= index < len(result["frames"]):
        parser.error("Frame outside prediction range")
    record = result["frames"][index]
    if record["frame"] != index:
        parser.error("Prediction frame order does not match the input")
    image = next(islice(frames(args.source), index, None), None)
    if image is None:
        parser.error("Frame outside image stack")
    truth = references(args.source).get(index, []) if args.truth else []
    args.output.parent.mkdir(exist_ok=True, parents=True)
    plot(image, record["points"], truth).save(args.output)


if __name__ == "__main__":
    main()
