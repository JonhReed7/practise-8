"""Diagnostic images with known intersections. Separate from the Zenodo sets."""

import argparse
from time import perf_counter

import numpy as np
import torch

from .detectors import HybridDetector
from .evaluate import report
from .heatmap.detector import DEFAULT_THRESHOLD, Detector
from .radial import RadialDetector, candidates


def cases(seed: int, count: int):
    """Independent images, balanced across angles and negative controls."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((96, 128))
    for label in ("30", "45", "60", "90", "parallel", "gap", "spot", "single"):
        for _ in range(count):
            cx, cy = rng.uniform([32, 24], [96, 72])
            angle = rng.uniform(0, np.pi)
            along = (x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)
            across = (y - cy) * np.cos(angle) - (x - cx) * np.sin(angle)
            width = rng.uniform(1, 2.2)
            signal = rng.uniform(80, 260)
            noise = rng.uniform(5, 25)

            def stripe(d):
                return np.exp(-0.5 * (d / width) ** 2)

            image = 150 + 0.3 * x + signal * stripe(across)
            truth = np.empty((0, 2))
            if label.isdigit():
                phi = np.deg2rad(int(label))
                extra = stripe(along * np.sin(phi) + across * np.cos(phi))
                truth = np.array([[cx, cy]])
            elif label == "parallel":
                extra = stripe(across - rng.uniform(4, 10))
            elif label == "gap":
                extra = stripe(np.hypot(along, np.maximum(2 - across, 0)))
            elif label == "spot":
                extra = stripe(np.hypot(along, across))
            else:
                extra = 0
            image += signal * rng.uniform(0.5, 1.25) * extra
            image += rng.normal(0, noise, x.shape)
            yield label, np.maximum(image, 0).astype(np.uint16), truth


def peaks(image):
    """Ablation without the opposite-ray test."""
    _, xy, _ = candidates(image)
    return np.column_stack((xy, np.ones(len(xy))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = list(cases(2026 if args.sweep else 2027, 40))
    print("   set    n   thr    px    TP    FP    FN      P      R     F1   med")
    radial = RadialDetector(0.05) if args.sweep else RadialDetector()
    methods = {"peaks": (peaks, 1.0), "radial": (radial, radial.threshold)}
    if not args.sweep:
        for rotate, suffix in [(False, "-1"), (True, "")]:
            net = Detector(rotate=rotate)
            hybrid = HybridDetector(
                Detector(threshold=HybridDetector.MIN_SCORE, rotate=rotate),
                DEFAULT_THRESHOLD,
            )
            methods["heatmap" + suffix] = (net, net.threshold)
            methods["hybrid" + suffix] = (hybrid, hybrid.threshold)
    for name, (detect, threshold) in methods.items():
        detect(data[0][1])
        start = perf_counter()
        records = [(truth, detect(frame)) for _, frame, truth in data]
        print(f"{name}: {1000 * (perf_counter() - start) / len(data):.2f} ms/image")
        if args.sweep and name == "radial":
            for k in range(1, 11):
                report(name, records, k / 20, 3)
        else:
            report(name, records, threshold, 3)
            for label in dict.fromkeys(row[0] for row in data):
                group = [
                    r for (category, _, _), r in zip(data, records) if category == label
                ]
                report(label, group, threshold, 3)


if __name__ == "__main__":
    main()
