"""Shared configuration for prediction and evaluation."""

import argparse
from collections.abc import Iterable, Iterator
from itertools import tee
from pathlib import Path

import numpy as np

from . import radial
from .points import PointDetector


class HybridDetector:
    """Boost weak network peaks with evidence of a second axis in the raw image."""

    BONUS = 0.25
    MIN_SCORE = 0.1

    def __init__(self, base: PointDetector, threshold: float):
        if not self.MIN_SCORE <= threshold <= 1:
            raise ValueError("Hybrid threshold must be between 0.1 and 1")
        self.base = base
        self.threshold = threshold

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return next(self.sequence([image]))

    def sequence(self, images: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        # The temporal detector looks ahead one frame. tee buffers just that gap.
        raw, stream = tee(images)
        for frame, points in zip(raw, self.base.sequence(stream), strict=True):
            if not len(points):
                yield points
                continue
            smooth, noise = radial.prepare(frame)
            scores = radial.support(smooth, points[:, :2], noise)
            result = points.copy()
            result[:, 2] = np.minimum(1, points[:, 2] + self.BONUS * scores)
            keep = result[result[:, 2] >= self.threshold]
            yield keep[np.argsort(-keep[:, 2], kind="stable")]


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--detector",
        choices=("heatmap", "heatmap-local", "heatmap-verified", "radial", "hybrid"),
        default="heatmap",
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--verifier-weights", type=Path, help="Override the patch classifier"
    )
    parser.add_argument(
        "--single-pass", action="store_true", help="Disable rotation averaging"
    )


def build_detector(
    parser: argparse.ArgumentParser, args: argparse.Namespace, threshold: float | None
) -> PointDetector:
    if args.verifier_weights and args.detector != "heatmap-verified":
        parser.error("--verifier-weights requires --detector heatmap-verified")
    if args.detector == "radial":
        if args.weights or args.single_pass:
            parser.error("--weights and --single-pass require heatmap or hybrid")
        return radial.RadialDetector(
            radial.DEFAULT_THRESHOLD if threshold is None else threshold
        )

    import torch

    from .heatmap.detector import DEFAULT_THRESHOLD, WEIGHTS, Detector

    torch.set_num_threads(4)
    if args.detector == "heatmap-verified":
        from .heatmap.verifier import (
            VERIFIED_THRESHOLD,
            VERIFIER_WEIGHTS,
            VerifiedDetector,
        )

        return VerifiedDetector(
            args.weights or WEIGHTS,
            args.verifier_weights or VERIFIER_WEIGHTS,
            VERIFIED_THRESHOLD if threshold is None else threshold,
            rotate=not args.single_pass,
        )
    if threshold is None:
        threshold = DEFAULT_THRESHOLD
    if args.detector in ("heatmap", "heatmap-local"):
        return Detector(
            args.weights or WEIGHTS,
            threshold,
            rotate=not args.single_pass,
            local=args.detector == "heatmap-local",
        )
    floor = max(HybridDetector.MIN_SCORE, threshold - HybridDetector.BONUS)
    base = Detector(args.weights or WEIGHTS, floor, rotate=not args.single_pass)
    return HybridDetector(base, threshold)
