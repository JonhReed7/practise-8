"""Train the heatmap detector on synthetic sequence archives."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model, save_model
from scipy.ndimage import maximum_filter
from scipy.spatial.distance import cdist
from torch import nn

from ..data import frames
from ..reference import references, split_sequences
from .detector import PROPOSAL_THRESHOLD, Detector
from .model import MARGIN, STRIDE, build_model, inputs, response
from .verifier import build_verifier, proposals

SEED = 2026
PATCH = 24


def heatmap(shape: tuple[int, int], points: np.ndarray) -> np.ndarray:
    """Render fractional point centers as Gaussian peaks (sigma = 1.8 px)."""
    target = np.zeros(shape, dtype=np.float32)
    for x, y in points / STRIDE:
        rows = slice(max(0, round(y) - 4), round(y) + 5)
        cols = slice(max(0, round(x) - 4), round(x) + 5)
        yy, xx = np.ogrid[
            rows.start : min(rows.stop, shape[0]), cols.start : min(cols.stop, shape[1])
        ]
        peak = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 0.9**2))
        target[rows, cols] = np.maximum(target[rows, cols], peak)
    return target


def hard_examples(scores: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Find strong but unlabelled peaks in a training image."""
    mask = (scores == maximum_filter(scores, size=5)) & (scores >= 0.1)
    y, x = np.where(mask & (target < 0.05))
    top = np.argsort(-scores[y, x])[:5]
    return np.column_stack((y[top], x[top]))


def training_patches(
    root: Path, miner: nn.Module | None, channels: int
) -> torch.Tensor:
    rng = np.random.default_rng(SEED)
    patches = []
    for sequence in split_sequences(root)["train"]:
        path = root / f"{sequence}.zip"
        truth = references(path)
        for i, window in enumerate(inputs(frames(path), channels)):
            image = window[channels // 2]
            points = truth.get(i, np.empty((0, 2)))
            target = heatmap(image.shape, points)
            # Mix true crossings with bright structures and ordinary background.
            # Every crop keeps all its annotations, regardless of how it was sampled.
            centers = np.rint(points[:, ::-1] / STRIDE).astype(int)
            centers += rng.integers(-3, 4, size=centers.shape)
            bright = np.argwhere(image >= np.percentile(image, 99))
            samples = np.vstack(
                (
                    centers,
                    rng.choice(bright, size=4),
                    rng.integers(image.shape, size=(1, 2)),
                )
            )
            if miner is not None:
                mined = hard_examples(response(miner, image[None]), target)
                samples = np.vstack((samples, mined))
            padded = np.pad(
                np.concatenate((window, target[None])),
                ((0, 0), (PATCH // 2, PATCH // 2), (PATCH // 2, PATCH // 2)),
            )
            for y, x in np.clip(samples, 0, np.array(image.shape) - 1):
                patches.append(padded[:, y : y + PATCH, x : x + PATCH].copy())
    return torch.from_numpy(np.stack(patches))


def verifier_patches(root: Path, weights: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """Label each training proposal by proximity to any crossing in its own frame."""
    detector = Detector(weights, threshold=PROPOSAL_THRESHOLD, local=True)
    patches, labels = [], []
    for sequence in split_sequences(root)["train"]:
        path = root / f"{sequence}.zip"
        truth = references(path)
        for i, (points, crops) in enumerate(proposals(detector, frames(path))):
            targets = truth.get(i, np.empty((0, 2)))
            distances = cdist(points[:, :2], targets)
            labels.append(np.any(distances <= 3, axis=1))
            patches.append(crops)
    if not any(len(batch) for batch in patches):
        raise ValueError("No training proposals found")
    images = torch.from_numpy(np.concatenate(patches))
    targets = torch.from_numpy(np.concatenate(labels)).float()
    return images, targets


def augment(
    batch: torch.Tensor, labels: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    # Rotate and reflect image and targets together, then vary camera contrast.
    batch = batch.rot90(int(torch.randint(4, ())), (2, 3))
    if torch.rand(()) < 0.5:
        batch = batch.flip(3)
    if labels is None:
        x, y = batch[:, :-1], batch[:, -1:]
    else:
        x, y = batch, labels
    if x.shape[1] > 1:
        if torch.rand(()) < 0.5:
            x = x.flip(1)
        # Also teach the network to work on individual TIFF images.
        center = x.shape[1] // 2
        x = torch.where(
            torch.rand((len(x), 1, 1, 1)) < 0.15, x[:, center : center + 1], x
        )
    gain = 0.75 + 0.5 * torch.rand(len(x), 1, 1, 1)
    return x * gain, y


def add_context(model: nn.Sequential) -> None:
    """Start with exactly the original detector, then learn the neighbor filters."""
    layer = nn.Conv2d(3, 16, 3, padding=1, bias=False)
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, 1:2].copy_(model[0].weight)
    model[0] = layer
    model.to(memory_format=torch.channels_last)


def train(
    root: Path,
    output: Path,
    epochs: int,
    refine: Path | None,
    temporal: bool,
    verifier: Path | None = None,
) -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    labels = None
    if verifier:
        patches, labels = verifier_patches(root, verifier)
        model = build_verifier()
        print(f"Positive proposals: {int(labels.sum())}", flush=True)
    else:
        model = build_model().to(memory_format=torch.channels_last)
        if refine:
            load_model(model, str(refine))
        patches = training_patches(
            root, model.eval() if refine else None, 3 if temporal else 1
        )
        if temporal:
            add_context(model)
    model.train()
    print(f"Training on {len(patches)} patches", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015 if refine else 0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00015
    )
    loss_fn = nn.BCEWithLogitsLoss()
    core = slice(MARGIN, -MARGIN)
    for epoch in range(epochs):
        total = 0.0
        for indices in torch.randperm(len(patches)).split(128):
            x, y = augment(
                patches[indices], labels[indices] if labels is not None else None
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.contiguous(memory_format=torch.channels_last))
            if labels is None:
                loss = loss_fn(logits[:, :, core, core], y[:, :, core, core])
            else:
                loss = loss_fn(logits.ravel(), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        schedule.step()
        print(f"Epoch {epoch + 1}/{epochs}: BCE {total / len(patches):.5f}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--refine", type=Path, help="Mine hard negatives with these initial weights"
    )
    stage.add_argument(
        "--verifier",
        type=Path,
        help="Train a verifier from proposals of these heatmap weights",
    )
    parser.add_argument(
        "--temporal", action="store_true", help="Include adjacent frames in refinement"
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.temporal and not args.refine:
        parser.error("--temporal requires single-frame weights via --refine")
    default = "verifier.safetensors" if args.verifier else "base.safetensors"
    output = args.output or Path("runs") / default
    source = args.refine or args.verifier
    if source and output.resolve() == source.resolve():
        parser.error("Choose an --output distinct from the input weights")
    train(args.data, output, args.epochs, args.refine, args.temporal, args.verifier)


if __name__ == "__main__":
    main()
