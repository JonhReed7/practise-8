"""Train the first detector on the synthetic sequence archives."""

import argparse
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_model
from torch import nn

from .data import frames
from .model import MARGIN, STRIDE, build_model, preprocess
from .reference import references, split_sequences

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


def training_patches(root: Path) -> torch.Tensor:
    rng = np.random.default_rng(SEED)
    patches = []
    for sequence in split_sequences(root)["train"]:
        path = root / f"{sequence}.zip"
        truth = references(path)
        for i, raw in enumerate(frames(path)):
            image = preprocess(raw)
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
            padded = np.pad(
                np.stack((image, target)),
                ((0, 0), (PATCH // 2, PATCH // 2), (PATCH // 2, PATCH // 2)),
            )
            for y, x in np.clip(samples, 0, np.array(image.shape) - 1):
                patches.append(padded[:, y : y + PATCH, x : x + PATCH].copy())
    return torch.from_numpy(np.stack(patches))


def augment(batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Rotate and reflect image and targets together, then vary camera contrast.
    batch = batch.rot90(int(torch.randint(4, ())), (2, 3))
    if torch.rand(()) < 0.5:
        batch = batch.flip(3)
    x, y = batch.split(1, dim=1)
    gain = 0.75 + 0.5 * torch.rand(len(x), 1, 1, 1)
    return x * gain, y


def train(root: Path, output: Path, epochs: int) -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model = build_model().to(memory_format=torch.channels_last)
    patches = training_patches(root)
    print(f"Training on {len(patches)} patches", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00015
    )
    loss_fn = nn.BCEWithLogitsLoss()
    core = slice(MARGIN, -MARGIN)
    for epoch in range(epochs):
        total = 0.0
        for indices in torch.randperm(len(patches)).split(128):
            x, y = augment(patches[indices])
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.contiguous(memory_format=torch.channels_last))
            loss = loss_fn(logits[:, :, core, core], y[:, :, core, core])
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
    parser.add_argument("--output", type=Path, default=Path("runs/artur.safetensors"))
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args.data, args.output, args.epochs)


if __name__ == "__main__":
    main()
