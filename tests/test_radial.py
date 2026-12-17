import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.detectors import HybridDetector
from src.illustrate import plot
from src.points import suppress
from src.predict import main, predict, sources
from src.radial import RadialDetector, candidates


def scene(angle=90):
    y, x = np.indices((73, 99))
    x, y = x - 60.25, y - 28.5
    noise = np.random.default_rng(42).normal(0, 10, x.shape)
    line = 200 * np.exp(-x**2 / 6)
    if angle == "parallel":
        extra = 200 * np.exp(-((x - 6) ** 2) / 6)
    elif angle == "spot":
        extra = 300 * np.exp(-(x**2 + y**2) / 6)
    else:
        theta = np.deg2rad(angle)
        d = x * np.cos(theta) + y * np.sin(theta)
        extra = 170 * np.exp(-d**2 / 6)
    return (140 + noise + line + extra).astype(np.uint16)


@pytest.mark.parametrize("angle", [45, 70, 90, 130])
def test_radial_crossing(angle):
    image = scene(angle)
    hits = RadialDetector()(image)
    assert hits.shape == (1, 3)
    np.testing.assert_allclose(hits[0, :2], [60.25, 28.5], atol=0.6)
    assert 0.35 <= hits[0, 2] <= 1
    np.testing.assert_allclose(RadialDetector()(image * 3 + 50), hits, atol=1e-4)


@pytest.mark.parametrize("kind", [0, "parallel", "spot"])
def test_negative_controls(kind):
    assert RadialDetector()(scene(kind)).shape == (0, 3)


def test_empty_and_invalid_frames():
    assert RadialDetector()(np.zeros((1, 2))).shape == (0, 3)
    for image in (np.empty((0, 5)), np.array([[np.inf]]), np.zeros((3, 5, 3))):
        with pytest.raises(ValueError):
            RadialDetector()(image)
    for invalid in (0, 1.1, np.nan):
        with pytest.raises(ValueError):
            RadialDetector(invalid)


def test_edge_peak_stays_in_frame():
    image = np.zeros((36, 36))
    image[0, -1] = 100
    _, centers, _ = candidates(image)
    np.testing.assert_array_equal(centers, [[35, 0]])


def test_suppression_inclusive_radius_and_stable_ties_across_cells():
    points = np.array([[2, 5, 0.6], [5, 5, 0.9], [8, 5, 0.9], [5, 8.001, 0.8]])
    np.testing.assert_array_equal(suppress(points), points[[1, 3]])


def test_hybrid_uses_correct_frame_and_keeps_strong_network_peak():
    weak = np.array([[60.25, 28.5, 0.27]])
    strong = np.array([[4.0, 3.0, 0.35]])
    base = SimpleNamespace(sequence=lambda images: iter([weak, weak, strong]))
    detector = HybridDetector(base, 0.35)
    blank = np.zeros((73, 99))
    a, b, c = detector.sequence(iter([scene(), blank, blank]))
    np.testing.assert_allclose(a[0, :2], [60.25, 28.5])
    assert 0.35 <= a[0, 2] <= 0.52
    assert b.shape == (0, 3)
    np.testing.assert_array_equal(c, strong)
    assert weak[0, 2] == 0.27


def test_cli_two_sequences_and_blank_csv_frame(tmp_path, monkeypatch):
    folder, out = tmp_path / "input", tmp_path / "output"
    folder.mkdir()
    blank = Image.fromarray(np.zeros_like(scene()))
    Image.fromarray(scene()).save(folder / "a.tif", save_all=True, append_images=[blank])
    blank.save(folder / "b.tiff")
    monkeypatch.setattr(sys, "argv", [
        "predict", "--input", str(folder), "--output", str(out), "--csv",
        "--detector", "radial",
    ])
    main()
    assert {p.name for p in out.iterdir()} == {"a.csv", "b.csv", "a.json", "b.json"}
    data = json.loads((out / "a.json").read_text())
    assert data["frames"][1] == {"frame": 1, "points": []}
    with (out / "a.csv").open(newline="") as stream:
        hit, empty = csv.DictReader(stream)
    assert float(hit["x"]) == data["frames"][0]["points"][0]["x"]
    assert float(hit["x"]) == pytest.approx(60.25, abs=0.5)
    assert empty == dict(sequence_id="a", frame="1", x="", y="", score="")
    assert json.loads((out / "b.json").read_text())["frames"] == [
        {"frame": 0, "points": []}
    ]


def test_explicit_annotations_and_ambiguous_names_rejected(tmp_path):
    mask = tmp_path / "mask.tif"
    mask.touch()
    with pytest.raises(ValueError):
        sources(mask)
    (tmp_path / "Stack.zip").touch()
    assert sources(tmp_path) == {"Stack": tmp_path / "Stack.zip"}
    (tmp_path / "STACK.tifF").touch()
    (tmp_path / "stack.TIF").touch()
    with pytest.raises(ValueError, match="Duplicate sequence"):
        sources(tmp_path)


def test_plot_preserves_pixel_coordinates_and_handles_flat_background():
    image = np.full((40, 60), 100, dtype=np.uint16)
    figure = plot(image, [{"x": 40.1, "y": 17.7}], [[12, 21]])
    assert figure.size == (60, 40)
    assert figure.getpixel((48, 18)) == (0, 238, 232)
    assert figure.getpixel((12, 21)) == (255, 180, 0)
    assert figure.getpixel((40, 18)) == (0, 0, 0)


def test_csv_does_not_replace_valid_results_after_bad_input(tmp_path):
    source = tmp_path / "bad.tif"
    Image.new("RGB", (25, 30)).save(source)
    path = tmp_path / "bad.csv"
    path.write_text("previous")
    with pytest.raises(ValueError, match="grayscale"):
        predict(RadialDetector(), source, "bad", tmp_path, csv_export=True)
    assert path.read_text() == "previous"
    assert not (tmp_path / "bad.json").exists()
