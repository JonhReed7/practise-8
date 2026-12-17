import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from PIL import Image

from src.data import frames
from src.heatmap.detector import Detector, decode
from src.heatmap.model import build_model, inputs, preprocess, response
from src.heatmap.train import add_context, hard_examples, heatmap
from src.predict import predict, sources


def crossing():
    y, x = np.indices((65, 85))
    noise = np.random.default_rng(42).normal(0, 15, x.shape)
    image = (
        150
        + noise
        + 300 * np.exp(-((x - 46) ** 2) / 8)
        + 300 * np.exp(-((y - 24) ** 2) / 8)
    )
    return image.astype(np.uint16)


@pytest.fixture(scope="module")
def detector():
    torch.set_num_threads(2)
    return Detector()


def test_detector_locates_noisy_crossing_and_handles_blank(detector):
    image = crossing()
    hits = detector(image)
    assert hits.shape == (1, 3)
    np.testing.assert_allclose(hits[0, :2], [46, 24], atol=1)
    assert 0 < hits[0, 2] <= 1
    assert detector(np.full_like(image, 300)).shape == (0, 3)


def test_normalization_is_stable_under_changes_of_camera_gain():
    image = crossing().astype(np.float32)
    np.testing.assert_allclose(
        preprocess(image), preprocess(3 * image + 130), atol=1e-5
    )
    assert np.isfinite(preprocess(np.zeros((1, 3)))).all()
    with pytest.raises(ValueError):
        preprocess(np.array([[np.nan]]))


def test_target_and_decoder_agree_on_fractional_and_border_positions():
    expected = np.array([[10.4, 17.7], [0.0, 0.0]])
    scores = heatmap((16, 16), expected)
    points = decode(scores, 0.5)
    assert points.shape == (2, 3)
    np.testing.assert_allclose(points[:, :2], expected[::-1], atol=0.8)
    assert decode(scores, 1).shape == (1, 3)


def test_nearby_equal_maxima_are_merged():
    scores = np.zeros((8, 8))
    scores[2, 3:5] = 0.9
    scores[6, 3] = 0.7
    np.testing.assert_allclose(decode(scores, 0.7), [[7, 4, 0.9], [6, 12, 0.7]])
    with pytest.raises(ValueError):
        decode(scores, 0)


def test_wide_plateau_counts_once_and_separate_peak_survives():
    scores = np.zeros((9, 15))
    scores[1:8, 1:8] = 0.7
    scores[4, 12] = 0.7
    np.testing.assert_allclose(decode(scores, 0.7), [[8, 8, 0.7], [24, 8, 0.7]])


@pytest.mark.parametrize("channels", [1, 3])
def test_original_sizes_must_match_even_when_downsampling_hides_difference(channels):
    with pytest.raises(ValueError, match="same size"):
        list(inputs([np.zeros((5, 5)), np.zeros((6, 6))], channels))


def test_tiff_and_zip_work_without_labels_and_keep_empty_frames(detector, tmp_path):
    image = crossing()
    blank = np.zeros_like(image)
    stack = tmp_path / "test.tif"
    Image.fromarray(image).save(
        stack, save_all=True, append_images=[Image.fromarray(blank)]
    )
    archive = tmp_path / "example.zip"
    with ZipFile(archive, "w") as z:
        z.write(stack, "example/stack.tif")
    for path in (stack, archive):
        raw = list(frames(path))
        assert len(raw) == 2 and raw[0].dtype == np.uint16
        np.testing.assert_array_equal(raw[0], image)
        np.testing.assert_array_equal(raw[1], blank)
        predict(detector, path, path.stem, tmp_path / "out")
        result = json.loads((tmp_path / "out" / f"{path.stem}.json").read_text())
        assert result["sequence_id"] == path.stem
        assert result["frames"][0]["frame"] == 0
        assert len(result["frames"][0]["points"]) == 1
        assert result["frames"][1] == {"frame": 1, "points": []}


def test_directory_ignores_annotations_and_rejects_duplicate_sequences(tmp_path):
    record = tmp_path / "seq"
    record.mkdir()
    for name in ("stack.tif", "centerline.tif", "mask.tif"):
        (record / name).touch()
    assert sources(record) == sources(tmp_path) == {"seq": record / "stack.tif"}
    (tmp_path / "seq.zip").touch()
    with pytest.raises(ValueError, match="Duplicate sequence"):
        sources(tmp_path)


def test_context_stops_at_sequence_boundaries():
    images = [np.roll(crossing(), k, axis=1) for k in (0, 3, 5)]
    a, b, c = map(preprocess, images)
    triples = list(inputs(iter(images), 3))
    np.testing.assert_array_equal(triples, [[a, a, b], [a, b, c], [b, c, c]])
    np.testing.assert_array_equal(list(inputs(images[:1], 3)), [[a, a, a]])
    np.testing.assert_array_equal(list(inputs(images, 1)), [[a], [b], [c]])
    assert not list(inputs([], 3))


def test_context_initialization_keeps_single_frame_response():
    model = build_model().eval()
    a, b = preprocess(crossing()), np.zeros((33, 43), dtype=np.float32)
    expected = response(model, a[None])
    add_context(model)
    np.testing.assert_allclose(
        response(model, np.stack((b, a, b))), expected, atol=1e-6
    )


def test_mining_excludes_correct_detections_and_weak_responses():
    target = heatmap((16, 16), np.array([[10, 10]]))
    scores = np.zeros_like(target)
    scores[5, 5] = 0.9
    scores[12, 4] = 0.8
    scores[1, 1] = 0.05
    np.testing.assert_array_equal(hard_examples(scores, target), [[12, 4]])
