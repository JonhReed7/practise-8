import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src import evaluate
from src.metrics import measure


def test_pooled_counts_include_empty_frames_and_apply_threshold_before_matching():
    truth = np.array([[0, 0], [8, 8]])
    hits = np.array([[0, 0, 0.3], [3, 0, 0.35], [8, 9, 0.9]])
    records = [(truth, hits), (truth[:0], hits[1:]), (truth[:1], hits[:0])]
    row = measure("dev", records, 0.35, 3)
    assert (row.frames, row.tp, row.fp, row.fn) == (3, 2, 2, 1)
    assert row.precision == 0.5
    assert row.recall == pytest.approx(2 / 3)
    assert row.f1 == pytest.approx(4 / 7)
    assert row.median_error == 2


def test_invalid_score_cannot_silently_disappear_during_thresholding():
    records = [(np.empty((0, 2)), np.array([[1.0, 2.0, np.nan]]))]
    with pytest.raises(ValueError, match="scores"):
        measure("dev", records, 0.35, 3)


@pytest.fixture
def sample_split(monkeypatch, tmp_path):
    """Two records, one with a single prediction 2.5 px from the reference."""
    truth = {0: np.array([[0.0, 0.0]])}
    monkeypatch.setattr(evaluate, "split_sequences", lambda root: {"dev": ["a", "b"]})
    monkeypatch.setattr(
        evaluate, "references", lambda path: truth if path.stem == "a" else {}
    )
    monkeypatch.setattr(evaluate, "frames", lambda path: [path.stem] * 30)

    def detect(images):
        for i, name in enumerate(images):
            if name == "a" and i == 0:
                yield np.array([[2.5, 0, 0.4]])
            else:
                yield np.empty((0, 3))

    def detector(parser, args, threshold):
        return SimpleNamespace(sequence=detect, threshold=threshold)

    monkeypatch.setattr(evaluate, "build_detector", detector)
    path = tmp_path / "reports" / "scores.json"
    monkeypatch.setattr(sys, "argv", ["evaluate", ".", "--json", str(path)])
    return path


def test_fixed_threshold_checks_f1_at_three_pixels(sample_split):
    sys.argv.extend(["--threshold", "0.4", "--min-f1", "1"])
    evaluate.main()
    result = json.loads(sample_split.read_text())
    assert result["sequences"] == ["a", "b"]
    assert result["per_sequence"][1]["f1"] is None
    assert result["per_sequence"][1]["median_error"] is None
    assert [row["f1"] for row in result["overall"]] == [0, 1, 1]
    assert all(row["frames"] == 60 for row in result["overall"])


@pytest.mark.parametrize("sequence", ["a", "b"])
def test_regression_or_undefined_f1_fails_after_writing_report(sample_split, sequence):
    sys.argv.extend(["--threshold", "0.5", "--min-f1", "0.7", "--sequences", sequence])
    with pytest.raises(SystemExit, match="F1"):
        evaluate.main()
    result = json.loads(sample_split.read_text())
    assert result["overall"][1]["f1"] == (0 if sequence == "a" else None)
    assert result["overall"][1]["label"] == "dev*"


def test_sweep_reports_the_lowest_threshold_on_a_tie(sample_split, capsys):
    sys.argv.append("--sweep")
    evaluate.main()
    assert "Best dev F1: 1.0000 at threshold 0.10" in capsys.readouterr().out
    rows = json.loads(sample_split.read_text())["overall"]
    assert len(rows) == 17
    assert [row["tp"] for row in rows] == [1] * 7 + [0] * 10


@pytest.mark.parametrize("flags", [["--sweep", "--min-f1", "0.7"], ["--min-f1", "nan"]])
def test_invalid_regression_check_rejected_before_loading_data(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["evaluate", ".", *flags])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2
