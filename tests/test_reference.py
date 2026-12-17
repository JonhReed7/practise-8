import csv
import sys
from itertools import product
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from src import evaluate
from src.explore import brightest
from src.metrics import match_distances
from src.reference import intersections, references, split_sequences


def tracks(*lines):
    return np.array(
        [
            [track, index, x, y]
            for track, line in enumerate(lines, start=1)
            for index, (x, y) in enumerate(line)
        ]
    )


def test_reference_uses_xy_and_sorts_point_indices(tmp_path):
    archive = tmp_path / "S0001.zip"
    with ZipFile(archive, "w") as z:
        z.writestr(
            "S0001/tracks.csv",
            "track_id,frame,point_index,y,x,width\n"
            "1,3,1,1,5,3\n"
            "2,3,0,0,2,3\n"
            "1,3,2,6,5,3\n"
            "1,3,0,1,0,3\n"
            "2,3,1,4,3,3\n"
            "3,4,0,0,1,3\n"
            "3,4,1,4,1,3\n",
        )
    truth = references(archive)
    np.testing.assert_allclose(truth[3], [[2.25, 1]])
    assert truth[4].shape == (0, 2)


def test_distinct_crossings_of_one_pair_and_triple_junction():
    lines = tracks(
        [(0, 2), (6, 2)],
        [(0, 1), (2, 3), (4, 1)],
        [(1, 0), (1, 4)],
    )
    np.testing.assert_allclose(intersections(lines), [[1, 2], [3, 2]])


@pytest.mark.parametrize(
    "lines",
    [
        tracks([(0, 0), (2, 2), (0, 2), (2, 0)]),  # self-intersection
        tracks([(0, 0), (4, 0)], [(1, 0), (3, 0)]),  # overlap
        tracks([(0, 0), (4, 0)], [(0, 0.1), (4, 0.1)]),  # near miss
    ],
)
def test_not_a_point_between_two_tracks(lines):
    assert intersections(lines).shape == (0, 2)


def test_matching_prioritizes_count_over_nearest_neighbor():
    # A greedy match between 0 and 1 would leave 3 without a partner.
    truth = np.array([[0, 0], [3, 0]])
    guesses = np.array([[1, 0], [-2, 0]])
    np.testing.assert_allclose(match_distances(truth, guesses, 2), [2, 2])
    assert len(match_distances(truth[:1], guesses, 2)) == 1
    assert len(match_distances(truth, guesses[:0], 2)) == 0
    assert len(match_distances(truth[:0], guesses, 2)) == 0


def test_exact_matching_and_invalid_inputs():
    point = np.array([[1.0, 0.0]])
    np.testing.assert_array_equal(match_distances(point, point, 0), [0])
    assert not len(match_distances(point, point + [3.00001, 0], 3))
    with pytest.raises(ValueError):
        match_distances(point, point, -1)
    with pytest.raises(ValueError):
        match_distances(point, np.array([[np.nan, 0]]), 3)


def test_no_peaks_when_oracle_count_is_zero():
    assert brightest(np.ones((4, 4)), 0).shape == (0, 2)
    with pytest.raises(ValueError):
        brightest(np.ones((4, 4)), -1)


def test_sweep_refuses_held_out_data_before_reading_any_files(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["evaluate", ".", "--split", "val", "--sweep"])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2
    assert "Use --split dev" in capsys.readouterr().err


@pytest.mark.parametrize("ids", [["S0002"], ["S0003", "S0003"]])
def test_subset_rejects_leakage_and_double_counting(monkeypatch, capsys, ids):
    split = {"dev": ["S0003"], "val": ["S0002"]}
    monkeypatch.setattr(evaluate, "split_sequences", lambda root: split)
    monkeypatch.setattr(sys, "argv", ["evaluate", ".", "--sweep", "--sequences", *ids])
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2
    assert "distinct IDs from dev" in capsys.readouterr().err


def test_missing_frame_cannot_silently_hide_false_negatives(tmp_path, monkeypatch):
    stack = tmp_path / "stack.tif"
    Image.new("L", (16, 16)).save(stack)
    with ZipFile(tmp_path / "short.zip", "w") as archive:
        archive.write(stack, "stack.tif")
        archive.writestr(
            "tracks.csv",
            "track_id,frame,point_index,y,x,width\n"
            "1,1,0,1,0,3\n1,1,1,1,3,3\n2,1,0,0,2,3\n2,1,1,2,2,3\n",
        )
    monkeypatch.setattr(evaluate, "split_sequences", lambda root: {"dev": ["short"]})
    monkeypatch.setattr(sys, "argv", ["evaluate", str(tmp_path), "--detector", "radial"])
    with pytest.raises(ValueError, match="30 frames"):
        evaluate.main()


def test_split_is_stratified_disjoint_and_independent_of_row_order(tmp_path):
    rows = [
        (f"{d}_{s}_{i}", d, s)
        for d, s, i in product((20, 40, 60), (6, 12, 20), range(8))
    ]
    results = []
    for data in (rows, rows[::-1]):
        with (tmp_path / "index.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "cell_density", "cell_snr"])
            writer.writerows(data)
        results.append(split_sequences(tmp_path))
    assert results[0] == results[1]
    split = results[0]
    assert {k: len(v) for k, v in split.items()} == {"train": 54, "dev": 9, "val": 9}
    assert len(set().union(*split.values())) == 72
    for group in split.values():
        assert len({name.rsplit("_", 1)[0] for name in group}) == 9
