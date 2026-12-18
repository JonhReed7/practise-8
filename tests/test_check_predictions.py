import json

import pytest
from PIL import Image

from src.check_predictions import check_predictions


@pytest.fixture
def sample(tmp_path):
    source = tmp_path / "test.tif"
    image = Image.new("L", (7, 4))
    image.save(source, save_all=True, append_images=[image])
    output = tmp_path / "results"
    output.mkdir()
    data = {
        "sequence_id": "test",
        "frames": [
            {"frame": 0, "points": []},
            {"frame": 1, "points": [{"x": 6, "y": 3, "score": 0.7}]},
        ],
    }
    return source, output, data


def test_complete_output_and_extra_file(sample):
    source, output, data = sample
    with pytest.raises(ValueError, match="Missing"):
        check_predictions(source, output)
    result = output / "test.json"
    result.write_text(json.dumps(data))
    check_predictions(source, output)
    assert result.read_text() == json.dumps(data)
    (output / "old.json").touch()
    with pytest.raises(ValueError, match="old.json"):
        check_predictions(source, output)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.update(sequence_id="other"),
        lambda d: d["frames"].pop(),
        lambda d: d["frames"].append({"frame": 2, "points": []}),
        lambda d: d["frames"][1].update(frame=0),
        lambda d: d["frames"][0].pop("points"),
        lambda d: d["frames"][1]["points"][0].update(y=4),
        lambda d: d["frames"][1]["points"][0].update(x=-1),
        lambda d: d["frames"][1]["points"][0].update(score=float("nan")),
        lambda d: d["frames"][1]["points"][0].update(score=True),
    ],
)
def test_bad_result(sample, change):
    source, output, data = sample
    change(data)
    (output / "test.json").write_text(json.dumps(data))
    with pytest.raises(ValueError):
        check_predictions(source, output)
