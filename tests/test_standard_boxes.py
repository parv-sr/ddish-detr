import copy
import math

import pytest

from experiments.experiment_08_standard_boxes.prepare import standard_box, standardize


def record(box, category=0):
    return {"width": 256, "height": 256, "annotations": [{"category_id": category, "bbox": box}]}


def test_training_only_size_and_no_mutation():
    splits = {"train": [record([10, 10, 4, 9]), record([20, 20, 16, 4], 2)],
              "valid": [record([100, 100, 50, 50])],
              "test": [record([100, 100, 2, 2], 1)]}
    before = copy.deepcopy(splits)
    result, manifest = standardize(splits, {"dataset": "original"})
    assert manifest["geometry"]["side_px"] == 7
    assert splits == before
    for split in splits:
        for old, new in zip(splits[split], result[split]):
            a, b = old["annotations"][0], new["annotations"][0]
            assert a["category_id"] == b["category_id"]
            assert b["bbox"][2:] == [7, 7]
            assert [a["bbox"][i] + a["bbox"][i+2]/2 for i in (0,1)] == pytest.approx(
                [b["bbox"][i] + b["bbox"][i+2]/2 for i in (0,1)])


@pytest.mark.parametrize("box", [[0, 8, 2, 4], [254, 10, 2, 4], [8, 0, 4, 2], [8, 254, 4, 2]])
def test_edge_square_preserves_centre(box):
    out = standard_box(box, 10, 256, 256)
    assert out[2:] == [2, 2]
    assert all(out[i] >= 0 and out[i] + out[i+2] <= 256 for i in (0,1))
    assert [out[i] + out[i+2]/2 for i in (0,1)] == pytest.approx(
        [box[i] + box[i+2]/2 for i in (0,1)])


def test_metrics_only_diagnostics(tmp_path, monkeypatch):
    import numpy as np
    from experiments.experiment_04_full_patches.diagnostics_core import diagnose
    monkeypatch.chdir(tmp_path)
    records = [{"path": "unused.png", "relative_path": "unused.png",
                "annotations": [{"bbox": [10, 10, 4, 4], "category_id": 0}]}]
    def predict(path):
        return np.array([[10, 10, 14, 14]]), np.array([.9]), np.array([0])
    result = diagnose(records, predict, output=None, count_metrics=False)
    assert "count_mae" not in result and "count_bias" not in result
    assert result["matching"]["centre_3px"]["HER2 (black)"]["tp"] == 1
    legacy = diagnose(records, predict, output=None)
    assert legacy["count_mae"] == 0 and legacy["count_bias"] == 0
    assert not list(tmp_path.iterdir())
