import csv
import json

import numpy as np
import pytest

from src.data.nuclei import prepare_nuclei
from src.evaluation import evaluate as module
from src.evaluation.metrics import APAccumulator
from src.run_metadata import run_info_path
from tests.test_nuclei import fixture


def test_confidence_points_ties_and_empty_negatives():
    metric = APAccumulator(("Black", "Pink"))
    metric.update(np.array([.9, .4, .4]), np.array([0, 0, 0]), np.array([0]),
                  np.array([[1.], [1.], [0.]]))
    metric.update(np.array([.8]), np.array([0]), np.array([], dtype=int),
                  np.zeros((1, 0)))
    points = metric.operating_points([.95, .85, .5, .4, .25])
    assert [p["classes"][0]["tp"] for p in points] == [0, 1, 1, 1, 1]
    assert [p["classes"][0]["fp"] for p in points] == [0, 0, 1, 3, 3]
    assert points[-1]["macro"]["precision"] == .25
    assert points[-1]["classes"][0]["f1"] == metric.summarize()["classes"][0]["f1"]
    curve = metric.precision_recall(0)
    assert curve["confidence"].tolist() == [.9, .8, .4]
    assert curve["fp"].tolist() == [0, 1, 3]
    assert metric.summarize()["classes"][1]["ap50"] is None


def test_prepared_evaluation_and_diagnostics(tmp_path, monkeypatch):
    raw, data, run = tmp_path / "raw", tmp_path / "data", tmp_path / "run"
    fixture(raw)
    manifest = prepare_nuclei(raw, data, "A")
    run.mkdir()
    weights = run / "best"
    weights.mkdir()
    info = run_info_path(run)
    info.parent.mkdir()
    info.write_text(json.dumps({"model": "rtdetrv2_s", "manifest": manifest}))
    calls = []

    def factory(model_name, path, class_names):
        assert tuple(class_names) == tuple(manifest["classes"])

        def predict(image, conf):
            calls.append(image)
            return (np.array([[5, 3, 15, 9]]), np.array([.8]), np.array([0]))
        return predict

    monkeypatch.setattr(module, "_predictions", factory)
    result = module.evaluate("rtdetrv2_s", weights, raw, run,
                             data_dir=data, eval_split="test")
    assert result["evaluation_images"] == 9
    assert len(calls) == 9
    row = result["signal_detection"]["classes"][0]
    assert (row["tp"], row["fp"], row["fn"]) == (3, 6, 0)
    assert {p.name for p in run.iterdir()} == {"best", "metrics.json"}
    assert row["ap50_95"] == row["map50_95"]
    assert result["signal_detection"]["macro"]["map50_95"] is not None
    with pytest.raises(ValueError, match="validation-only"):
        module.evaluate("rtdetrv2_s", weights, raw, run / "bad",
                        data_dir=data, eval_split="test", diagnostics=True)
    calls.clear()
    module.evaluate("rtdetrv2_s", weights, raw, run / "valid",
                    data_dir=data, diagnostics=True, visualize=1)
    assert len(calls) == len(manifest["valid"]["images"])
    out = run / "valid"
    assert len((out / "predictions.jsonl").read_text().splitlines()) == len(calls)
    with (out / "confidence_sweep.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert any(r["class"] == "macro" and float(r["confidence"]) == .25 for r in rows)
    for name in ("precision_recall", "precision_confidence", "recall_confidence",
                 "f1_confidence"):
        assert (out / f"{name}.png").is_file()
    assert len(list((out / "predictions").glob("*.png"))) == 1
    for name in ("prediction_errors.csv", "image_errors.csv", "image_counts.csv",
                 "error_breakdown.csv", "error_summary.json", "count_summary.csv",
                 "nms_sweep.csv", "nms_sweep.json", "nms_sweep.png",
                 "best_validation_thresholds.json", "error_breakdown.png"):
        assert (out / name).is_file()
    assert (out / "galleries" / "most_false_positives").is_dir()
    with (out / "nms_sweep.json").open() as file:
        nms = json.load(file)
    assert [r["nms_iou"] for r in nms] == [None, .3, .5, .7, .9]
    info.write_text(json.dumps({"model": "rtdetrv2_s", "manifest": {}}))
    with pytest.raises(ValueError, match="manifest"):
        module.evaluate("rtdetrv2_s", weights, raw, run / "bad", data_dir=data)
