import csv
import json

import numpy as np
import pytest

from experiments.experiment_03_diagnostics import evaluate as module
from src.data.nuclei import prepare_nuclei
from src.run_metadata import run_info_path
from tests.test_nuclei import fixture


def test_extended_evaluation_is_separate_and_single_pass(tmp_path, monkeypatch):
    raw, data, baseline = (tmp_path / name for name in ("raw", "data", "baseline"))
    fixture(raw)
    manifest = prepare_nuclei(raw, data, "A")
    baseline.mkdir()
    weights = baseline / "best"
    weights.mkdir()
    info = run_info_path(baseline)
    info.parent.mkdir()
    info.write_text(json.dumps({"model": "rtdetrv2_s", "manifest": manifest}))
    calls = []

    def factory(model_name, path, names):
        assert names == tuple(manifest["classes"])
        def predict(image, conf):
            calls.append(image)
            return np.array([[5,3,15,9]]), np.array([.8]), np.array([0])
        return predict

    monkeypatch.setattr(module, "_predictions", factory)
    out = tmp_path / "diagnostic_report"
    result = module.evaluate("rtdetrv2_s", weights, out, data_dir=data, visualize=1)
    assert result["eval_split"] == "valid"
    assert len(calls) == len(manifest["valid"]["images"])
    assert all(p.parent.name == "valid" for p in calls)
    assert {p.name for p in baseline.iterdir()} == {"best"}
    assert len((out / "predictions.jsonl").read_text().splitlines()) == len(calls)
    with (out / "confidence_sweep.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert any(r["class"] == "macro" and float(r["confidence"]) == .25 for r in rows)
    for name in ("README.md", "metrics.json", "signals.csv", "prediction_errors.csv",
                 "image_errors.csv", "image_counts.csv", "error_breakdown.csv",
                 "error_summary.json", "count_summary.csv", "nms_sweep.csv",
                 "nms_sweep.json", "nms_sweep.png", "best_validation_thresholds.json",
                 "error_breakdown.png", "precision_recall.png", "precision_confidence.png",
                 "recall_confidence.png", "f1_confidence.png", "count_comparison.png"):
        assert (out / name).is_file(), name
    assert "internal validation only" in (out / "README.md").read_text(encoding="utf-8")
    assert (out / "galleries" / "most_false_positives").is_dir()
    assert len(list((out / "predictions").glob("*.png"))) == 1
    nms = json.loads((out / "nms_sweep.json").read_text())
    assert [r["nms_iou"] for r in nms] == [None, .3, .5, .7, .9]
    assert nms[0]["macro"] == result["signal_detection"]["macro"]
    with pytest.raises(FileExistsError):
        module.evaluate("rtdetrv2_s", weights, out, data_dir=data)
    with pytest.raises(ValueError, match="separate"):
        module.evaluate("rtdetrv2_s", weights, baseline / "diagnostics", data_dir=data)
