import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.experiment_02_large_dataset import run
from src.models import rfdetr
from src.run_metadata import run_info_path
from src.training.rfdetr_options import model_options, train_options


def test_rf_protocol():
    args = run.parse_args(["--model", "rfdetr_small", "--folds", "50217_SK",
                          "--imgsz", "256", "--fused-adamw", "--tf32",
                          "--cudnn-benchmark", "--batch-size", "4",
                          "--grad-accum-steps", "8", "--workers", "4"])
    config = run.config_for(args)
    options = config["performance"]
    assert model_options(options) == {"resolution": 256, "fused_optimizer": True}
    native = train_options(options, config)
    assert native["resolution"] == 256 and not native["multi_scale"]
    assert native["grad_accum_steps"] * config["batch_size"] == 32
    assert native["seed"] == 42 and native["amp_dtype"] == "fp16"
    assert native["lr_scheduler"] == "cosine"
    assert native["lr_scheduler_kwargs"] == {"min_factor": .1}
    assert native["compute_val_loss"] and not native["run_test"]
    assert native["checkpoint_interval"] > config["epochs"]
    assert "performance" not in run.config_for(run.parse_args(["--model", "rfdetr_small"]))
    assert train_options({}, config) == {}
    with pytest.raises(SystemExit):
        run.parse_args(["--model", "rfdetr_small", "--sdpa"])
    with pytest.raises(SystemExit):
        run.parse_args(["--model", "rtdetrv2_s", "--grad-accum-steps", "2"])


def test_rf_reload_resolution_and_background_filter(tmp_path, monkeypatch):
    folder = tmp_path / "rf"
    folder.mkdir()
    weights = folder / "checkpoint_best_total.pth"
    weights.touch()
    info = run_info_path(folder)
    info.parent.mkdir()
    info.write_text(json.dumps({"config": {"performance": {"imgsz": 256}}}))
    calls = []
    def factory(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(model_config=SimpleNamespace(resolution=kwargs["resolution"],
                                                            num_classes=kwargs["num_classes"]),
                               predict=lambda *a, **k: SimpleNamespace(
                                   xyxy=[[0,0,1,1],[0,0,2,2]],
                                   confidence=[.8,.2], class_id=[3,4]))
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRSmall=factory))
    model = rfdetr.load_model(weights, ("a","b","c","d"))
    assert calls[0]["resolution"] == 256 and calls[0]["num_classes"] == 4
    boxes, scores, classes = rfdetr.predict(model, "image.png")
    assert classes.tolist() == [3] and len(boxes) == len(scores) == 1
    np.testing.assert_allclose(scores, [.8])
    with pytest.raises(ValueError, match="differs"):
        rfdetr.load_model(weights, ("a","b","c","d"), resolution=512)
