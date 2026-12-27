"""Experiment 03 only: extensive diagnostics on the internal validation split."""

import csv
import json
from pathlib import Path

import numpy as np

from experiments.experiment_03_diagnostics.diagnostics import PredictionDiagnostics
from experiments.experiment_03_diagnostics.output_guide import write_guide
from src.data.exported import read_exported
from src.evaluation.metrics import APAccumulator, pairwise_box_iou
from src.run_metadata import find_run_info


def _predictions(model_name, weights, class_names):
    """Reuse detector inference APIs, not the baseline evaluation runner."""
    if model_name == "rtdetrv2_s":
        import torch
        from src.models.rtdetrv2 import load_finetuned, predict

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor, model = load_finetuned(weights, class_names)
        model.to(device).eval()
        return lambda path, conf: predict(model, processor, path, device, conf)
    if model_name == "rfdetr_small":
        from src.models.rfdetr import load_model, predict

        model = load_model(weights, class_names)
        return lambda path, conf: predict(model, path, conf)
    raise ValueError(f"Unknown detector {model_name}")


def evaluate(model_name, weights, output_dir, *, data_dir, fixed_conf=.25, visualize=30):
    """Read saved validation membership and run one inference pass."""
    conf, max_det = .001, 300
    if not conf <= fixed_conf <= 1 or visualize < 0:
        raise ValueError("Invalid confidence or visualization count")
    weights, output_dir = Path(weights).resolve(), Path(output_dir).resolve()
    baseline = weights.parent
    data_dir = Path(data_dir).resolve()
    for protected in (baseline, data_dir):
        if (output_dir == protected or protected in output_dir.parents
                or output_dir in protected.parents):
            raise ValueError("Diagnostics must use a separate output directory")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Diagnostic output is not empty: {output_dir}; use a fresh output root")
    manifest, validation = read_exported(data_dir, "valid")
    info = find_run_info(baseline)
    saved = json.loads(info.read_text(encoding="utf-8"))
    if saved["model"] != model_name or saved["manifest"] != manifest:
        raise ValueError("Checkpoint training manifest does not match dataset")
    names = tuple(manifest["classes"])
    predict = _predictions(model_name, weights, names)
    metric = APAccumulator(names, fixed_conf=fixed_conf)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_guide(output_dir, model=model_name, held_out=manifest["held_out_subject"],
                fixed_conf=fixed_conf, visualize=visualize)
    extras = PredictionDiagnostics(output_dir, validation, names, fixed_conf,
                                   True, visualize, manifest["seed"])
    for index, record in enumerate(validation, 1):
        boxes, scores, classes = predict(record["path"], conf)
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1,4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        classes = np.asarray(classes, dtype=np.int64).reshape(-1)
        if not len(boxes) == len(scores) == len(classes):
            raise ValueError("Prediction arrays have inconsistent sizes")
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError("Non-finite predictions")
        if np.any((classes < 0) | (classes >= len(names))):
            raise ValueError("Unexpected detector class ID")
        boxes[:, [0,2]] = np.clip(boxes[:, [0,2]], 0, record["width"])
        boxes[:, [1,3]] = np.clip(boxes[:, [1,3]], 0, record["height"])
        keep = np.flatnonzero((boxes[:,2] > boxes[:,0]) & (boxes[:,3] > boxes[:,1])
                              & (scores >= conf))
        keep = keep[np.argsort(-scores[keep], kind="stable")][:max_det]
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep]
        truth = record["annotations"]
        gt_classes = np.array([a["category_id"] for a in truth], dtype=np.int64)
        gt_boxes = np.array([[x,y,x+w,y+h] for a in truth
                             for x,y,w,h in [a["bbox"]]], dtype=np.float64).reshape(-1,4)
        metric.update(scores, classes, gt_classes, pairwise_box_iou(boxes, gt_boxes))
        extras.add(index, record, boxes, scores, classes, gt_boxes, gt_classes)
        if index % 30 == 0 or index == len(validation):
            print(f"Evaluated {index}/{len(validation)} validation crops", flush=True)
    print("Generating diagnostic tables, plots and galleries", flush=True)
    extras.finish(metric)
    result = metric.summarize()
    report = {"model": model_name, "weights": str(weights), "split": manifest["split"],
              "seed": manifest["seed"], "eval_split": "valid",
              "evaluation_images": len(validation), "validation_images": len(validation),
              "minimum_ap_conf": conf, "fixed_prf1_conf": fixed_conf,
              "match_iou": .5, "max_det": max_det, "nms": "none",
              "dataset_dir": str(data_dir), "dataset": manifest["dataset"],
              "held_out_subject": manifest["held_out_subject"], "classes": list(names),
              "source_sha256_by_subject": manifest["source_sha256_by_subject"],
              "signal_detection": result}
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output_dir / "signals.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result["classes"][0]))
        writer.writeheader()
        writer.writerows(result["classes"])
    print("Validation macro:", result["macro"], flush=True)
    print("Diagnostic outputs:", output_dir, flush=True)
    return report
