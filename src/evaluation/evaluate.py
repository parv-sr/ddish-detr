"""Evaluate both detectors using the YOLO11 signal-box metric definitions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.data.records import SIGNAL_NAMES, load_records
from src.data.splits import split_random
from src.evaluation.metrics import APAccumulator, pairwise_box_iou


def _predictions(model_name: str, weights: Path):
    if model_name == "rfdetr_small":
        from src.models.rfdetr import load_model, predict

        model = load_model(weights)
        return lambda path, conf: predict(model, path, conf)

    if model_name == "rtdetrv2_s":
        import torch

        from src.models.rtdetrv2 import load_finetuned, predict

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor, model = load_finetuned(weights)
        model.to(device).eval()

        return lambda path, conf: predict(model, processor, path, device, conf)

    raise ValueError(f"Unknown detector: {model_name}")


def evaluate(model_name: str, weights: str | Path, raw_root: str | Path,
             output_dir: str | Path, conf: float = 0.001, fixed_conf: float = 0.25,
             max_det: int = 300) -> dict:
    if not 0 <= conf <= fixed_conf <= 1:
        raise ValueError("Require 0 <= conf <= fixed_conf <= 1")
    if max_det < 1:
        raise ValueError("max_det must be positive")

    weights = Path(weights).resolve()
    output_dir = Path(output_dir)
    _, validation = split_random(load_records(raw_root), seed=42)

    if len(validation) != 180:
        raise ValueError(f"Expected 180 validation patches, got {len(validation)}")

    run_prediction = _predictions(model_name, weights)
    metric = APAccumulator(SIGNAL_NAMES, fixed_conf=fixed_conf)

    for index, record in enumerate(validation, start=1):
        boxes, scores, classes = run_prediction(record["path"], conf)

        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        classes = np.asarray(classes, dtype=np.int64).reshape(-1)

        if len(boxes) != len(scores) or len(scores) != len(classes):
            raise ValueError("Prediction arrays have inconsistent sizes")
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError("Non-finite predictions encountered")
        if np.any((classes < 0) | (classes >= len(SIGNAL_NAMES))):
            raise ValueError("Unexpected detector class ID; verify COCO remapping")

        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, record["width"])
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, record["height"])

        valid = (
            (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
            & (scores >= conf)
        )
        indices = np.flatnonzero(valid)
        indices = indices[np.argsort(-scores[indices], kind="stable")][:max_det]

        boxes, scores, classes = boxes[indices], scores[indices], classes[indices]

        truth = record["annotations"]
        gt_classes = np.array([ann["category_id"] for ann in truth], dtype=np.int64)
        gt_boxes = np.array([
            [x, y, x + w, y + h] for ann in truth
            for x, y, w, h in [ann["bbox"]]
        ], dtype=np.float64).reshape(-1, 4)

        metric.update(scores, classes, gt_classes, pairwise_box_iou(boxes, gt_boxes))

        if index % 30 == 0:
            print(f"Evaluated {index}/{len(validation)} patches", flush=True)

    result = metric.summarize()
    report = {
        "model": model_name,
        "weights": str(weights),
        "split": "random",
        "seed": 42,
        "validation_images": len(validation),
        "minimum_ap_conf": conf,
        "fixed_prf1_conf": fixed_conf,
        "match_iou": 0.50,
        "max_det": max_det,
        "nms": "none",
        "signal_detection": result,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    with (output_dir / "signals.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(result["classes"][0]))
        writer.writeheader()
        writer.writerows(result["classes"])

    print(f"\n{'Class':<18} {'P':>8} {'R':>8} {'F1':>8} {'AP50':>8} {'AP50-95':>9}")
    for row in result["classes"]:
        print(f"{row['class']:<18} {row['precision']:8.3f} {row['recall']:8.3f} "
              f"{row['f1']:8.3f} {row['ap50']:8.3f} {row['map50_95']:9.3f}")
    print("Macro:", result["macro"])

    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("rfdetr_small", "rtdetrv2_s"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--fixed-conf", type=float, default=0.25)
    parser.add_argument("--max-det", type=int, default=300)
    args = parser.parse_args()

    evaluate(args.model, args.weights, args.raw_root, args.output_dir,
             args.conf, args.fixed_conf, args.max_det)


if __name__ == "__main__":
    main()
