"""Evaluate both detectors using the YOLO11 signal-box metric definitions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.data.exported import read_exported
from src.data.records import SIGNAL_NAMES, load_records
from src.data.splits import split_random
from src.evaluation.metrics import APAccumulator, pairwise_box_iou
from src.run_metadata import find_run_info


def _predictions(model_name: str, weights: Path, class_names=SIGNAL_NAMES):
    if model_name == "rfdetr_small":
        from src.models.rfdetr import load_model, predict

        model = load_model(weights, class_names)
        return lambda path, conf: predict(model, path, conf)

    if model_name == "rtdetrv2_s":
        import torch

        from src.models.rtdetrv2 import load_finetuned, predict

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        processor, model = load_finetuned(weights, class_names)
        model.to(device).eval()

        return lambda path, conf: predict(model, processor, path, device, conf)

    raise ValueError(f"Unknown detector: {model_name}")


def evaluate(model_name: str, weights: str | Path, raw_root: str | Path,
             output_dir: str | Path, conf: float = 0.001, fixed_conf: float = 0.25,
             max_det: int = 300, *, data_dir: str | Path | None = None,
             eval_split: str = "valid", diagnostics: bool = False,
             visualize: int = 0) -> dict:
    if not 0 <= conf <= fixed_conf <= 1:
        raise ValueError("Require 0 <= conf <= fixed_conf <= 1")
    if max_det < 1:
        raise ValueError("max_det must be positive")

    if eval_split not in ("valid", "test"):
        raise ValueError("Select valid or test for evaluation")
    if diagnostics and conf > 0.05:
        raise ValueError("Diagnostics require minimum AP confidence <= 0.05")
    if diagnostics and eval_split != "valid":
        raise ValueError("Threshold diagnostics are validation-only; do not tune on test")
    if visualize < 0:
        raise ValueError("visualize must be nonnegative")
    weights = Path(weights).resolve()
    output_dir = Path(output_dir)
    if data_dir is None:
        if eval_split != "valid":
            raise ValueError("Legacy Experiment 01 has only a validation split")
        _, validation = split_random(load_records(raw_root), seed=42)
        if len(validation) != 180:
            raise ValueError(f"Expected 180 validation patches, got {len(validation)}")
        manifest = {"split": "random", "seed": 42, "classes": list(SIGNAL_NAMES)}
    else:
        manifest, validation = read_exported(data_dir, eval_split)
        # The training manifest binds the checkpoint to an independent split.
        run_info = find_run_info(weights.parent)
        if manifest.get("dataset"):
            if not run_info.is_file():
                raise FileNotFoundError(f"Checkpoint provenance requires {run_info}")
            saved = json.loads(run_info.read_text(encoding="utf-8"))
            if saved["model"] != model_name or saved["manifest"] != manifest:
                raise ValueError("Checkpoint training manifest does not match dataset")

    class_names = tuple(manifest["classes"])
    run_prediction = _predictions(model_name, weights, class_names)
    metric = APAccumulator(class_names, fixed_conf=fixed_conf)
    output_dir.mkdir(parents=True, exist_ok=True)

    extras = None
    if diagnostics or visualize:
        from src.evaluation.diagnostics import PredictionDiagnostics

        extras = PredictionDiagnostics(output_dir, validation, class_names,
                                       fixed_conf, diagnostics, visualize, manifest["seed"])

    for index, record in enumerate(validation, start=1):
        boxes, scores, classes = run_prediction(record["path"], conf)

        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        classes = np.asarray(classes, dtype=np.int64).reshape(-1)

        if len(boxes) != len(scores) or len(scores) != len(classes):
            raise ValueError("Prediction arrays have inconsistent sizes")
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError("Non-finite predictions encountered")
        if np.any((classes < 0) | (classes >= len(class_names))):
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
        if extras is not None:
            extras.add(index, record, boxes, scores, classes, gt_boxes, gt_classes)

        if index % 30 == 0:
            print(f"Evaluated {index}/{len(validation)} patches", flush=True)

    result = metric.summarize()
    report = {
        "model": model_name,
        "weights": str(weights),
        "split": manifest["split"],
        "seed": manifest["seed"],
        "eval_split": eval_split,
        "evaluation_images": len(validation),
        "minimum_ap_conf": conf,
        "fixed_prf1_conf": fixed_conf,
        "match_iou": 0.50,
        "max_det": max_det,
        "nms": "none",
        "signal_detection": result,
    }

    if eval_split == "valid":
        report["validation_images"] = len(validation)
    if data_dir is not None:
        report["dataset_dir"] = str(Path(data_dir).resolve())
        report["dataset"] = manifest.get("dataset", "legacy")
        report["held_out_subject"] = manifest.get("held_out_subject")
        report["classes"] = list(class_names)
        report["source_sha256_by_subject"] = manifest.get("source_sha256_by_subject")
    if extras is not None:
        extras.finish(metric)
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    # Historical Experiment 01 retains its CSV; new baseline runs write JSON only.
    if data_dir is None or diagnostics:
        with (output_dir / "signals.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(result["classes"][0]))
            writer.writeheader()
            writer.writerows(result["classes"])

    print(f"\n{'Class':<18} {'P':>8} {'R':>8} {'F1':>8} {'AP50':>8} {'AP50-95':>9}")
    for row in result["classes"]:
        values = [row[key] for key in ("precision", "recall", "f1", "ap50", "map50_95")]
        formatted = " ".join(f"{v:8.3f}" if v is not None else f"{'N/A':>8}" for v in values)
        print(f"{row['class']:<18} {formatted}")
    print("Macro:", result["macro"])

    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("rfdetr_small", "rtdetrv2_s"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"),
                        help="Legacy Experiment 01 source")
    parser.add_argument("--data-dir", type=Path, help="Prepared COCO export containing manifest")
    parser.add_argument("--eval-split", choices=("valid", "test"), default="valid")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.001)
    parser.add_argument("--fixed-conf", type=float, default=0.25)
    parser.add_argument("--max-det", type=int, default=300)
    args = parser.parse_args()

    evaluate(args.model, args.weights, args.raw_root, args.output_dir,
             args.conf, args.fixed_conf, args.max_det, data_dir=args.data_dir,
             eval_split=args.eval_split)


if __name__ == "__main__":
    main()
