"""Score identical native box predictions against both annotation geometries."""
import json
from pathlib import Path

import numpy as np

from experiments.experiment_04_full_patches.diagnostics_core import diagnose, CLASS_NAMES, arrays
from experiments.experiment_05_reverse_site.data import load_partition
from src.data.exported import read_exported
from src.evaluation.evaluate import _predictions
from src.evaluation.metrics import APAccumulator, pairwise_box_iou
from .prepare import standardize


def evaluate_both(raw_root, data_dir, weights, run_dir, manifest, visualize=12):
    originals, parent = load_partition(raw_root)
    standardized, expected = standardize(originals, parent)
    if expected != manifest:
        raise ValueError("Source or geometry differs from training manifest")
    predict = _predictions("rtdetrv2_s", Path(weights).resolve(), CLASS_NAMES)
    reports = {}
    for split in ("train", "valid", "test"):
        _, exported = read_exported(data_dir, split, standardized[split])
        # One inference per patch; both evaluations use exactly the same predictions.
        cache = {}
        for geometry, records in (("standardized", exported), ("original", originals[split])):
            output = Path(run_dir) / "diagnostics" / geometry / split
            accumulator = APAccumulator(CLASS_NAMES, fixed_conf=.25)
            by_path = {r["path"]: r for r in records}

            def predict_and_accumulate(path):
                record = by_path[path]
                key = record["relative_path"]
                if key not in cache:
                    cache[key] = arrays(*predict(path, .001))
                boxes, scores, labels = cache[key]
                gt = np.asarray([a["bbox"] for a in record["annotations"]], dtype=float).reshape(-1, 4)
                gt[:, 2:] += gt[:, :2]
                gt_labels = np.asarray([a["category_id"] for a in record["annotations"]], dtype=int)
                accumulator.update(scores, labels, gt_labels, pairwise_box_iou(boxes, gt))
                return boxes, scores, labels

            report = diagnose(records, predict_and_accumulate, output, visualize)
            report.update(model="rtdetrv2_s", eval_split=split, dataset=manifest["dataset"],
                          evaluation_geometry=geometry, geometry=manifest["geometry"],
                          source_sha256_by_subject=manifest["source_sha256_by_subject"],
                          weights=str(weights), seed=42, signal_detection=accumulator.summarize())
            (output / "metrics.json").write_text(json.dumps(report, indent=2))
            if split == "test":
                reports[geometry] = report
    # Written only once both geometries and all splits are evaluated.
    (Path(run_dir) / "metrics.json").write_text(json.dumps(reports, indent=2))
    return reports
