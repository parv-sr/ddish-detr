"""One consolidated report and five seeded random test overlays."""
import json
import random
from pathlib import Path

import numpy as np

from experiments.experiment_04_full_patches.diagnostics_core import diagnose, CLASS_NAMES, arrays, overlay
from experiments.experiment_05_reverse_site.data import load_partition
from src.data.exported import read_exported
from src.evaluation.evaluate import _predictions
from src.evaluation.metrics import APAccumulator, pairwise_box_iou
from .prepare import standardize


def evaluate_both(raw_root, data_dir, weights, run_dir, manifest):
    originals, parent = load_partition(raw_root)
    standardized, expected = standardize(originals, parent)
    if expected != manifest:
        raise ValueError("Source or geometry differs from training manifest")
    predict = _predictions("rtdetrv2_s", Path(weights).resolve(), CLASS_NAMES)
    run_dir = Path(run_dir)
    report = {
        "experiment": "RT-DETRv2 standardized boxes | HBCH to SNG",
        "model": "rtdetrv2_s", "dataset": manifest["dataset"],
        "geometry": manifest["geometry"], "seed": 42, "weights": str(weights),
        "source_sha256_by_subject": manifest["source_sha256_by_subject"],
        "splits": {},
    }
    for split in ("train", "valid", "test"):
        _, exported = read_exported(data_dir, split, standardized[split])
        cache = {}
        rows = {"subjects": manifest[split]["subjects"]}
        for geometry, records in (("standardized", exported), ("original", originals[split])):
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

            print(f"{split} | {geometry}", flush=True)
            metrics = diagnose(records, predict_and_accumulate, output=None, visualize=0, count_metrics=False)
            metrics["signal_detection"] = accumulator.summarize()
            rows[geometry] = metrics
        report["splits"][split] = rows
        if split == "test":
            gallery = run_dir / "overlays"
            gallery.mkdir(exist_ok=True)
            selected = random.Random(42).sample(originals[split], 5)
            report["overlay_images"] = [r["relative_path"] for r in selected]
            for index, record in enumerate(selected, 1):
                boxes, scores, labels = cache[record["relative_path"]]
                gt = np.asarray([a["bbox"] for a in record["annotations"]], dtype=float).reshape(-1, 4)
                gt[:, 2:] += gt[:, :2]
                gt_labels = np.asarray([a["category_id"] for a in record["annotations"]], dtype=int)
                overlay(record["path"], boxes, scores, labels, gt, gt_labels,
                        gallery / f"{index:02d}.png")
    tmp = run_dir / "metrics.tmp"
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(run_dir / "metrics.json")
    return report
