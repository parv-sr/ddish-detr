"""Offline NMS ablation on saved reverse-site box predictions. No GPU required."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.experiment_04_full_patches.diagnostics_core import (
    CLASS_NAMES, arrays, geometry, match, summarize,
)

# Tune suppression only on validation. Same 0.25 P/R/F1 and 0.001 AP
# confidence thresholds, same top-300 candidate set as original diagnostics.
SETTINGS = [("none", 0., False)] + [
    (kind, threshold, agnostic)
    for kind, thresholds in (("iou", (.3, .5, .7)), ("centre", (1., 2., 3.)))
    for threshold in thresholds
    for agnostic in (False, True)
]


def setting_name(setting):
    kind, threshold, agnostic = setting
    if kind == "none":
        return "none"
    return f"{kind}_{threshold:g}_{'agnostic' if agnostic else 'aware'}"


def suppress(boxes, scores, labels, setting, overlaps=None):
    kind, threshold, agnostic = setting
    order = np.argsort(-scores, kind="stable")
    if kind == "none" or not len(order):
        return order
    if overlaps is None:
        overlaps = geometry(boxes, boxes)
    q = overlaps[0 if kind == "iou" else 1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        redundant = q[i, rest] > threshold if kind == "iou" else q[i, rest] <= threshold
        if not agnostic:
            redundant &= labels[rest] == labels[i]
        order = rest[~redundant]
    return np.asarray(keep, dtype=int)


def evaluate(path, settings):
    keys = ["centre_1px", "centre_2px", "centre_3px", "centre_5px", "iou_0.1", "iou_0.25", "iou_0.5"]
    acc = {setting: {k: [[[], [], 0] for _ in CLASS_NAMES] for k in keys} for setting in settings}
    errors = {setting: [] for setting in settings}
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            boxes, scores, labels = arrays(row["pred_boxes_xyxy"], row["scores"], row["classes"])
            gt = np.asarray(row["gt_boxes_xyxy"], dtype=float).reshape(-1, 4)
            gt_labels = np.asarray(row["gt_classes"], dtype=int)
            overlaps = geometry(boxes, boxes)
            iou, dist = geometry(boxes, gt)
            for setting in settings:
                keep = suppress(boxes, scores, labels, setting, overlaps)
                errors[setting].append(int((scores[keep] >= .25).sum()) - len(gt))
                for ci in range(len(CLASS_NAMES)):
                    pi = keep[labels[keep] == ci]
                    gi = np.flatnonzero(gt_labels == ci)
                    for k in keys:
                        is_dist = k.startswith("centre")
                        threshold = float(k.split("_")[1].removesuffix("px"))
                        q = (dist if is_dist else iou)[np.ix_(pi, gi)]
                        bucket = acc[setting][k][ci]
                        bucket[0].append(scores[pi])
                        bucket[1].append(match(q, threshold, is_dist))
                        bucket[2] += len(gi)
    reports = {}
    for setting in settings:
        if not errors[setting]:
            raise ValueError(f"Empty predictions: {path}")
        results = {}
        for k in keys:
            rows = {c: summarize(*bucket) for c, bucket in zip(CLASS_NAMES, acc[setting][k])}
            rows["macro"] = {m: float(np.mean([rows[c][m] for c in CLASS_NAMES if rows[c]["gt"]]))
                             for m in ("precision", "recall", "f1", "ap")}
            results[k] = rows
        reports[setting_name(setting)] = {"matching": results,
                                          "images": len(errors[setting]),
                                          "count_mae": float(np.abs(errors[setting]).mean()),
                                          "count_bias": float(np.mean(errors[setting]))}
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-root", type=Path, default=Path("runs/reverse_site_diagnostics/rtdetrv2_s"))
    p.add_argument("--output", type=Path, default=Path("runs/reverse_site_diagnostics/rtdetrv2_s/nms_sweep.json"))
    p.add_argument("--allow-agnostic-selection", action="store_true",
                   help="Allow cross-class suppression as a validation-selected candidate (not default)")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    validation = evaluate(a.input_root / "valid/predictions.jsonl", SETTINGS)
    eligible = [s for s in SETTINGS if a.allow_agnostic_selection or not s[2]]
    best = max(eligible, key=lambda s: validation[setting_name(s)]["matching"]["centre_3px"]["macro"]["f1"])
    selected = [SETTINGS[0]] if best == SETTINGS[0] else [SETTINGS[0], best]
    test = evaluate(a.input_root / "test/predictions.jsonl", selected)
    for split, reports in (("valid", validation), ("test", test)):
        print(split, flush=True)
        for name, row in reports.items():
            print(name, row["matching"]["centre_3px"]["macro"],
                  "count MAE", row["count_mae"], flush=True)
    result = {"selection": "validation macro F1 at 3px and confidence 0.25",
              "selected": setting_name(best), "minimum_ap_conf": .001, "fixed_conf": .25,
              "candidate_limit": 300, "validation": validation, "test": test}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))
    print("Selected:", setting_name(best), "| Saved:", a.output)


if __name__ == "__main__":
    main()
