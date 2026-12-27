"""Validation-only detection error attribution and offline postprocessing probes.

Categories are mutually exclusive, confidence-greedy, and descriptive rather
than causal. A duplicate overlaps an already matched same-class GT at IoU>=.5.
"""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.evaluation.metrics import APAccumulator, pairwise_box_iou

ERRORS = ("tp", "duplicate", "classification", "localization",
          "class_and_localization", "background")
COLORS = {"tp": "#43ef75", "duplicate": "#ffad32", "classification": "#dc65ff",
          "localization": "#54c9ff", "class_and_localization": "#f4e35c",
          "background": "#ff5151", "fn": "#ffffff"}
CLASS_COLORS = ("#31d5f4", "#ff77b4", "#efce39", "#a7f36c")


def classify_predictions(boxes, scores, classes, gt_boxes, gt_classes,
                         fixed_conf=.25, match_iou=.5, weak_iou=.1):
    """Match at IoU50 like APAccumulator; attribute each remaining FP once."""
    ious = pairwise_box_iou(boxes, gt_boxes)
    selected = np.flatnonzero(scores >= fixed_conf)
    selected = selected[np.argsort(-scores[selected], kind="stable")]
    claimed = set()
    rows = []
    for idx in selected:
        same = np.flatnonzero(gt_classes == classes[idx])
        strong = same[ious[idx, same] >= match_iou]
        available = [int(g) for g in strong if int(g) not in claimed]
        gt = None
        if available:
            gt = max(available, key=lambda g: ious[idx, g])
            claimed.add(gt)
            kind = "tp"
        elif len(strong):
            gt = int(strong[np.argmax(ious[idx, strong])])
            kind = "duplicate"
        elif len(gt_boxes):
            gt = int(np.argmax(ious[idx]))
            overlap = ious[idx, gt]
            if overlap >= match_iou:
                kind = "classification"
            elif len(same) and np.max(ious[idx, same]) >= weak_iou:
                gt = int(same[np.argmax(ious[idx, same])])
                kind = "localization"
            elif overlap >= weak_iou:
                kind = "class_and_localization"
            else:
                kind = "background"
        else:
            kind = "background"
        rows.append({"prediction": int(idx), "class_id": int(classes[idx]),
                     "score": float(scores[idx]), "error": kind,
                     "gt_index": gt,
                     "gt_class_id": int(gt_classes[gt]) if gt is not None else None,
                     "iou": float(ious[idx, gt]) if gt is not None else 0.})
    return rows, [i for i in range(len(gt_boxes)) if i not in claimed]


def nms_indices(boxes, scores, classes, threshold):
    """Stable class-aware greedy NMS; suppress only IoU strictly above threshold."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    ious = pairwise_box_iou(boxes, boxes)
    while len(order):
        idx = int(order[0])
        keep.append(idx)
        rest = order[1:]
        order = rest[(classes[rest] != classes[idx]) |
                     (ious[idx, rest] <= threshold)]
    return np.asarray(keep, dtype=np.int64)


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0]) if rows else []
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def summarize_counts(rows):
    values = np.asarray([r["error_count"] for r in rows], dtype=float)
    return {"images": len(rows), "gt": sum(r["gt"] for r in rows),
            "predicted": sum(r["predicted"] for r in rows),
            "mae": float(np.abs(values).mean()) if len(values) else None,
            "rmse": float(np.sqrt((values**2).mean())) if len(values) else None,
            "bias": float(values.mean()) if len(values) else None,
            "exact_fraction": float((values == 0).mean()) if len(values) else None,
            "overcount_images": int((values > 0).sum()),
            "undercount_images": int((values < 0).sum())}


class ErrorAnalysis:
    """Collect one validation inference pass, then analyze cached predictions."""

    def __init__(self, output_dir, class_names, fixed_conf):
        self.root = Path(output_dir)
        self.names = tuple(class_names)
        self.conf = fixed_conf
        self.images = []
        self.errors = []
        self.counts = []
        self.image_rows = []
        self.nms_thresholds = (.3, .5, .7, .9)
        self.nms_metrics = {t: APAccumulator(self.names, fixed_conf)
                            for t in self.nms_thresholds}
        self.removed = Counter()

    def add(self, index, record, boxes, scores, classes, gt_boxes, gt_classes):
        rows, missed = classify_predictions(boxes, scores, classes, gt_boxes,
                                            gt_classes, self.conf)
        image = record["relative_path"]
        counts = Counter(row["error"] for row in rows)
        for row in rows:
            self.errors.append({"image": image, **row,
                                "class": self.names[row["class_id"]],
                                "gt_class": self.names[row["gt_class_id"]]
                                if row["gt_class_id"] is not None else "",
                                "box_xyxy": json.dumps(boxes[row["prediction"]].tolist())})
        for idx in missed:
            self.errors.append({"image": image, "prediction": None,
                                "class_id": int(gt_classes[idx]), "score": None,
                                "error": "fn", "gt_index": idx,
                                "gt_class_id": int(gt_classes[idx]), "iou": None,
                                "class": self.names[gt_classes[idx]],
                                "gt_class": self.names[gt_classes[idx]],
                                "box_xyxy": json.dumps(gt_boxes[idx].tolist())})
        selected = scores >= self.conf
        for cls, name in enumerate(self.names):
            gt = int((gt_classes == cls).sum())
            pred = int(((classes == cls) & selected).sum())
            self.counts.append({"image": image, "class": name, "gt": gt,
                                "predicted": pred, "error_count": pred - gt})
        fusion_ids = {i for i, n in enumerate(self.names) if "fusion" in n.lower()}
        fusion_fp = sum(r["error"] != "tp" and r["class_id"] in fusion_ids for r in rows)
        item = {"image": image, "gt": len(gt_boxes), "predicted": len(rows),
                **{k: counts[k] for k in ERRORS}, "fn": len(missed),
                "fp": len(rows) - counts["tp"], "fusion_fp": fusion_fp,
                "count_error": len(rows) - len(gt_boxes)}
        self.image_rows.append(item)
        self.images.append((index, record, boxes, scores, classes, gt_boxes,
                            gt_classes, rows, missed, item))
        for threshold, metric in self.nms_metrics.items():
            keep = nms_indices(boxes, scores, classes, threshold)
            self.removed[threshold] += int(selected.sum() - selected[keep].sum())
            metric.update(scores[keep], classes[keep], gt_classes,
                          pairwise_box_iou(boxes[keep], gt_boxes))

    def gallery(self, name, items, limit=40):
        folder = self.root / "galleries" / name
        folder.mkdir(parents=True, exist_ok=True)
        for entry in items[:limit]:
            index, record, boxes, scores, classes, gt_boxes, gt_classes, rows, missed, info = entry
            with Image.open(record["path"]) as image:
                image = image.convert("RGB")
            factor = max(1., 360 / max(image.size))
            size = tuple(max(1, round(d * factor)) for d in image.size)
            base = image.resize(size, Image.Resampling.NEAREST)
            scale = np.array([size[0] / image.width, size[1] / image.height] * 2)
            w, h = size
            canvas = Image.new("RGB", (max(760, w * 3 + 24), h + 104), "#202020")
            draw = ImageDraw.Draw(canvas)
            draw.text((5, 3), f"{name} | {info['image']}", fill="white")
            panels = [base.copy() for _ in range(3)]
            def box(panel, coords, label, color):
                d = ImageDraw.Draw(panels[panel])
                xy = tuple(float(v) for v in coords * scale)
                d.rectangle(xy, outline=color, width=2)
                d.text((xy[0], max(0, xy[1]-11)), label, fill=color,
                       stroke_width=1, stroke_fill="black")
            for g, cls in enumerate(gt_classes):
                box(0, gt_boxes[g], str(cls), CLASS_COLORS[int(cls) % 4])
                if g in missed:
                    box(2, gt_boxes[g], f"FN:{cls}", COLORS["fn"])
            for row in rows:
                j, cls = row["prediction"], row["class_id"]
                label = f"{cls}:{scores[j]:.2f}"
                box(1, boxes[j], label, CLASS_COLORS[cls % 4])
                box(2, boxes[j], f"{row['error'][:3]}:{label}", COLORS[row["error"]])
            for i, title in enumerate(("Ground truth", f"Pred >= {self.conf:g}", "Error attribution")):
                x = i * (w+12)
                draw.text((x+3, 20), title, fill="white")
                canvas.paste(panels[i], (x, 36))
            y = h + 42
            draw.text((5, y), f"GT={info['gt']} pred={info['predicted']} TP={info['tp']} "
                      f"FP={info['fp']} FN={info['fn']} dup={info['duplicate']} "
                      f"Fusion FP={info['fusion_fp']}", fill="white")
            for i, (kind, color) in enumerate(COLORS.items()):
                draw.text((5+(i%4)*185, y+15+(i//4)*15), kind, fill=color)
            draw.text((5, y+46), " | ".join(f"{i}: {n}" for i,n in enumerate(self.names)),
                      fill="white")
            canvas.save(folder / f"{index:05d}.png")

    def finish(self, metric):
        fields = ["image", "prediction", "class_id", "score", "error", "gt_index",
                  "gt_class_id", "iou", "class", "gt_class", "box_xyxy"]
        write_csv(self.root / "prediction_errors.csv", self.errors, fields)
        write_csv(self.root / "image_errors.csv", self.image_rows)
        write_csv(self.root / "image_counts.csv", self.counts)
        by_class = []
        confusion = Counter()
        for name in self.names:
            c = Counter(r["error"] for r in self.errors if r["class"] == name)
            by_class.append({"class": name, **{k: c[k] for k in (*ERRORS, "fn")},
                             "fp": sum(c[k] for k in ERRORS if k != "tp")})
        for r in self.errors:
            if r["error"] == "classification":
                confusion[(r["gt_class"], r["class"])] += 1
        write_csv(self.root / "error_breakdown.csv", by_class)
        write_csv(self.root / "class_confusion.csv",
                  [{"ground_truth": a, "predicted": b, "count": n}
                   for (a,b), n in sorted(confusion.items())],
                  ["ground_truth", "predicted", "count"])
        counts = [{"class": n, **summarize_counts([r for r in self.counts if r["class"] == n])}
                  for n in self.names]
        counts.append({"class": "all", **summarize_counts(
            [{"gt": r["gt"], "predicted": r["predicted"], "error_count": r["count_error"]}
             for r in self.image_rows])})
        write_csv(self.root / "count_summary.csv", counts)
        baseline = metric.summarize()
        nms = [{"nms_iou": None, "removed_at_fixed_conf": 0, **baseline}]
        nms.extend({"nms_iou": t, "removed_at_fixed_conf": self.removed[t],
                    **m.summarize()} for t,m in self.nms_metrics.items())
        write_json(self.root / "nms_sweep.json", nms)
        write_csv(self.root / "nms_sweep.csv",
                  [{"nms_iou": r["nms_iou"], "removed_at_fixed_conf": r["removed_at_fixed_conf"],
                    "class": "macro", **r["macro"]} for r in nms] +
                  [{"nms_iou": r["nms_iou"], "removed_at_fixed_conf": r["removed_at_fixed_conf"],
                    "class": c["class"], **{k:c[k] for k in
                    ("precision","recall","f1","ap50","map50_95")}}
                   for r in nms for c in r["classes"]])
        thresholds = np.unique(np.r_[.001, np.arange(.01, 1., .01), self.conf])
        points = metric.operating_points(thresholds)
        best = {}
        for i, name in enumerate(self.names):
            if metric.gt_count[i]:
                point = max(points, key=lambda p: p["classes"][i]["f1"])
                best[name] = {"confidence": point["confidence"], **point["classes"][i]}
        if any(metric.gt_count):
            point = max(points, key=lambda p: p["macro"]["f1"])
            best["macro"] = {"confidence": point["confidence"], **point["macro"]}
        write_json(self.root / "best_validation_thresholds.json", best)
        write_json(self.root / "error_summary.json", {"fixed_conf": self.conf,
                   "match_iou": .5, "weak_iou": .1, "per_class": by_class,
                   "count_summary": counts, "best_validation_thresholds": best,
                   "background_only_images": sum(r["gt"] == 0 for r in self.image_rows),
                   "background_only_images_with_predictions": sum(
                       r["gt"] == 0 and r["predicted"] > 0 for r in self.image_rows)})
        for name, key in (("most_false_positives", "fp"), ("duplicates", "duplicate"),
                          ("fusion_false_positives", "fusion_fp"), ("false_negatives", "fn"),
                          ("overcount", "count_error"), ("class_confusion", "classification"),
                          ("localization", "localization")):
            self.gallery(name, sorted((x for x in self.images if x[-1][key] > 0),
                                      key=lambda x: -x[-1][key]))
        self.gallery("empty_crop_false_positives",
                     sorted((x for x in self.images if x[-1]["gt"] == 0 and x[-1]["fp"]),
                            key=lambda x: -x[-1]["fp"]))
        self.gallery("clean_examples", [x for x in self.images
                     if x[-1]["gt"] > 0 and x[-1]["fp"] == 0 and x[-1]["fn"] == 0])
        self.plots(by_class, counts, nms)

    def plots(self, errors, counts, nms):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        labels = [r["class"] for r in errors]
        fig, ax = plt.subplots(figsize=(9,5))
        bottom = np.zeros(len(labels))
        for kind in ERRORS[1:]:
            values = np.array([r[kind] for r in errors])
            ax.bar(labels, values, bottom=bottom, label=kind, color=COLORS[kind])
            bottom += values
        ax.set(ylabel="False positives", title=f"Validation errors at confidence {self.conf:g}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(self.root / "error_breakdown.png", dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8,5))
        x = np.arange(len(counts))
        ax.bar(x-.18, [r["gt"] for r in counts], .36, label="GT")
        ax.bar(x+.18, [r["predicted"] for r in counts], .36, label="Predicted")
        ax.set_xticks(x, [r["class"] for r in counts], rotation=15)
        ax.set(ylabel="Signals", title="Validation count comparison")
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.root / "count_comparison.png", dpi=160)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(8,5))
        for key in ("precision", "recall", "f1", "ap50", "map50_95"):
            ax.plot(range(len(nms)), [r["macro"][key] for r in nms], marker="o", label=key)
        ax.set_xticks(range(len(nms)), ["none"]+[str(t) for t in self.nms_thresholds])
        ax.set(xlabel="Class-aware NMS IoU", ylabel="Macro metric", ylim=(0,1),
               title="Offline NMS sweep — validation only")
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.root / "nms_sweep.png", dpi=160)
        plt.close(fig)
