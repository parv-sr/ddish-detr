"""Optional validation diagnostics: one inference pass, raw predictions and curves."""

import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiments.experiment_03_diagnostics.error_analysis import ErrorAnalysis


class PredictionDiagnostics:
    def __init__(self, output_dir, records, class_names, fixed_conf,
                 enabled, visualize, seed):
        self.output_dir = Path(output_dir)
        self.class_names = class_names
        self.fixed_conf = fixed_conf
        self.enabled = enabled
        self.samples = set(random.Random(seed).sample(
            range(1, len(records) + 1), min(visualize, len(records))))
        if self.samples:
            (self.output_dir / "predictions").mkdir(exist_ok=True)
        self.raw_path = self.output_dir / "predictions.jsonl"
        self.analysis = ErrorAnalysis(output_dir, class_names, fixed_conf) if enabled else None
        if enabled:
            self.raw_path.write_text("", encoding="utf-8")

    def add(self, index, record, boxes, scores, classes, gt_boxes, gt_classes):
        if self.enabled:
            self.analysis.add(index, record, boxes, scores, classes, gt_boxes, gt_classes)
            row = {
                "image": record["relative_path"],
                "width": record["width"], "height": record["height"],
                "boxes_xyxy": boxes.tolist(), "scores": scores.tolist(),
                "classes": classes.tolist(), "gt_boxes_xyxy": gt_boxes.tolist(),
                "gt_classes": gt_classes.tolist(),
            }
            with self.raw_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row) + "\n")
        if index not in self.samples:
            return
        with Image.open(record["path"]) as image:
            image = image.convert("RGB")
        # Enlarge only for inspection; preserve the exact prediction coordinates.
        factor = min(8, max(1, 420 / max(image.size)))
        size = tuple(max(1, round(d * factor)) for d in image.size)
        original = image.resize(size, Image.Resampling.NEAREST)
        scale = np.array([size[0] / image.width, size[1] / image.height] * 2)
        canvas = Image.new("RGB", (size[0] * 2 + 12, size[1] + 60), "#202020")
        colors = ("#31d5f4", "#ff77b4", "#efce39", "#a7f36c")
        for panel, coords, ids, confidences in (
            (0, gt_boxes, gt_classes, None),
            (1, boxes[scores >= self.fixed_conf], classes[scores >= self.fixed_conf],
             scores[scores >= self.fixed_conf]),
        ):
            copy = original.copy()
            draw = ImageDraw.Draw(copy)
            for j, (box, cls) in enumerate(zip(coords, ids, strict=True)):
                color = colors[int(cls) % len(colors)]
                scaled = tuple(float(v) for v in box * scale)
                draw.rectangle(scaled, outline=color, width=1)
                label = str(cls) if confidences is None else f"{cls}:{confidences[j]:.2f}"
                draw.text((scaled[0], max(0, scaled[1] - 10)), label, fill=color,
                          stroke_width=1, stroke_fill="black")
            offset = panel * (size[0] + 12)
            canvas.paste(copy, (offset, 20))
            title = "Ground truth" if panel == 0 else f"Predictions >= {self.fixed_conf:g}"
            ImageDraw.Draw(canvas).text((offset + 2, 3), title, fill="white")
        draw = ImageDraw.Draw(canvas)
        for i, name in enumerate(self.class_names):
            draw.text(((i % 2) * (size[0] + 12), size[1] + 24 + (i // 2) * 14),
                      f"{i}: {name}", fill=colors[i % len(colors)])
        canvas.save(self.output_dir / "predictions" /
                    f"{index:05d}_{Path(record['relative_path']).stem}.png")

    def finish(self, metric):
        if not self.enabled:
            return
        self.analysis.finish(metric)
        thresholds = np.unique(np.r_[.001, np.arange(1, 100) / 100, self.fixed_conf])
        operating = metric.operating_points(thresholds)
        rows = []
        for point in operating:
            for row in point["classes"]:
                rows.append({"confidence": point["confidence"], **row})
            rows.append({"confidence": point["confidence"], "class": "macro",
                         **point["macro"]})
        with (self.output_dir / "confidence_sweep.csv").open("w", newline="",
                                                           encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (self.output_dir / "confidence_sweep.json").write_text(
            json.dumps(operating, indent=2), encoding="utf-8")

        with (self.output_dir / "precision_recall.csv").open("w", newline="",
                                                           encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["class", "confidence", "precision", "recall", "tp", "fp"])
            for i, name in enumerate(self.class_names):
                if not metric.gt_count[i]:
                    continue
                curve = metric.precision_recall(i)
                for point in zip(*(curve[k] for k in
                                   ("confidence", "precision", "recall", "tp", "fp")),
                                 strict=True):
                    writer.writerow([name, *point])

        # Plots are optional at import time, so base synthetic CI remains lightweight.
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5))
        for i, name in enumerate(self.class_names):
            if not metric.gt_count[i]:
                continue
            curve = metric.precision_recall(i)
            ax.plot(curve["recall"], curve["precision"], label=name)
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
               title="Precision–recall at IoU 0.50 (validation)")
        ax.legend()
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(self.output_dir / "precision_recall.png", dpi=160)
        plt.close(fig)

        for key in ("precision", "recall", "f1"):
            fig, ax = plt.subplots(figsize=(7, 5))
            for i, name in enumerate(self.class_names):
                if metric.gt_count[i]:
                    ax.plot(thresholds, [p["classes"][i][key] for p in operating],
                            label=name)
            if any(metric.gt_count):
                ax.plot(thresholds, [p["macro"][key] for p in operating],
                        color="black", linestyle="--", label="Macro")
            ax.set(xlabel="Confidence threshold", ylabel=key.upper(), xlim=(0, 1),
                   ylim=(0, 1.02), title=f"{key.upper()} vs confidence (validation)")
            ax.legend()
            ax.grid(alpha=.2)
            fig.tight_layout()
            fig.savefig(self.output_dir / f"{key}_confidence.png", dpi=160)
            plt.close(fig)
