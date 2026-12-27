"""Match the ddish-yolo11 101-point AP and greedy box matching protocol."""

import numpy as np


IOU_THRESHOLDS = np.linspace(0.50, 0.95, 10)


def pairwise_box_iou(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 4)
    true = np.asarray(true, dtype=np.float64).reshape(-1, 4)

    if not len(pred) or not len(true):
        return np.zeros((len(pred), len(true)), dtype=np.float64)

    top_left = np.maximum(pred[:, None, :2], true[None, :, :2])
    bottom_right = np.minimum(pred[:, None, 2:], true[None, :, 2:])
    sizes = np.maximum(bottom_right - top_left, 0)
    intersection = sizes[..., 0] * sizes[..., 1]

    pred_area = np.prod(np.maximum(pred[:, 2:] - pred[:, :2], 0), axis=1)
    true_area = np.prod(np.maximum(true[:, 2:] - true[:, :2], 0), axis=1)

    union = pred_area[:, None] + true_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def interpolated_ap(tp: np.ndarray, n_gt: int) -> float:
    if n_gt == 0 or len(tp) == 0 or not tp.any():
        return 0.0

    recall = np.cumsum(tp) / n_gt
    precision = np.cumsum(tp) / np.arange(1, len(tp) + 1)

    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]

    points = np.linspace(0.0, 1.0, 101)
    positions = np.searchsorted(recall, points, side="left")

    return float(precision[positions].mean())


class APAccumulator:
    def __init__(self, class_names: tuple[str, ...], fixed_conf: float = 0.25) -> None:
        self.class_names = class_names
        self.fixed_conf = fixed_conf
        self.gt_count = np.zeros(len(class_names), dtype=np.int64)
        self.scores = [[] for _ in class_names]
        self.matches = [[] for _ in class_names]
        self._ranked_cache = {}

    def update(self, scores: np.ndarray, pred_classes: np.ndarray,
               gt_classes: np.ndarray, ious: np.ndarray) -> None:
        scores = np.asarray(scores, dtype=np.float64)
        pred_classes = np.asarray(pred_classes, dtype=np.int64)
        gt_classes = np.asarray(gt_classes, dtype=np.int64)
        ious = np.asarray(ious, dtype=np.float64)

        self._ranked_cache.clear()
        if ious.shape != (len(scores), len(gt_classes)):
            raise ValueError("IoU matrix shape mismatch")

        for class_id in range(len(self.class_names)):
            pred_ids = np.flatnonzero(pred_classes == class_id)
            pred_ids = pred_ids[np.argsort(-scores[pred_ids], kind="stable")]
            gt_ids = np.flatnonzero(gt_classes == class_id)
            self.gt_count[class_id] += len(gt_ids)

            correct = np.zeros((len(pred_ids), len(IOU_THRESHOLDS)), dtype=bool)
            overlaps = ious[np.ix_(pred_ids, gt_ids)]

            for index, threshold in enumerate(IOU_THRESHOLDS):
                claimed = np.zeros(len(gt_ids), dtype=bool)

                for row_index, row in enumerate(overlaps):
                    available = np.flatnonzero((row >= threshold) & ~claimed)
                    if len(available) == 0:
                        continue

                    match = available[np.argmax(row[available])]
                    claimed[match] = True
                    correct[row_index, index] = True

            self.scores[class_id].append(scores[pred_ids])
            self.matches[class_id].append(correct)

    def ranked(self, class_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Confidence-sorted scores and matched flags, cached across diagnostics."""
        if class_id not in self._ranked_cache:
            if not self.scores[class_id]:
                return np.empty(0), np.empty((0, len(IOU_THRESHOLDS)), dtype=bool)
            scores = np.concatenate(self.scores[class_id])
            correct = np.concatenate(self.matches[class_id], axis=0)
            order = np.argsort(-scores, kind="stable")
            self._ranked_cache[class_id] = (scores[order], correct[order])
        return self._ranked_cache[class_id]

    def precision_recall(self, class_id: int) -> dict:
        """Return measured PR operating points at distinct score cutoffs (IoU50)."""
        scores, correct = self.ranked(class_id)
        n_gt = int(self.gt_count[class_id])
        if not len(scores):
            return {"confidence": np.empty(0), "precision": np.empty(0),
                    "recall": np.empty(0), "tp": np.empty(0, dtype=int),
                    "fp": np.empty(0, dtype=int)}
        # Group tied scores: equal-score predictions cannot be separated by a threshold.
        ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True])
        tp = np.cumsum(correct[:, 0])[ends]
        n = ends + 1
        return {"confidence": scores[ends], "precision": tp / n,
                "recall": tp / n_gt if n_gt else np.zeros(len(ends)),
                "tp": tp, "fp": n - tp}

    def operating_points(self, thresholds) -> list[dict]:
        """P/R/F1 at all cutoffs without rerunning inference or greedy matching."""
        thresholds = np.asarray(list(thresholds), dtype=float)
        if thresholds.ndim != 1 or not np.isfinite(thresholds).all() or np.any(
                (thresholds < 0) | (thresholds > 1)):
            raise ValueError("Invalid confidence thresholds")
        rows = [[] for _ in thresholds]
        for class_id, name in enumerate(self.class_names):
            scores, correct = self.ranked(class_id)
            n_gt = int(self.gt_count[class_id])
            n = np.searchsorted(-scores, -thresholds, side="right")
            cumulative = np.r_[0, np.cumsum(correct[:, 0])]
            for index, (total, tp) in enumerate(zip(n, cumulative[n], strict=True)):
                tp, total = int(tp), int(total)
                p = tp / total if total else 0.
                r = tp / n_gt if n_gt else 0.
                rows[index].append({
                    "class": name, "gt": n_gt, "tp": tp, "fp": total - tp,
                    "fn": n_gt - tp, "precision": p, "recall": r,
                    "f1": 2 * p * r / (p + r) if p + r else 0.,
                })
        result = []
        for threshold, points in zip(thresholds, rows, strict=True):
            evaluable = [p for p in points if p["gt"]]
            macro = {k: float(np.mean([p[k] for p in evaluable])) if evaluable else None
                     for k in ("precision", "recall", "f1")}
            result.append({"confidence": float(threshold), "classes": points, "macro": macro})
        return result

    def summarize(self) -> dict:
        rows = []

        for class_id, name in enumerate(self.class_names):
            scores, correct = self.ranked(class_id)

            n_gt = int(self.gt_count[class_id])
            selected = scores >= self.fixed_conf
            tp = int(correct[selected, 0].sum())
            fp = int(selected.sum()) - tp
            fn = n_gt - tp

            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / n_gt if n_gt else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

            aps = [interpolated_ap(correct[:, i], n_gt) for i in range(len(IOU_THRESHOLDS))]

            rows.append({
                "class": name,
                "gt": n_gt,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "ap50": aps[0] if n_gt else None,
                "ap50_95": float(np.mean(aps)) if n_gt else None,
                "map50_95": float(np.mean(aps)) if n_gt else None,
            })

        evaluable = [row for row in rows if row["gt"] > 0]
        macro = {}

        for key in ("precision", "recall", "f1", "ap50", "map50_95"):
            macro[key] = (
                float(np.mean([row[key] for row in evaluable])) if evaluable else None
            )

        return {"classes": rows, "macro": macro}
