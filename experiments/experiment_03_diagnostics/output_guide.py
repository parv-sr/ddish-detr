"""Short guide generated alongside each extended diagnostic report."""

from pathlib import Path


def write_guide(output, *, model, held_out, fixed_conf, visualize):
    guide = f"""# Diagnostic outputs

{model} | held-out subject: {held_out} | **internal validation only**.
One inference pass; score floor 0.001, IoU match 0.50, max 300 predictions.
Error/count analysis uses confidence {fixed_conf:g}; baseline predictions are NMS-free.

| File(s) | What to look for |
|---|---|
| metrics.json, signals.csv | Overall/per-class P, R, F1, AP50 and AP50–95 at the original setting. |
| error_summary.json, error_breakdown.csv/png | Start here: which classes and FP types dominate? |
| prediction_errors.csv, image_errors.csv | Individual predictions and crop-level error counts; find problem images. |
| class_confusion.csv | Wrong-class predictions with IoU >= 0.50; not a full confusion matrix. |
| confidence_sweep.csv/json, precision_confidence.png, recall_confidence.png, f1_confidence.png | How thresholds trade precision against recall; compare F1 peaks. |
| best_validation_thresholds.json | Best macro and per-class F1 thresholds on the validation grid. |
| precision_recall.csv/png | Full confidence-ranked PR curves; stronger curves lie closer to the top right. |
| nms_sweep.csv/json/png | Compare no NMS with IoU 0.3/0.5/0.7/0.9; check whether FP suppression costs recall/AP. |
| image_counts.csv, count_summary.csv, count_comparison.png | Crop/class counts; positive bias means overcounting. MAE/RMSE lower is better. Exact fraction higher is better. |
| predictions.jsonl | All retained boxes (original pixel xyxy), scores, class IDs and GT for replay. |
| predictions/ | Up to {visualize} seeded random GT/prediction comparisons. |
| galleries/ | Up to 40 targeted crops per category: duplicates, Fusion FP, highest FP, empty-crop FP, confusion, localization, overcount, FN and clean cases. |

**Gallery panels:** ground truth, predictions, error overlay. Class IDs follow
metrics.json. Error colors: green TP, orange duplicate, purple class error,
cyan localization, yellow class+localization, red background FP, white FN.

Duplicate = same-class IoU >= 0.50 with an already matched GT.
Localization-related errors have weak overlap >= 0.10. These are matching
heuristics, not proven biological causes. Empty crops can include omitted classes.
Gallery examples are ranked, not representative prevalence samples.

Choose thresholds/NMS on validation only; do not tune on the independent test.
Counting metrics concern annotated signal objects, not an inferred HER2 ratio.
"""
    (Path(output) / "README.md").write_text(guide, encoding="utf-8")
